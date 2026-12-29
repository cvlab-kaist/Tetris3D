"""Visible-3D-token to invisible-3D-token attention branches."""

from __future__ import annotations

from dataclasses import dataclass
import math
import types
import warnings
from typing import Any, Callable, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.attention.modules import MultiHeadRMSNorm
from ..modules.norm import LayerNorm32
from ..modules.sparse import SparseTensor
from ..modules.sparse.attention.modules import SparseMultiHeadRMSNorm


class AmodalAttentionError(RuntimeError):
    """Stable error for a missing/misaligned visibility contract."""


AMODAL_VISIBLE_TOKEN_MASK_KEY = "__amodal_visible_token_mask__"
AMODAL_INVISIBLE_TOKEN_MASK_KEY = "__amodal_invisible_token_mask__"
AMODAL_VISIBILITY_DEPTH_DROPPED_KEY = "__amodal_visibility_depth_dropped__"
AMODAL_COMPLETION_DROPPED_KEY = "__amodal_completion_dropped__"
AMODAL_DDP_CARRIER_KEYS = (
    AMODAL_VISIBLE_TOKEN_MASK_KEY,
    AMODAL_INVISIBLE_TOKEN_MASK_KEY,
    AMODAL_VISIBILITY_DEPTH_DROPPED_KEY,
    AMODAL_COMPLETION_DROPPED_KEY,
)

DINO_FULLY_VALID_EPSILON = 1e-6


class AmodalCondition(dict):
    """Ordered legacy condition keys plus non-key DINO token roles."""

    def __init__(
        self,
        values: Mapping[str, Any],
        *,
        amodal_visible_token_mask: torch.Tensor,
        amodal_invisible_token_mask: torch.Tensor,
        visibility_depth_dropped: Optional[torch.Tensor] = None,
        amodal_completion_dropped: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(values)
        self.amodal_visible_token_mask = amodal_visible_token_mask
        self.amodal_invisible_token_mask = amodal_invisible_token_mask
        self.visibility_depth_dropped = visibility_depth_dropped
        self.amodal_completion_dropped = amodal_completion_dropped


def pack_amodal_ddp_condition(
    values: Mapping[str, Any],
    *,
    amodal_visible_token_mask: torch.Tensor,
    amodal_invisible_token_mask: torch.Tensor,
    visibility_depth_dropped: Optional[torch.Tensor] = None,
    amodal_completion_dropped: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Pack hidden amodal metadata into a plain DDP-transferable mapping.

    PyTorch DDP reconstructs every ``dict`` subclass as ``type(obj)(items)``.
    Passing :class:`AmodalCondition` across that boundary therefore loses its
    non-key attributes.  Reserved trailing keys carry the tensors only until
    model entry; ``unpack_amodal_ddp_condition`` removes them before any
    frozen spatial-control or cross-attention ABI sees the condition.
    """
    if not isinstance(values, Mapping):
        raise TypeError("amodal condition values must be a mapping")
    collision = [key for key in AMODAL_DDP_CARRIER_KEYS if key in values]
    if collision:
        raise AmodalAttentionError(
            "amodal DDP carrier key collision: " + ", ".join(collision)
        )
    if not isinstance(amodal_visible_token_mask, torch.Tensor):
        raise TypeError("amodal visibility carrier must be a tensor")
    if not isinstance(amodal_invisible_token_mask, torch.Tensor):
        raise TypeError("amodal invisibility carrier must be a tensor")
    result = dict(values)
    result[AMODAL_VISIBLE_TOKEN_MASK_KEY] = amodal_visible_token_mask
    result[AMODAL_INVISIBLE_TOKEN_MASK_KEY] = amodal_invisible_token_mask
    result[AMODAL_VISIBILITY_DEPTH_DROPPED_KEY] = visibility_depth_dropped
    result[AMODAL_COMPLETION_DROPPED_KEY] = amodal_completion_dropped
    return result


def unpack_amodal_ddp_condition(
    condition: Mapping[str, Any],
) -> tuple[
    dict[str, Any],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Remove the DDP carrier atomically and return the legacy condition."""
    if isinstance(condition, AmodalCondition):
        return (
            dict(condition),
            condition.amodal_visible_token_mask,
            condition.amodal_invisible_token_mask,
            condition.visibility_depth_dropped,
            condition.amodal_completion_dropped,
        )
    if not isinstance(condition, Mapping):
        raise TypeError("amodal model condition must be a mapping")
    present = tuple(key in condition for key in AMODAL_DDP_CARRIER_KEYS)
    if any(present) and not all(present):
        raise AmodalAttentionError("amodal DDP carrier is incomplete")
    values = dict(condition)
    if not all(present):
        return values, None, None, None, None
    visible = values.pop(AMODAL_VISIBLE_TOKEN_MASK_KEY)
    invisible = values.pop(AMODAL_INVISIBLE_TOKEN_MASK_KEY)
    visibility_drop = values.pop(AMODAL_VISIBILITY_DEPTH_DROPPED_KEY)
    completion_drop = values.pop(AMODAL_COMPLETION_DROPPED_KEY)
    if not isinstance(visible, torch.Tensor):
        raise TypeError("amodal visibility carrier must remain a tensor")
    if not isinstance(invisible, torch.Tensor):
        raise TypeError("amodal invisibility carrier must remain a tensor")
    for name, value in (
        ("visibility-depth dropout", visibility_drop),
        ("amodal-completion dropout", completion_drop),
    ):
        if value is not None and not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} carrier must be a tensor or None")
    return values, visible, invisible, visibility_drop, completion_drop


def projected_dino_token_roles(
    valid_weight: torch.Tensor,
    *,
    active_mask: Optional[torch.Tensor] = None,
    fully_valid_epsilon: float = DINO_FULLY_VALID_EPSILON,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition projected 3D tokens by their interpolated DINO validity.

    Fully DINO-valid active tokens provide K/V evidence.  Active tokens with
    any material learned-null contribution become invisible queries.  Tokens
    without a valid camera projection are inactive rather than being mistaken
    for an occluded image region.
    """
    if (
        not isinstance(valid_weight, torch.Tensor)
        or not torch.is_floating_point(valid_weight)
        or valid_weight.ndim < 2
        or valid_weight.shape[-1] != 1
    ):
        raise AmodalAttentionError(
            "projected DINO validity must be floating [...,1]"
        )
    weights = valid_weight[..., 0]
    if active_mask is None:
        active = torch.ones_like(weights, dtype=torch.bool)
    else:
        if (
            not isinstance(active_mask, torch.Tensor)
            or active_mask.dtype != torch.bool
        ):
            raise AmodalAttentionError("DINO role active mask must be bool")
        active = (
            active_mask[..., 0]
            if active_mask.shape == valid_weight.shape
            else active_mask
        )
        if active.shape != weights.shape or active.device != weights.device:
            raise AmodalAttentionError(
                "DINO validity and active mask must be row aligned"
            )
    if valid_weight.device != active.device:
        raise AmodalAttentionError("DINO role tensors must share a device")
    if not 0.0 <= float(fully_valid_epsilon) < 1.0:
        raise AmodalAttentionError("fully-valid epsilon must lie in [0,1)")
    fully_visible = weights >= (1.0 - float(fully_valid_epsilon))
    visible = (active & fully_visible).contiguous()
    invisible = (active & ~fully_visible).contiguous()
    return visible, invisible


@dataclass(frozen=True)
class InitializationRecord:
    target: str
    source: str
    status: str
    target_shape: tuple[int, ...]
    source_shape: tuple[int, ...] | None


def _validate_dense_mask(mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or tuple(mask.shape) != tuple(x.shape[:2])
        or mask.device != x.device
    ):
        raise AmodalAttentionError("dense visibility must be bool [B,L] on x.device")
    return mask


def _validate_sparse_mask(mask: torch.Tensor, x: SparseTensor) -> torch.Tensor:
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or tuple(mask.shape) != (x.feats.shape[0],)
        or mask.device != x.device
        or not mask.is_contiguous()
    ):
        raise AmodalAttentionError("sparse visibility must be contiguous bool [T]")
    return mask


def _ddp_safe_zero_anchor(module: nn.Module, reference: torch.Tensor) -> torch.Tensor:
    """Return scalar zero connected to every trainable branch parameter."""
    anchor = reference.new_zeros(())
    for parameter in module.parameters():
        if parameter.requires_grad:
            anchor = anchor + parameter.reshape(-1)[0].to(reference.dtype) * 0.0
    return anchor


class DenseVisibleToInvisibleAttention(nn.Module):
    """Sample-local full attention that updates only invisible dense tokens."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        *,
        kv_scope: str,
        qk_rms_norm: bool,
    ) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        if kv_scope not in {"visible", "all"}:
            raise ValueError("kv_scope must be visible or all")
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = channels // num_heads
        self.kv_scope = kv_scope
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.to_q = nn.Linear(channels, channels, bias=True)
        self.to_kv = nn.Linear(channels, 2 * channels, bias=True)
        self.qk_rms_norm = bool(qk_rms_norm)
        if self.qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels, bias=True)
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self._debug_sink: Optional[Callable[[Mapping[str, Any]], None]] = None
        self._last_debug: dict[str, torch.Tensor] = {}
        self.runtime_enabled = True

    def set_debug_sink(self, sink: Optional[Callable[[Mapping[str, Any]], None]]) -> None:
        if sink is not None and not callable(sink):
            raise TypeError("attention debug sink must be callable or None")
        self._debug_sink = sink

    def forward(
        self,
        x: torch.Tensor,
        visible_mask: torch.Tensor,
        invisible_mask: torch.Tensor,
    ) -> torch.Tensor:
        visible = _validate_dense_mask(visible_mask, x)
        invisible = _validate_dense_mask(invisible_mask, x)
        if bool((visible & invisible).any()):
            raise AmodalAttentionError("dense visible/invisible roles overlap")
        output = torch.zeros_like(x)
        if not self.runtime_enabled:
            zero_norm = x.new_zeros(x.shape[0], dtype=torch.float32)
            self._last_debug = {
                "gate": self.gate.detach().float(),
                "visible_count": visible.sum(dim=1),
                "invisible_count": invisible.sum(dim=1),
                "ungated_residual_norm": zero_norm,
                "gated_residual_norm": zero_norm,
            }
            if self._debug_sink is not None:
                self._debug_sink({**self._last_debug, "attention_examples": ()})
            return output + _ddp_safe_zero_anchor(self, output)
        normalized = self.norm(x)
        visible_counts = []
        invisible_counts = []
        residual_norms = []
        ungated_residual_norms = []
        attention_examples = []
        for batch_index in range(x.shape[0]):
            visible_index = torch.nonzero(visible[batch_index], as_tuple=False).flatten()
            invisible_index = torch.nonzero(
                invisible[batch_index], as_tuple=False
            ).flatten()
            visible_counts.append(int(visible_index.numel()))
            invisible_counts.append(int(invisible_index.numel()))
            if visible_index.numel() == 0 or invisible_index.numel() == 0:
                residual_norms.append(torch.zeros((), device=x.device))
                ungated_residual_norms.append(torch.zeros((), device=x.device))
                continue
            key_index = (
                visible_index
                if self.kv_scope == "visible"
                else torch.arange(x.shape[1], device=x.device)
            )
            query = self.to_q(normalized[batch_index, invisible_index]).reshape(
                -1, self.num_heads, self.head_dim
            )
            key, value = self.to_kv(
                normalized[batch_index, key_index]
            ).reshape(-1, 2, self.num_heads, self.head_dim).unbind(dim=1)
            if self.qk_rms_norm:
                query = self.q_rms_norm(query)
                key = self.k_rms_norm(key)
            attended = F.scaled_dot_product_attention(
                query.permute(1, 0, 2).unsqueeze(0),
                key.permute(1, 0, 2).unsqueeze(0),
                value.permute(1, 0, 2).unsqueeze(0),
            )[0].permute(1, 0, 2).reshape(-1, self.channels)
            delta = self.to_out(attended)
            gated = delta * self.gate.to(dtype=delta.dtype)
            output[batch_index, invisible_index] = gated
            ungated_residual_norms.append(delta.float().norm(dim=-1).mean())
            residual_norms.append(gated.float().norm(dim=-1).mean())
            if self._debug_sink is not None:
                count = min(32, int(query.shape[0]))
                chosen = torch.linspace(
                    0,
                    int(query.shape[0]) - 1,
                    count,
                    device=x.device,
                ).round().long().unique(sorted=True)
                logits = torch.einsum(
                    "qhd,khd->hqk", query[chosen].float(), key.float()
                ) / math.sqrt(float(self.head_dim))
                attention_examples.append(
                    {
                        "batch_index": batch_index,
                        "query_token_indices": invisible_index[chosen].detach().cpu(),
                        "key_token_indices": key_index.detach().cpu(),
                        "head_mean_attention": logits.softmax(dim=-1)
                        .mean(dim=0)
                        .detach()
                        .cpu(),
                    }
                )
        self._last_debug = {
            "gate": self.gate.detach().float(),
            "visible_count": torch.tensor(visible_counts, device=x.device),
            "invisible_count": torch.tensor(invisible_counts, device=x.device),
            "ungated_residual_norm": torch.stack(ungated_residual_norms).detach(),
            "gated_residual_norm": torch.stack(residual_norms).detach(),
        }
        if self._debug_sink is not None:
            self._debug_sink(
                {**self._last_debug, "attention_examples": tuple(attention_examples)}
            )
        return output + _ddp_safe_zero_anchor(self, output)


class SparseVisibleToInvisibleAttention(nn.Module):
    """Varlen sample-local attention that never crosses sparse batch rows."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        *,
        kv_scope: str,
        qk_rms_norm: bool,
    ) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        if kv_scope not in {"visible", "all"}:
            raise ValueError("kv_scope must be visible or all")
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = channels // num_heads
        self.kv_scope = kv_scope
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.to_q = nn.Linear(channels, channels, bias=True)
        self.to_kv = nn.Linear(channels, 2 * channels, bias=True)
        self.qk_rms_norm = bool(qk_rms_norm)
        if self.qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels, bias=True)
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self._debug_sink: Optional[Callable[[Mapping[str, Any]], None]] = None
        self._last_debug: dict[str, torch.Tensor] = {}

    def set_debug_sink(self, sink: Optional[Callable[[Mapping[str, Any]], None]]) -> None:
        if sink is not None and not callable(sink):
            raise TypeError("attention debug sink must be callable or None")
        self._debug_sink = sink

    def forward(
        self,
        x: SparseTensor,
        visible_mask: torch.Tensor,
        invisible_mask: torch.Tensor,
    ) -> SparseTensor:
        visible = _validate_sparse_mask(visible_mask, x)
        invisible = _validate_sparse_mask(invisible_mask, x)
        if bool((visible & invisible).any()):
            raise AmodalAttentionError("sparse visible/invisible roles overlap")
        normalized = self.norm(x.feats)
        output = torch.zeros_like(x.feats)
        visible_counts = []
        invisible_counts = []
        residual_norms = []
        ungated_residual_norms = []
        attention_examples = []
        for layout in x.layout:
            local_visible = visible[layout]
            local_invisible = invisible[layout]
            visible_index = torch.nonzero(local_visible, as_tuple=False).flatten()
            invisible_index = torch.nonzero(
                local_invisible, as_tuple=False
            ).flatten()
            visible_counts.append(int(visible_index.numel()))
            invisible_counts.append(int(invisible_index.numel()))
            if visible_index.numel() == 0 or invisible_index.numel() == 0:
                residual_norms.append(torch.zeros((), device=x.device))
                ungated_residual_norms.append(torch.zeros((), device=x.device))
                continue
            key_index = (
                visible_index
                if self.kv_scope == "visible"
                else torch.arange(layout.stop - layout.start, device=x.device)
            )
            rows = normalized[layout]
            query = self.to_q(rows[invisible_index]).reshape(
                -1, self.num_heads, self.head_dim
            )
            key, value = self.to_kv(rows[key_index]).reshape(
                -1, 2, self.num_heads, self.head_dim
            ).unbind(dim=1)
            if self.qk_rms_norm:
                query = self.q_rms_norm(query)
                key = self.k_rms_norm(key)
            attended = F.scaled_dot_product_attention(
                query.permute(1, 0, 2).unsqueeze(0),
                key.permute(1, 0, 2).unsqueeze(0),
                value.permute(1, 0, 2).unsqueeze(0),
            )[0].permute(1, 0, 2).reshape(-1, self.channels)
            delta = self.to_out(attended)
            gated = delta * self.gate.to(dtype=delta.dtype)
            global_invisible = invisible_index + int(layout.start)
            output[global_invisible] = gated
            ungated_residual_norms.append(delta.float().norm(dim=-1).mean())
            residual_norms.append(gated.float().norm(dim=-1).mean())
            if self._debug_sink is not None:
                count = min(32, int(query.shape[0]))
                chosen = torch.linspace(
                    0,
                    int(query.shape[0]) - 1,
                    count,
                    device=x.device,
                ).round().long().unique(sorted=True)
                logits = torch.einsum(
                    "qhd,khd->hqk", query[chosen].float(), key.float()
                ) / math.sqrt(float(self.head_dim))
                attention_examples.append(
                    {
                        "batch_index": len(visible_counts) - 1,
                        "query_token_indices": (
                            invisible_index[chosen] + int(layout.start)
                        )
                        .detach()
                        .cpu(),
                        "key_token_indices": (key_index + int(layout.start))
                        .detach()
                        .cpu(),
                        "head_mean_attention": logits.softmax(dim=-1)
                        .mean(dim=0)
                        .detach()
                        .cpu(),
                    }
                )
        self._last_debug = {
            "gate": self.gate.detach().float(),
            "visible_count": torch.tensor(visible_counts, device=x.device),
            "invisible_count": torch.tensor(invisible_counts, device=x.device),
            "ungated_residual_norm": torch.stack(ungated_residual_norms).detach(),
            "gated_residual_norm": torch.stack(residual_norms).detach(),
        }
        if self._debug_sink is not None:
            self._debug_sink(
                {**self._last_debug, "attention_examples": tuple(attention_examples)}
            )
        output = output + _ddp_safe_zero_anchor(self, output)
        return x.replace(output)


def _underlying_cross_attention(value: nn.Module) -> nn.Module:
    current = value
    visited = set()
    while hasattr(current, "cross_attn_block"):
        if id(current) in visited:
            raise AmodalAttentionError("cross-attention wrapper cycle")
        visited.add(id(current))
        current = current.cross_attn_block
    for name in ("to_q", "to_kv", "to_out"):
        if not hasattr(current, name):
            raise AmodalAttentionError(f"underlying cross attention lacks {name}")
    return current


def _copy_parameter(
    target: torch.Tensor,
    source: Optional[torch.Tensor],
    *,
    target_name: str,
    source_name: str,
    records: list[InitializationRecord],
) -> None:
    if source is None or tuple(source.shape) != tuple(target.shape):
        warnings.warn(
            "AMODAL-ROBUSTNESS shape-aware initialization fallback: "
            f"{target_name} {tuple(target.shape)} <- {source_name} "
            f"{None if source is None else tuple(source.shape)}; keeping the "
            "deterministic module initializer",
            RuntimeWarning,
            stacklevel=2,
        )
        records.append(
            InitializationRecord(
                target=target_name,
                source=source_name,
                status="deterministic_standard_init",
                target_shape=tuple(target.shape),
                source_shape=None if source is None else tuple(source.shape),
            )
        )
        return
    target.data.copy_(source.detach().to(device=target.device, dtype=target.dtype))
    records.append(
        InitializationRecord(
            target=target_name,
            source=source_name,
            status="copied",
            target_shape=tuple(target.shape),
            source_shape=tuple(source.shape),
        )
    )


def initialize_shape_aware(
    block: nn.Module,
    branch: nn.Module,
    *,
    block_index: int,
) -> tuple[InitializationRecord, ...]:
    """Copy only semantic/shape-compatible pretrained tensors."""
    records: list[InitializationRecord] = []
    cross = _underlying_cross_attention(block.cross_attn)
    self_attention = block.self_attn
    _copy_parameter(
        branch.norm.weight,
        getattr(block.norm2, "weight", None),
        target_name=f"blocks.{block_index}.amodal_completion.norm.weight",
        source_name=f"blocks.{block_index}.norm2.weight",
        records=records,
    )
    _copy_parameter(
        branch.norm.bias,
        getattr(block.norm2, "bias", None),
        target_name=f"blocks.{block_index}.amodal_completion.norm.bias",
        source_name=f"blocks.{block_index}.norm2.bias",
        records=records,
    )
    for suffix in ("weight", "bias"):
        _copy_parameter(
            getattr(branch.to_q, suffix),
            getattr(cross.to_q, suffix, None),
            target_name=f"blocks.{block_index}.amodal_completion.to_q.{suffix}",
            source_name=f"blocks.{block_index}.cross_attn.to_q.{suffix}",
            records=records,
        )
    qkv = self_attention.to_qkv
    channels = branch.channels
    for suffix in ("weight", "bias"):
        source = getattr(qkv, suffix, None)
        source_kv = None if source is None else source[channels : 3 * channels]
        _copy_parameter(
            getattr(branch.to_kv, suffix),
            source_kv,
            target_name=f"blocks.{block_index}.amodal_completion.to_kv.{suffix}",
            source_name=f"blocks.{block_index}.self_attn.to_qkv.{suffix}[K:V]",
            records=records,
        )
    for suffix in ("weight", "bias"):
        _copy_parameter(
            getattr(branch.to_out, suffix),
            getattr(cross.to_out, suffix, None),
            target_name=f"blocks.{block_index}.amodal_completion.to_out.{suffix}",
            source_name=f"blocks.{block_index}.cross_attn.to_out.{suffix}",
            records=records,
        )
    if branch.qk_rms_norm:
        _copy_parameter(
            branch.q_rms_norm.gamma,
            getattr(getattr(cross, "q_rms_norm", None), "gamma", None),
            target_name=f"blocks.{block_index}.amodal_completion.q_rms_norm.gamma",
            source_name=f"blocks.{block_index}.cross_attn.q_rms_norm.gamma",
            records=records,
        )
        _copy_parameter(
            branch.k_rms_norm.gamma,
            getattr(getattr(self_attention, "k_rms_norm", None), "gamma", None),
            target_name=f"blocks.{block_index}.amodal_completion.k_rms_norm.gamma",
            source_name=f"blocks.{block_index}.self_attn.k_rms_norm.gamma",
            records=records,
        )
    with torch.no_grad():
        branch.gate.zero_()
    if branch.gate.dtype != torch.float32 or float(branch.gate.detach()) != 0.0:
        raise AmodalAttentionError("amodal residual gate must be exact FP32 +0")
    records.append(
        InitializationRecord(
            target=f"blocks.{block_index}.amodal_completion.gate",
            source="exact_fp32_zero",
            status="zero_initialized",
            target_shape=(),
            source_shape=(),
        )
    )
    return tuple(records)


def _dense_amodal_inner(
    block,
    x: torch.Tensor,
    mod: torch.Tensor,
    context: Mapping[str, Any],
    phases: Optional[torch.Tensor],
    visible_mask: torch.Tensor,
    invisible_mask: torch.Tensor,
) -> torch.Tensor:
    if block.share_mod:
        values = (block.modulation + mod).type(mod.dtype).chunk(6, dim=1)
    else:
        values = block.adaLN_modulation(mod).chunk(6, dim=1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = values
    h = block.norm1(x)
    h = h * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
    h = block.self_attn(h, phases=phases)
    x = x + h * gate_msa.unsqueeze(1)
    h = block.cross_attn(block.norm2(x), context)
    x = x + h
    x = x + block.amodal_completion(x, visible_mask, invisible_mask)
    h = block.norm3(x)
    h = h * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
    h = block.mlp(h)
    return x + h * gate_mlp.unsqueeze(1)


def _dense_amodal_forward(block, x, mod, context, phases=None):
    visible = getattr(context, "amodal_visible_token_mask", None)
    invisible = getattr(context, "amodal_invisible_token_mask", None)
    if visible is None or invisible is None:
        raise AmodalAttentionError("enabled dense amodal block lacks DINO roles")
    if block.use_checkpoint:
        return torch.utils.checkpoint.checkpoint(
            block._amodal_inner,
            x,
            mod,
            context,
            phases,
            visible,
            invisible,
            use_reentrant=False,
        )
    return block._amodal_inner(x, mod, context, phases, visible, invisible)


def _sparse_amodal_inner(
    block,
    x,
    mod,
    context,
    visible_mask,
    invisible_mask,
):
    if block.share_mod:
        values = (block.modulation + mod).type(mod.dtype).chunk(6, dim=1)
    else:
        values = block.adaLN_modulation(mod).chunk(6, dim=1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = values
    h = x.replace(block.norm1(x.feats))
    h = block.self_attn(h * (1 + scale_msa) + shift_msa)
    x = x + h * gate_msa
    h = block.cross_attn(x.replace(block.norm2(x.feats)), context)
    x = x + h
    x = x + block.amodal_completion(x, visible_mask, invisible_mask)
    h = x.replace(block.norm3(x.feats))
    h = block.mlp(h * (1 + scale_mlp) + shift_mlp)
    return x + h * gate_mlp


def _sparse_amodal_forward(block, x, mod, context):
    surface = context.get("surface_field") if isinstance(context, Mapping) else None
    visible = getattr(surface, "_amodal_visible_token_mask", None)
    invisible = getattr(surface, "_amodal_invisible_token_mask", None)
    if visible is None or invisible is None:
        raise AmodalAttentionError("enabled sparse amodal block lacks DINO roles")
    if block.use_checkpoint:
        return torch.utils.checkpoint.checkpoint(
            block._amodal_inner,
            x,
            mod,
            context,
            visible,
            invisible,
            use_reentrant=False,
        )
    return block._amodal_inner(x, mod, context, visible, invisible)


def _projection_dtype(block: nn.Module) -> torch.dtype:
    return block.self_attn.to_qkv.weight.dtype


def install_dense_amodal_branch(
    block: nn.Module,
    *,
    block_index: int,
    channels: int,
    num_heads: int,
    kv_scope: str,
    initialization_seed: int,
) -> tuple[InitializationRecord, ...]:
    if hasattr(block, "amodal_completion"):
        raise AmodalAttentionError("dense amodal branch is already installed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(initialization_seed + block_index))
        branch = DenseVisibleToInvisibleAttention(
            channels,
            num_heads,
            kv_scope=kv_scope,
            qk_rms_norm=bool(block.self_attn.qk_rms_norm),
        )
    branch.to(device=block.self_attn.to_qkv.weight.device, dtype=_projection_dtype(block))
    branch.gate.data = branch.gate.data.float()
    block.add_module("amodal_completion", branch)
    records = initialize_shape_aware(block, branch, block_index=block_index)
    block._amodal_inner = types.MethodType(_dense_amodal_inner, block)
    block.forward = types.MethodType(_dense_amodal_forward, block)
    return records


def install_sparse_amodal_branch(
    block: nn.Module,
    *,
    block_index: int,
    channels: int,
    num_heads: int,
    kv_scope: str,
    initialization_seed: int,
) -> tuple[InitializationRecord, ...]:
    if hasattr(block, "amodal_completion"):
        raise AmodalAttentionError("sparse amodal branch is already installed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(initialization_seed + block_index))
        branch = SparseVisibleToInvisibleAttention(
            channels,
            num_heads,
            kv_scope=kv_scope,
            qk_rms_norm=bool(block.self_attn.qk_rms_norm),
        )
    branch.to(device=block.self_attn.to_qkv.weight.device, dtype=_projection_dtype(block))
    branch.gate.data = branch.gate.data.float()
    block.add_module("amodal_completion", branch)
    records = initialize_shape_aware(block, branch, block_index=block_index)
    block._amodal_inner = types.MethodType(_sparse_amodal_inner, block)
    block.forward = types.MethodType(_sparse_amodal_forward, block)
    return records


def amodal_state_key_prefixes(block_indices: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(f"blocks.{index}.amodal_completion." for index in block_indices)


__all__ = [
    "AMODAL_COMPLETION_DROPPED_KEY",
    "AMODAL_DDP_CARRIER_KEYS",
    "AMODAL_INVISIBLE_TOKEN_MASK_KEY",
    "AMODAL_VISIBILITY_DEPTH_DROPPED_KEY",
    "AMODAL_VISIBLE_TOKEN_MASK_KEY",
    "DINO_FULLY_VALID_EPSILON",
    "AmodalAttentionError",
    "AmodalCondition",
    "DenseVisibleToInvisibleAttention",
    "InitializationRecord",
    "SparseVisibleToInvisibleAttention",
    "amodal_state_key_prefixes",
    "initialize_shape_aware",
    "install_dense_amodal_branch",
    "install_sparse_amodal_branch",
    "pack_amodal_ddp_condition",
    "projected_dino_token_roles",
    "unpack_amodal_ddp_condition",
]
