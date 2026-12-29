"""Sparse projection attention with typed, zero-gated surface interaction."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn

from ..basic import SparseTensor, VarLenTensor
from ...slat_surface_field.contract import (
    SURFACE_FIELD_WIDTH,
    SurfaceInteractionSpec,
)
from ...conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    CFG_IMAGE_ONLY,
    normalize_cfg_mode,
)


def _tensor_payload_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare tensor payload bytes, including the IEEE signed-zero bit.

    ``torch.equal`` intentionally treats ``-0.0`` and ``+0.0`` as equal.  The
    released-projection parity contract is stricter: a disabled residual must
    preserve the exact legacy payload, so the audit compares a byte view.
    """
    if (
        left.shape != right.shape
        or left.dtype != right.dtype
        or left.device != right.device
    ):
        return False
    left_bytes = left.detach().contiguous().reshape(-1).view(torch.uint8)
    right_bytes = right.detach().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(left_bytes, right_bytes))


class _PayloadPreservingResidualAdd(torch.autograd.Function):
    """Add a residual while making an exact-zero branch a forward no-op.

    A regular ``legacy + 0`` can canonicalize ``-0.0`` into ``+0.0``.  The
    forward therefore selects the legacy payload verbatim when requested.
    Backward deliberately retains the derivative of ``legacy + residual`` so
    a zero-initialized gate receives its first gradient and every typed encoder
    parameter remains in the DDP graph with a present (possibly zero) gradient.
    """

    @staticmethod
    def forward(
        ctx: Any,
        legacy: torch.Tensor,
        residual: torch.Tensor,
        preserve_legacy_payload: torch.Tensor,
    ) -> torch.Tensor:
        del ctx
        if legacy.shape != residual.shape or legacy.dtype != residual.dtype:
            raise ValueError("legacy and residual tensors must have one shape/dtype")
        if (
            preserve_legacy_payload.dtype != torch.bool
            or preserve_legacy_payload.device != legacy.device
            or preserve_legacy_payload.numel() != 1
        ):
            raise ValueError("payload-preservation selector must be one bool tensor")
        return torch.where(
            preserve_legacy_payload,
            legacy,
            legacy + residual,
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        del ctx
        return grad_output, grad_output, None


class SparseSurfaceInteractionEncoder(nn.Module):
    """Encode geometry by semantic component instead of a raw 10-D MLP."""

    PARAMETER_TENSORS_PER_BLOCK = 9

    def __init__(
        self,
        *,
        channels: int,
        hidden_channels: int,
        spec: SurfaceInteractionSpec,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0 or hidden_channels % 4 != 0:
            raise ValueError(
                "surface interaction hidden_channels must be positive and divisible by 4"
            )
        component_channels = hidden_channels // 4
        self.hidden_channels = int(hidden_channels)
        self.component_channels = int(component_channels)
        self.spec = SurfaceInteractionSpec.from_value(spec)
        self.validation_audit_enabled = False

        self.distance_embedding = nn.Parameter(torch.empty(component_channels))
        self.direction_proj = nn.Linear(3, component_channels, bias=False)
        self.normal_proj = nn.Linear(3, component_channels, bias=False)
        self.interaction_type_embedding = nn.Embedding(
            self.spec.num_interaction_types,
            component_channels,
        )
        self.null_embedding = nn.Parameter(torch.empty(hidden_channels))
        self.fusion = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_channels, channels, bias=True),
        )
        self._last_debug: dict[str, Any] = {}

    def convert_to(self, dtype: torch.dtype) -> None:
        """Convert direct embeddings omitted by the repository's Linear caster."""
        for parameter in self.parameters():
            parameter.data = parameter.data.to(dtype=dtype)

    @torch.no_grad()
    def reset_parameters_with_generator(self, generator: torch.Generator) -> None:
        """Deterministically initialize every typed branch using a local RNG."""

        def normal_(parameter: torch.Tensor, std: float) -> None:
            sample = torch.randn(
                parameter.shape,
                generator=generator,
                dtype=torch.float32,
                device="cpu",
            ) * std
            parameter.copy_(sample.to(parameter.device, parameter.dtype))

        normal_(self.distance_embedding, 1.0 / math.sqrt(self.component_channels))
        normal_(self.direction_proj.weight, 1.0 / math.sqrt(3.0))
        normal_(self.normal_proj.weight, 1.0 / math.sqrt(3.0))
        normal_(
            self.interaction_type_embedding.weight,
            1.0 / math.sqrt(self.component_channels),
        )
        normal_(self.null_embedding, 1.0 / math.sqrt(self.hidden_channels))
        normal_(self.fusion[0].weight, 1.0 / math.sqrt(self.hidden_channels))
        normal_(self.fusion[2].weight, 1.0 / math.sqrt(self.hidden_channels))
        self.fusion[0].bias.zero_()
        self.fusion[2].bias.zero_()

    def forward(
        self,
        features: torch.Tensor,
        interaction_type_ids: torch.Tensor,
        surface_component_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            features.ndim != 2
            or features.shape[1] != SURFACE_FIELD_WIDTH
            or not features.is_contiguous()
        ):
            raise ValueError(
                f"surface field features must be contiguous [T,{SURFACE_FIELD_WIDTH}]"
            )
        if (
            interaction_type_ids.dtype != torch.int64
            or interaction_type_ids.ndim != 1
            or interaction_type_ids.shape[0] != features.shape[0]
            or interaction_type_ids.device != features.device
            or not interaction_type_ids.is_contiguous()
        ):
            raise ValueError(
                "interaction_type_ids must be row-aligned contiguous int64 [T]"
            )
        if interaction_type_ids.numel() and (
            bool((interaction_type_ids < 0).any())
            or bool(
                (interaction_type_ids >= self.spec.num_interaction_types).any()
            )
        ):
            raise ValueError("interaction_type_ids exceed the configured table")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("surface field features contain NaN or Inf")
        valid_values = features[:, 9]
        if not bool(((valid_values == 0) | (valid_values == 1)).all()):
            raise ValueError("surface_valid audit channel must be binary")
        if bool((features[:, 0] < 0).any()) or bool((features[:, 0] > 1).any()):
            raise ValueError("truncated uSDF must lie in [0,1]")

        normalized_tudf = features[:, 0:1]
        distance_weight = (
            1.0 - normalized_tudf
            if self.spec.uses_surface_proximity
            else normalized_tudf
        )
        if not bool(torch.isfinite(distance_weight).all()) or bool(
            ((distance_weight < 0) | (distance_weight > 1)).any()
        ):
            raise ValueError("surface distance weight must lie in [0,1]")
        usdf_component = (
            distance_weight * self.distance_embedding.unsqueeze(0)
        )
        direction_component = self.direction_proj(-features[:, 1:4])
        normal_component = self.normal_proj(features[:, 4:7])
        type_component = self.interaction_type_embedding(interaction_type_ids)

        if surface_component_valid_mask is None:
            active_usdf = usdf_component * float(self.spec.use_usdf_embedding)
            active_direction = direction_component * float(
                self.spec.use_source_to_target_direction
            )
            active_normal = normal_component * float(
                self.spec.use_nearby_surface_normal
            )
            active_type = type_component * float(
                self.spec.use_interaction_type_embedding
            )
            surface_valid = valid_values.to(torch.bool).reshape(-1, 1)
        else:
            if (
                surface_component_valid_mask.dtype != torch.bool
                or surface_component_valid_mask.shape != (features.shape[0], 4)
                or surface_component_valid_mask.device != features.device
                or not surface_component_valid_mask.is_contiguous()
            ):
                raise ValueError(
                    "surface_component_valid_mask must be contiguous bool [T,4]"
                )
            component_row_valid = surface_component_valid_mask.any(dim=1)
            if bool((component_row_valid & ~valid_values.to(torch.bool)).any()):
                raise ValueError(
                    "surface_component_valid_mask enables an invalid surface row"
                )
            component_weight = surface_component_valid_mask.to(features.dtype)
            active_usdf = usdf_component * component_weight[:, 0:1]
            active_direction = direction_component * component_weight[:, 1:2]
            active_normal = normal_component * component_weight[:, 2:3]
            active_type = type_component * component_weight[:, 3:4]
            surface_valid = component_row_valid.reshape(-1, 1)
        typed = torch.cat(
            [active_usdf, active_direction, active_normal, active_type],
            dim=-1,
        )
        if self.spec.uses_exact_zero_inactive_rows:
            encoded_input = typed + (
                self.null_embedding.reshape(1, -1) * 0.0
            )
            delta = self.fusion(encoded_input)
            delta = torch.where(
                surface_valid,
                delta,
                torch.zeros_like(delta),
            )
        else:
            encoded_input = torch.where(
                surface_valid,
                typed,
                self.null_embedding.reshape(1, -1),
            )
            delta = self.fusion(encoded_input)
        delta = delta * float(self.spec.any_component_enabled)
        self._last_debug = {
            "valid_fraction": surface_valid.detach().float().mean(),
            "distance_weight_mean": distance_weight.detach().float().mean(),
            "distance_weight_max": distance_weight.detach().float().max(),
            "usdf_component_rms": active_usdf.detach().float().square().mean().sqrt(),
            "direction_component_rms": (
                active_direction.detach().float().square().mean().sqrt()
            ),
            "normal_component_rms": (
                active_normal.detach().float().square().mean().sqrt()
            ),
            "interaction_type_component_rms": (
                active_type.detach().float().square().mean().sqrt()
            ),
            "component_valid_counts": (
                None
                if surface_component_valid_mask is None
                else surface_component_valid_mask.detach().sum(dim=0)
            ),
            "null_row_count": (
                0
                if self.spec.uses_exact_zero_inactive_rows
                else int((~surface_valid).sum().item())
            ),
            "inactive_row_count": int((~surface_valid).sum().item()),
        }
        if self.validation_audit_enabled:
            self._last_debug.update(
                {
                    "normalized_tudf": normalized_tudf.detach(),
                    "distance_weight": distance_weight.detach(),
                    "active_row_mask": surface_valid.detach(),
                    "encoded_input": encoded_input.detach(),
                    "encoded_delta": delta.detach(),
                }
            )
        return delta


class SparseSurfaceFieldProjectAttention(nn.Module):
    """Preserve released projection output and add typed interaction control."""

    def __init__(
        self,
        cross_attn_block: nn.Module,
        channels: int,
        proj_in_channels: int,
        *,
        field_hidden_channels: int = 256,
        interaction_spec: SurfaceInteractionSpec | Mapping[str, Any] | None = None,
        block_index: int,
        initialization_seed: int = 3407,
        slat_occlusion_capability: str = "none",
        global_context_channels: int = 1024,
        cfg_conditioning_mode: str = CFG_IMAGE_ONLY,
    ) -> None:
        super().__init__()
        if block_index < 0:
            raise ValueError("block_index must be non-negative")
        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(proj_in_channels, channels, bias=True)
        self.surface_field_mlp = SparseSurfaceInteractionEncoder(
            channels=channels,
            hidden_channels=field_hidden_channels,
            spec=SurfaceInteractionSpec.from_value(interaction_spec),
        )
        self.surface_field_gate = nn.Parameter(
            torch.tensor(0.0, dtype=torch.float32)
        )
        if slat_occlusion_capability not in {"none", "masked_dual_null_v1"}:
            raise ValueError("unknown Shape-SLat occlusion capability")
        self.slat_occlusion_capability = str(slat_occlusion_capability)
        self.cfg_conditioning_mode = normalize_cfg_mode(cfg_conditioning_mode)
        self.global_context_channels = int(global_context_channels)
        self.proj_in_channels = int(proj_in_channels)
        if self.slat_occlusion_capability == "masked_dual_null_v1":
            if self.global_context_channels != 1024 or self.proj_in_channels != 2048:
                raise ValueError(
                    "masked_dual_null_v1 requires global1024/projection2048"
                )
            self.global_occlusion_null_embedding = nn.Parameter(
                torch.zeros(self.global_context_channels, dtype=torch.float32)
            )
            self.projected_occlusion_null_embedding = nn.Parameter(
                torch.zeros(self.proj_in_channels, dtype=torch.float32)
            )
        self.block_index = int(block_index)
        self.initialization_seed = int(initialization_seed)
        self._last_surface_field_debug: dict[str, Any] = {}
        self.validation_audit_enabled = False

    @torch.no_grad()
    def reset_surface_field_parameters(self) -> None:
        """Apply deterministic local-RNG initialization after model-wide init."""
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.initialization_seed + self.block_index)
        self.surface_field_mlp.reset_parameters_with_generator(generator)
        self.surface_field_gate.zero_()
        if self.surface_field_gate.dtype != torch.float32:
            raise RuntimeError("surface_field_gate must remain FP32")
        if self.slat_occlusion_capability == "masked_dual_null_v1":
            self.global_occlusion_null_embedding.zero_()
            self.projected_occlusion_null_embedding.zero_()

    @staticmethod
    def _active_null_mix(
        payload: torch.Tensor,
        weight: torch.Tensor,
        null: torch.Tensor,
    ) -> torch.Tensor:
        """Mix in FP32 with exact endpoint selection and no epsilon snap."""
        if (
            not torch.is_floating_point(payload)
            or not torch.is_floating_point(weight)
            or weight.shape != (*payload.shape[:-1], 1)
            or null.shape != (payload.shape[-1],)
        ):
            raise ValueError("active Shape-SLat null-mix ABI differs")
        if not bool(torch.isfinite(payload).all()) or not bool(
            torch.isfinite(weight).all()
        ):
            raise ValueError("active Shape-SLat image condition is non-finite")
        if bool(((weight < 0) | (weight > 1)).any()):
            raise ValueError("active Shape-SLat validity lies outside [0,1]")
        payload_fp32 = payload.float()
        weight_fp32 = weight.float()
        null_fp32 = null.float().reshape(*([1] * (payload.ndim - 1)), -1)
        mixed = payload_fp32 + (1.0 - weight_fp32) * null_fp32
        mixed = torch.where(
            weight_fp32 == 0,
            null_fp32.expand_as(payload_fp32),
            mixed,
        )
        return torch.where(weight_fp32 == 1, payload_fp32, mixed)

    def forward(
        self,
        x: SparseTensor,
        context: Mapping[str, Any],
    ) -> SparseTensor:
        legacy_expected = {
            "global", "proj", "surface_field", "interaction_type_ids"
        }
        all_base_expected = (
            "global",
            "proj",
            "surface_field",
            "surface_component_valid_mask",
            "interaction_type_ids",
        )
        legacy_active_expected = (
            "global",
            "global_image_valid_weight",
            "proj",
            "proj_dino_valid_weight",
            "proj_naf_valid_weight",
            "surface_field",
            "interaction_type_ids",
        )
        all_active_expected = (
            "global",
            "global_image_valid_weight",
            "proj",
            "proj_dino_valid_weight",
            "proj_naf_valid_weight",
            "surface_field",
            "surface_component_valid_mask",
            "interaction_type_ids",
        )
        if self.slat_occlusion_capability == "none":
            expected = (
                all_base_expected
                if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
                else legacy_expected
            )
            valid_context = (
                isinstance(context, Mapping)
                and (
                    tuple(context) == expected
                    if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
                    else set(context) == expected
                )
            )
            if not valid_context:
                raise ValueError(
                    "proj_sdf_control context must contain exactly global/proj/"
                    "surface_field/component-mask/interaction-type fields for "
                    f"cfg mode {self.cfg_conditioning_mode!r}"
                )
        else:
            expected = (
                all_active_expected
                if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
                else legacy_active_expected
            )
            if not isinstance(context, Mapping) or tuple(context) != expected:
                raise ValueError(
                    "masked_dual_null_v1 context keys/order must be exactly "
                    f"{expected}"
                )
        global_context = context["global"]
        proj_context = context["proj"]
        surface_field = context["surface_field"]
        interaction_type_ids = context["interaction_type_ids"]
        component_mask = context.get("surface_component_valid_mask")
        if not isinstance(global_context, (torch.Tensor, VarLenTensor)):
            raise TypeError("global context must be Tensor or VarLenTensor")
        if not isinstance(proj_context, SparseTensor):
            raise TypeError("proj_sdf_control requires sparse proj context")
        if not isinstance(surface_field, SparseTensor):
            raise TypeError("proj_sdf_control requires sparse surface_field")
        if not isinstance(interaction_type_ids, torch.Tensor):
            raise TypeError("interaction_type_ids must be a Tensor")
        if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS and (
            not isinstance(component_mask, torch.Tensor)
            or component_mask.dtype != torch.bool
            or component_mask.shape != (surface_field.feats.shape[0], 4)
            or component_mask.device != surface_field.feats.device
            or not component_mask.is_contiguous()
        ):
            raise ValueError(
                "surface_component_valid_mask must be row-aligned contiguous bool [T,4]"
            )

        if self.slat_occlusion_capability == "masked_dual_null_v1":
            if not isinstance(global_context, torch.Tensor):
                raise TypeError("active global context must be a dense Tensor")
            global_weight = context["global_image_valid_weight"]
            dino_weight = context["proj_dino_valid_weight"]
            naf_weight = context["proj_naf_valid_weight"]
            if (
                global_context.ndim != 3
                or global_context.shape[-1] != self.global_context_channels
                or global_weight.shape != (*global_context.shape[:2], 1)
                or not isinstance(dino_weight, SparseTensor)
                or not isinstance(naf_weight, SparseTensor)
                or dino_weight.feats.shape != (proj_context.feats.shape[0], 1)
                or naf_weight.feats.shape != (proj_context.feats.shape[0], 1)
                or proj_context.feats.shape[1] != self.proj_in_channels
            ):
                raise ValueError("active Shape-SLat context shape differs")
            if (
                dino_weight.coords.data_ptr() != proj_context.coords.data_ptr()
                or naf_weight.coords.data_ptr() != proj_context.coords.data_ptr()
            ):
                raise ValueError("projected validity does not share proj coords")
            effective_global = self._active_null_mix(
                global_context,
                global_weight,
                self.global_occlusion_null_embedding,
            )
            split = self.proj_in_channels // 2
            projected_null = self.projected_occlusion_null_embedding
            effective_low = self._active_null_mix(
                proj_context.feats[:, :split],
                dino_weight.feats,
                projected_null[:split],
            )
            effective_high = self._active_null_mix(
                proj_context.feats[:, split:],
                naf_weight.feats,
                projected_null[split:],
            )
            effective_proj = torch.cat([effective_low, effective_high], dim=-1)
            cross_dtype = next(self.cross_attn_block.parameters()).dtype
            proj_dtype = self.proj_linear.weight.dtype
            global_out = self.cross_attn_block(
                x, effective_global.to(dtype=cross_dtype)
            )
            proj_feats = self.proj_linear(effective_proj.to(dtype=proj_dtype))
            self._last_occlusion_debug = {
                "global_null_norm": self.global_occlusion_null_embedding.detach().norm(),
                "projected_null_norm": (
                    self.projected_occlusion_null_embedding.detach().norm()
                ),
                "global_valid_mean": global_weight.detach().float().mean(),
                "dino_valid_mean": dino_weight.feats.detach().float().mean(),
                "naf_valid_mean": naf_weight.feats.detach().float().mean(),
                "pure_null_rows": int(
                    ((dino_weight.feats == 0) & (naf_weight.feats == 0)).sum().item()
                ),
            }
            if self.validation_audit_enabled:
                self._last_occlusion_debug.update(
                    {
                        "effective_global": effective_global.detach(),
                        "effective_proj": effective_proj.detach(),
                        "global_image_valid_weight": global_weight.detach(),
                        "proj_dino_valid_weight": dino_weight.feats.detach(),
                        "proj_naf_valid_weight": naf_weight.feats.detach(),
                    }
                )
        else:
            global_out = self.cross_attn_block(x, global_context)
            proj_feats = self.proj_linear(proj_context.feats)
        surface_input = surface_field.feats
        if self.slat_occlusion_capability == "masked_dual_null_v1":
            surface_dtype = next(self.surface_field_mlp.parameters()).dtype
            surface_input = surface_input.to(dtype=surface_dtype)
        self.surface_field_mlp.validation_audit_enabled = bool(
            self.validation_audit_enabled
        )
        raw_delta = self.surface_field_mlp(
            surface_input,
            interaction_type_ids,
            component_mask,
        )
        gated_delta = (
            raw_delta.float() * self.surface_field_gate
        ).to(dtype=global_out.feats.dtype)
        legacy_combined = proj_feats + global_out.feats
        preserve_legacy_payload = self.surface_field_gate == 0
        if not self.surface_field_mlp.spec.any_component_enabled:
            preserve_legacy_payload = torch.ones_like(
                self.surface_field_gate,
                dtype=torch.bool,
            )
        combined = _PayloadPreservingResidualAdd.apply(
            legacy_combined,
            gated_delta,
            preserve_legacy_payload,
        )
        self._last_surface_field_debug = {
            "gate": self.surface_field_gate.detach(),
            "raw_delta_rms": raw_delta.detach().float().square().mean().sqrt(),
            "gated_delta_rms": gated_delta.detach().float().square().mean().sqrt(),
            "field_rms": surface_field.feats.detach().float().square().mean().sqrt(),
            **self.surface_field_mlp._last_debug,
        }
        if self.validation_audit_enabled:
            self._last_surface_field_debug.update(
                {
                    "raw_delta_all_finite": bool(torch.isfinite(raw_delta).all()),
                    "gated_delta_nonzero_count": int(
                        torch.count_nonzero(gated_delta).item()
                    ),
                    "legacy_output_exact": _tensor_payload_equal(
                        combined,
                        legacy_combined,
                    ),
                    "raw_delta": raw_delta.detach(),
                    "gated_delta": gated_delta.detach(),
                    "global_out": global_out.feats.detach(),
                    "legacy_combined": legacy_combined.detach(),
                    "post_attention_output": combined.detach(),
                }
            )
        return global_out.replace(combined)


__all__ = [
    "SparseSurfaceFieldProjectAttention",
    "SparseSurfaceInteractionEncoder",
]
