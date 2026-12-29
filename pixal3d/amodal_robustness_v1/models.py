"""Additive SS/SLat denoisers with optional amodal-completion attention."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from ..models.sparse_structure_flow import SparseStructureFlowModel
from ..models.structured_latent_flow import ElasticSLatFlowModel, SLatFlowModel
from ..modules.utils import manual_cast
from .attention import (
    AmodalCondition,
    InitializationRecord,
    install_dense_amodal_branch,
    install_sparse_amodal_branch,
    initialize_shape_aware,
    unpack_amodal_ddp_condition,
)
from .config import AmodalCompletionAttentionSpec


def _canonical_digest(value: Mapping[str, Any]) -> bytes:
    payload = (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


class _AmodalModelMixin:
    """Common topology installation and post-checkpoint initialization."""

    _amodal_sparse: bool

    def _install_amodal_completion(self, raw_spec, *, sparse: bool) -> None:
        self.amodal_completion_spec = AmodalCompletionAttentionSpec.from_mapping(
            raw_spec,
            num_blocks=int(self.num_blocks),
        )
        self._amodal_sparse = bool(sparse)
        self.amodal_initialization_records: tuple[InitializationRecord, ...] = ()
        if not self.amodal_completion_spec.enabled:
            return
        digest = _canonical_digest(self.amodal_completion_spec.to_dict())
        self.register_buffer(
            "amodal_completion_contract_digest",
            torch.tensor(list(digest), dtype=torch.uint8),
            persistent=True,
        )
        records = []
        installer = (
            install_sparse_amodal_branch if sparse else install_dense_amodal_branch
        )
        for block_index in self.amodal_completion_spec.block_indices:
            records.extend(
                installer(
                    self.blocks[block_index],
                    block_index=block_index,
                    channels=int(self.model_channels),
                    num_heads=int(self.num_heads),
                    kv_scope=self.amodal_completion_spec.kv_scope,
                    initialization_seed=(
                        self.amodal_completion_spec.initialization_seed
                    ),
                )
            )
        self.amodal_initialization_records = tuple(records)

    def reinitialize_amodal_completion_from_backbone(
        self,
    ) -> tuple[InitializationRecord, ...]:
        """Re-copy shape-compatible sources after RAW shared weights load."""
        if not self.amodal_completion_spec.enabled:
            return ()
        records = []
        for block_index in self.amodal_completion_spec.block_indices:
            block = self.blocks[block_index]
            records.extend(
                initialize_shape_aware(
                    block,
                    block.amodal_completion,
                    block_index=block_index,
                )
            )
        self.amodal_initialization_records = tuple(records)
        return self.amodal_initialization_records

    def amodal_gate_values(self) -> dict[int, torch.Tensor]:
        return {
            block_index: self.blocks[block_index]
            .amodal_completion.gate.detach()
            .float()
            for block_index in self.amodal_completion_spec.block_indices
        }


class AmodalRobustSparseStructureFlowModel(
    _AmodalModelMixin,
    SparseStructureFlowModel,
):
    """Dense R16 SS denoiser with a hidden visibility carrier."""

    def __init__(self, *args, amodal_completion_attention=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._install_amodal_completion(
            amodal_completion_attention,
            sparse=False,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond) -> torch.Tensor:
        if not self.amodal_completion_spec.enabled:
            return super().forward(x, t, cond)
        (
            condition_values,
            visible_mask,
            invisible_mask,
            visibility_depth_dropped,
            amodal_completion_dropped,
        ) = unpack_amodal_ddp_condition(cond)
        expected_tokens = self.resolution**3
        for label, mask in (
            ("visible", visible_mask),
            ("invisible", invisible_mask),
        ):
            if (
                not isinstance(mask, torch.Tensor)
                or mask.dtype != torch.bool
                or tuple(mask.shape) != (x.shape[0], expected_tokens)
            ):
                raise ValueError(
                    "enabled SS amodal attention requires bool "
                    f"{label} roles [B,R^3]"
                )
        if [*x.shape] != [x.shape[0], self.in_channels, *[self.resolution] * 3]:
            raise ValueError("SS input shape differs from configured resolution")

        h = x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = self.input_layer(h)
        if self.pe_mode == "ape":
            h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        h = manual_cast(h, self.dtype)

        if self.image_attn_mode != "spatial_control":
            raise ValueError("SS amodal attention requires spatial_control mode")
        expected_condition_keys = self.spatial_control_spec.condition_keys
        if tuple(condition_values) != expected_condition_keys:
            raise ValueError(
                f"spatial condition keys must be exactly {expected_condition_keys}"
            )
        global_cond = manual_cast(
            condition_values["global"].to(device=h.device), self.dtype
        )
        proj_cond = manual_cast(
            condition_values["proj"].to(device=h.device), self.dtype
        )
        global_weight = (
            condition_values["global_image_valid_weight"].to(device=h.device)
            if "global_image_valid_weight" in condition_values
            else None
        )
        depth_valid = condition_values["depth_valid_mask"].to(device=h.device)
        ray_valid = condition_values["ray_valid_mask"].to(device=h.device)
        occupied = condition_values["preoccupied_mask"].to(device=h.device)
        occupied_embedding_valid = (
            condition_values["occupied_embedding_valid_mask"].to(device=h.device)
            if "occupied_embedding_valid_mask" in condition_values
            else None
        )
        normal = condition_values["preoccupied_surface_normal"].to(
            device=h.device
        )
        occupied_normal_valid = (
            condition_values["occupied_normal_valid_mask"].to(device=h.device)
            if "occupied_normal_valid_mask" in condition_values
            else None
        )
        image_weight = (
            condition_values["image_valid_weight"].to(device=h.device)
            if "image_valid_weight" in condition_values
            else None
        )
        bool_values = [depth_valid, ray_valid, occupied]
        bool_values.extend(
            value
            for value in (occupied_embedding_valid, occupied_normal_valid)
            if value is not None
        )
        if any(value.dtype != torch.bool for value in bool_values):
            raise TypeError("spatial control masks must remain bool")
        if not torch.is_floating_point(normal):
            raise TypeError("preoccupied normal must be floating point")

        normalized: dict[str, torch.Tensor] = {"global": global_cond}
        if global_weight is not None:
            normalized["global_image_valid_weight"] = manual_cast(
                global_weight, self.dtype
            )
        normalized.update(
            {
                "proj": proj_cond,
                "depth_valid_mask": depth_valid,
                "ray_valid_mask": ray_valid,
                "preoccupied_mask": occupied,
            }
        )
        if occupied_embedding_valid is not None:
            normalized["occupied_embedding_valid_mask"] = occupied_embedding_valid
        normalized["preoccupied_surface_normal"] = manual_cast(normal, self.dtype)
        if occupied_normal_valid is not None:
            normalized["occupied_normal_valid_mask"] = occupied_normal_valid
        if image_weight is not None:
            normalized["image_valid_weight"] = manual_cast(image_weight, self.dtype)
        if tuple(normalized) != expected_condition_keys:
            raise RuntimeError("spatial condition ABI drifted during successor casting")
        normalized_cond = AmodalCondition(
            normalized,
            amodal_visible_token_mask=visible_mask.to(device=h.device),
            amodal_invisible_token_mask=invisible_mask.to(device=h.device),
            visibility_depth_dropped=visibility_depth_dropped,
            amodal_completion_dropped=amodal_completion_dropped,
        )
        for block in self.blocks:
            h = block(h, t_emb, normalized_cond, self.rope_phases)
        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        return h.permute(0, 2, 1).view(
            h.shape[0], h.shape[2], *[self.resolution] * 3
        ).contiguous()


class AmodalRobustSLatFlowModel(_AmodalModelMixin, SLatFlowModel):
    """Sparse Shape-SLat denoiser with selected amodal propagation blocks."""

    def __init__(self, *args, amodal_completion_attention=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._install_amodal_completion(
            amodal_completion_attention,
            sparse=True,
        )


class AmodalRobustElasticSLatFlowModel(_AmodalModelMixin, ElasticSLatFlowModel):

    def __init__(self, *args, amodal_completion_attention=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._install_amodal_completion(
            amodal_completion_attention,
            sparse=True,
        )

    @contextmanager
    def with_mem_ratio(self, mem_ratio=1.0):
        """Honor Stage-2 checkpoint OFF without changing legacy Stage-1 policy."""
        if self.amodal_completion_spec.enabled and not self.use_checkpoint:
            yield 1.0
            return
        with super().with_mem_ratio(mem_ratio) as exact_mem_ratio:
            yield exact_mem_ratio


__all__ = [
    "AmodalRobustElasticSLatFlowModel",
    "AmodalRobustSLatFlowModel",
    "AmodalRobustSparseStructureFlowModel",
]
