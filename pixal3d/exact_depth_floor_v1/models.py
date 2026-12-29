"""Dense R16 successor model with zero-gated continuous/relation branches."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from ..amodal_robustness_v1.attention import (
    AmodalCondition,
    unpack_amodal_ddp_condition,
)
from ..amodal_robustness_v1.models import AmodalRobustSparseStructureFlowModel
from ..modules.utils import manual_cast
from .attention import exact_condition_keys, install_exact_depth_floor_attention
from .config import ExactDepthFloorSpec


def _contract_digest(spec: ExactDepthFloorSpec) -> bytes:
    payload = json.dumps(
        spec.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


class ExactDepthFloorSparseStructureFlowModel(
    AmodalRobustSparseStructureFlowModel
):
    """Amodal-capable SS denoiser with additive exact-depth/floor control."""

    def __init__(
        self,
        *args,
        exact_depth_floor=None,
        _allow_relation_without_floor: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.exact_depth_floor_spec = ExactDepthFloorSpec.from_mapping(
            exact_depth_floor,
            allow_relation_without_floor=_allow_relation_without_floor,
        )
        if self.image_attn_mode != "spatial_control":
            raise ValueError("exact-depth/floor requires spatial_control mode")
        if not self.spatial_control_spec.use_depth:
            raise ValueError("exact-depth/floor requires the valid-cell depth branch")
        if self.spatial_control_spec.depth_feature_mode != "embedding":
            raise ValueError("exact depth keeps the learnable depth-embedding branch")
        if self.exact_depth_floor_spec.use_floor and not self.spatial_control_spec.use_occupancy:
            raise ValueError("floor conditioning requires occupancy topology")
        self.register_buffer(
            "exact_depth_floor_contract_digest",
            torch.tensor(
                list(_contract_digest(self.exact_depth_floor_spec)), dtype=torch.uint8
            ),
            persistent=True,
        )
        for block_index, block in enumerate(self.blocks):
            install_exact_depth_floor_attention(
                block.cross_attn,
                channels=int(self.model_channels),
                block_index=block_index,
                spec=self.exact_depth_floor_spec,
            )
        self.exact_depth_floor_condition_keys = exact_condition_keys(
            self.spatial_control_spec.condition_keys
        )

    def set_exact_depth_floor_debug(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("exact-depth/floor debug flag must be bool")
        for block in self.blocks:
            block.cross_attn._exact_depth_floor_debug_enabled = enabled
            if not enabled:
                block.cross_attn._exact_depth_floor_last_debug = None

    def exact_depth_floor_gate_values(self) -> dict[str, dict[int, torch.Tensor]]:
        return {
            "continuous_depth": {
                index: block.cross_attn.continuous_depth_gate.detach().float()
                for index, block in enumerate(self.blocks)
            },
            "physical_attribute": {
                index: block.cross_attn.physical_attribute_gate.detach().float()
                for index, block in enumerate(self.blocks)
            },
        }

    def _normalize_condition(
        self,
        cond: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        expected = self.exact_depth_floor_condition_keys
        if not isinstance(cond, dict) or tuple(cond) != expected:
            raise ValueError(
                f"exact-depth/floor condition keys must be exactly {expected}"
            )
        float_keys = {
            "global",
            "global_image_valid_weight",
            "proj",
            "preoccupied_surface_normal",
            "image_valid_weight",
            "surface_offset_cells",
            "ray_direction_local",
        }
        bool_keys = {
            "depth_valid_mask",
            "ray_valid_mask",
            "preoccupied_mask",
            "occupied_embedding_valid_mask",
            "occupied_normal_valid_mask",
            "floor_surface_mask",
            "physical_attribute_valid_mask",
            "physical_relation_cfg_mask",
        }
        normalized: dict[str, torch.Tensor] = {}
        for key in expected:
            value = cond[key].to(device=device)
            if key in float_keys:
                if not torch.is_floating_point(value):
                    raise TypeError(f"{key} must remain floating point")
                value = manual_cast(value, self.dtype)
            elif key in bool_keys:
                if value.dtype != torch.bool:
                    raise TypeError(f"{key} must remain bool")
            elif key == "physical_attribute_ids":
                if value.dtype != torch.int64:
                    raise TypeError("physical_attribute_ids must remain int64")
            else:
                raise RuntimeError(f"unclassified exact-depth/floor key: {key}")
            normalized[key] = value
        token_count = self.resolution**3
        batch_size = normalized["global"].shape[0]
        expected_mask = (batch_size, token_count, 1)
        expected_vector = (batch_size, token_count, 3)
        if normalized["surface_offset_cells"].shape != expected_vector:
            raise ValueError("surface_offset_cells must be [B,R^3,3]")
        if normalized["ray_direction_local"].shape != expected_vector:
            raise ValueError("ray_direction_local must be [B,R^3,3]")
        for key in (
            "floor_surface_mask",
            "physical_attribute_valid_mask",
            "physical_relation_cfg_mask",
        ):
            if normalized[key].shape != expected_mask:
                raise ValueError(f"{key} must be [B,R^3,1]")
        ids = normalized["physical_attribute_ids"]
        if ids.shape != (batch_size, token_count):
            raise ValueError("physical_attribute_ids must be [B,R^3]")
        return normalized

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond) -> torch.Tensor:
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
        if self.amodal_completion_spec.enabled:
            (
                condition_values,
                visible,
                invisible,
                visibility_depth_dropped,
                amodal_completion_dropped,
            ) = unpack_amodal_ddp_condition(cond)
        else:
            condition_values = cond
            visible = None
            invisible = None
            visibility_depth_dropped = None
            amodal_completion_dropped = None
        normalized = self._normalize_condition(
            condition_values, device=h.device
        )

        if self.amodal_completion_spec.enabled:
            for label, mask in (("visible", visible), ("invisible", invisible)):
                if (
                    not isinstance(mask, torch.Tensor)
                    or mask.dtype != torch.bool
                    or mask.shape != (x.shape[0], self.resolution**3)
                ):
                    raise ValueError(
                        "enabled amodal attention requires bool "
                        f"{label} roles [B,R^3]"
                    )
            normalized_cond = AmodalCondition(
                normalized,
                amodal_visible_token_mask=visible.to(device=h.device),
                amodal_invisible_token_mask=invisible.to(device=h.device),
                visibility_depth_dropped=visibility_depth_dropped,
                amodal_completion_dropped=amodal_completion_dropped,
            )
        else:
            normalized_cond = normalized
        for block in self.blocks:
            h = block(h, t_emb, normalized_cond, self.rope_phases)
        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        return h.permute(0, 2, 1).view(
            h.shape[0], h.shape[2], *[self.resolution] * 3
        ).contiguous()


__all__ = ["ExactDepthFloorSparseStructureFlowModel"]
