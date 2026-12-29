"""V1 inner-shell SS denoiser extended by an R16 nearest-surface field."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Mapping

import torch

from ..ss_inner_shell_v1.models import (
    SSInnerShellExactDepthFloorSparseStructureFlowModel,
)
from ..exact_depth_floor_v1.models import (
    ExactDepthFloorSparseStructureFlowModel,
)
from .attention import (
    install_nearest_surface_attention,
    nearest_surface_condition_keys,
    nearest_surface_state_keys,
)
from .config import (
    SSNearestSurfaceFieldSpec,
    UNIT_VECTOR_PROXIMITY_POLICY,
    WEIGHTED_PROXIMITY_POLICY,
)
from .geometry import (
    SURFACE_CFG_KEEP_KEY,
    SURFACE_DIRECTION_KEY,
    SURFACE_NORMAL_KEY,
    SURFACE_USDF_KEY,
)


WARMSTART_INNER_SHELL = "warmstart_inner_shell_v1_complete"
FRESH_BASE_SUCCESSOR = "fresh_base_successor_v1"
FRESH_RELEASED_FIELD_ONLY = "fresh_released_field_only_v1"
INITIALIZATION_MODES = {WARMSTART_INNER_SHELL, FRESH_BASE_SUCCESSOR}


def _digest(spec: SSNearestSurfaceFieldSpec) -> bytes:
    payload = json.dumps(
        spec.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _load_unit_vector_digest(
    module, state_dict, prefix, local_metadata, strict,
    missing_keys, unexpected_keys, error_msgs,
) -> None:
    """Migrate only the semantic buffer; every learned tensor loads unchanged."""
    spec = module.ss_nearest_surface_field_spec
    if spec.distance_policy != UNIT_VECTOR_PROXIMITY_POLICY:
        return
    key = prefix + "ss_nearest_surface_field_contract_digest"
    saved = state_dict.get(key)
    if saved is None:
        return
    desired = module.ss_nearest_surface_field_contract_digest
    legacy = torch.tensor(
        list(_digest(replace(spec, distance_policy=WEIGHTED_PROXIMITY_POLICY))),
        dtype=torch.uint8,
    )
    if torch.equal(saved.detach().cpu(), legacy):
        state_dict[key] = desired.detach().clone()
        print(
            "[SS-UNIT-VECTORS] checkpoint policy migrated; learned tensors unchanged",
            flush=True,
        )
    elif not torch.equal(saved.detach().cpu(), desired.detach().cpu()):
        error_msgs.append(f"{key}: field settings differ beyond vector weighting")


class SSNearestSurfaceFieldSparseStructureFlowModel(
    SSInnerShellExactDepthFloorSparseStructureFlowModel
):
    """Fixed-topology successor with a bitwise-zero initial residual."""

    def __init__(
        self,
        *args,
        ss_nearest_surface_field=None,
        nearest_surface_initialization_mode: str = WARMSTART_INNER_SHELL,
        **kwargs,
    ) -> None:
        self.ss_nearest_surface_field_spec = (
            SSNearestSurfaceFieldSpec.from_mapping(ss_nearest_surface_field)
        )
        super().__init__(
            *args,
            _allow_relation_without_floor=(
                self.ss_nearest_surface_field_spec.use_nearest_surface_relation
            ),
            **kwargs,
        )
        if nearest_surface_initialization_mode not in INITIALIZATION_MODES:
            raise ValueError("unsupported nearest-surface initialization mode")
        self.nearest_surface_initialization_mode = str(
            nearest_surface_initialization_mode
        )
        inherited_successor_keys = tuple(self.additional_successor_state_keys)
        self.register_buffer(
            "ss_nearest_surface_field_contract_digest",
            torch.tensor(
                list(_digest(self.ss_nearest_surface_field_spec)),
                dtype=torch.uint8,
            ),
            persistent=True,
        )
        self.register_load_state_dict_pre_hook(_load_unit_vector_digest)
        for block_index, block in enumerate(self.blocks):
            install_nearest_surface_attention(
                block.cross_attn,
                channels=int(self.model_channels),
                block_index=block_index,
                spec=self.ss_nearest_surface_field_spec,
            )
        self.nearest_surface_condition_keys = nearest_surface_condition_keys(
            self.inner_shell_condition_keys
        )
        new_keys = (
            *nearest_surface_state_keys(int(self.num_blocks)),
            "ss_nearest_surface_field_contract_digest",
        )
        self.additional_successor_state_keys = (
            new_keys
            if self.nearest_surface_initialization_mode == WARMSTART_INNER_SHELL
            else (*inherited_successor_keys, *new_keys)
        )
        self.set_inner_shell_runtime_enabled(
            self.ss_nearest_surface_field_spec.use_legacy_inner_shell
        )

    def _normalize_condition(
        self,
        cond: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if (
            not isinstance(cond, dict)
            or tuple(cond) != self.nearest_surface_condition_keys
        ):
            raise ValueError(
                "nearest-surface condition keys must be exactly "
                f"{self.nearest_surface_condition_keys}"
            )
        inner = {key: cond[key] for key in self.inner_shell_condition_keys}
        normalized = super()._normalize_condition(inner, device=device)
        batch_size = int(normalized["global"].shape[0])
        tokens = int(self.resolution) ** 3
        usdf = cond[SURFACE_USDF_KEY].to(device=device)
        direction = cond[SURFACE_DIRECTION_KEY].to(device=device)
        normal = cond[SURFACE_NORMAL_KEY].to(device=device)
        keep = cond[SURFACE_CFG_KEEP_KEY].to(device=device)
        if (
            usdf.shape != (batch_size, tokens, 1)
            or direction.shape != (batch_size, tokens, 3)
            or normal.shape != (batch_size, tokens, 3)
            or keep.shape != (batch_size, 1, 1)
            or not torch.is_floating_point(usdf)
            or not torch.is_floating_point(direction)
            or not torch.is_floating_point(normal)
            or keep.dtype != torch.bool
        ):
            raise ValueError("nearest-surface normalized tensor contract differs")
        normalized[SURFACE_USDF_KEY] = usdf.contiguous()
        normalized[SURFACE_DIRECTION_KEY] = direction.contiguous()
        normalized[SURFACE_NORMAL_KEY] = normal.contiguous()
        normalized[SURFACE_CFG_KEEP_KEY] = keep.contiguous()
        return normalized

    def set_nearest_surface_runtime_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("nearest-surface runtime flag must be bool")
        for block in self.blocks:
            block.cross_attn._nearest_surface_runtime_enabled = enabled

    def set_nearest_surface_debug(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("nearest-surface debug flag must be bool")
        for block in self.blocks:
            block.cross_attn._nearest_surface_debug_enabled = enabled
            if not enabled:
                block.cross_attn._nearest_surface_last_debug = None

    def nearest_surface_gate_values(self) -> dict[int, torch.Tensor]:
        return {
            index: block.cross_attn.nearest_surface_gate.detach().float()
            for index, block in enumerate(self.blocks)
        }


class SSNearestSurfaceFieldOnlySparseStructureFlowModel(
    ExactDepthFloorSparseStructureFlowModel
):
    """Released-checkpoint successor without occupancy/inner-shell branches.

    The all-condition dictionary retains parameter-free zero placeholders for
    ABI stability, while ``use_occupancy=False`` removes the learned occupied
    embedding/normal topology itself. The paired dataset supplies exact zeros
    for legacy occupied and floor-mask inputs. T-uSDF, query-to-nearest-
    surface direction, and its nearest normal enter the new field branch; an
    opt-in relation ID for that same winner reuses the exact-depth relation
    embedding/gate as a separate branch.
    """

    def __init__(
        self,
        *args,
        ss_nearest_surface_field=None,
        nearest_surface_initialization_mode: str = FRESH_RELEASED_FIELD_ONLY,
        **kwargs,
    ) -> None:
        self.ss_nearest_surface_field_spec = (
            SSNearestSurfaceFieldSpec.from_mapping(ss_nearest_surface_field)
        )
        super().__init__(
            *args,
            _allow_relation_without_floor=(
                self.ss_nearest_surface_field_spec.use_nearest_surface_relation
            ),
            **kwargs,
        )
        if nearest_surface_initialization_mode != FRESH_RELEASED_FIELD_ONLY:
            raise ValueError(
                "field-only Stage 1 requires fresh_released_field_only_v1"
            )
        self.nearest_surface_initialization_mode = str(
            nearest_surface_initialization_mode
        )
        spec = self.ss_nearest_surface_field_spec
        if spec.use_legacy_preoccupied_geometry or spec.use_legacy_inner_shell:
            raise ValueError("field-only model rejects every legacy geometry branch")
        if self.spatial_control_spec.use_occupancy:
            raise ValueError("field-only model requires occupancy-free topology")
        if self.exact_depth_floor_spec.use_floor:
            raise ValueError("field-only model routes floor only through T-uSDF")
        if (
            spec.use_nearest_surface_relation
            != self.exact_depth_floor_spec.use_physical_relation
        ):
            raise ValueError(
                "field-only nearest relation and physical relation topology differ"
            )
        self.register_buffer(
            "ss_nearest_surface_field_contract_digest",
            torch.tensor(list(_digest(spec)), dtype=torch.uint8),
            persistent=True,
        )
        self.register_load_state_dict_pre_hook(_load_unit_vector_digest)
        for block_index, block in enumerate(self.blocks):
            install_nearest_surface_attention(
                block.cross_attn,
                channels=int(self.model_channels),
                block_index=block_index,
                spec=spec,
                predecessor="exact_depth_floor",
            )
        self.nearest_surface_condition_keys = nearest_surface_condition_keys(
            self.exact_depth_floor_condition_keys
        )
        self.additional_successor_state_keys = (
            *nearest_surface_state_keys(int(self.num_blocks)),
            "ss_nearest_surface_field_contract_digest",
        )

    def _normalize_condition(
        self,
        cond: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if (
            not isinstance(cond, dict)
            or tuple(cond) != self.nearest_surface_condition_keys
        ):
            raise ValueError(
                "field-only nearest-surface keys must be exactly "
                f"{self.nearest_surface_condition_keys}"
            )
        exact = {
            key: cond[key] for key in self.exact_depth_floor_condition_keys
        }
        normalized = super()._normalize_condition(exact, device=device)
        batch_size = int(normalized["global"].shape[0])
        token_count = int(self.resolution) ** 3
        expected_scalar = (batch_size, token_count, 1)
        expected_vector = (batch_size, token_count, 3)
        values = {
            SURFACE_USDF_KEY: cond[SURFACE_USDF_KEY].to(device=device),
            SURFACE_DIRECTION_KEY: cond[SURFACE_DIRECTION_KEY].to(device=device),
            SURFACE_NORMAL_KEY: cond[SURFACE_NORMAL_KEY].to(device=device),
            SURFACE_CFG_KEEP_KEY: cond[SURFACE_CFG_KEEP_KEY].to(device=device),
        }
        if (
            values[SURFACE_USDF_KEY].shape != expected_scalar
            or values[SURFACE_DIRECTION_KEY].shape != expected_vector
            or values[SURFACE_NORMAL_KEY].shape != expected_vector
            or values[SURFACE_CFG_KEEP_KEY].shape != (batch_size, 1, 1)
            or not torch.is_floating_point(values[SURFACE_USDF_KEY])
            or not torch.is_floating_point(values[SURFACE_DIRECTION_KEY])
            or not torch.is_floating_point(values[SURFACE_NORMAL_KEY])
            or values[SURFACE_CFG_KEEP_KEY].dtype != torch.bool
        ):
            raise ValueError("field-only nearest-surface tensor contract differs")
        normalized.update(
            {key: value.contiguous() for key, value in values.items()}
        )
        return normalized

    def set_nearest_surface_runtime_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("nearest-surface runtime flag must be bool")
        for block in self.blocks:
            block.cross_attn._nearest_surface_runtime_enabled = enabled

    def set_nearest_surface_debug(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("nearest-surface debug flag must be bool")
        for block in self.blocks:
            block.cross_attn._nearest_surface_debug_enabled = enabled
            if not enabled:
                block.cross_attn._nearest_surface_last_debug = None

    def nearest_surface_gate_values(self) -> dict[int, torch.Tensor]:
        return {
            index: block.cross_attn.nearest_surface_gate.detach().float()
            for index, block in enumerate(self.blocks)
        }


__all__ = [
    "FRESH_BASE_SUCCESSOR",
    "FRESH_RELEASED_FIELD_ONLY",
    "INITIALIZATION_MODES",
    "SSNearestSurfaceFieldOnlySparseStructureFlowModel",
    "SSNearestSurfaceFieldSparseStructureFlowModel",
    "WARMSTART_INNER_SHELL",
]
