"""Opt-in CoMoB SS datasets with surface-only occupancy plus inner shell."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import torch

from ..datasets.comob_stage2_ss import (
    ComobStage2ExactDepthSparseStructureDataset,
    ComobStage2SSDatasetError,
    ComobTwoStageExactDepthSparseStructureDataset,
)
from .config import SSInnerShellSpec
from .geometry import GRID_RESOLUTION, InnerShellBuilder


class SSInnerShellDatasetError(ComobStage2SSDatasetError):
    """Stable failure at the opt-in surface/inner dataset boundary."""


class _ComobInnerShellDatasetMixin:
    """Consume the predecessor's decoded R16 evidence without another read."""

    def __init__(
        self,
        *args,
        ss_inner_shell: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self.ss_inner_shell_spec = SSInnerShellSpec.from_mapping(ss_inner_shell)
        super().__init__(*args, **kwargs)
        if not self.exact_depth_floor_spec.use_floor and (
            self.ss_inner_shell_spec.use_floor_inner_shell
        ):
            raise SSInnerShellDatasetError(
                "floor inner shell requires exact-depth floor conditioning"
            )
        self._ss_inner_shell_builder = InnerShellBuilder(
            self.ss_inner_shell_spec
        )
        self.header = {
            **self.header,
            "ss_inner_shell_v1": self.ss_inner_shell_spec.to_dict(),
        }

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": "comob-ss-inner-shell-resume-v1",
            "parent": deepcopy(super().resume_identity),
            "ss_inner_shell": self.ss_inner_shell_spec.to_dict(),
            "surface_semantics": "context-plus-floor-surface-only-v1",
            "inner_semantics": "strict-solid-one-cell-v1",
        }

    def _postprocess_exact_sample(
        self,
        *,
        record: Mapping[str, Any],
        sample: dict[str, Any],
        base_debug: dict[str, Any],
        include_debug: bool,
    ) -> dict[str, Any]:
        context_surface = np.asarray(
            base_debug["context_preoccupied_mask"], dtype=np.bool_
        )
        context_normal = np.asarray(
            base_debug["context_preoccupied_normal_local"], dtype=np.float32
        )
        context_instance = np.asarray(
            base_debug["context_preoccupied_instance_id"], dtype=np.int32
        )
        raw_floor_surface = np.asarray(
            base_debug["virtual_floor_surface_mask"], dtype=np.bool_
        )
        raw_floor_selected = np.asarray(
            base_debug["virtual_floor_selected_mask"], dtype=np.bool_
        )
        active_floor_surface = sample["floor_surface_mask"].numpy().reshape(-1)
        floor_below = (
            raw_floor_selected & ~raw_floor_surface
            if bool(active_floor_surface.any())
            else np.zeros_like(raw_floor_selected)
        )
        field = self._ss_inner_shell_builder.build(
            raw_root=self.roots["raw"],
            scene_id=str(record["scene_id"]),
            target_id=str(record["target_id"]),
            local_to_world=sample["scene_local_to_world"].numpy(),
            context_surface_mask=context_surface,
            context_surface_normal_local=context_normal,
            context_normal_valid_mask=context_surface.copy(),
            context_instance_id=context_instance,
            floor_surface_mask=np.ascontiguousarray(active_floor_surface),
            floor_below_mask=np.ascontiguousarray(floor_below),
        )
        shape = (GRID_RESOLUTION,) * 3
        predecessor_normal = sample["preoccupied_surface_normal"].numpy().reshape(
            -1, 3
        )
        surface_normal = np.ascontiguousarray(predecessor_normal.copy())
        surface_normal[~field.surface_mask] = 0.0
        relation_valid = sample["physical_attribute_valid_mask"].numpy().reshape(
            -1
        )
        if (
            np.any(field.inner_shell_mask & field.surface_mask)
            or np.any(relation_valid & ~field.surface_mask)
            or np.any(surface_normal[~field.surface_mask] != 0)
        ):
            raise SSInnerShellDatasetError(
                "surface/inner/normal/relation invariants differ"
            )
        result = dict(sample)
        result["preoccupied_mask"] = torch.from_numpy(
            field.surface_mask.reshape(shape).copy()
        )
        result["preoccupied_surface_normal"] = torch.from_numpy(
            surface_normal.reshape(*shape, 3).copy()
        )
        result["preoccupied_inner_shell_mask"] = torch.from_numpy(
            field.inner_shell_mask.reshape(shape).copy()
        )
        result["ss_inner_shell_statistics"] = torch.from_numpy(
            field.statistics.copy()
        )
        if include_debug:
            base_debug["ss_inner_shell_v1"] = {
                "spec": self.ss_inner_shell_spec.to_dict(),
                "scene_id": str(record["scene_id"]),
                "target_id": str(record["target_id"]),
                "surface_mask": field.surface_mask.reshape(shape).copy(),
                "surface_normal_local": surface_normal.reshape(*shape, 3).copy(),
                "object_inner_mask": field.object_inner_mask.reshape(shape).copy(),
                "floor_inner_mask": field.floor_inner_mask.reshape(shape).copy(),
                "inner_shell_mask": field.inner_shell_mask.reshape(shape).copy(),
                "object_candidate_mask": field.object_candidate_mask.reshape(
                    shape
                ).copy(),
                "surface_collision_mask": field.surface_collision_mask.reshape(
                    shape
                ).copy(),
                "outside_rejected_mask": field.outside_rejected_mask.reshape(
                    shape
                ).copy(),
                "boundary_rejected_mask": field.boundary_rejected_mask.reshape(
                    shape
                ).copy(),
                "unavailable_source_mask": field.unavailable_source_mask.reshape(
                    shape
                ).copy(),
                "statistics": field.statistics.copy(),
            }
        return result


class ComobStage2InnerShellExactDepthSparseStructureDataset(
    _ComobInnerShellDatasetMixin,
    ComobStage2ExactDepthSparseStructureDataset,
):
    """Single-stage exact-depth CoMoB stream with V1 inner shell."""

    dataset_name = "comob-stage2-inner-shell-exact-depth-sparse-structure"


class ComobTwoStageInnerShellExactDepthSparseStructureDataset(
    _ComobInnerShellDatasetMixin,
    ComobTwoStageExactDepthSparseStructureDataset,
):
    """Complete or 25/25/50 stream with the same V1 inner geometry."""

    dataset_name = "comob-two-stage-inner-shell-exact-depth-sparse-structure"


__all__ = [
    "ComobStage2InnerShellExactDepthSparseStructureDataset",
    "ComobTwoStageInnerShellExactDepthSparseStructureDataset",
    "SSInnerShellDatasetError",
]
