"""Opt-in CoMoB SS datasets with an on-the-fly R16 surface field."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import torch

from ..datasets.comob_stage2_ss import (
    ComobStage2ExactDepthSparseStructureDataset,
    ComobStage2SSDatasetError,
    ComobTwoStageExactDepthSparseStructureDataset,
    SUCCESSOR_RELATION_SOURCE,
)
from ..datasets.comob_simulation_relations import PHYSICAL_RELATION_NAMES
from ..ss_inner_shell_v1.datasets import (
    ComobStage2InnerShellExactDepthSparseStructureDataset,
    ComobTwoStageInnerShellExactDepthSparseStructureDataset,
)
from ..ss_inner_shell_v1.geometry import GRID_RESOLUTION, TOKEN_COUNT
from .config import SSNearestSurfaceFieldSpec
from .geometry import (
    NearestSurfaceField,
    NearestSurfaceFieldBuilder,
    SURFACE_DIRECTION_KEY,
    SURFACE_FIELD_STAT_NAMES,
    SURFACE_NORMAL_KEY,
    SURFACE_USDF_KEY,
)
from .relation import (
    NearestSurfaceRelationError,
    build_nearest_surface_relation_field,
)


class SSNearestSurfaceFieldDatasetError(ComobStage2SSDatasetError):
    """Stable failure at the opt-in nearest-surface dataset boundary."""


def _empty_field() -> NearestSurfaceField:
    return NearestSurfaceField(
        surface_usdf=np.zeros(TOKEN_COUNT, dtype=np.float32),
        surface_direction=np.zeros((TOKEN_COUNT, 3), dtype=np.float32),
        surface_normal=np.zeros((TOKEN_COUNT, 3), dtype=np.float32),
        near_mask=np.zeros(TOKEN_COUNT, dtype=np.bool_),
        nearest_points=np.zeros((TOKEN_COUNT, 3), dtype=np.float32),
        nearest_source_ordinal=np.full(TOKEN_COUNT, -2, dtype=np.int32),
        nearest_face_index=np.full(TOKEN_COUNT, -1, dtype=np.int64),
        source_ids=(),
        source_triangles=np.zeros((0, 3, 3), dtype=np.float32),
        source_triangle_ordinals=np.zeros(0, dtype=np.int32),
        source_triangle_face_indices=np.zeros(0, dtype=np.int64),
        statistics=np.zeros(len(SURFACE_FIELD_STAT_NAMES), dtype=np.int64),
    )


class _ComobNearestSurfaceFieldDatasetMixin:
    """Append the new field after the real exact-depth/inner-shell path."""

    def __init__(
        self,
        *args,
        ss_nearest_surface_field: Mapping[str, Any] | None = None,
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
        if self.ss_nearest_surface_field_spec.use_nearest_surface_relation:
            if not self.exact_depth_floor_spec.use_physical_relation:
                self.close()
                raise SSNearestSurfaceFieldDatasetError(
                    "nearest-surface relation requires the physical relation branch"
                )
            if self.simulation_relation_index is None:
                self.close()
                raise SSNearestSurfaceFieldDatasetError(
                    "nearest-surface relation requires a simulation relation index"
                )
        elif (
            not self.ss_nearest_surface_field_spec.use_legacy_preoccupied_geometry
            and self.exact_depth_floor_spec.use_physical_relation
        ):
            self.close()
            raise SSNearestSurfaceFieldDatasetError(
                "field-only physical relation lacks an explicit source policy"
            )
        self._ss_nearest_surface_builder = NearestSurfaceFieldBuilder(
            inner_spec=getattr(self, "ss_inner_shell_spec", None),
            field_spec=self.ss_nearest_surface_field_spec,
        )
        self.header = {
            **self.header,
            "ss_nearest_surface_field_v1": (
                self.ss_nearest_surface_field_spec.to_dict()
            ),
        }

    def _physical_relation_source_policy(self) -> str:
        spec = getattr(self, "ss_nearest_surface_field_spec", None)
        if spec is not None and spec.use_nearest_surface_relation:
            return SUCCESSOR_RELATION_SOURCE
        return super()._physical_relation_source_policy()

    def _nearest_surface_relation(
        self,
        *,
        field: NearestSurfaceField,
        base_debug: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Mapping[str, int]]:
        """Assign relation IDs from the exact nearest-source winner rows."""
        context = base_debug.get("_physical_relation_successor_context")
        if not isinstance(context, Mapping) or context.get(
            "source_policy"
        ) != SUCCESSOR_RELATION_SOURCE:
            raise SSNearestSurfaceFieldDatasetError(
                "nearest-surface relation successor context is absent"
            )
        mapping = context.get("mapping")
        if not isinstance(mapping, Mapping):
            raise SSNearestSurfaceFieldDatasetError(
                "nearest-surface relation mapping is malformed"
            )
        try:
            relation = build_nearest_surface_relation_field(
                field=field,
                relation_by_object_id=mapping,
            )
        except NearestSurfaceRelationError as exc:
            raise SSNearestSurfaceFieldDatasetError(
                "nearest-surface relation mapping differs"
            ) from exc
        return (
            relation.ids,
            relation.valid_mask,
            relation.counts,
            {str(key): int(value) for key, value in mapping.items()},
        )

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": "comob-ss-nearest-surface-field-resume-v1",
            "parent": deepcopy(super().resume_identity),
            "ss_nearest_surface_field": (
                self.ss_nearest_surface_field_spec.to_dict()
            ),
            "geometry_source": "worker-local-exact-triangle-query-no-sidecar-v1",
        }

    def _postprocess_exact_sample(
        self,
        *,
        record: Mapping[str, Any],
        sample: dict[str, Any],
        base_debug: dict[str, Any],
        include_debug: bool,
    ) -> dict[str, Any]:
        result = super()._postprocess_exact_sample(
            record=record,
            sample=sample,
            base_debug=base_debug,
            include_debug=include_debug,
        )
        spec = self.ss_nearest_surface_field_spec
        if spec.active or include_debug:
            floor_z = None
            if spec.include_analytic_floor:
                if bool(result["floor_valid"].item()):
                    floor_z = float(result["floor_z_world"].item())
                else:
                    floor_row = record.get("virtual_floor")
                    if isinstance(floor_row, Mapping):
                        candidate = floor_row.get("floor_z_render")
                        if isinstance(candidate, (int, float)) and np.isfinite(
                            candidate
                        ):
                            floor_z = float(candidate)
            field = self._ss_nearest_surface_builder.build(
                raw_root=self.roots["raw"],
                scene_id=str(record["scene_id"]),
                target_id=str(record["target_id"]),
                local_to_world=result["scene_local_to_world"].numpy(),
                floor_z_world=floor_z,
                include_audit_geometry=include_debug,
            )
        else:
            field = _empty_field()
        shape = (GRID_RESOLUTION,) * 3
        if (
            np.any(field.surface_usdf[~field.near_mask] != 0.0)
            or np.any(field.surface_direction[~field.near_mask] != 0.0)
            or np.any(field.surface_normal[~field.near_mask] != 0.0)
        ):
            raise SSNearestSurfaceFieldDatasetError(
                "outside-cutoff nearest-surface descriptors must be exact zero"
            )
        result = dict(result)
        result[SURFACE_USDF_KEY] = torch.from_numpy(
            field.surface_usdf.reshape(shape).copy()
        )
        result[SURFACE_DIRECTION_KEY] = torch.from_numpy(
            field.surface_direction.reshape(*shape, 3).copy()
        )
        result[SURFACE_NORMAL_KEY] = torch.from_numpy(
            field.surface_normal.reshape(*shape, 3).copy()
        )
        result["ss_nearest_surface_field_statistics"] = torch.from_numpy(
            field.statistics.copy()
        )

        relation_counts = np.zeros(
            max(PHYSICAL_RELATION_NAMES) + 1, dtype=np.int64
        )
        relation_mapping: Mapping[str, int] = {}
        if spec.use_nearest_surface_relation:
            (
                relation_ids,
                relation_valid,
                relation_counts,
                relation_mapping,
            ) = self._nearest_surface_relation(
                field=field,
                base_debug=base_debug,
            )
            result["physical_attribute_ids"] = torch.from_numpy(
                relation_ids.reshape(shape).copy()
            )
            result["physical_attribute_valid_mask"] = torch.from_numpy(
                relation_valid.reshape(shape).copy()
            )
        result["ss_nearest_surface_relation_counts"] = torch.from_numpy(
            relation_counts.copy()
        )

        if not spec.use_legacy_preoccupied_geometry:
            result["preoccupied_mask"] = torch.zeros_like(
                result["preoccupied_mask"]
            )
            result["preoccupied_surface_normal"] = torch.zeros_like(
                result["preoccupied_surface_normal"]
            )
            if not spec.use_nearest_surface_relation:
                result["physical_attribute_valid_mask"] = torch.zeros_like(
                    result["physical_attribute_valid_mask"]
                )
                result["physical_attribute_ids"] = torch.zeros_like(
                    result["physical_attribute_ids"]
                )
            result["floor_surface_mask"] = torch.zeros_like(
                result["floor_surface_mask"]
            )
        if not spec.use_legacy_inner_shell:
            inner = result.get("preoccupied_inner_shell_mask")
            if isinstance(inner, torch.Tensor):
                result["preoccupied_inner_shell_mask"] = torch.zeros_like(
                    inner
                )

        if include_debug:
            base_debug["ss_nearest_surface_field_v1"] = {
                "spec": spec.to_dict(),
                "scene_id": str(record["scene_id"]),
                "target_id": str(record["target_id"]),
                "surface_usdf": field.surface_usdf.reshape(shape).copy(),
                "surface_direction": field.surface_direction.reshape(
                    *shape, 3
                ).copy(),
                "surface_normal": field.surface_normal.reshape(*shape, 3).copy(),
                "near_mask": field.near_mask.reshape(shape).copy(),
                "nearest_points": field.nearest_points.reshape(*shape, 3).copy(),
                "nearest_source_ordinal": (
                    field.nearest_source_ordinal.reshape(shape).copy()
                ),
                "nearest_face_index": field.nearest_face_index.reshape(
                    shape
                ).copy(),
                "field_floor_z_world": floor_z,
                "source_ids": list(field.source_ids),
                "source_triangles": field.source_triangles.copy(),
                "source_triangle_ordinals": (
                    field.source_triangle_ordinals.copy()
                ),
                "source_triangle_face_indices": (
                    field.source_triangle_face_indices.copy()
                ),
                "statistics": field.statistics.copy(),
                "nearest_surface_relation_ids": result[
                    "physical_attribute_ids"
                ].numpy().reshape(shape).copy(),
                "nearest_surface_relation_valid_mask": result[
                    "physical_attribute_valid_mask"
                ].numpy().reshape(shape).copy(),
                "nearest_surface_relation_counts": relation_counts.copy(),
                "nearest_surface_relation_mapping": dict(relation_mapping),
                "actual_model_inputs": {
                    "legacy_preoccupied_enabled": (
                        spec.use_legacy_preoccupied_geometry
                    ),
                    "legacy_inner_shell_enabled": spec.use_legacy_inner_shell,
                    "nearest_surface_enabled": spec.use_nearest_surface_field,
                    "nearest_surface_relation_enabled": (
                        spec.use_nearest_surface_relation
                    ),
                },
            }
        return result


class ComobStage2NearestSurfaceFieldSparseStructureDataset(
    _ComobNearestSurfaceFieldDatasetMixin,
    ComobStage2InnerShellExactDepthSparseStructureDataset,
):
    """Single-stage exact-depth stream with the R16 nearest field."""

    dataset_name = "comob-stage2-nearest-surface-field-sparse-structure"


class ComobTwoStageNearestSurfaceFieldSparseStructureDataset(
    _ComobNearestSurfaceFieldDatasetMixin,
    ComobTwoStageInnerShellExactDepthSparseStructureDataset,
):
    """Complete/synthetic/natural stream with the same geometry field."""

    dataset_name = "comob-two-stage-nearest-surface-field-sparse-structure"


class ComobStage2NearestSurfaceFieldOnlySparseStructureDataset(
    _ComobNearestSurfaceFieldDatasetMixin,
    ComobStage2ExactDepthSparseStructureDataset,
):
    """Complete-image field-only stream with no inner-shell construction."""

    dataset_name = "comob-stage2-nearest-surface-field-only-sparse-structure"


class ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset(
    _ComobNearestSurfaceFieldDatasetMixin,
    ComobTwoStageExactDepthSparseStructureDataset,
):
    """Two-stage-capable field-only stream, kept for future Stage 2."""

    dataset_name = "comob-two-stage-nearest-surface-field-only-sparse-structure"


__all__ = [
    "ComobStage2NearestSurfaceFieldOnlySparseStructureDataset",
    "ComobStage2NearestSurfaceFieldSparseStructureDataset",
    "ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset",
    "ComobTwoStageNearestSurfaceFieldSparseStructureDataset",
    "SSNearestSurfaceFieldDatasetError",
]
