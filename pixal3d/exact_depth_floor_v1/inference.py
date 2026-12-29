"""Raw-input condition construction for exact-depth/floor V1 inference.

Image cropping and DINO encoding remain owned by the existing scene-spatial
adapter.  This builder gives raw inference and training the same metric-depth
and analytic-floor geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .config import ExactDepthFloorSpec
from .geometry import (
    ExactSurfaceField,
    PlaneVoxelization,
    build_exact_surface_field,
    canonical_cell_size_world,
    merge_floor_occupancy,
    voxelize_world_plane,
)


GRID_RESOLUTION = 16
TOKEN_COUNT = GRID_RESOLUTION**3
PhysicalRelation = Literal["none", "onto_support"]


class ExactDepthFloorInferenceError(ValueError):
    """Raised when a raw inference request cannot satisfy the V1 contract."""


@dataclass(frozen=True)
class ExactDepthFloorInferenceField:
    """Dense R16 payload plus explicit audit metadata."""

    tensors: dict[str, np.ndarray]
    exact_surface: ExactSurfaceField
    floor: PlaneVoxelization
    floor_valid: bool
    floor_z_world: float | None
    floor_plane_normal_world: np.ndarray | None
    floor_plane_offset_world: float | None
    physical_relation: PhysicalRelation


def _empty_occupancy() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((GRID_RESOLUTION,) * 3, dtype=np.bool_),
        np.zeros((GRID_RESOLUTION,) * 3 + (3,), dtype=np.float32),
    )


def _empty_floor(local_to_world: np.ndarray) -> PlaneVoxelization:
    return PlaneVoxelization(
        surface_mask=np.zeros(TOKEN_COUNT, dtype=np.bool_),
        normal_local=np.zeros((TOKEN_COUNT, 3), dtype=np.float32),
        cell_size_world=canonical_cell_size_world(
            local_to_world, grid_resolution=GRID_RESOLUTION
        ),
        plane_normal_world=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        plane_offset_world=0.0,
    )


def _resolve_floor_plane(
    *,
    explicit_floor_plane_world: tuple[Sequence[float], float] | None,
    explicit_floor_z_world: float | None,
    context_object_min_world_z: Sequence[float] | None,
) -> tuple[np.ndarray, float, float | None] | None:
    if explicit_floor_plane_world is not None:
        if explicit_floor_z_world is not None or context_object_min_world_z is not None:
            raise ExactDepthFloorInferenceError(
                "explicit floor plane is mutually exclusive with Z/context bottoms"
            )
        try:
            normal_raw, offset_raw = explicit_floor_plane_world
            normal = np.asarray(normal_raw, dtype=np.float64)
            offset = float(offset_raw)
        except (TypeError, ValueError) as exc:
            raise ExactDepthFloorInferenceError(
                "explicit_floor_plane_world must be (normal_xyz, offset)"
            ) from exc
        norm = float(np.linalg.norm(normal)) if normal.shape == (3,) else 0.0
        if (
            normal.shape != (3,)
            or not np.isfinite(normal).all()
            or not np.isfinite(offset)
            or norm <= 1.0e-12
        ):
            raise ExactDepthFloorInferenceError(
                "explicit floor plane must be finite and non-degenerate"
            )
        normal = normal / norm
        offset /= norm
        horizontal_z = (
            -offset / normal[2]
            if np.allclose(normal, [0.0, 0.0, 1.0], atol=1.0e-8, rtol=0.0)
            else None
        )
        return normal, offset, horizontal_z
    if explicit_floor_z_world is not None:
        value = float(explicit_floor_z_world)
        if not np.isfinite(value):
            raise ExactDepthFloorInferenceError(
                "explicit_floor_z_world must be finite"
            )
        return np.asarray([0.0, 0.0, 1.0]), -value, value
    if context_object_min_world_z is None:
        return None
    values = np.asarray(tuple(context_object_min_world_z), dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ExactDepthFloorInferenceError(
            "context object bottoms must be a finite one-dimensional sequence"
        )
    if values.size == 0:
        return None
    value = float(values.min())
    return np.asarray([0.0, 0.0, 1.0]), -value, value


def build_exact_depth_floor_inference_field(
    *,
    scene_depth: np.ndarray,
    visible_mask: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    local_to_world: np.ndarray,
    preoccupied_mask: np.ndarray | None = None,
    preoccupied_surface_normal: np.ndarray | None = None,
    explicit_floor_plane_world: tuple[Sequence[float], float] | None = None,
    explicit_floor_z_world: float | None = None,
    context_object_min_world_z: Sequence[float] | None = None,
    physical_relation: PhysicalRelation = "none",
    spec: ExactDepthFloorSpec | None = None,
) -> ExactDepthFloorInferenceField:
    """Build fixed-topology successor tensors from raw metric geometry.

    ``visible_mask`` is the final target-visible mask after natural/synthetic
    occlusion.  Requesting ``onto_support`` without a usable floor is an error
    instead of a silent condition drop.
    """
    resolved_spec = spec or ExactDepthFloorSpec()
    if physical_relation not in {"none", "onto_support"}:
        raise ExactDepthFloorInferenceError(
            "physical_relation must be 'none' or 'onto_support'"
        )
    if (
        physical_relation == "onto_support"
        and not resolved_spec.use_physical_relation
    ):
        raise ExactDepthFloorInferenceError(
            "onto_support was requested while relation conditioning is disabled"
        )
    exact = build_exact_surface_field(
        scene_depth=scene_depth,
        visible_mask=visible_mask,
        intrinsics=intrinsics,
        cam2world=cam2world,
        local_to_world=local_to_world,
        grid_resolution=GRID_RESOLUTION,
    )
    if preoccupied_mask is None and preoccupied_surface_normal is None:
        occupied, normals = _empty_occupancy()
    elif preoccupied_mask is None or preoccupied_surface_normal is None:
        raise ExactDepthFloorInferenceError(
            "preoccupied mask and normal must be supplied together"
        )
    else:
        occupied = np.asarray(preoccupied_mask)
        normals = np.asarray(preoccupied_surface_normal)
        if occupied.dtype != np.bool_ or occupied.shape != (GRID_RESOLUTION,) * 3:
            raise ExactDepthFloorInferenceError(
                "preoccupied_mask must be bool [16,16,16]"
            )
        if normals.dtype != np.float32 or normals.shape != (
            GRID_RESOLUTION,
            GRID_RESOLUTION,
            GRID_RESOLUTION,
            3,
        ):
            raise ExactDepthFloorInferenceError(
                "preoccupied_surface_normal must be float32 [16,16,16,3]"
            )
        if (
            not np.isfinite(normals).all()
            or np.any(normals[~occupied] != 0)
            or np.any(np.linalg.norm(normals, axis=-1) > 1.0001)
        ):
            raise ExactDepthFloorInferenceError(
                "preoccupied normals must be finite/unit and zero outside occupancy"
            )
        occupied = np.ascontiguousarray(occupied)
        normals = np.ascontiguousarray(normals)

    floor_plane = _resolve_floor_plane(
        explicit_floor_plane_world=explicit_floor_plane_world,
        explicit_floor_z_world=explicit_floor_z_world,
        context_object_min_world_z=context_object_min_world_z,
    )
    floor_valid = bool(resolved_spec.use_floor and floor_plane is not None)
    if floor_valid:
        plane_normal, plane_offset, floor_z = floor_plane
        floor = voxelize_world_plane(
            local_to_world=local_to_world,
            plane_normal_world=plane_normal,
            plane_offset_world=plane_offset,
            grid_resolution=GRID_RESOLUTION,
        )
        occupied, normals = merge_floor_occupancy(
            preoccupied_mask=occupied,
            preoccupied_normal=normals,
            floor=floor,
        )
    else:
        floor = _empty_floor(local_to_world)
        floor_z = None
    if physical_relation == "onto_support" and not floor_valid:
        raise ExactDepthFloorInferenceError(
            "onto_support requires an explicit floor or context-object bottom"
        )
    relation_valid = (
        floor.surface_mask.copy()
        if physical_relation == "onto_support"
        else np.zeros(TOKEN_COUNT, dtype=np.bool_)
    )
    relation_ids = np.zeros(TOKEN_COUNT, dtype=np.int64)
    relation_ids[relation_valid] = resolved_spec.onto_support_id
    shape = (GRID_RESOLUTION,) * 3
    tensors = {
        "preoccupied_mask": np.ascontiguousarray(occupied),
        "preoccupied_surface_normal": np.ascontiguousarray(normals),
        "exact_depth_valid_mask": exact.depth_valid_mask.reshape(shape).copy(),
        "surface_offset_cells": exact.surface_offset_cells.reshape(*shape, 3).copy(),
        "ray_direction_local": exact.ray_direction_local.reshape(*shape, 3).copy(),
        "floor_surface_mask": floor.surface_mask.reshape(shape).copy(),
        "physical_attribute_ids": relation_ids.reshape(shape).copy(),
        "physical_attribute_valid_mask": relation_valid.reshape(shape).copy(),
    }
    return ExactDepthFloorInferenceField(
        tensors=tensors,
        exact_surface=exact,
        floor=floor,
        floor_valid=floor_valid,
        floor_z_world=floor_z,
        floor_plane_normal_world=(
            floor.plane_normal_world.copy() if floor_valid else None
        ),
        floor_plane_offset_world=(
            float(floor.plane_offset_world) if floor_valid else None
        ),
        physical_relation=physical_relation,
    )


__all__ = [
    "ExactDepthFloorInferenceError",
    "ExactDepthFloorInferenceField",
    "PhysicalRelation",
    "build_exact_depth_floor_inference_field",
]
