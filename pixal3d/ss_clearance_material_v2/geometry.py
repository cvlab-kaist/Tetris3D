"""Shared on-the-fly R16 clearance and conservative R64 material geometry.

R16 conditioning uses endpoint lattice nodes while decoded sparse-structure
occupancy uses R64 cell centers.  Keeping both conversions here prevents the
coordinate convention from drifting between training, inference, metrics,
hard filtering, and visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import trimesh
from trimesh.ray.ray_util import contains_points as ray_contains_points

from ..ss_inner_shell_v1.config import SSInnerShellSpec
from ..ss_inner_shell_v1.geometry import (
    GRID_RESOLUTION,
    TOKEN_COUNT,
    InnerShellBuilder,
)
from .config import SSClearanceMaterialSpec


R64_RESOLUTION = 64
R64_TOKEN_COUNT = R64_RESOLUTION**3
CLEARANCE_KEYS = (
    "context_clearance_valid_mask",
    "context_clearance_offset_cells",
    "context_signed_clearance_cells",
)
CLEARANCE_STAT_NAMES = (
    "surface_cells",
    "band_cells",
    "valid_clearance_cells",
    "unavailable_owner_cells",
    "object_nearest_cells",
    "floor_nearest_cells",
    "negative_clearance_cells",
    "positive_clearance_cells",
    "unavailable_source_count",
)

STRICT_INSIDE_DIRECTIONS = np.asarray(
    (
        (0.4395064455, 0.617598629942, 0.652231566745),
        (0.2690691176, -0.5342238723, 0.8013358085),
        (-0.7212184451, 0.3112705143, 0.6187804599),
    ),
    dtype=np.float64,
)
STRICT_INSIDE_DIRECTIONS /= np.linalg.norm(
    STRICT_INSIDE_DIRECTIONS, axis=1, keepdims=True
)


class SSClearanceMaterialGeometryError(RuntimeError):
    """Raised when existing corpus geometry cannot satisfy the V2 contract."""


@dataclass(frozen=True)
class ClearanceField:
    """Actual R16 tensors consumed by the V2 dataset and denoiser."""

    clearance_valid_mask: np.ndarray
    clearance_offset_cells: np.ndarray
    signed_clearance_cells: np.ndarray
    nearest_instance_id: np.ndarray
    nearest_triangle_id: np.ndarray
    statistics: np.ndarray


@dataclass(frozen=True)
class VerifiedMaterialField:
    """Inference-only R64 classifier output for metrics and hard filtering."""

    candidate_mask_r64: np.ndarray
    verified_material_mask_r64: np.ndarray
    unavailable_source_count: int


@dataclass(frozen=True)
class ClearanceSolidQuery:
    """One reliable context solid represented in target-local coordinates."""

    instance_id: int
    mesh: trimesh.Trimesh
    boundary_epsilon: float


def classify_r64_material_cells(
    coords: np.ndarray,
    *,
    solids: list[ClearanceSolidQuery],
    floor_plane_local: tuple[np.ndarray, float] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Classify arbitrary native-R64 cells with the shared strict policy.

    Metric tools pass generated occupied coordinates, while the dense-mask
    builder passes its R16-derived candidate band. Both therefore share the
    identical center, fixed-ray, and closed-cell triangle/AABB decisions.
    """
    value = np.asarray(coords)
    if (
        value.ndim != 2
        or value.shape[1] != 3
        or value.dtype.kind not in "iu"
        or np.any(value < 0)
        or np.any(value >= R64_RESOLUTION)
    ):
        raise SSClearanceMaterialGeometryError(
            "material query coords must be integer [N,3] in [0,64)"
        )
    centers = r64_cell_centers_local(value)
    accepted = np.zeros(len(value), dtype=np.bool_)
    audits: list[dict[str, Any]] = []
    for solid in sorted(solids, key=lambda row: row.instance_id):
        inside = _strict_inside(solid.mesh, centers)
        vertices_grid = (
            np.asarray(solid.mesh.vertices, dtype=np.float64) + 0.5
        ) * 64.0 - 0.5
        triangles_grid = vertices_grid[
            np.asarray(solid.mesh.faces, dtype=np.int64)
        ]
        intersects = _surface_intersects_cells(value, triangles_grid)
        full = inside & ~intersects
        accepted |= full
        audits.append(
            {
                "source_kind": "object",
                "instance_id": int(solid.instance_id),
                "query_count": int(len(value)),
                "center_inside_count": int(inside.sum()),
                "surface_intersection_count": int(intersects.sum()),
                "fully_material_count_before_union": int(full.sum()),
            }
        )
    if floor_plane_local is not None:
        normal = np.asarray(floor_plane_local[0], dtype=np.float64)
        offset = float(floor_plane_local[1])
        if (
            normal.shape != (3,)
            or not np.isfinite(normal).all()
            or not np.isfinite(offset)
            or not np.isclose(np.linalg.norm(normal), 1.0)
        ):
            raise SSClearanceMaterialGeometryError(
                "floor_plane_local must be normalized and finite"
            )
        signed = centers @ normal + offset
        maximum_signed = signed + (0.5 / 64.0) * float(
            np.abs(normal).sum()
        )
        full = maximum_signed < -1.0e-12
        accepted |= full
        audits.append(
            {
                "source_kind": "floor",
                "instance_id": -1,
                "query_count": int(len(value)),
                "fully_material_count_before_union": int(full.sum()),
            }
        )
    return np.ascontiguousarray(accepted), audits


def r16_nodes_local() -> np.ndarray:
    """Return endpoint-node coordinates in canonical xyz flatten order."""
    axis = np.linspace(-0.5, 0.5, GRID_RESOLUTION, dtype=np.float64)
    return np.ascontiguousarray(
        np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
            -1, 3
        )
    )


def r64_cell_centers_local(coords: np.ndarray | None = None) -> np.ndarray:
    """Return native R64 cell centers, optionally for an integer subset."""
    if coords is None:
        axis = (np.arange(R64_RESOLUTION, dtype=np.float64) + 0.5) / 64.0 - 0.5
        return np.ascontiguousarray(
            np.stack(
                np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1
            ).reshape(-1, 3)
        )
    value = np.asarray(coords)
    if (
        value.ndim != 2
        or value.shape[1] != 3
        or value.dtype.kind not in "iu"
        or np.any(value < 0)
        or np.any(value >= R64_RESOLUTION)
    ):
        raise SSClearanceMaterialGeometryError(
            "R64 coords must be integer [N,3] in [0,64)"
        )
    return np.ascontiguousarray(
        (value.astype(np.float64) + 0.5) / 64.0 - 0.5
    )


def _as_flat_bool(value: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (TOKEN_COUNT,):
        raise SSClearanceMaterialGeometryError(f"{label} must be bool [4096]")
    return np.ascontiguousarray(array)


def _six_neighbor_dilation(mask: np.ndarray) -> np.ndarray:
    grid = _as_flat_bool(mask, "dilation mask").reshape(
        (GRID_RESOLUTION,) * 3
    )
    result = grid.copy()
    for axis in range(3):
        leading = [slice(None)] * 3
        trailing = [slice(None)] * 3
        leading[axis] = slice(1, None)
        trailing[axis] = slice(None, -1)
        result[tuple(leading)] |= grid[tuple(trailing)]
        result[tuple(trailing)] |= grid[tuple(leading)]
    return np.ascontiguousarray(result.reshape(-1))


def _strict_inside(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    try:
        votes = np.stack(
            [
                np.asarray(
                    ray_contains_points(
                        mesh.ray,
                        np.asarray(points, dtype=np.float64),
                        check_direction=direction,
                    ),
                    dtype=np.bool_,
                )
                for direction in STRICT_INSIDE_DIRECTIONS
            ],
            axis=0,
        )
    except (ValueError, RuntimeError, ModuleNotFoundError) as exc:
        raise SSClearanceMaterialGeometryError(
            "fixed-ray point-in-solid query failed"
        ) from exc
    if votes.shape != (len(points),) and votes.shape != (3, len(points)):
        raise SSClearanceMaterialGeometryError(
            "fixed-ray point-in-solid result shape differs"
        )
    return np.ascontiguousarray(votes.all(axis=0))


def _triangle_box_overlap(
    triangles: np.ndarray,
    center: np.ndarray,
    *,
    half_extent: float = 0.5,
    tolerance: float = 1.0e-9,
) -> np.ndarray:
    """Triangle/AABB SAT used by metric, hard filter, and training mask."""
    tri = np.asarray(triangles, dtype=np.float64) - np.asarray(center)[None, None]
    if not len(tri):
        return np.zeros(0, dtype=np.bool_)
    half = np.full(3, float(half_extent), dtype=np.float64)
    overlap = np.logical_and(
        tri.min(axis=1) <= half[None] + tolerance,
        tri.max(axis=1) >= -half[None] - tolerance,
    ).all(axis=1)
    edges = (
        tri[:, 1] - tri[:, 0],
        tri[:, 2] - tri[:, 1],
        tri[:, 0] - tri[:, 2],
    )
    normal = np.cross(edges[0], tri[:, 2] - tri[:, 0])
    plane = np.einsum("ij,ij->i", normal, tri[:, 0])
    radius = np.abs(normal) @ half
    overlap &= np.abs(plane) <= radius + tolerance
    basis = np.eye(3, dtype=np.float64)
    for edge in edges:
        for axis in basis:
            candidate_axis = np.cross(edge, axis[None])
            projection = np.einsum("mvi,mi->mv", tri, candidate_axis)
            axis_radius = np.abs(candidate_axis) @ half
            nondegenerate = np.linalg.norm(candidate_axis, axis=1) > tolerance
            separated = nondegenerate & (
                (projection.min(axis=1) > axis_radius + tolerance)
                | (projection.max(axis=1) < -axis_radius - tolerance)
            )
            overlap &= ~separated
    return overlap


def _surface_intersects_cells(
    coords: np.ndarray, triangles_grid: np.ndarray
) -> np.ndarray:
    if not len(coords):
        return np.zeros(0, dtype=np.bool_)
    triangle_min = triangles_grid.min(axis=1)
    triangle_max = triangles_grid.max(axis=1)
    result = np.zeros(len(coords), dtype=np.bool_)
    for index, center in enumerate(np.asarray(coords, dtype=np.float64)):
        broad = np.logical_and(
            triangle_min <= center[None] + 0.5 + 1.0e-9,
            triangle_max >= center[None] - 0.5 - 1.0e-9,
        ).all(axis=1)
        if broad.any():
            result[index] = bool(
                _triangle_box_overlap(triangles_grid[broad], center).any()
            )
    return result


def _local_plane(
    local_to_world: np.ndarray, floor_z_world: float
) -> tuple[np.ndarray, float]:
    transform = np.asarray(local_to_world, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise SSClearanceMaterialGeometryError(
            "local_to_world must be finite [4,4]"
        )
    normal_raw = transform[:3, :3].T @ np.asarray(
        [0.0, 0.0, 1.0], dtype=np.float64
    )
    norm = float(np.linalg.norm(normal_raw))
    if not np.isfinite(norm) or norm <= 1.0e-12:
        raise SSClearanceMaterialGeometryError("local floor normal is singular")
    offset_raw = float(transform[2, 3] - floor_z_world)
    return np.ascontiguousarray(normal_raw / norm), offset_raw / norm


def _nearest_surface_owner(
    surface_mask: np.ndarray,
    context_instance_id: np.ndarray,
    floor_surface_mask: np.ndarray,
    band_mask: np.ndarray,
) -> np.ndarray:
    surface_flat = np.flatnonzero(surface_mask)
    band_flat = np.flatnonzero(band_mask)
    owner = np.zeros(TOKEN_COUNT, dtype=np.int32)
    if not len(surface_flat) or not len(band_flat):
        return owner
    surface_xyz = np.column_stack(
        np.unravel_index(surface_flat, (GRID_RESOLUTION,) * 3)
    ).astype(np.int16)
    band_xyz = np.column_stack(
        np.unravel_index(band_flat, (GRID_RESOLUTION,) * 3)
    ).astype(np.int16)
    surface_owner = np.asarray(context_instance_id, dtype=np.int32)[surface_flat]
    floor_only = np.asarray(floor_surface_mask, dtype=np.bool_)[surface_flat] & (
        surface_owner == 0
    )
    surface_owner = surface_owner.copy()
    surface_owner[floor_only] = -1
    for row_start in range(0, len(band_xyz), 512):
        rows = band_xyz[row_start : row_start + 512]
        distance = ((rows[:, None, :] - surface_xyz[None, :, :]) ** 2).sum(
            axis=2
        )
        minimum = distance.min(axis=1)
        selected = np.empty(len(rows), dtype=np.int64)
        for index in range(len(rows)):
            ties = np.flatnonzero(distance[index] == minimum[index])
            keys = np.asarray(
                [
                    (0, int(surface_owner[tie]))
                    if surface_owner[tie] > 0
                    else (1, 0)
                    for tie in ties
                ],
                dtype=[("kind", np.int32), ("instance", np.int32)],
            )
            selected[index] = ties[int(np.argsort(keys, order=("kind", "instance"))[0])]
        owner[band_flat[row_start : row_start + len(rows)]] = surface_owner[
            selected
        ]
    return owner


def _r64_candidates_from_r16(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask_grid = _as_flat_bool(mask, "R16 material candidate mask").reshape(
        (GRID_RESOLUTION,) * 3
    )
    axis = np.arange(R64_RESOLUTION, dtype=np.float64)
    nearest = np.floor(((axis + 0.5) * 15.0 / 64.0) + 0.5).astype(np.int16)
    mapped = mask_grid[
        nearest[:, None, None],
        nearest[None, :, None],
        nearest[None, None, :],
    ]
    coords = np.argwhere(mapped).astype(np.int16, copy=False)
    return np.ascontiguousarray(mapped.reshape(-1)), np.ascontiguousarray(coords)


def apply_verified_material_hard_filter(
    occupancy_r64: np.ndarray,
    verified_material_mask_r64: np.ndarray,
) -> tuple[np.ndarray, dict[str, int | str]]:
    """Remove only R64 cells proven fully inside context material."""
    occupancy = np.asarray(occupancy_r64)
    material = np.asarray(verified_material_mask_r64)
    expected = (R64_RESOLUTION,) * 3
    if occupancy.dtype != np.bool_ or occupancy.shape != expected:
        raise SSClearanceMaterialGeometryError(
            "occupancy_r64 must be bool [64,64,64]"
        )
    if material.dtype != np.bool_ or material.shape != expected:
        raise SSClearanceMaterialGeometryError(
            "verified material mask must be bool [64,64,64]"
        )
    removed = occupancy & material
    filtered = np.ascontiguousarray(occupancy & ~material)
    return filtered, {
        "policy": "verified-full-material-r64-only-v1",
        "occupied_before": int(occupancy.sum()),
        "verified_material_cells": int(material.sum()),
        "removed_cells": int(removed.sum()),
        "occupied_after": int(filtered.sum()),
    }


class ClearanceMaterialBuilder(InnerShellBuilder):
    """Worker-local builder reusing V1 mesh/scene LRU without preprocessing."""

    def __init__(
        self,
        *,
        inner_spec: SSInnerShellSpec,
        clearance_spec: SSClearanceMaterialSpec,
    ) -> None:
        if inner_spec.mesh_cache_size != clearance_spec.mesh_cache_size:
            raise SSClearanceMaterialGeometryError(
                "inner and clearance mesh cache sizes must match"
            )
        super().__init__(inner_spec)
        self.clearance_spec = clearance_spec

    def _local_solids(
        self,
        *,
        raw_root: Path,
        scene_id: str,
        instance_ids: np.ndarray,
        local_to_world: np.ndarray,
    ) -> tuple[list[ClearanceSolidQuery], set[int]]:
        rows = self._scene_objects(raw_root, scene_id)
        try:
            world_to_local = np.linalg.inv(local_to_world)
        except np.linalg.LinAlgError as exc:
            raise SSClearanceMaterialGeometryError(
                "local_to_world is singular"
            ) from exc
        solids: list[ClearanceSolidQuery] = []
        unavailable: set[int] = set()
        for instance_id in sorted(int(value) for value in np.unique(instance_ids) if value > 0):
            row = rows.get(instance_id)
            if row is None:
                unavailable.add(instance_id)
                continue
            cached = self._source_mesh(raw_root, row)
            source_to_world = np.asarray(
                row.get("source_local_to_render_world"), dtype=np.float64
            )
            if (
                cached.mesh is None
                or source_to_world.shape != (4, 4)
                or not np.isfinite(source_to_world).all()
            ):
                unavailable.add(instance_id)
                continue
            vertices = np.asarray(cached.mesh.vertices, dtype=np.float64)
            homogeneous = np.concatenate(
                (vertices, np.ones((len(vertices), 1), dtype=np.float64)),
                axis=1,
            )
            vertices_local = (
                homogeneous @ (world_to_local @ source_to_world).T
            )[:, :3]
            mesh = trimesh.Trimesh(
                vertices=vertices_local,
                faces=np.asarray(cached.mesh.faces, dtype=np.int64),
                process=False,
                validate=False,
            )
            if not mesh.is_watertight or not mesh.is_winding_consistent:
                unavailable.add(instance_id)
                continue
            diagonal = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
            solids.append(
                ClearanceSolidQuery(
                    instance_id=instance_id,
                    mesh=mesh,
                    boundary_epsilon=max(diagonal * 1.0e-9, 1.0e-10),
                )
            )
        return solids, unavailable

    def build_clearance(
        self,
        *,
        raw_root: str | Path,
        scene_id: str,
        target_id: str,
        local_to_world: np.ndarray,
        context_surface_mask: np.ndarray,
        context_instance_id: np.ndarray,
        floor_surface_mask: np.ndarray,
        floor_z_world: float | None,
        floor_plane_local: tuple[np.ndarray, float] | None = None,
        predecessor_surface_mask: np.ndarray,
        inner_shell_mask: np.ndarray,
    ) -> ClearanceField:
        """Build the training-safe R16 V2 tensors from existing evidence."""
        del target_id
        root = Path(raw_root).expanduser().resolve(strict=True)
        transform = np.asarray(local_to_world, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise SSClearanceMaterialGeometryError(
                "local_to_world must be finite [4,4]"
            )
        context_surface = _as_flat_bool(
            context_surface_mask, "context_surface_mask"
        )
        floor_surface = _as_flat_bool(
            floor_surface_mask, "floor_surface_mask"
        )
        predecessor_surface = _as_flat_bool(
            predecessor_surface_mask, "predecessor_surface_mask"
        )
        inner_shell = _as_flat_bool(inner_shell_mask, "inner_shell_mask")
        instance = np.asarray(context_instance_id)
        if (
            instance.dtype != np.int32
            or instance.shape != (TOKEN_COUNT,)
            or np.any(instance[~context_surface] != 0)
            or np.any(instance[context_surface] <= 0)
        ):
            raise SSClearanceMaterialGeometryError(
                "context instance ownership must be int32 [4096]"
            )
        surface = np.ascontiguousarray(context_surface | floor_surface)
        if not np.array_equal(surface, predecessor_surface):
            raise SSClearanceMaterialGeometryError(
                "V2 surface differs from V1 shared inner field"
            )
        if np.any(inner_shell & surface):
            raise SSClearanceMaterialGeometryError(
                "V1 surface and inner-shell masks overlap"
            )
        band = surface.copy()
        for _ in range(self.clearance_spec.clearance_band_layers):
            band = _six_neighbor_dilation(band)
        owner = _nearest_surface_owner(
            surface, instance, floor_surface, band
        )
        solids, unavailable = self._local_solids(
            raw_root=root,
            scene_id=str(scene_id),
            instance_ids=instance[context_surface],
            local_to_world=transform,
        )
        solid_by_id = {solid.instance_id: solid for solid in solids}
        floor_active = bool(floor_surface.any())
        if floor_active:
            if floor_plane_local is not None:
                floor_normal = np.asarray(
                    floor_plane_local[0], dtype=np.float64
                )
                floor_offset = float(floor_plane_local[1])
                if (
                    floor_normal.shape != (3,)
                    or not np.isfinite(floor_normal).all()
                    or not np.isfinite(floor_offset)
                    or not np.isclose(np.linalg.norm(floor_normal), 1.0)
                ):
                    raise SSClearanceMaterialGeometryError(
                        "floor_plane_local must be normalized and finite"
                    )
            else:
                if floor_z_world is None or not np.isfinite(floor_z_world):
                    raise SSClearanceMaterialGeometryError(
                        "active floor requires finite floor_z_world"
                    )
                floor_normal, floor_offset = _local_plane(
                    transform, float(floor_z_world)
                )
        else:
            floor_normal = np.zeros(3, dtype=np.float64)
            floor_offset = 0.0

        nodes = r16_nodes_local()
        band_flat = np.flatnonzero(band)
        points = nodes[band_flat]
        best_distance = np.full(len(points), np.inf, dtype=np.float64)
        best_point = np.zeros((len(points), 3), dtype=np.float64)
        best_instance = np.zeros(len(points), dtype=np.int32)
        best_triangle = np.full(len(points), -1, dtype=np.int32)
        inside_union = np.zeros(len(points), dtype=np.bool_)
        failed_sources: set[int] = set()

        for solid in sorted(solids, key=lambda value: value.instance_id):
            try:
                closest, distance, triangle = trimesh.proximity.closest_point(
                    solid.mesh, points
                )
                distance = np.asarray(distance, dtype=np.float64)
                triangle = np.asarray(triangle, dtype=np.int64)
                inside = _strict_inside(solid.mesh, points)
            except (
                ValueError,
                RuntimeError,
                ModuleNotFoundError,
                SSClearanceMaterialGeometryError,
            ):
                failed_sources.add(solid.instance_id)
                continue
            if (
                closest.shape != (len(points), 3)
                or distance.shape != (len(points),)
                or triangle.shape != (len(points),)
                or not np.isfinite(closest).all()
                or not np.isfinite(distance).all()
            ):
                failed_sources.add(solid.instance_id)
                continue
            inside_union |= inside & (distance > solid.boundary_epsilon)
            better = distance < best_distance - 1.0e-12
            best_distance[better] = distance[better]
            best_point[better] = closest[better]
            best_instance[better] = solid.instance_id
            best_triangle[better] = triangle[better].astype(np.int32)

        floor_signed = None
        if floor_active:
            floor_signed = points @ floor_normal + floor_offset
            floor_distance = np.abs(floor_signed)
            floor_closest = points - floor_signed[:, None] * floor_normal[None]
            inside_union |= floor_signed < -1.0e-12
            better = floor_distance < best_distance - 1.0e-12
            best_distance[better] = floor_distance[better]
            best_point[better] = floor_closest[better]
            best_instance[better] = -1
            best_triangle[better] = -1

        owner_available = np.asarray(
            [
                (value == -1 and floor_active)
                or (value > 0 and value in solid_by_id and value not in failed_sources)
                for value in owner[band_flat]
            ],
            dtype=np.bool_,
        )
        valid_band = owner_available & np.isfinite(best_distance)
        valid = np.zeros(TOKEN_COUNT, dtype=np.bool_)
        valid[band_flat] = valid_band
        offsets = np.zeros((TOKEN_COUNT, 3), dtype=np.float32)
        signed = np.zeros(TOKEN_COUNT, dtype=np.float32)
        nearest_instance = np.zeros(TOKEN_COUNT, dtype=np.int32)
        nearest_triangle = np.full(TOKEN_COUNT, -1, dtype=np.int32)
        valid_flat = band_flat[valid_band]
        offset_value = (best_point[valid_band] - points[valid_band]) * 15.0
        signed_value = best_distance[valid_band] * 15.0
        signed_value[inside_union[valid_band]] *= -1.0
        signed_value[best_distance[valid_band] <= 1.0e-12] = 0.0
        signed_value = np.clip(
            signed_value,
            -float(self.clearance_spec.signed_clearance_clamp_cells),
            float(self.clearance_spec.signed_clearance_clamp_cells),
        )
        offsets[valid_flat] = offset_value.astype(np.float32)
        signed[valid_flat] = signed_value.astype(np.float32)
        nearest_instance[valid_flat] = best_instance[valid_band]
        nearest_triangle[valid_flat] = best_triangle[valid_band]

        invalid_count = int((band & ~valid).sum())
        stats = np.asarray(
            [
                int(surface.sum()),
                int(band.sum()),
                int(valid.sum()),
                invalid_count,
                int((nearest_instance > 0).sum()),
                int((nearest_instance == -1).sum()),
                int((signed < 0).sum()),
                int((signed > 0).sum()),
                int(len(unavailable | failed_sources)),
            ],
            dtype=np.int64,
        )
        if (
            np.any(offsets[~valid] != 0)
            or np.any(signed[~valid] != 0)
            or not np.isfinite(offsets).all()
            or not np.isfinite(signed).all()
        ):
            raise SSClearanceMaterialGeometryError(
                "V2 clearance/material output invariants differ"
            )
        return ClearanceField(
            clearance_valid_mask=np.ascontiguousarray(valid),
            clearance_offset_cells=np.ascontiguousarray(offsets),
            signed_clearance_cells=np.ascontiguousarray(signed),
            nearest_instance_id=np.ascontiguousarray(nearest_instance),
            nearest_triangle_id=np.ascontiguousarray(nearest_triangle),
            statistics=stats,
        )

    def build_verified_material(
        self,
        *,
        raw_root: str | Path,
        scene_id: str,
        local_to_world: np.ndarray,
        context_surface_mask: np.ndarray,
        context_instance_id: np.ndarray,
        floor_surface_mask: np.ndarray,
        floor_z_world: float | None,
        floor_plane_local: tuple[np.ndarray, float] | None = None,
        inner_shell_mask: np.ndarray,
        query_coords_r64: np.ndarray | None = None,
    ) -> VerifiedMaterialField:
        """Build the R64 full-material mask only for inference diagnostics."""
        root = Path(raw_root).expanduser().resolve(strict=True)
        transform = np.asarray(local_to_world, dtype=np.float64)
        context_surface = _as_flat_bool(
            context_surface_mask, "context_surface_mask"
        )
        floor_surface = _as_flat_bool(
            floor_surface_mask, "floor_surface_mask"
        )
        inner_shell = _as_flat_bool(inner_shell_mask, "inner_shell_mask")
        instance = np.asarray(context_instance_id)
        if instance.dtype != np.int32 or instance.shape != (TOKEN_COUNT,):
            raise SSClearanceMaterialGeometryError(
                "context instance ownership must be int32 [4096]"
            )
        solids, unavailable = self._local_solids(
            raw_root=root,
            scene_id=str(scene_id),
            instance_ids=instance[context_surface],
            local_to_world=transform,
        )
        floor_active = bool(floor_surface.any())
        if floor_active:
            if floor_plane_local is not None:
                floor_normal = np.asarray(
                    floor_plane_local[0], dtype=np.float64
                )
                floor_offset = float(floor_plane_local[1])
                if (
                    floor_normal.shape != (3,)
                    or not np.isfinite(floor_normal).all()
                    or not np.isfinite(floor_offset)
                    or not np.isclose(np.linalg.norm(floor_normal), 1.0)
                ):
                    raise SSClearanceMaterialGeometryError(
                        "floor_plane_local must be normalized and finite"
                    )
            else:
                if floor_z_world is None or not np.isfinite(floor_z_world):
                    raise SSClearanceMaterialGeometryError(
                        "active floor requires finite floor_z_world"
                    )
                floor_normal, floor_offset = _local_plane(
                    transform, float(floor_z_world)
                )
        else:
            floor_normal = np.zeros(3, dtype=np.float64)
            floor_offset = 0.0
        if query_coords_r64 is None:
            candidate_mask, candidate_coords = _r64_candidates_from_r16(
                context_surface | floor_surface | inner_shell
            )
        else:
            candidate_coords = np.asarray(query_coords_r64)
            if (
                candidate_coords.ndim != 2
                or candidate_coords.shape[1] != 3
                or candidate_coords.dtype.kind not in "iu"
                or np.any(candidate_coords < 0)
                or np.any(candidate_coords >= R64_RESOLUTION)
            ):
                raise SSClearanceMaterialGeometryError(
                    "query_coords_r64 must be integer [N,3] in [0,64)"
                )
            candidate_coords = np.unique(
                candidate_coords.astype(np.int16), axis=0
            )
            candidate_mask = np.zeros(R64_TOKEN_COUNT, dtype=np.bool_)
            if len(candidate_coords):
                candidate_mask[
                    np.ravel_multi_index(
                        candidate_coords.T, (R64_RESOLUTION,) * 3
                    )
                ] = True
        candidate_centers = r64_cell_centers_local(candidate_coords)
        failed: set[int] = set()
        usable_solids: list[ClearanceSolidQuery] = []
        for solid in sorted(solids, key=lambda value: value.instance_id):
            try:
                _strict_inside(solid.mesh, candidate_centers[:1])
            except SSClearanceMaterialGeometryError:
                failed.add(solid.instance_id)
                continue
            usable_solids.append(solid)
        accepted, _ = classify_r64_material_cells(
            candidate_coords,
            solids=usable_solids,
            floor_plane_local=(
                (floor_normal, floor_offset) if floor_active else None
            ),
        )
        material = np.zeros(R64_TOKEN_COUNT, dtype=np.bool_)
        candidate_flat = np.ravel_multi_index(
            candidate_coords.T, (R64_RESOLUTION,) * 3
        )
        material[candidate_flat[accepted]] = True
        if np.any(material & ~candidate_mask):
            raise SSClearanceMaterialGeometryError(
                "verified material escaped its inference candidate band"
            )
        return VerifiedMaterialField(
            candidate_mask_r64=np.ascontiguousarray(candidate_mask),
            verified_material_mask_r64=np.ascontiguousarray(material),
            unavailable_source_count=int(len(unavailable | failed)),
        )


__all__ = [
    "CLEARANCE_KEYS",
    "CLEARANCE_STAT_NAMES",
    "ClearanceMaterialBuilder",
    "ClearanceField",
    "ClearanceSolidQuery",
    "R64_RESOLUTION",
    "R64_TOKEN_COUNT",
    "SSClearanceMaterialGeometryError",
    "STRICT_INSIDE_DIRECTIONS",
    "apply_verified_material_hard_filter",
    "classify_r64_material_cells",
    "r16_nodes_local",
    "r64_cell_centers_local",
    "VerifiedMaterialField",
]
