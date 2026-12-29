"""CPU reference geometry for exact visible-depth and analytic floor cells.

The dense SS token order is x-major/y-middle/z-minor, matching
``reshape(16, 16, 16)`` and the model positional embedding.  Pixel centers and
OpenGL camera signs match the 3D-FRONT renderer contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np


class ExactDepthFloorGeometryError(ValueError):
    """Raised when camera/canonical geometry violates the V1 contract."""


@dataclass(frozen=True)
class ExactSurfaceField:
    """One deterministic payload per occupied exact-depth R16 cell."""

    depth_valid_mask: np.ndarray
    surface_offset_cells: np.ndarray
    ray_direction_local: np.ndarray
    source_pixel_id: np.ndarray
    surface_point_local: np.ndarray
    source_visible_pixel_count: int


@dataclass(frozen=True)
class PlaneVoxelization:
    """Analytic world plane intersected with canonical grid-cell AABBs."""

    surface_mask: np.ndarray
    normal_local: np.ndarray
    cell_size_world: float
    plane_normal_world: np.ndarray
    plane_offset_world: float


def _matrix(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ExactDepthFloorGeometryError(f"{label} must be finite {shape}")
    return result


def _grid_centers(resolution: int) -> np.ndarray:
    axis = np.linspace(-0.5, 0.5, resolution, dtype=np.float64)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 3
    )


def _candidate_rows(
    continuous_index: np.ndarray,
    *,
    tie_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand mathematically exact half-cell ties without duplicating rows."""
    lower = np.floor(continuous_index).astype(np.int64)
    fraction = continuous_index - lower
    tied = np.isclose(fraction, 0.5, rtol=0.0, atol=tie_tolerance)
    nearest = np.floor(continuous_index + 0.5).astype(np.int64)
    base = np.where(tied, lower, nearest)
    point_rows: list[np.ndarray] = []
    cell_rows: list[np.ndarray] = []
    count = continuous_index.shape[0]
    source_rows = np.arange(count, dtype=np.int64)
    for choices in product((0, 1), repeat=3):
        active = np.ones(count, dtype=np.bool_)
        candidate = base.copy()
        for axis, choose_upper in enumerate(choices):
            if choose_upper:
                active &= tied[:, axis]
                candidate[:, axis] = lower[:, axis] + 1
        if active.any():
            point_rows.append(source_rows[active])
            cell_rows.append(candidate[active])
    return np.concatenate(point_rows), np.concatenate(cell_rows, axis=0)


def build_exact_surface_field(
    *,
    scene_depth: np.ndarray,
    visible_mask: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    local_to_world: np.ndarray,
    grid_resolution: int = 16,
    depth_limit: float = 1.0e4,
    cube_tolerance: float = 1.0e-8,
    half_cell_tie_tolerance: float = 1.0e-7,
) -> ExactSurfaceField:
    """Back-project visible metric depth and splat it to nearest R16 nodes.

    A source surface point always owns at least one in-cube cell.  Half-cell
    coordinates own both adjacent cells; the tolerance covers only float32
    depth decoding error before the float64 camera transform.  For collisions, squared
    cell-center distance wins and source pixel flat index is the stable tie
    breaker; no iteration order or thread scheduling enters the decision.
    """
    depth = np.asarray(scene_depth)
    mask = np.asarray(visible_mask)
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ExactDepthFloorGeometryError("scene_depth/visible_mask shapes differ")
    if depth.dtype != np.float32 or mask.dtype != np.bool_:
        raise ExactDepthFloorGeometryError(
            "scene_depth must be float32 and visible_mask must be bool"
        )
    if (
        isinstance(grid_resolution, bool)
        or not isinstance(grid_resolution, int)
        or grid_resolution < 2
    ):
        raise ExactDepthFloorGeometryError("grid_resolution must be at least two")
    k = _matrix(intrinsics, (3, 3), "intrinsics")
    camera = _matrix(cam2world, (4, 4), "cam2world")
    local_to_world_value = _matrix(local_to_world, (4, 4), "local_to_world")
    if abs(float(np.linalg.det(k))) < 1.0e-12 or abs(
        float(np.linalg.det(local_to_world_value))
    ) < 1.0e-12:
        raise ExactDepthFloorGeometryError("camera/canonical transform is singular")

    usable = mask & np.isfinite(depth) & (depth > 0.0) & (depth < depth_limit)
    rows, columns = np.nonzero(usable)
    token_count = grid_resolution**3
    empty_bool = np.zeros(token_count, dtype=np.bool_)
    empty_vec = np.zeros((token_count, 3), dtype=np.float32)
    empty_ids = np.full(token_count, -1, dtype=np.int64)
    if len(rows) == 0:
        return ExactSurfaceField(
            depth_valid_mask=empty_bool,
            surface_offset_cells=empty_vec.copy(),
            ray_direction_local=empty_vec.copy(),
            source_pixel_id=empty_ids,
            surface_point_local=empty_vec.copy(),
            source_visible_pixel_count=0,
        )

    z = depth[rows, columns].astype(np.float64)
    pixels = np.stack(
        (
            columns.astype(np.float64) + 0.5,
            rows.astype(np.float64) + 0.5,
            np.ones(len(rows), dtype=np.float64),
        ),
        axis=1,
    )
    normalized = pixels @ np.linalg.inv(k).T
    if np.any(np.abs(normalized[:, 2]) <= 1.0e-12):
        raise ExactDepthFloorGeometryError("camera intrinsic ray is degenerate")
    normalized = normalized[:, :2] / normalized[:, 2:3]
    camera_points = np.stack(
        (normalized[:, 0] * z, -normalized[:, 1] * z, -z), axis=1
    )
    world_points = camera_points @ camera[:3, :3].T + camera[:3, 3]
    world_to_local = np.linalg.inv(local_to_world_value)
    world_h = np.concatenate(
        (world_points, np.ones((len(world_points), 1), dtype=np.float64)), axis=1
    )
    local_points = (world_h @ world_to_local.T)[:, :3]
    inside = np.all(
        (local_points >= -0.5 - cube_tolerance)
        & (local_points <= 0.5 + cube_tolerance),
        axis=1,
    )
    if not inside.any():
        return ExactSurfaceField(
            depth_valid_mask=empty_bool,
            surface_offset_cells=empty_vec.copy(),
            ray_direction_local=empty_vec.copy(),
            source_pixel_id=empty_ids,
            surface_point_local=empty_vec.copy(),
            source_visible_pixel_count=int(len(rows)),
        )
    local_points = np.clip(local_points[inside], -0.5, 0.5)
    rows = rows[inside]
    columns = columns[inside]
    source_ids = rows.astype(np.int64) * depth.shape[1] + columns.astype(np.int64)
    continuous = (local_points + 0.5) * float(grid_resolution - 1)
    point_rows, cells = _candidate_rows(
        continuous,
        tie_tolerance=half_cell_tie_tolerance,
    )
    in_grid = np.all((cells >= 0) & (cells < grid_resolution), axis=1)
    point_rows = point_rows[in_grid]
    cells = cells[in_grid]
    offsets = continuous[point_rows] - cells.astype(np.float64)
    distance_squared = np.einsum("ij,ij->i", offsets, offsets)
    flat = (
        (cells[:, 0] * grid_resolution + cells[:, 1]) * grid_resolution
        + cells[:, 2]
    )
    candidate_source_ids = source_ids[point_rows]
    order = np.lexsort((candidate_source_ids, distance_squared, flat))
    sorted_flat = flat[order]
    first = np.ones(len(order), dtype=np.bool_)
    first[1:] = sorted_flat[1:] != sorted_flat[:-1]
    winners = order[first]

    winner_flat = flat[winners]
    winner_points = point_rows[winners]
    winner_offsets = offsets[winners]
    camera_origin_world = camera[:3, 3]
    camera_origin_local = (
        np.concatenate((camera_origin_world, np.ones(1))) @ world_to_local.T
    )[:3]
    rays = local_points[winner_points] - camera_origin_local[None]
    ray_norm = np.linalg.norm(rays, axis=1)
    if np.any(~np.isfinite(ray_norm)) or np.any(ray_norm <= 1.0e-12):
        raise ExactDepthFloorGeometryError("camera-to-surface ray is degenerate")
    rays /= ray_norm[:, None]

    valid = empty_bool.copy()
    offset_output = empty_vec.copy()
    ray_output = empty_vec.copy()
    id_output = empty_ids.copy()
    point_output = empty_vec.copy()
    valid[winner_flat] = True
    offset_output[winner_flat] = winner_offsets.astype(np.float32)
    ray_output[winner_flat] = rays.astype(np.float32)
    id_output[winner_flat] = source_ids[winner_points]
    point_output[winner_flat] = local_points[winner_points].astype(np.float32)
    return ExactSurfaceField(
        depth_valid_mask=np.ascontiguousarray(valid),
        surface_offset_cells=np.ascontiguousarray(offset_output),
        ray_direction_local=np.ascontiguousarray(ray_output),
        source_pixel_id=np.ascontiguousarray(id_output),
        surface_point_local=np.ascontiguousarray(point_output),
        source_visible_pixel_count=int(len(rows)),
    )


def canonical_cell_size_world(
    local_to_world: np.ndarray, *, grid_resolution: int = 16
) -> float:
    """Return the R16 pitch after validating the adaptive cube is isotropic."""
    transform = _matrix(local_to_world, (4, 4), "local_to_world")
    scales = np.linalg.norm(transform[:3, :3], axis=0)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ExactDepthFloorGeometryError("canonical cube has invalid axis scales")
    mean = float(scales.mean())
    if float(np.max(np.abs(scales - mean))) > max(1.0e-8, mean * 1.0e-5):
        raise ExactDepthFloorGeometryError("canonical cube must use isotropic scale")
    normalized = transform[:3, :3] / scales[None]
    gram = normalized.T @ normalized
    if float(np.max(np.abs(gram - np.eye(3)))) > 1.0e-5:
        raise ExactDepthFloorGeometryError(
            "canonical cube axes must be an orthonormal basis"
        )
    return mean / float(grid_resolution - 1)


def voxelize_world_plane(
    *,
    local_to_world: np.ndarray,
    plane_normal_world: np.ndarray,
    plane_offset_world: float,
    grid_resolution: int = 16,
    intersection_epsilon_world: float = 1.0e-9,
) -> PlaneVoxelization:
    """Intersect an arbitrary world plane with every canonical cell AABB.

    The plane equation is ``normal dot world_point + offset = 0``.  Endpoint
    grid nodes are treated as cell centers with half-pitch support, matching the
    existing dense R16 control convention.
    """
    transform = _matrix(local_to_world, (4, 4), "local_to_world")
    normal = np.asarray(plane_normal_world, dtype=np.float64)
    if normal.shape != (3,) or not np.isfinite(normal).all():
        raise ExactDepthFloorGeometryError("plane normal must be finite [3]")
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-12:
        raise ExactDepthFloorGeometryError("plane normal cannot be zero")
    normal = normal / norm
    offset = float(plane_offset_world) / norm
    if not np.isfinite(offset):
        raise ExactDepthFloorGeometryError("plane offset must be finite")
    centers_local = _grid_centers(grid_resolution)
    centers_world = centers_local @ transform[:3, :3].T + transform[:3, 3]
    signed = centers_world @ normal + offset
    normal_local_unscaled = transform[:3, :3].T @ normal
    local_norm = float(np.linalg.norm(normal_local_unscaled))
    if local_norm <= 1.0e-12:
        raise ExactDepthFloorGeometryError("world plane is degenerate in local axes")
    half_pitch_local = 0.5 / float(grid_resolution - 1)
    support = half_pitch_local * float(np.abs(normal_local_unscaled).sum())
    surface = np.abs(signed) <= support + float(intersection_epsilon_world)
    normal_local = normal_local_unscaled / local_norm
    normal_field = np.zeros((grid_resolution**3, 3), dtype=np.float32)
    normal_field[surface] = normal_local.astype(np.float32)
    return PlaneVoxelization(
        surface_mask=np.ascontiguousarray(surface.astype(np.bool_)),
        normal_local=np.ascontiguousarray(normal_field),
        cell_size_world=canonical_cell_size_world(
            transform, grid_resolution=grid_resolution
        ),
        plane_normal_world=np.ascontiguousarray(normal.astype(np.float64)),
        plane_offset_world=offset,
    )


def target_contacts_floor(
    *,
    target_min_world_z: float,
    floor_z_world: float,
    cell_size_world: float,
    contact_tolerance_cells: float,
    penetration_tolerance_cells: float,
) -> tuple[bool, float]:
    values = (
        target_min_world_z,
        floor_z_world,
        cell_size_world,
        contact_tolerance_cells,
        penetration_tolerance_cells,
    )
    if not all(np.isfinite(float(value)) for value in values) or cell_size_world <= 0:
        raise ExactDepthFloorGeometryError("floor-contact values must be finite")
    delta = float(target_min_world_z) - float(floor_z_world)
    contact = float(contact_tolerance_cells) * float(cell_size_world)
    penetration = float(penetration_tolerance_cells) * float(cell_size_world)
    return bool(-penetration <= delta <= contact), delta


def merge_floor_occupancy(
    *,
    preoccupied_mask: np.ndarray,
    preoccupied_normal: np.ndarray,
    floor: PlaneVoxelization,
) -> tuple[np.ndarray, np.ndarray]:
    """Union floor support and give the semantic floor normal overlap priority."""
    occupied = np.asarray(preoccupied_mask)
    normal = np.asarray(preoccupied_normal)
    if occupied.dtype != np.bool_ or occupied.ndim != 3:
        raise ExactDepthFloorGeometryError("preoccupied_mask must be bool [R,R,R]")
    if normal.shape != (*occupied.shape, 3) or normal.dtype != np.float32:
        raise ExactDepthFloorGeometryError(
            "preoccupied_normal must be float32 [R,R,R,3]"
        )
    flat_occupied = occupied.reshape(-1)
    flat_normal = normal.reshape(-1, 3)
    if floor.surface_mask.shape != flat_occupied.shape:
        raise ExactDepthFloorGeometryError("floor/preoccupied resolutions differ")
    union = flat_occupied | floor.surface_mask
    merged = flat_normal.copy()
    merged[floor.surface_mask] = floor.normal_local[floor.surface_mask]
    merged[~union] = 0.0
    return (
        np.ascontiguousarray(union.reshape(occupied.shape)),
        np.ascontiguousarray(merged.reshape(normal.shape)),
    )


__all__ = [
    "ExactDepthFloorGeometryError",
    "ExactSurfaceField",
    "PlaneVoxelization",
    "build_exact_surface_field",
    "canonical_cell_size_world",
    "merge_floor_occupancy",
    "target_contacts_floor",
    "voxelize_world_plane",
]
