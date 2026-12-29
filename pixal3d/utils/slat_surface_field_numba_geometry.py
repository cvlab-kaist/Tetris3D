"""Strict compiled exact backend for bounded Shape-SLat surface queries.

The semantic winner remains the legacy float64 tuple
``(distance2, source_ordinal, original_face_index)``.  Numba only moves the
row/face loop out of Python; ``fastmath`` and parallel reductions are disabled.
Large row×face products fall back to the existing spatial-bucket builder.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..modules.slat_surface_field.contract import (
    SurfaceFieldContractError,
    canonical_unoriented_normal,
    coords_to_cell_centers,
)
from .slat_surface_field_bounded_geometry import (
    CACHE_CUTOFF_CELLS,
    BoundedQueryStats,
    BoundedSurfaceFieldGeometryError,
    BoundedSurfaceFieldResult,
    _prepare_faces,
    build_bounded_surface_field,
)
from .slat_surface_field_geometry import (
    SurfaceSourceMesh,
    _validate_affine,
    _validate_id,
    mesh_source_payload_sha256,
)


NUMBA_EXACT_BACKEND = "numba_bruteforce_exact_v1"
PYTHON_EXACT_BACKEND = "python_bucket_exact_v1"
MAX_COMPILED_AABB_TESTS = 100_000_000


class NumbaBoundedSurfaceFieldError(RuntimeError):
    """Raised when the strict compiled query cannot preserve the contract."""


try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised by explicit runtime failure.
    njit = None


if njit is not None:

    @njit(cache=True, fastmath=False, parallel=False)
    def _positive_down(value: np.float64) -> np.float64:
        result = np.nextafter(value, -np.inf)
        if result < 0.0:
            return np.float64(0.0)
        if result == 0.0:
            return np.float64(0.0)
        return result


    @njit(cache=True, fastmath=False, parallel=False)
    def _closest_point_triangle_compiled(
        query: np.ndarray, triangle: np.ndarray
    ) -> tuple[np.ndarray, np.float64, int]:
        a = triangle[0]
        b = triangle[1]
        c = triangle[2]
        ab = b - a
        ac = c - a
        ap = query - a
        d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]
        d2_ac = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2]
        status = 0
        if d1 <= 0.0 and d2_ac <= 0.0:
            closest = a.copy()
        else:
            bp = query - b
            d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2]
            d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2]
            if d3 >= 0.0 and d4 <= d3:
                closest = b.copy()
            else:
                vc = d1 * d4 - d3 * d2_ac
                if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                    denominator = d1 - d3
                    if denominator <= 0.0 or not np.isfinite(denominator):
                        return np.zeros(3, dtype=np.float64), np.float64(0.0), 1
                    closest = a + (d1 / denominator) * ab
                else:
                    cp = query - c
                    d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2]
                    d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2]
                    if d6 >= 0.0 and d5 <= d6:
                        closest = c.copy()
                    else:
                        vb = d5 * d2_ac - d1 * d6
                        if vb <= 0.0 and d2_ac >= 0.0 and d6 <= 0.0:
                            denominator = d2_ac - d6
                            if denominator <= 0.0 or not np.isfinite(denominator):
                                return (
                                    np.zeros(3, dtype=np.float64),
                                    np.float64(0.0),
                                    2,
                                )
                            closest = a + (d2_ac / denominator) * ac
                        else:
                            va = d3 * d6 - d5 * d4
                            if (
                                va <= 0.0
                                and (d4 - d3) >= 0.0
                                and (d5 - d6) >= 0.0
                            ):
                                denominator = (d4 - d3) + (d5 - d6)
                                if denominator <= 0.0 or not np.isfinite(denominator):
                                    return (
                                        np.zeros(3, dtype=np.float64),
                                        np.float64(0.0),
                                        3,
                                    )
                                closest = b + ((d4 - d3) / denominator) * (c - b)
                            else:
                                denominator = va + vb + vc
                                if denominator <= 0.0 or not np.isfinite(denominator):
                                    return (
                                        np.zeros(3, dtype=np.float64),
                                        np.float64(0.0),
                                        4,
                                    )
                                v = vb / denominator
                                w = vc / denominator
                                closest = a + ab * v + ac * w
        dx = closest[0] - query[0]
        dy = closest[1] - query[1]
        dz = closest[2] - query[2]
        distance2 = dx * dx + dy * dy + dz * dz
        if not np.isfinite(distance2) or distance2 < 0.0:
            status = 5
        if distance2 == 0.0:
            distance2 = np.float64(0.0)
        return closest, distance2, status


    @njit(cache=True, fastmath=False, parallel=False)
    def _query_compiled(
        queries: np.ndarray,
        triangles: np.ndarray,
        lower_cells: np.ndarray,
        upper_cells: np.ndarray,
        source_indices: np.ndarray,
        face_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        row_count = len(queries)
        face_count = len(triangles)
        distances = np.full(row_count, np.inf, dtype=np.float64)
        winner_ids = np.full(row_count, -1, dtype=np.int64)
        nearest_points = np.zeros((row_count, 3), dtype=np.float64)
        scalar_test_count = 0
        error_code = 0
        for row in range(row_count):
            query = queries[row]
            qx = query[0] * 64.0
            qy = query[1] * 64.0
            qz = query[2] * 64.0
            for face_id in range(face_count):
                total = np.float64(0.0)
                for axis in range(3):
                    if axis == 0:
                        query_cell = qx
                    elif axis == 1:
                        query_cell = qy
                    else:
                        query_cell = qz
                    lower_gap = lower_cells[face_id, axis] - query_cell
                    upper_gap = query_cell - upper_cells[face_id, axis]
                    gap = lower_gap if lower_gap >= upper_gap else upper_gap
                    if gap < 0.0:
                        gap = np.float64(0.0)
                    gap = _positive_down(gap)
                    gap = _positive_down(gap * gap)
                    total = _positive_down(total + gap)
                if total > 100.0:
                    continue
                point, distance2, status = _closest_point_triangle_compiled(
                    query, triangles[face_id]
                )
                scalar_test_count += 1
                if status != 0:
                    error_code = status
                    return (
                        distances,
                        winner_ids,
                        nearest_points,
                        scalar_test_count,
                        error_code,
                    )
                winner_id = winner_ids[row]
                if (
                    distance2 < distances[row]
                    or (
                        distance2 == distances[row]
                        and (
                            winner_id < 0
                            or source_indices[face_id] < source_indices[winner_id]
                            or (
                                source_indices[face_id] == source_indices[winner_id]
                                and face_indices[face_id] < face_indices[winner_id]
                            )
                        )
                    )
                ):
                    distances[row] = distance2
                    winner_ids[row] = face_id
                    nearest_points[row] = point
        return (
            distances,
            winner_ids,
            nearest_points,
            scalar_test_count,
            error_code,
        )


def warm_numba_surface_kernel() -> None:
    """Compile the strict kernel in the parent before worker processes fork."""
    if njit is None:
        raise NumbaBoundedSurfaceFieldError("numba is not installed")
    queries = np.zeros((1, 3), dtype=np.float64)
    triangles = np.asarray(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=np.float64,
    )
    lower = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
    upper = np.asarray([[64.0, 64.0, 0.0]], dtype=np.float64)
    _query_compiled(
        queries,
        triangles,
        lower,
        upper,
        np.asarray([0], dtype=np.int32),
        np.asarray([0], dtype=np.int64),
    )


def _winner_normals(
    triangles: np.ndarray, winner_ids: np.ndarray, orientation: str
) -> np.ndarray:
    values = []
    normal_cache: list[np.ndarray | None] = [None] * len(triangles)
    for winner_id in winner_ids:
        face_id = int(winner_id)
        normal = normal_cache[face_id]
        if normal is None:
            triangle = triangles[face_id]
            raw = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = float(np.linalg.norm(raw))
            if not math.isfinite(length) or length <= 0.0:
                raise NumbaBoundedSurfaceFieldError(
                    "winning triangle normal is invalid"
                )
            if orientation == "raw_winding":
                normal = np.ascontiguousarray(raw / length, dtype=np.float64)
                normal[normal == 0.0] = np.float64(0.0)
            else:
                normal = canonical_unoriented_normal(raw)
            normal_cache[face_id] = normal
        values.append(normal)
    result = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    return np.ascontiguousarray(result)


def build_bounded_surface_field_numba(
    *,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    coords: np.ndarray,
    runtime_grid_resolution: int,
    normal_orientation: str = "raw_winding",
    allow_empty_context: bool = False,
    cache_cutoff_cells: float = CACHE_CUTOFF_CELLS,
    max_compiled_aabb_tests: int = MAX_COMPILED_AABB_TESTS,
) -> BoundedSurfaceFieldResult:
    """Build the exact bounded cache with a strict compiled row/face loop."""
    if njit is None:
        raise NumbaBoundedSurfaceFieldError("numba is not installed")
    if float(cache_cutoff_cells) != CACHE_CUTOFF_CELLS:
        raise NumbaBoundedSurfaceFieldError("cache cutoff must equal 10 cells")
    runtime = int(runtime_grid_resolution)
    if runtime != 64:
        raise NumbaBoundedSurfaceFieldError("runtime grid resolution must equal 64")
    coords_array = np.ascontiguousarray(coords)
    try:
        centers = coords_to_cell_centers(coords_array, runtime)
    except SurfaceFieldContractError as exc:
        raise NumbaBoundedSurfaceFieldError(str(exc)) from exc
    if np.unique(coords_array, axis=0).shape[0] != coords_array.shape[0]:
        raise NumbaBoundedSurfaceFieldError("query coords contain duplicates")
    source_list = tuple(sources)
    if not source_list:
        _validate_id(target_id, label="target_id")
        _validate_affine(target_local_to_world, label="target_local_to_world")
        if not allow_empty_context:
            raise NumbaBoundedSurfaceFieldError(
                "empty source context requires allow_empty_context=true"
            )
        return build_bounded_surface_field(
            target_id=target_id,
            target_local_to_world=target_local_to_world,
            sources=source_list,
            coords=coords_array,
            runtime_grid_resolution=runtime,
            normal_orientation=normal_orientation,
            allow_empty_context=True,
            cache_cutoff_cells=cache_cutoff_cells,
        )
    prepared = _prepare_faces(
        target_id=target_id,
        target_local_to_world=target_local_to_world,
        sources=source_list,
        normal_orientation=normal_orientation,
    )
    projected_tests = int(len(centers)) * int(len(prepared.triangles))
    if projected_tests > int(max_compiled_aabb_tests):
        return build_bounded_surface_field(
            target_id=target_id,
            target_local_to_world=target_local_to_world,
            sources=source_list,
            coords=coords_array,
            runtime_grid_resolution=runtime,
            normal_orientation=normal_orientation,
            allow_empty_context=allow_empty_context,
            cache_cutoff_cells=cache_cutoff_cells,
        )
    triangles_cells = np.ascontiguousarray(
        prepared.triangles * np.float64(runtime)
    )
    lower_cells = np.ascontiguousarray(triangles_cells.min(axis=1))
    upper_cells = np.ascontiguousarray(triangles_cells.max(axis=1))
    distances, winner_ids, nearest_points, scalar_tests, error_code = _query_compiled(
        np.ascontiguousarray(centers, dtype=np.float64),
        prepared.triangles,
        lower_cells,
        upper_cells,
        prepared.source_indices,
        prepared.face_indices,
    )
    if error_code != 0:
        raise NumbaBoundedSurfaceFieldError(
            f"compiled closest-point kernel failed closed: code={error_code}"
        )
    hit_mask = (winner_ids >= 0) & (
        distances * np.float64(runtime * runtime)
        <= np.float64(CACHE_CUTOFF_CELLS**2)
    )
    row_index = np.ascontiguousarray(np.flatnonzero(hit_mask), dtype=np.int64)
    selected_winners = np.ascontiguousarray(winner_ids[hit_mask], dtype=np.int64)
    winner_distance2 = np.ascontiguousarray(distances[hit_mask], dtype=np.float64)
    winner_offsets = np.ascontiguousarray(
        nearest_points[hit_mask] - centers[hit_mask], dtype=np.float64
    )
    winner_normals = _winner_normals(
        prepared.triangles, selected_winners, normal_orientation
    )
    for value in (winner_distance2, winner_offsets, winner_normals):
        value[value == 0.0] = np.float64(0.0)
    source_indices = np.ascontiguousarray(
        prepared.source_indices[selected_winners], dtype=np.int32
    )
    face_indices = np.ascontiguousarray(
        prepared.face_indices[selected_winners], dtype=np.int64
    )
    stats = BoundedQueryStats(
        face_count=int(len(prepared.triangles)),
        grid_face_count=int(len(prepared.triangles)),
        oversized_face_count=0,
        bucket_reference_count=0,
        broad_candidate_count=projected_tests,
        aabb_candidate_count=int(scalar_tests),
        scalar_test_count=int(scalar_tests),
        hit_count=int(len(row_index)),
        bucket_span_p50=0.0,
        bucket_span_p95=0.0,
        bucket_span_p99=0.0,
        bucket_span_max=0,
    )
    return BoundedSurfaceFieldResult(
        row_count=int(len(coords_array)),
        row_index=row_index,
        winner_distance2=winner_distance2,
        winner_offsets=winner_offsets,
        winner_normals=winner_normals,
        source_indices=source_indices,
        face_indices=face_indices,
        runtime_grid_resolution=runtime,
        cache_cutoff_cells=CACHE_CUTOFF_CELLS,
        source_ids=prepared.source_ids,
        source_triangle_inventory=prepared.source_triangle_inventory,
        source_payload_sha256=prepared.source_payload_sha256,
        allow_empty_context=False,
        stats=stats,
    )


__all__ = [
    "MAX_COMPILED_AABB_TESTS",
    "NUMBA_EXACT_BACKEND",
    "PYTHON_EXACT_BACKEND",
    "NumbaBoundedSurfaceFieldError",
    "build_bounded_surface_field_numba",
    "warm_numba_surface_kernel",
]
