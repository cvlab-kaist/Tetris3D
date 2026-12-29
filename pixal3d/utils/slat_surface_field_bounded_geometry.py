"""Exact bounded nearest-surface queries for scene-level Shape-SLat caches.

This module is a new, opt-in preprocessing path.  It deliberately leaves the
released/global v2 builder untouched and reuses its authoritative transform,
closest-point, winner-key, and normal conventions for final values.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from typing import Sequence

import numpy as np

from ..modules.slat_surface_field.contract import (
    SurfaceFieldContractError,
    canonical_dropped_face_payload,
    canonical_unoriented_normal,
    coords_to_cell_centers,
)
from .slat_surface_field_geometry import (
    SurfaceSourceMesh,
    _closest_point_triangle,
    _transform_points,
    _validate_affine,
    _validate_id,
    mesh_source_payload_sha256,
    numeric_winner_key,
)


CACHE_CUTOFF_CELLS = 10.0
BUCKET_WIDTH_CELLS = 4.0
MAX_FACE_BUCKET_SPAN = 4096
MAX_BUCKET_QUOTIENT = 2**52


class BoundedSurfaceFieldGeometryError(RuntimeError):
    """Raised when the exact bounded-query contract cannot be satisfied."""


@dataclass(frozen=True)
class BoundedQueryStats:
    """Operational counters; never part of winner semantics."""

    face_count: int
    grid_face_count: int
    oversized_face_count: int
    bucket_reference_count: int
    broad_candidate_count: int
    aabb_candidate_count: int
    scalar_test_count: int
    hit_count: int
    bucket_span_p50: float
    bucket_span_p95: float
    bucket_span_p99: float
    bucket_span_max: int


@dataclass(frozen=True)
class BoundedSurfaceFieldResult:
    """Compact authoritative hits inside the fixed 10-cell cache cutoff."""

    row_count: int
    row_index: np.ndarray
    winner_distance2: np.ndarray
    winner_offsets: np.ndarray
    winner_normals: np.ndarray
    source_indices: np.ndarray
    face_indices: np.ndarray
    runtime_grid_resolution: int
    cache_cutoff_cells: float
    source_ids: tuple[str, ...]
    source_triangle_inventory: tuple[dict[str, object], ...]
    source_payload_sha256: str
    allow_empty_context: bool
    stats: BoundedQueryStats


@dataclass(frozen=True)
class _PreparedFaces:
    source_ids: tuple[str, ...]
    triangles: np.ndarray
    source_indices: np.ndarray
    face_indices: np.ndarray
    source_triangle_inventory: tuple[dict[str, object], ...]
    source_payload_sha256: str


def _positive_down_inplace(value: np.ndarray) -> np.ndarray:
    """Allocation-free counterpart for a writable float64 work array."""
    np.nextafter(value, np.float64(-np.inf), out=value)
    np.maximum(value, np.float64(0.0), out=value)
    value[value == 0.0] = np.float64(0.0)
    return value


def directed_aabb_distance2_cells(
    query_cells: np.ndarray,
    lower_cells: np.ndarray,
    upper_cells: np.ndarray,
) -> np.ndarray:
    """Return a conservative float64 lower bound to closed face AABBs.

    Every arithmetic operation which could round upward is followed by one
    ``nextafter(-inf)``.  Inputs are the authoritative transformed float64
    vertices scaled by the exact power-of-two runtime resolution.
    """
    query = np.asarray(query_cells, dtype=np.float64)
    lower = np.asarray(lower_cells, dtype=np.float64)
    upper = np.asarray(upper_cells, dtype=np.float64)
    if query.shape != (3,) or lower.ndim != 2 or lower.shape[1] != 3:
        raise BoundedSurfaceFieldGeometryError("AABB lower-bound shapes differ")
    if upper.shape != lower.shape or not (
        np.isfinite(query).all()
        and np.isfinite(lower).all()
        and np.isfinite(upper).all()
        and np.all(lower <= upper)
    ):
        raise BoundedSurfaceFieldGeometryError("AABB lower-bound inputs are invalid")

    return _directed_aabb_distance2_cells_unchecked(query, lower, upper)


def _directed_aabb_distance2_cells_unchecked(
    query: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Execute directed AABB arithmetic on already validated float64 arrays."""

    lower_gap = np.subtract(lower, query)
    upper_gap = np.subtract(query, upper)
    gap = np.maximum(np.maximum(lower_gap, upper_gap), np.float64(0.0))
    _positive_down_inplace(gap)
    np.multiply(gap, gap, out=gap)
    _positive_down_inplace(gap)
    total = np.zeros(lower.shape[0], dtype=np.float64)
    for axis in range(3):
        np.add(total, gap[:, axis], out=total)
        _positive_down_inplace(total)
    if not np.isfinite(total).all():
        raise BoundedSurfaceFieldGeometryError(
            "directed lower-bound arithmetic became non-finite"
        )
    return total


def exact_aabb_distance2_fraction(
    query_cells: np.ndarray,
    lower_cells: np.ndarray,
    upper_cells: np.ndarray,
) -> tuple[Fraction, ...]:
    """Slow exact-real reference used only by property tests."""
    query = np.asarray(query_cells, dtype=np.float64)
    lower = np.asarray(lower_cells, dtype=np.float64)
    upper = np.asarray(upper_cells, dtype=np.float64)
    if query.shape != (3,) or lower.shape != upper.shape or lower.shape[1:] != (3,):
        raise BoundedSurfaceFieldGeometryError("exact AABB reference shapes differ")
    result: list[Fraction] = []
    for lo, hi in zip(lower, upper):
        total = Fraction(0)
        for axis in range(3):
            q = Fraction.from_float(float(query[axis]))
            low = Fraction.from_float(float(lo[axis]))
            high = Fraction.from_float(float(hi[axis]))
            gap = low - q if q < low else q - high if q > high else Fraction(0)
            total += gap * gap
        result.append(total)
    return tuple(result)


def _prepare_faces(
    *,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    normal_orientation: str,
) -> _PreparedFaces:
    """Prepare the same valid transformed faces and inventory as the v2 builder."""
    canonical_target = _validate_id(target_id, label="target_id")
    _, world_to_target = _validate_affine(
        target_local_to_world,
        label="target_local_to_world",
    )
    canonical_sources = sorted(
        list(sources),
        key=lambda source: _validate_id(
            source.source_id, label="source_id"
        ).encode("utf-8"),
    )
    source_ids = tuple(source.source_id for source in canonical_sources)
    if len(set(source_ids)) != len(source_ids):
        raise BoundedSurfaceFieldGeometryError("source IDs must be unique")
    if canonical_target in source_ids:
        raise BoundedSurfaceFieldGeometryError("target cannot be a source")
    if normal_orientation not in {"raw_winding", "canonical_unoriented"}:
        raise BoundedSurfaceFieldGeometryError("normal orientation is unsupported")

    triangle_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    inventories: list[dict[str, object]] = []
    for source_ordinal, source in enumerate(canonical_sources):
        source_matrix, _ = _validate_affine(
            source.local_to_world,
            label=f"source[{source.source_id}].local_to_world",
        )
        vertices = np.asarray(source.vertices, dtype=np.float64)
        faces = np.asarray(source.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise BoundedSurfaceFieldGeometryError(
                f"source {source.source_id} vertices must be [V,3]"
            )
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
            raise BoundedSurfaceFieldGeometryError(
                f"source {source.source_id} faces must be integer [F,3]"
            )
        faces = np.ascontiguousarray(faces, dtype=np.int64)
        if faces.size and (faces.min() < 0 or faces.max() >= vertices.shape[0]):
            raise BoundedSurfaceFieldGeometryError(
                f"source {source.source_id} has out-of-range faces"
            )

        finite_vertices = np.isfinite(vertices).all(axis=1)
        target_vertices = np.full(vertices.shape, np.nan, dtype=np.float64)
        if finite_vertices.any():
            target_vertices[finite_vertices] = _transform_points(
                _transform_points(vertices[finite_vertices], source_matrix),
                world_to_target,
            )
        transformed = np.ascontiguousarray(target_vertices[faces], dtype=np.float64)
        finite_faces = np.isfinite(transformed).all(axis=(1, 2))
        edges_ab = transformed[:, 1] - transformed[:, 0]
        edges_ac = transformed[:, 2] - transformed[:, 0]
        raw_normals = np.cross(edges_ab, edges_ac)
        normal_max = np.max(np.abs(raw_normals), axis=1)
        safe_min = np.float64(math.sqrt(float(np.finfo(np.float64).tiny)))
        safe_max = np.nextafter(
            np.float64(math.sqrt(float(np.finfo(np.float64).max) / 3.0)),
            np.float64(0.0),
        )
        safely_valid = (
            finite_faces
            & np.isfinite(raw_normals).all(axis=1)
            & (normal_max >= safe_min)
            & (normal_max <= safe_max)
        )
        valid_mask = safely_valid.copy()
        dropped: list[tuple[int, str]] = []
        for face_index in np.flatnonzero(finite_faces & ~safely_valid):
            triangle = transformed[int(face_index)]
            raw_normal = np.cross(
                triangle[1] - triangle[0], triangle[2] - triangle[0]
            )
            length = float(np.linalg.norm(raw_normal))
            valid_mask[int(face_index)] = math.isfinite(length) and length > 0.0
        valid_indices = np.flatnonzero(valid_mask).astype(np.int64, copy=False)
        for face_index in np.flatnonzero(~finite_faces):
            dropped.append((int(face_index), "nonfinite_vertex_or_transform"))
        for face_index in np.flatnonzero(finite_faces & ~valid_mask):
            dropped.append((int(face_index), "degenerate_or_nonfinite_normal"))
        dropped.sort(key=lambda item: item[0])
        if not valid_indices.size:
            raise BoundedSurfaceFieldGeometryError(
                f"source {source.source_id} has no valid triangle"
            )
        selected = np.asarray(valid_indices, dtype=np.int64)
        triangle_parts.append(np.ascontiguousarray(transformed[selected]))
        source_parts.append(
            np.full(selected.shape, source_ordinal, dtype=np.int32)
        )
        face_parts.append(selected)
        dropped_faces, dropped_payload = canonical_dropped_face_payload(
            [
                {"face_index": int(index), "reason": reason}
                for index, reason in dropped
            ],
            total_face_count=len(faces),
        )
        inventories.append(
            {
                "source_id": source.source_id,
                "total_face_count": int(len(faces)),
                "valid_face_count": int(valid_indices.size),
                "dropped_face_count": int(len(dropped)),
                "dropped_faces": dropped_faces,
                "dropped_face_reason_sha256": hashlib.sha256(
                    dropped_payload
                ).hexdigest(),
            }
        )

    return _PreparedFaces(
        source_ids=source_ids,
        triangles=np.ascontiguousarray(np.concatenate(triangle_parts)),
        source_indices=np.ascontiguousarray(np.concatenate(source_parts)),
        face_indices=np.ascontiguousarray(np.concatenate(face_parts)),
        source_triangle_inventory=tuple(inventories),
        source_payload_sha256=mesh_source_payload_sha256(
            canonical_target,
            np.asarray(target_local_to_world, dtype=np.float64),
            canonical_sources,
        ),
    )


def _bucket_range(lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low = np.floor(
        np.nextafter(lower, np.float64(-np.inf)) / BUCKET_WIDTH_CELLS
    )
    high = np.floor(
        np.nextafter(upper, np.float64(np.inf)) / BUCKET_WIDTH_CELLS
    )
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise BoundedSurfaceFieldGeometryError("bucket range became non-finite")
    if np.any(np.abs(low) >= MAX_BUCKET_QUOTIENT) or np.any(
        np.abs(high) >= MAX_BUCKET_QUOTIENT
    ):
        raise BoundedSurfaceFieldGeometryError("bucket index exceeds int64-safe ABI")
    return low.astype(np.int64), high.astype(np.int64)


def _winner_normal(triangle: np.ndarray, orientation: str) -> np.ndarray:
    raw = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    length = float(np.linalg.norm(raw))
    if not math.isfinite(length) or length <= 0.0:
        raise BoundedSurfaceFieldGeometryError("winning triangle normal is invalid")
    if orientation == "raw_winding":
        normal = np.ascontiguousarray(raw / length, dtype=np.float64)
        normal[normal == 0.0] = np.float64(0.0)
        return normal
    return canonical_unoriented_normal(raw)


def build_bounded_surface_field(
    *,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    coords: np.ndarray,
    runtime_grid_resolution: int,
    normal_orientation: str = "raw_winding",
    allow_empty_context: bool = False,
    cache_cutoff_cells: float = CACHE_CUTOFF_CELLS,
) -> BoundedSurfaceFieldResult:
    """Build exact compact hits at or inside the fixed 10-cell cutoff."""
    if float(cache_cutoff_cells) != CACHE_CUTOFF_CELLS:
        raise BoundedSurfaceFieldGeometryError("v3 cache cutoff must equal 10 cells")
    runtime = int(runtime_grid_resolution)
    if runtime != 64:
        raise BoundedSurfaceFieldGeometryError("v3 cache runtime R must equal 64")
    coords_array = np.ascontiguousarray(coords)
    try:
        centers = coords_to_cell_centers(coords_array, runtime)
    except SurfaceFieldContractError as exc:
        raise BoundedSurfaceFieldGeometryError(str(exc)) from exc
    if np.unique(coords_array, axis=0).shape[0] != coords_array.shape[0]:
        raise BoundedSurfaceFieldGeometryError("query coords contain duplicates")
    row_count = int(coords_array.shape[0])
    source_list = tuple(sources)
    if not source_list:
        _validate_id(target_id, label="target_id")
        _validate_affine(target_local_to_world, label="target_local_to_world")
        if not allow_empty_context:
            raise BoundedSurfaceFieldGeometryError(
                "empty source context requires allow_empty_context=true"
            )
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_vec = np.empty((0, 3), dtype=np.float64)
        stats = BoundedQueryStats(0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0)
        return BoundedSurfaceFieldResult(
            row_count=row_count,
            row_index=empty_i64,
            winner_distance2=empty_f64,
            winner_offsets=empty_vec,
            winner_normals=empty_vec.copy(),
            source_indices=np.empty(0, dtype=np.int32),
            face_indices=empty_i64.copy(),
            runtime_grid_resolution=runtime,
            cache_cutoff_cells=CACHE_CUTOFF_CELLS,
            source_ids=(),
            source_triangle_inventory=(),
            source_payload_sha256=mesh_source_payload_sha256(
                target_id,
                np.asarray(target_local_to_world, dtype=np.float64),
                (),
            ),
            allow_empty_context=True,
            stats=stats,
        )

    prepared = _prepare_faces(
        target_id=target_id,
        target_local_to_world=target_local_to_world,
        sources=source_list,
        normal_orientation=normal_orientation,
    )
    scale = np.float64(runtime)
    triangles_cells = np.ascontiguousarray(prepared.triangles * scale)
    triangle_ab = np.ascontiguousarray(
        prepared.triangles[:, 1] - prepared.triangles[:, 0]
    )
    triangle_ac = np.ascontiguousarray(
        prepared.triangles[:, 2] - prepared.triangles[:, 0]
    )
    triangle_bc = np.ascontiguousarray(
        prepared.triangles[:, 2] - prepared.triangles[:, 1]
    )
    lower_cells = np.ascontiguousarray(triangles_cells.min(axis=1))
    upper_cells = np.ascontiguousarray(triangles_cells.max(axis=1))
    face_bucket_low, face_bucket_high = _bucket_range(lower_cells, upper_cells)
    bucket_sizes = face_bucket_high - face_bucket_low + 1
    spans = tuple(
        int(size[0]) * int(size[1]) * int(size[2]) for size in bucket_sizes
    )

    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    oversized: list[int] = []
    bucket_reference_count = 0
    for face_id, (low, high, span) in enumerate(
        zip(face_bucket_low, face_bucket_high, spans)
    ):
        if int(span) > MAX_FACE_BUCKET_SPAN:
            oversized.append(face_id)
            continue
        for x in range(int(low[0]), int(high[0]) + 1):
            for y in range(int(low[1]), int(high[1]) + 1):
                for z in range(int(low[2]), int(high[2]) + 1):
                    buckets[(x, y, z)].append(face_id)
                    bucket_reference_count += 1
    bucket_arrays = {
        key: np.asarray(value, dtype=np.int64) for key, value in buckets.items()
    }
    oversized_array = np.asarray(oversized, dtype=np.int64)

    query_cells = np.ascontiguousarray(centers * scale)
    query_low, query_high = _bucket_range(
        query_cells - CACHE_CUTOFF_CELLS,
        query_cells + CACHE_CUTOFF_CELLS,
    )
    hit_rows: list[int] = []
    hit_distance2: list[np.float64] = []
    hit_offsets: list[np.ndarray] = []
    hit_normals: list[np.ndarray] = []
    hit_sources: list[int] = []
    hit_faces: list[int] = []
    broad_candidate_count = 0
    aabb_candidate_count = 0
    scalar_test_count = 0
    cutoff2_cells = np.float64(CACHE_CUTOFF_CELLS**2)
    runtime2 = np.float64(runtime * runtime)
    query_candidate_cache: dict[tuple[int, int, int, int, int, int], np.ndarray] = {}
    empty_candidates = np.empty(0, dtype=np.int64)
    winner_normal_cache: list[np.ndarray | None] = [None] * len(
        prepared.triangles
    )

    for row, (query, query_cell, low, high) in enumerate(
        zip(centers, query_cells, query_low, query_high)
    ):
        query_key = (
            int(low[0]),
            int(low[1]),
            int(low[2]),
            int(high[0]),
            int(high[1]),
            int(high[2]),
        )
        candidates = query_candidate_cache.get(query_key)
        if candidates is None:
            parts: list[np.ndarray] = []
            for x in range(query_key[0], query_key[3] + 1):
                for y in range(query_key[1], query_key[4] + 1):
                    for z in range(query_key[2], query_key[5] + 1):
                        values = bucket_arrays.get((x, y, z))
                        if values is not None:
                            parts.append(values)
            if oversized_array.size:
                parts.append(oversized_array)
            candidates = (
                np.unique(np.concatenate(parts)) if parts else empty_candidates
            )
            query_candidate_cache[query_key] = candidates
        if not candidates.size:
            continue
        broad_candidate_count += int(candidates.size)
        lower_bound = _directed_aabb_distance2_cells_unchecked(
            query_cell,
            lower_cells[candidates],
            upper_cells[candidates],
        )
        keep = lower_bound <= cutoff2_cells
        candidates = candidates[keep]
        lower_bound = lower_bound[keep]
        aabb_candidate_count += int(candidates.size)
        if not candidates.size:
            continue
        order = np.lexsort(
            (
                prepared.face_indices[candidates],
                prepared.source_indices[candidates],
                lower_bound,
            )
        )
        winner_id: int | None = None
        winner_point: np.ndarray | None = None
        winner_key: tuple[np.float64, int, int] | None = None
        for ordered_index in order:
            candidate_id = int(candidates[int(ordered_index)])
            bound = np.float64(lower_bound[int(ordered_index)])
            if winner_key is not None and bound > winner_key[0] * runtime2:
                break
            triangle = prepared.triangles[candidate_id]
            nearest, distance2 = _closest_point_triangle(
                query,
                triangle,
                triangle_ab[candidate_id],
                triangle_ac[candidate_id],
                triangle_bc[candidate_id],
            )
            scalar_test_count += 1
            key = numeric_winner_key(
                distance2,
                int(prepared.source_indices[candidate_id]),
                int(prepared.face_indices[candidate_id]),
            )
            if winner_key is None or key < winner_key:
                winner_id = candidate_id
                winner_point = nearest
                winner_key = key
        if winner_id is None or winner_point is None or winner_key is None:
            continue
        if winner_key[0] * runtime2 > cutoff2_cells:
            continue
        offset = np.ascontiguousarray(winner_point - query, dtype=np.float64)
        offset[offset == 0.0] = np.float64(0.0)
        hit_rows.append(row)
        hit_distance2.append(np.float64(winner_key[0]))
        hit_offsets.append(offset)
        winner_normal = winner_normal_cache[winner_id]
        if winner_normal is None:
            winner_normal = _winner_normal(
                prepared.triangles[winner_id], normal_orientation
            )
            winner_normal_cache[winner_id] = winner_normal
        hit_normals.append(winner_normal)
        hit_sources.append(int(prepared.source_indices[winner_id]))
        hit_faces.append(int(prepared.face_indices[winner_id]))

    row_index = np.ascontiguousarray(hit_rows, dtype=np.int64)
    winner_distance2 = np.ascontiguousarray(hit_distance2, dtype=np.float64)
    winner_offsets = np.ascontiguousarray(
        np.asarray(hit_offsets, dtype=np.float64).reshape(-1, 3)
    )
    winner_normals = np.ascontiguousarray(
        np.asarray(hit_normals, dtype=np.float64).reshape(-1, 3)
    )
    for value in (winner_distance2, winner_offsets, winner_normals):
        value[value == 0.0] = np.float64(0.0)
    source_indices = np.ascontiguousarray(hit_sources, dtype=np.int32)
    face_indices = np.ascontiguousarray(hit_faces, dtype=np.int64)
    if row_index.size and (
        np.any(row_index[1:] <= row_index[:-1])
        or int(row_index[0]) < 0
        or int(row_index[-1]) >= row_count
    ):
        raise BoundedSurfaceFieldGeometryError("compact hit rows are invalid")

    percentiles = (
        np.percentile(np.asarray(spans, dtype=np.float64), [50, 95, 99])
        if spans
        else np.zeros(3)
    )
    stats = BoundedQueryStats(
        face_count=int(len(prepared.triangles)),
        grid_face_count=int(len(prepared.triangles) - len(oversized)),
        oversized_face_count=int(len(oversized)),
        bucket_reference_count=int(bucket_reference_count),
        broad_candidate_count=int(broad_candidate_count),
        aabb_candidate_count=int(aabb_candidate_count),
        scalar_test_count=int(scalar_test_count),
        hit_count=int(row_index.size),
        bucket_span_p50=float(percentiles[0]),
        bucket_span_p95=float(percentiles[1]),
        bucket_span_p99=float(percentiles[2]),
        bucket_span_max=max(spans) if spans else 0,
    )
    return BoundedSurfaceFieldResult(
        row_count=row_count,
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
    "BUCKET_WIDTH_CELLS",
    "CACHE_CUTOFF_CELLS",
    "MAX_FACE_BUCKET_SPAN",
    "BoundedQueryStats",
    "BoundedSurfaceFieldGeometryError",
    "BoundedSurfaceFieldResult",
    "build_bounded_surface_field",
    "directed_aabb_distance2_cells",
    "exact_aabb_distance2_fraction",
]
