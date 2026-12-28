"""Deterministic top-open 2.5D cavity routing for C3 assets.

The procedural grid utilities in :mod:`comob_v2.geometry.cavity` supply the
exact authority and matching primitives used here.  This module supplies a
bounded production specialization for bottom-filled top-open height fields:
stable-pose routing, conservative height-field certification, priority flood,
and 96/192 opening/floor/wall/rim authorities.
"""

from __future__ import annotations

from collections import Counter
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import heapq
import math
import struct
from types import MappingProxyType
from typing import Iterable

import numpy as np
from scipy import ndimage

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.cavity_v2 import (
    FRAMING_SHA256,
    PRIMARY_SHA256,
    cavity_id_v2,
    verify_cavity_v2_bundle,
)
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.descriptors.core import (
    AssetDescriptors,
    StablePoseDescriptor,
    _rotate_vector_nonfused,
)
from comob_v2.geometry.cavity import (
    FloorAuthority,
    marching_squares_loops,
    match_cavity_resolutions,
)
from comob_v2.geometry.exact import Point2, Point3, Triangle, distance_squared3
from comob_v2.geometry.heightfield_v2 import (
    FloodResult,
    interval_priority_flood,
    pack_occupied_bitmap,
)
from comob_v2.geometry.triangles import closest_point_on_triangle
from comob_v2.interactions.containment import triangle_segment_distance_squared


SCOUT_SIZE = 32
COARSE_SIZE = 96
FINE_SIZE = 192
ROUTED_POSE_CAP = 4
BOUNDARY_DISTANCE_SQUARED = Fraction(1, 10**16)
BOUNDARY_DISTANCE = Fraction(1, 10**8)
BOUNDARY_CANDIDATE_CAP = 16_777_216
ORACLE_ANGLE_CAP = 536_870_912


class CavityWorkCapError(ContractError):
    """A named frozen work cap reached its rejecting count."""

    def __init__(self, kind: str, count: int, cap: int) -> None:
        self.kind = kind
        self.count = count
        self.cap = cap
        super().__init__(f"{kind}:count={count}:cap={cap}")


@dataclass(frozen=True, slots=True)
class OracleAuditRow:
    y: int
    x: int
    region_code: int
    present: bool
    z_index: int
    winding_binary64_be_bits: bytes
    winding_class_code: int
    distance_class_code: int
    digest: bytes


@dataclass(frozen=True, slots=True)
class OracleAuditCertificate:
    size: int
    selected_columns: tuple[tuple[int, int], ...]
    rows: tuple[OracleAuditRow, ...]
    selection_set_digest: bytes

    def __post_init__(self) -> None:
        if len(self.rows) != 3 * len(self.selected_columns):
            raise ContractError("oracle audit must retain three rows per selected column")
        if len(self.selection_set_digest) != 32:
            raise ContractError("oracle audit selection digest must contain 32 bytes")


@dataclass(frozen=True, slots=True)
class HeightFieldCavityAuthority:
    """One convergent top-open component at a single grid resolution."""

    size: int
    component_columns: tuple[tuple[int, int], ...]
    grid_pitch: Fraction
    grid_origin_xy: Point2
    spill_z: Fraction
    spill_mask: frozenset[tuple[int, int]]
    opening_loops: tuple[tuple[Point2, ...], ...]
    floor: FloorAuthority
    wall_face_ids: tuple[int, ...]
    boundary_face_ids: tuple[int, ...]
    rim_face_ids: tuple[int, ...]
    audit: OracleAuditCertificate
    flood_certificate_bytes: bytes
    basin_cell_count: int
    maximum_depth_cells: int
    opening_inradius_cells: float
    bitmap_bytes: bytes

    def __post_init__(self) -> None:
        if self.size not in {COARSE_SIZE, FINE_SIZE}:
            raise ContractError("height-field cavity has an invalid resolution")
        if (
            not self.component_columns
            or tuple(sorted(set(self.component_columns))) != self.component_columns
            or self.spill_mask != frozenset(self.component_columns)
        ):
            raise ContractError("height-field cavity columns are not canonical")
        if self.grid_pitch <= 0 or self.spill_z <= self.floor.floor_z:
            raise ContractError("height-field cavity has invalid height evidence")
        if not self.opening_loops or self.basin_cell_count <= 0:
            raise ContractError("height-field cavity lacks basin/opening evidence")
        if self.maximum_depth_cells < 4 or self.opening_inradius_cells < 3.0:
            raise ContractError("height-field cavity misses the real-resolution minima")
        for label, values in (
            ("floor", self.floor.floor_face_ids),
            ("wall", self.wall_face_ids),
            ("boundary", self.boundary_face_ids),
            ("rim", self.rim_face_ids),
        ):
            if not values or values != tuple(sorted(set(values))):
                raise ContractError(f"height-field cavity {label} faces are not canonical")
        if not isinstance(self.bitmap_bytes, bytes) or not self.bitmap_bytes:
            raise ContractError("height-field cavity bitmap is empty")
        if self.audit.size != self.size or not self.flood_certificate_bytes:
            raise ContractError("height-field cavity lacks its resolution certificates")
        if self.floor.floor_face_ties is None:
            raise ContractError("height-field cavity lacks exact floor tie evidence")


@dataclass(frozen=True, slots=True)
class CavityDescriptor:
    cavity_id: str
    stable_pose_id: str
    coarse_component_rank: int
    coarse: HeightFieldCavityAuthority
    fine: HeightFieldCavityAuthority
    scout_audit: OracleAuditCertificate

    def __post_init__(self) -> None:
        if (
            not self.cavity_id.startswith("c2_")
            or len(self.cavity_id) != 67
            or not self.stable_pose_id.startswith("sp_")
            or len(self.stable_pose_id) != 67
        ):
            raise ContractError("cavity descriptor has an invalid typed ID")
        if self.coarse.size != COARSE_SIZE or self.fine.size != FINE_SIZE:
            raise ContractError("cavity descriptor did not select 96/192 evidence")
        if self.scout_audit.size != SCOUT_SIZE:
            raise ContractError("cavity descriptor lacks its N=32 audit")

    @property
    def converged_96_192(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class CavityBuildResult:
    cavities: tuple[CavityDescriptor, ...]
    scout_pose_count: int
    scout_qualifying_pose_count: int
    routed_pose_count: int
    skipped_qualifying_pose_count: int
    failure_counts: MappingProxyType
    work_counts: MappingProxyType


@dataclass(frozen=True, slots=True)
class _HeightRaster:
    size: int
    center: Point3
    pitch: Fraction
    origin_xy: Point2
    minimum_z: Fraction
    x_centers: np.ndarray
    y_centers: np.ndarray
    heights: np.ndarray
    lower_heights: np.ndarray
    face_ids: np.ndarray


@dataclass(frozen=True, slots=True)
class _BasinCandidate:
    mask: np.ndarray
    spill_z: float
    floor_z: float
    basin_cell_count: int
    maximum_depth_cells: int
    opening_inradius_cells: float
    minimum_column: tuple[int, int]
    bitmap_bytes: bytes


@dataclass(frozen=True, slots=True)
class _VoxelRaster:
    size: int
    center: Point3
    pitch: Fraction
    origin_xy: Point2
    z_centers: tuple[Fraction, ...]
    upper_heights: MappingProxyType
    upper_face_ids: MappingProxyType
    material_intervals: MappingProxyType
    boundary_cells: frozenset[tuple[int, int, int]]
    occupied: np.ndarray
    bitmap_bytes: bytes
    projected_candidate_count: int
    boundary_candidate_count: int


@dataclass(frozen=True, slots=True)
class _VoxelCandidate:
    component_rank: int
    mask: np.ndarray
    spill_index: int
    basin_cell_count: int
    maximum_depth_cells: int
    opening_inradius_cells: float
    minimum_column: tuple[int, int]
    bitmap_bytes: bytes
    flood_certificate_bytes: bytes


@dataclass(frozen=True, slots=True)
class _FaceIndex:
    triangles: tuple[Triangle, ...]
    minimum: np.ndarray
    maximum: np.ndarray


def _oriented_triangles(
    triangles: tuple[Triangle, ...], pose: StablePoseDescriptor
) -> tuple[Triangle, ...]:
    result: list[Triangle] = []
    for triangle in triangles:
        vertices: list[Point3] = []
        for point in triangle.vertices:
            rotated = _rotate_vector_nonfused(
                pose.quaternion_wxyz,
                tuple(float(value) for value in point),  # type: ignore[arg-type]
            )
            if not all(math.isfinite(value) for value in rotated):
                raise ContractError("stable-pose cavity rotation is non-finite")
            vertices.append(tuple(Fraction.from_float(value) for value in rotated))  # type: ignore[arg-type]
        result.append(Triangle(triangle.face_id, tuple(vertices)))  # type: ignore[arg-type]
    return tuple(result)


def _grid_frame(
    triangles: tuple[Triangle, ...], size: int
) -> tuple[Point3, Fraction, Point2, Fraction]:
    points = tuple(point for triangle in triangles for point in triangle.vertices)
    minimum = tuple(min(point[axis] for point in points) for axis in range(3))
    maximum = tuple(max(point[axis] for point in points) for axis in range(3))
    center = tuple((minimum[axis] + maximum[axis]) / 2 for axis in range(3))
    length = max(maximum[axis] - minimum[axis] for axis in range(3))
    if length <= 0:
        raise ContractError("cavity grid needs positive oriented extent")
    pitch = length / (size - 2)
    origin_xy = (
        center[0] + Fraction(1 - size, 2) * pitch,
        center[1] + Fraction(1 - size, 2) * pitch,
    )
    return center, pitch, origin_xy, minimum[2]


def _rasterize_upper_surface(
    triangles: tuple[Triangle, ...], size: int
) -> _HeightRaster:
    center, pitch, origin_xy, minimum_z = _grid_frame(triangles, size)
    x_centers = np.asarray(
        [float(origin_xy[0] + index * pitch) for index in range(size)],
        dtype=np.float64,
    )
    y_centers = np.asarray(
        [float(origin_xy[1] + index * pitch) for index in range(size)],
        dtype=np.float64,
    )
    heights = np.full((size, size), -np.inf, dtype=np.float64)
    upper_minimum = np.full((size, size), np.inf, dtype=np.float64)
    lower_minimum = np.full((size, size), np.inf, dtype=np.float64)
    lower_maximum = np.full((size, size), -np.inf, dtype=np.float64)
    face_ids = np.full((size, size), np.iinfo(np.int64).max, dtype=np.int64)
    epsilon = 64.0 * np.finfo(np.float64).eps

    for triangle in triangles:
        if triangle.normal[2] == 0:
            continue
        values = np.asarray(
            [[float(component) for component in point] for point in triangle.vertices],
            dtype=np.float64,
        )
        x0, y0, _ = values[0]
        x1, y1, _ = values[1]
        x2, y2, _ = values[2]
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if not math.isfinite(float(denominator)) or denominator == 0.0:
            continue
        x_start = max(0, int(np.searchsorted(x_centers, np.min(values[:, 0]), side="left")) - 1)
        x_stop = min(size, int(np.searchsorted(x_centers, np.max(values[:, 0]), side="right")) + 1)
        y_start = max(0, int(np.searchsorted(y_centers, np.min(values[:, 1]), side="left")) - 1)
        y_stop = min(size, int(np.searchsorted(y_centers, np.max(values[:, 1]), side="right")) + 1)
        if x_start >= x_stop or y_start >= y_stop:
            continue
        grid_x, grid_y = np.meshgrid(
            x_centers[x_start:x_stop], y_centers[y_start:y_stop]
        )
        first = ((y1 - y2) * (grid_x - x2) + (x2 - x1) * (grid_y - y2)) / denominator
        second = ((y2 - y0) * (grid_x - x2) + (x0 - x2) * (grid_y - y2)) / denominator
        third = 1.0 - first - second
        inside = (
            (first >= -epsilon)
            & (second >= -epsilon)
            & (third >= -epsilon)
            & (first <= 1.0 + epsilon)
            & (second <= 1.0 + epsilon)
            & (third <= 1.0 + epsilon)
        )
        if not np.any(inside):
            continue
        z_values = first * values[0, 2] + second * values[1, 2] + third * values[2, 2]
        if triangle.normal[2] > 0:
            target_height = heights[y_start:y_stop, x_start:x_stop]
            target_minimum = upper_minimum[y_start:y_stop, x_start:x_stop]
            target_face = face_ids[y_start:y_stop, x_start:x_stop]
            target_minimum[inside] = np.minimum(target_minimum[inside], z_values[inside])
            greater = inside & (z_values > target_height)
            tied = inside & (z_values == target_height) & (triangle.face_id < target_face)
            update = greater | tied
            target_height[update] = z_values[update]
            target_face[update] = triangle.face_id
        else:
            target_minimum = lower_minimum[y_start:y_stop, x_start:x_stop]
            target_maximum = lower_maximum[y_start:y_stop, x_start:x_stop]
            target_minimum[inside] = np.minimum(target_minimum[inside], z_values[inside])
            target_maximum[inside] = np.maximum(target_maximum[inside], z_values[inside])

    upper_finite = np.isfinite(heights)
    lower_finite = np.isfinite(lower_maximum)
    tolerance = max(1e-12, float(pitch) * 1e-8)
    if not np.array_equal(upper_finite, lower_finite):
        raise ContractError("cavity pose is not a closed 2.5D height field")
    if np.any((heights[upper_finite] - upper_minimum[upper_finite]) > tolerance):
        raise ContractError("cavity pose contains multiple upward surface layers")
    if np.any((lower_maximum[lower_finite] - lower_minimum[lower_finite]) > tolerance):
        raise ContractError("cavity pose contains multiple downward surface layers")
    if np.any(lower_maximum[lower_finite] > upper_minimum[upper_finite] + tolerance):
        raise ContractError("cavity pose has inverted material intervals")
    if np.any(np.abs(lower_minimum[lower_finite] - float(minimum_z)) > tolerance):
        raise ContractError("cavity pose is not bottom-filled 2.5D material")

    x_centers.setflags(write=False)
    y_centers.setflags(write=False)
    heights.setflags(write=False)
    lower_minimum.setflags(write=False)
    face_ids.setflags(write=False)
    return _HeightRaster(
        size,
        center,
        pitch,
        origin_xy,
        minimum_z,
        x_centers,
        y_centers,
        heights,
        lower_minimum,
        face_ids,
    )


def _priority_flood(raster: _HeightRaster) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(raster.heights)
    terrain = np.where(
        finite,
        raster.heights,
        float(raster.minimum_z - raster.pitch),
    )
    costs = np.full_like(terrain, np.inf)
    queue: list[tuple[float, int, int]] = []
    size = raster.size
    seeds = sorted(
        {(0, index) for index in range(size)}
        | {(size - 1, index) for index in range(size)}
        | {(index, 0) for index in range(size)}
        | {(index, size - 1) for index in range(size)}
    )
    for y, x in seeds:
        value = float(terrain[y, x])
        costs[y, x] = value
        heapq.heappush(queue, (value, y, x))
    neighbors = ((-1, 0), (0, -1), (0, 1), (1, 0))
    while queue:
        cost, y, x = heapq.heappop(queue)
        if costs[y, x] != cost:
            continue
        for dy, dx in neighbors:
            next_y, next_x = y + dy, x + dx
            if not (0 <= next_y < size and 0 <= next_x < size):
                continue
            new_cost = max(cost, float(terrain[next_y, next_x]))
            if new_cost < costs[next_y, next_x]:
                costs[next_y, next_x] = new_cost
                heapq.heappush(queue, (new_cost, next_y, next_x))
    return terrain, costs


def _bitmap_bytes(raster: _HeightRaster, mask: np.ndarray) -> bytes:
    packed = np.packbits(mask.reshape(-1).astype(np.uint8), bitorder="big")
    finite = np.isfinite(raster.heights)
    finite_bytes = np.packbits(finite.reshape(-1).astype(np.uint8), bitorder="big")
    upper = np.where(finite, raster.heights, 0.0).astype(">f8", copy=False)
    lower = np.where(finite, raster.lower_heights, 0.0).astype(">f8", copy=False)
    return (
        struct.pack(">II", raster.size, int(np.count_nonzero(mask)))
        + finite_bytes.tobytes()
        + upper.tobytes(order="C")
        + lower.tobytes(order="C")
        + packed.tobytes()
    )


def _basin_candidates(
    raster: _HeightRaster,
    *,
    minimum_cells: int,
    minimum_depth_cells: int,
    minimum_inradius_cells: int,
) -> tuple[_BasinCandidate, ...]:
    terrain, costs = _priority_flood(raster)
    pitch = float(raster.pitch)
    finite = np.isfinite(raster.heights)
    depth_cells = (costs - terrain) / pitch
    qualifying = finite & (depth_cells >= minimum_depth_cells - 1e-12)
    structure = np.asarray(((0, 1, 0), (1, 1, 1), (0, 1, 0)), dtype=np.uint8)
    labels, count = ndimage.label(qualifying, structure=structure)
    result: list[_BasinCandidate] = []
    for label in range(1, count + 1):
        mask = labels == label
        columns = np.argwhere(mask)
        if not len(columns):
            continue
        spill_z = float(np.min(costs[mask]))
        floor_z = float(np.max(terrain[mask]))
        scalar_depth = (spill_z - floor_z) / pitch
        if scalar_depth < minimum_depth_cells - 1e-12:
            continue
        volume_cells = int(
            np.sum(np.floor(np.maximum(0.0, (spill_z - terrain[mask]) / pitch) + 1e-12))
        )
        if volume_cells < minimum_cells:
            continue
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        distances = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        inradius = float(np.max(distances[mask]))
        if inradius < minimum_inradius_cells - 1e-12:
            continue
        maximum_depth = int(
            math.floor(float(np.max((spill_z - terrain[mask]) / pitch)) + 1e-12)
        )
        payload = _bitmap_bytes(raster, mask)
        result.append(
            _BasinCandidate(
                mask=mask,
                spill_z=spill_z,
                floor_z=floor_z,
                basin_cell_count=volume_cells,
                maximum_depth_cells=maximum_depth,
                opening_inradius_cells=inradius,
                minimum_column=tuple(int(value) for value in columns[0]),  # type: ignore[arg-type]
                bitmap_bytes=payload,
            )
        )
    return tuple(
        sorted(
            result,
            key=lambda item: (item.minimum_column, item.bitmap_bytes),
        )
    )


def _face_index(triangles: tuple[Triangle, ...]) -> _FaceIndex:
    minimum = np.asarray(
        [
            [float(min(point[axis] for point in triangle.vertices)) for axis in range(3)]
            for triangle in triangles
        ],
        dtype=np.float64,
    )
    maximum = np.asarray(
        [
            [float(max(point[axis] for point in triangle.vertices)) for axis in range(3)]
            for triangle in triangles
        ],
        dtype=np.float64,
    )
    minimum.setflags(write=False)
    maximum.setflags(write=False)
    return _FaceIndex(triangles, minimum, maximum)


def _nearest_face_ids(point: Point3, index: _FaceIndex) -> tuple[int, ...]:
    """Exact nearest faces after a deterministic float AABB lower-bound pass."""

    query = np.asarray([float(value) for value in point], dtype=np.float64)
    delta = np.maximum(np.maximum(index.minimum - query, query - index.maximum), 0.0)
    lower = np.einsum("ij,ij->i", delta, delta)
    order = np.lexsort(
        (
            np.asarray([row.face_id for row in index.triangles], dtype=np.int64),
            lower,
        )
    )
    best: Fraction | None = None
    winners: list[int] = []
    for position in order:
        if best is not None and lower[position] > float(best) + 1e-12:
            break
        triangle = index.triangles[int(position)]
        distance = distance_squared3(
            point,
            closest_point_on_triangle(point, triangle),
        )
        if best is None or distance < best:
            best = distance
            winners = [triangle.face_id]
        elif distance == best:
            winners.append(triangle.face_id)
    if best is None:
        raise ContractError("cavity face index is empty")
    return tuple(sorted(winners))


def _nearest_face_ids_many(
    points: tuple[Point3, ...], index: _FaceIndex
) -> tuple[tuple[int, ...], ...]:
    """Batch the conservative AABB pass while retaining exact final ties."""

    results: list[tuple[int, ...]] = []
    for offset in range(0, len(points), 256):
        batch = points[offset : offset + 256]
        queries = np.asarray(
            [[float(value) for value in point] for point in batch], dtype=np.float64
        )
        delta = np.maximum(
            np.maximum(
                index.minimum[None, :, :] - queries[:, None, :],
                queries[:, None, :] - index.maximum[None, :, :],
            ),
            0.0,
        )
        lower = np.einsum("bij,bij->bi", delta, delta)
        minimum_lower = np.min(lower, axis=1)
        for local, point in enumerate(batch):
            candidate_positions = np.flatnonzero(
                lower[local] <= minimum_lower[local] + 1e-12
            )
            best: Fraction | None = None
            winners: list[int] = []
            for position in candidate_positions:
                triangle = index.triangles[int(position)]
                distance = distance_squared3(
                    point, closest_point_on_triangle(point, triangle)
                )
                if best is None or distance < best:
                    best = distance
                    winners = [triangle.face_id]
                elif distance == best:
                    winners.append(triangle.face_id)
            if best is None:
                # This is only a defensive fallback for non-finite float AABBs;
                # canonical production geometry is finite.
                results.append(_nearest_face_ids(point, index))
            else:
                results.append(tuple(sorted(winners)))
    return tuple(results)


def _select_rim_faces_spatial(
    candidates: tuple[Triangle, ...],
    segments: tuple[tuple[Point2, Point2], ...],
    *,
    spill_z: Fraction,
    pitch: Fraction,
) -> tuple[int, ...]:
    """Apply the exact rim rule after an exact segment/AABB lower bound."""

    threshold = pitch * pitch
    selected: list[int] = []
    by_id = {triangle.face_id: triangle for triangle in candidates}
    segment_minimum_float = np.asarray(
        [
            [float(min(start[0], end[0])), float(min(start[1], end[1])), float(spill_z)]
            for start, end in segments
        ],
        dtype=np.float64,
    )
    segment_maximum_float = np.asarray(
        [
            [float(max(start[0], end[0])), float(max(start[1], end[1])), float(spill_z)]
            for start, end in segments
        ],
        dtype=np.float64,
    )
    threshold_float = float(threshold)
    conservative_slack = max(1e-12, abs(threshold_float) * 1e-12)
    for triangle in candidates:
        minimum = tuple(min(point[axis] for point in triangle.vertices) for axis in range(3))
        maximum = tuple(max(point[axis] for point in triangle.vertices) for axis in range(3))
        minimum_float = np.asarray(tuple(map(float, minimum)), dtype=np.float64)
        maximum_float = np.asarray(tuple(map(float, maximum)), dtype=np.float64)
        float_gaps = np.maximum(
            np.maximum(
                minimum_float[None, :] - segment_maximum_float,
                segment_minimum_float - maximum_float[None, :],
            ),
            0.0,
        )
        float_lower = np.einsum("ij,ij->i", float_gaps, float_gaps)
        candidate_segments = np.flatnonzero(
            float_lower <= threshold_float + conservative_slack
        )
        for segment_index in candidate_segments:
            start, end = segments[int(segment_index)]
            segment_minimum = (
                min(start[0], end[0]),
                min(start[1], end[1]),
                spill_z,
            )
            segment_maximum = (
                max(start[0], end[0]),
                max(start[1], end[1]),
                spill_z,
            )
            gaps = tuple(
                max(
                    Fraction(),
                    minimum[axis] - segment_maximum[axis],
                    segment_minimum[axis] - maximum[axis],
                )
                for axis in range(3)
            )
            if sum((value * value for value in gaps), Fraction()) > threshold:
                continue
            lifted_start = (start[0], start[1], spill_z)
            lifted_end = (end[0], end[1], spill_z)
            if (
                triangle_segment_distance_squared(
                    triangle,
                    lifted_start,
                    lifted_end,
                )
                <= threshold
            ):
                selected.append(triangle.face_id)
                break
    result = tuple(sorted(set(selected)))
    if not result:
        raise ContractError("rim face authority is empty")
    rows = tuple(by_id[face_id] for face_id in result)
    normal_sum = tuple(
        sum((triangle.normal[axis] for triangle in rows), Fraction())
        for axis in range(3)
    )
    numerator = math.sqrt(
        float(sum((component * component for component in normal_sum), Fraction()))
    )
    denominator = sum(math.sqrt(float(triangle.normal_squared)) for triangle in rows)
    if denominator == 0.0 or numerator / denominator < 0.25:
        raise ContractError("rim face normal resultant is below 0.25")
    return result


def _component_authority(
    raster: _HeightRaster,
    candidate: _BasinCandidate,
    triangles: tuple[Triangle, ...],
) -> HeightFieldCavityAuthority:
    columns = tuple(tuple(int(value) for value in row) for row in np.argwhere(candidate.mask))
    spill_mask = frozenset(columns)
    loops = marching_squares_loops(
        spill_mask,
        pitch=raster.pitch,
        origin_xy=raster.origin_xy,
    )
    floor_map: dict[tuple[int, int], Fraction] = {}
    face_map: dict[tuple[int, int], int] = {}
    for y, x in columns:
        face_id = int(raster.face_ids[y, x])
        if face_id == np.iinfo(np.int64).max:
            raise ContractError("cavity floor column has no upper-surface face")
        floor_map[(y, x)] = Fraction.from_float(float(raster.heights[y, x]))
        face_map[(y, x)] = face_id
    floor_z = max(floor_map.values())
    spill_z = Fraction.from_float(candidate.spill_z)
    floor = FloorAuthority(
        MappingProxyType(floor_map),
        MappingProxyType(face_map),
        floor_z,
        tuple(sorted(set(face_map.values()))),
    )

    face_index = _face_index(triangles)
    wall_queries: set[Point3] = set()
    size = raster.size
    for y, x in columns:
        base_z = floor_map[(y, x)]
        for dy, dx in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            next_y, next_x = y + dy, x + dx
            if 0 <= next_y < size and 0 <= next_x < size and candidate.mask[next_y, next_x]:
                continue
            wall_queries.add(
                (
                    raster.origin_xy[0] + (Fraction(x) + Fraction(dx, 2)) * raster.pitch,
                    raster.origin_xy[1] + (Fraction(y) + Fraction(dy, 2)) * raster.pitch,
                    (base_z + spill_z) / 2,
                )
            )
    if not wall_queries:
        raise ContractError("cavity component has no wall queries")
    wall_face_ids = tuple(
        sorted(
            {
                _nearest_face_ids(point, face_index)[0]
                for point in sorted(wall_queries)
            }
        )
    )
    segments = tuple(
        (loop[index], loop[(index + 1) % len(loop)])
        for loop in loops
        for index in range(len(loop))
    )
    rim_candidate_ids: set[int] = set()
    for start, end in segments:
        midpoint = (
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2,
            spill_z,
        )
        rim_candidate_ids.update(_nearest_face_ids(midpoint, face_index))
    by_face_id = {triangle.face_id: triangle for triangle in triangles}
    rim_candidates = tuple(by_face_id[face_id] for face_id in sorted(rim_candidate_ids))
    rim_face_ids = _select_rim_faces_spatial(
        rim_candidates,
        segments,
        spill_z=spill_z,
        pitch=raster.pitch,
    )
    boundary_face_ids = tuple(
        sorted(set(floor.floor_face_ids) | set(wall_face_ids) | set(rim_face_ids))
    )
    return HeightFieldCavityAuthority(
        size=raster.size,
        component_columns=columns,
        grid_pitch=raster.pitch,
        grid_origin_xy=raster.origin_xy,
        spill_z=spill_z,
        spill_mask=spill_mask,
        opening_loops=loops,
        floor=floor,
        wall_face_ids=wall_face_ids,
        boundary_face_ids=boundary_face_ids,
        rim_face_ids=rim_face_ids,
        basin_cell_count=candidate.basin_cell_count,
        maximum_depth_cells=candidate.maximum_depth_cells,
        opening_inradius_cells=candidate.opening_inradius_cells,
        bitmap_bytes=candidate.bitmap_bytes,
    )


def _orient2(a: Point2, b: Point2, point: Point2) -> Fraction:
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (
        point[0] - a[0]
    )


def _point_on_projected_segment(point: Point2, start: Point2, end: Point2) -> bool:
    if _orient2(start, end, point) != 0:
        return False
    return all(
        min(start[axis], end[axis]) <= point[axis] <= max(start[axis], end[axis])
        for axis in (0, 1)
    )


def _boundary_band_cells(
    triangles: tuple[Triangle, ...],
    centers: tuple[tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]],
    occupied: np.ndarray,
) -> tuple[frozenset[tuple[int, int, int]], int]:
    """Enumerate the complete exact <=1e-16 point/triangle boundary band."""

    x_centers, y_centers, z_centers = centers
    axes = (x_centers, y_centers, z_centers)
    boundary: set[tuple[int, int, int]] = set()
    candidate_count = 0
    for triangle in triangles:
        minima = tuple(min(point[axis] for point in triangle.vertices) for axis in range(3))
        maxima = tuple(max(point[axis] for point in triangle.vertices) for axis in range(3))
        bounds = tuple(
            (
                bisect_left(axes[axis], minima[axis] - BOUNDARY_DISTANCE),
                bisect_right(axes[axis], maxima[axis] + BOUNDARY_DISTANCE),
            )
            for axis in range(3)
        )
        normal = triangle.normal
        normal_squared = triangle.normal_squared
        anchor = triangle.vertices[0]
        volume = math.prod(stop - start for start, stop in bounds)
        if candidate_count + volume >= BOUNDARY_CANDIDATE_CAP:
            raise CavityWorkCapError(
                "boundary_cell_triangle_candidates_reaching_rejects",
                BOUNDARY_CANDIDATE_CAP,
                BOUNDARY_CANDIDATE_CAP,
            )
        candidate_count += volume
        if volume == 0:
            continue

        # A wide, conservative binary64 plane-distance screen removes cells
        # that are many orders of magnitude outside the exact 1e-16 band.  It
        # never decides occupancy: every retained cell still passes the exact
        # AABB, plane, and point/triangle predicates below.
        normal_float = np.asarray(tuple(map(float, normal)), dtype=np.float64)
        normal_squared_float = float(np.dot(normal_float, normal_float))
        anchor_float = np.asarray(tuple(map(float, anchor)), dtype=np.float64)
        x_values = np.asarray(
            [float(x_centers[x]) for x in range(*bounds[0])], dtype=np.float64
        )
        y_values = np.asarray(
            [float(y_centers[y]) for y in range(*bounds[1])], dtype=np.float64
        )
        grid_x, grid_y = np.meshgrid(x_values, y_values)
        plane_screen_squared = 1e-10
        for z in range(*bounds[2]):
            plane = normal_float[0] * (grid_x - anchor_float[0])
            plane = plane + normal_float[1] * (grid_y - anchor_float[1])
            plane = plane + normal_float[2] * (float(z_centers[z]) - anchor_float[2])
            if normal_squared_float > 0.0:
                near_plane = (plane * plane) <= (
                    plane_screen_squared * normal_squared_float
                )
            else:
                near_plane = np.ones_like(grid_x, dtype=np.bool_)
            for local_y, local_x in np.argwhere(near_plane):
                y = bounds[1][0] + int(local_y)
                x = bounds[0][0] + int(local_x)
                point = (x_centers[x], y_centers[y], z_centers[z])
                gaps = tuple(
                    max(
                        Fraction(),
                        minima[axis] - point[axis],
                        point[axis] - maxima[axis],
                    )
                    for axis in range(3)
                )
                if sum((gap * gap for gap in gaps), Fraction()) > BOUNDARY_DISTANCE_SQUARED:
                    continue
                plane_numerator = sum(
                    (
                        normal[axis] * (point[axis] - anchor[axis])
                        for axis in range(3)
                    ),
                    Fraction(),
                )
                if (
                    normal_squared > 0
                    and plane_numerator * plane_numerator
                    > BOUNDARY_DISTANCE_SQUARED * normal_squared
                ):
                    continue
                if distance_squared3(
                    point, closest_point_on_triangle(point, triangle)
                ) <= BOUNDARY_DISTANCE_SQUARED:
                    occupied[z, y, x] = True
                    boundary.add((z, y, x))
    return frozenset(boundary), candidate_count


def _rounded_grid_centers(
    triangles: tuple[Triangle, ...], size: int
) -> tuple[Point3, Fraction, Point2, tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]]:
    points = tuple(point for triangle in triangles for point in triangle.vertices)
    minimum = tuple(min(point[axis] for point in points) for axis in range(3))
    maximum = tuple(max(point[axis] for point in points) for axis in range(3))
    center = tuple((minimum[axis] + maximum[axis]) / 2 for axis in range(3))
    length = max(maximum[axis] - minimum[axis] for axis in range(3))
    if length <= 0:
        raise ContractError("cavity-v2 grid needs positive oriented extent")
    pitch = length / (size - 2)
    origins = tuple(
        center[axis] + Fraction(1 - size, 2) * pitch for axis in range(3)
    )

    def axis_centers(axis: int) -> tuple[Fraction, ...]:
        # The v2 contract freezes one binary64 rounding per exact cell center;
        # Fraction.from_float then preserves those bits for all later tests.
        return tuple(
            Fraction.from_float(float(origins[axis] + index * pitch))
            for index in range(size)
        )

    return (
        center,  # type: ignore[return-value]
        pitch,
        (origins[0], origins[1]),
        axis_centers(0),
        axis_centers(1),
        axis_centers(2),
    )


def _voxelize_single_interval(
    triangles: tuple[Triangle, ...], size: int
) -> _VoxelRaster:
    """Certify at most one exact vertical material interval per XY column."""

    center, pitch, origin_xy, x_centers, y_centers, z_centers = _rounded_grid_centers(
        triangles, size
    )
    intersections: dict[int, list[tuple[Fraction, int, int]]] = {}
    caps = {SCOUT_SIZE: 1_048_576, COARSE_SIZE: 4_194_304, FINE_SIZE: 16_777_216}
    candidate_cap = caps[size]
    candidate_count = 0

    for triangle in triangles:
        normal_z = triangle.normal[2]
        projected = tuple((point[0], point[1]) for point in triangle.vertices)
        denominator = _orient2(projected[0], projected[1], projected[2])
        minimum_x = min(point[0] for point in projected)
        maximum_x = max(point[0] for point in projected)
        minimum_y = min(point[1] for point in projected)
        maximum_y = max(point[1] for point in projected)
        x_start = bisect_left(x_centers, minimum_x)
        x_stop = bisect_right(x_centers, maximum_x)
        y_start = bisect_left(y_centers, minimum_y)
        y_stop = bisect_right(y_centers, maximum_y)
        for y in range(y_start, y_stop):
            for x in range(x_start, x_stop):
                candidate_count += 1
                if candidate_count >= candidate_cap:
                    raise CavityWorkCapError(
                        "projected_triangle_column_candidates_reaching_rejects",
                        candidate_count,
                        candidate_cap,
                    )
                point = (x_centers[x], y_centers[y])
                if denominator == 0 or normal_z == 0:
                    if any(
                        _point_on_projected_segment(
                            point, projected[index], projected[(index + 1) % 3]
                        )
                        for index in range(3)
                    ):
                        raise ContractError("projected_edge_vertex_or_degenerate_column")
                    continue
                sides = (
                    _orient2(projected[0], projected[1], point),
                    _orient2(projected[1], projected[2], point),
                    _orient2(projected[2], projected[0], point),
                )
                if denominator > 0:
                    inside = all(value >= 0 for value in sides)
                else:
                    inside = all(value <= 0 for value in sides)
                if not inside:
                    continue
                if any(value == 0 for value in sides):
                    raise ContractError("projected_edge_or_vertex_column")
                a = triangle.vertices[0]
                normal = triangle.normal
                height = a[2] - (
                    normal[0] * (point[0] - a[0])
                    + normal[1] * (point[1] - a[1])
                ) / normal_z
                intersections.setdefault(y * size + x, []).append(
                    (height, -1 if normal_z < 0 else 1, triangle.face_id)
                )

    occupied = np.zeros((size, size, size), dtype=np.bool_)
    upper_heights: dict[tuple[int, int], Fraction] = {}
    upper_face_ids: dict[tuple[int, int], tuple[int, ...]] = {}
    material_intervals: dict[tuple[int, int], tuple[int, int]] = {}
    for ordinal, raw_rows in sorted(intersections.items()):
        rows = sorted(raw_rows, key=lambda row: (row[0], row[1], row[2]))
        position = 0
        while position < len(rows):
            height = rows[position][0]
            same_height: list[tuple[Fraction, int, int]] = []
            while position < len(rows) and rows[position][0] == height:
                same_height.append(rows[position])
                position += 1
            if len(same_height) != 1:
                raise ContractError("cavity-v2 column has a coincident crossing")
        if len(rows) != 2 or rows[0][1] != -1 or rows[1][1] != 1:
            raise ContractError("cavity-v2 column is odd, nonalternating, or multi-interval")
        lower, upper = rows
        y, x = divmod(ordinal, size)
        lo_index = bisect_left(z_centers, lower[0])
        hi_index = bisect_right(z_centers, upper[0])
        if lo_index < hi_index:
            occupied[lo_index:hi_index, y, x] = True
            material_intervals[(y, x)] = (lo_index, hi_index - 1)
        upper_heights[(y, x)] = upper[0]
        upper_face_ids[(y, x)] = (upper[2],)

    boundary_cells, boundary_candidate_count = _boundary_band_cells(
        triangles, (x_centers, y_centers, z_centers), occupied
    )

    payload = pack_occupied_bitmap(occupied)
    occupied.setflags(write=False)
    return _VoxelRaster(
        size=size,
        center=center,
        pitch=pitch,
        origin_xy=origin_xy,
        z_centers=z_centers,
        upper_heights=MappingProxyType(upper_heights),
        upper_face_ids=MappingProxyType(upper_face_ids),
        material_intervals=MappingProxyType(material_intervals),
        boundary_cells=boundary_cells,
        occupied=occupied,
        bitmap_bytes=payload,
        projected_candidate_count=candidate_count,
        boundary_candidate_count=boundary_candidate_count,
    )


def _pairwise_winding_numbers(
    points: tuple[Point3, ...], triangles: tuple[Triangle, ...]
) -> tuple[float, ...]:
    """Vectorized binary64 solid angles with the frozen pairwise reduction."""

    if not points or not triangles:
        if not triangles:
            raise ContractError("oracle winding needs at least one triangle")
        return ()
    ordered = tuple(
        sorted(
            triangles,
            key=lambda triangle: (triangle.cyclic_canonical_vertices(), triangle.face_id),
        )
    )
    vertices = np.asarray(
        [[[float(value) for value in vertex] for vertex in triangle.vertices] for triangle in ordered],
        dtype=np.float64,
    )
    result: list[float] = []
    batch_size = max(1, min(64, 2_000_000 // max(1, len(ordered))))
    with np.errstate(all="raise"):
        for offset in range(0, len(points), batch_size):
            query = np.asarray(
                [[float(value) for value in point] for point in points[offset : offset + batch_size]],
                dtype=np.float64,
            )
            vectors = vertices[None, :, :, :] - query[:, None, None, :]
            a, b, c = vectors[:, :, 0, :], vectors[:, :, 1, :], vectors[:, :, 2, :]

            def length(row: np.ndarray) -> np.ndarray:
                squared = (row[:, :, 0] * row[:, :, 0] + row[:, :, 1] * row[:, :, 1])
                squared = squared + row[:, :, 2] * row[:, :, 2]
                return np.sqrt(squared)

            la, lb, lc = length(a), length(b), length(c)
            first = a[:, :, 0] * (
                b[:, :, 1] * c[:, :, 2] - b[:, :, 2] * c[:, :, 1]
            )
            second = a[:, :, 1] * (
                b[:, :, 0] * c[:, :, 2] - b[:, :, 2] * c[:, :, 0]
            )
            third = a[:, :, 2] * (
                b[:, :, 0] * c[:, :, 1] - b[:, :, 1] * c[:, :, 0]
            )
            determinant = (first - second) + third

            def dot(left: np.ndarray, right: np.ndarray) -> np.ndarray:
                value = left[:, :, 0] * right[:, :, 0] + left[:, :, 1] * right[:, :, 1]
                return value + left[:, :, 2] * right[:, :, 2]

            denominator = (la * lb) * lc
            denominator = denominator + dot(a, b) * lc
            denominator = denominator + dot(b, c) * la
            denominator = denominator + dot(c, a) * lb
            angles = 2.0 * np.arctan2(determinant, denominator)
            current = angles
            while current.shape[1] > 1:
                paired = current[:, 0 : current.shape[1] - 1 : 2] + current[:, 1::2]
                if current.shape[1] % 2:
                    paired = np.concatenate((paired, current[:, -1:]), axis=1)
                current = paired
            winding = current[:, 0] / (4.0 * math.pi)
            if not np.all(np.isfinite(winding)):
                raise ContractError("oracle winding accumulation was non-finite")
            result.extend(float(value) for value in winding)
    return tuple(result)


def _oracle_row_digest(
    asset_id: str,
    stable_pose_id: str,
    size: int,
    y: int,
    x: int,
    region_code: int,
    present: bool,
    z_index: int,
    winding_bits: bytes,
    winding_class_code: int,
    distance_class_code: int,
) -> bytes:
    return H(
        "heightfield-cavity-oracle-row-v2",
        Text(asset_id),
        Text(stable_pose_id),
        U64(size),
        U64(y),
        U64(x),
        U64(region_code),
        U64(int(present)),
        U64(z_index),
        Bytes(winding_bits),
        U64(winding_class_code),
        U64(distance_class_code),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )


def _oracle_audit(
    raster: _VoxelRaster,
    triangles: tuple[Triangle, ...],
    asset_id: str,
    stable_pose_id: str,
) -> OracleAuditCertificate:
    ranked = sorted(
        (
            H(
                "heightfield-cavity-oracle-column-v2",
                Text(asset_id),
                Text(stable_pose_id),
                U64(raster.size),
                U64(y),
                U64(x),
            ),
            y,
            x,
        )
        for y in range(raster.size)
        for x in range(raster.size)
    )[: min(raster.size * raster.size, 4096)]
    selected = tuple((y, x) for _, y, x in ranked)
    sentinel = (1 << 64) - 1
    specifications: list[tuple[int, int, int, bool, int, int]] = []
    query_points: list[Point3] = []
    query_positions: list[int] = []
    for y, x in selected:
        interval = raster.material_intervals.get((y, x))
        ranges = (
            None if interval is None or interval[0] == 0 else (0, interval[0] - 1),
            interval,
            None
            if interval is None or interval[1] == raster.size - 1
            else (interval[1] + 1, raster.size - 1),
        )
        if interval is None:
            ranges = (None, None, None)
        for region_code, bounds in enumerate(ranges):
            if bounds is None:
                specifications.append((y, x, region_code, False, sentinel, 0))
                continue
            z_index = bounds[0] + (bounds[1] - bounds[0]) // 2
            if (z_index, y, x) in raster.boundary_cells:
                raise ContractError("oracle_distance_boundary")
            expected_class = 2 if region_code == 1 else 1
            specifications.append((y, x, region_code, True, z_index, expected_class))
            query_positions.append(len(specifications) - 1)
            query_points.append(
                (
                    Fraction.from_float(float(raster.origin_xy[0] + x * raster.pitch)),
                    Fraction.from_float(float(raster.origin_xy[1] + y * raster.pitch)),
                    raster.z_centers[z_index],
                )
            )
    angle_evaluations = len(query_points) * len(triangles)
    if angle_evaluations >= ORACLE_ANGLE_CAP:
        raise CavityWorkCapError(
            "oracle_angle_evaluations_per_emitted_pose_reaching_rejects",
            angle_evaluations,
            ORACLE_ANGLE_CAP,
        )
    windings = _pairwise_winding_numbers(tuple(query_points), triangles)
    by_position = dict(zip(query_positions, windings, strict=True))
    rows: list[OracleAuditRow] = []
    for position, (y, x, region_code, present, z_index, expected_class) in enumerate(
        specifications
    ):
        if not present:
            bits = bytes(8)
            winding_class = 0
            distance_class = 0
        else:
            winding = by_position[position]
            bits = struct.pack(">d", winding)
            if 0.75 <= winding <= 1.25:
                winding_class = 2
            elif abs(winding) <= 0.25:
                winding_class = 1
            else:
                raise ContractError("oracle_winding_ambiguous")
            if winding_class != expected_class:
                raise ContractError("oracle_winding_disagreement")
            distance_class = 1
        digest = _oracle_row_digest(
            asset_id,
            stable_pose_id,
            raster.size,
            y,
            x,
            region_code,
            present,
            z_index,
            bits,
            winding_class,
            distance_class,
        )
        rows.append(
            OracleAuditRow(
                y,
                x,
                region_code,
                present,
                z_index,
                bits,
                winding_class,
                distance_class,
                digest,
            )
        )
    selection_digest = H(
        "heightfield-cavity-oracle-selection-set-v2",
        Text(asset_id),
        Text(stable_pose_id),
        U64(raster.size),
        U64(len(selected)),
        U64(len(rows)),
        Bytes(b"".join(row.digest for row in rows)),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )
    return OracleAuditCertificate(raster.size, selected, tuple(rows), selection_digest)


def _voxel_basin_candidates(
    raster: _VoxelRaster,
    *,
    minimum_cells: int,
    minimum_depth_cells: int,
    minimum_inradius_cells: int,
) -> tuple[_VoxelCandidate, ...]:
    flood = interval_priority_flood(
        raster.occupied,
        minimum_depth_cells=minimum_depth_cells,
        z_centers=raster.z_centers,
    )
    flood_certificate_bytes = flood.certificate_bytes()
    result: list[_VoxelCandidate] = []
    for component_rank, spill_index, opening in flood.openings:
        component = flood.components == component_rank
        basin_count = int(np.count_nonzero(component))
        if basin_count < minimum_cells or not opening:
            continue
        mask = np.zeros((raster.size, raster.size), dtype=np.bool_)
        for y, x in opening:
            mask[y, x] = True
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        distances = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        inradius = float(np.max(distances[mask]))
        if inradius < minimum_inradius_cells - 1e-12:
            continue
        z_indices, y_indices, x_indices = np.nonzero(component)
        maximum_depth = int(
            np.max(
                flood.costs[z_indices, y_indices, x_indices].astype(np.int32)
                - z_indices.astype(np.int32)
            )
        )
        if maximum_depth < minimum_depth_cells:
            continue
        columns = np.argwhere(mask)
        result.append(
            _VoxelCandidate(
                component_rank=component_rank,
                mask=mask,
                spill_index=spill_index,
                basin_cell_count=basin_count,
                maximum_depth_cells=maximum_depth,
                opening_inradius_cells=inradius,
                minimum_column=tuple(int(value) for value in columns[0]),  # type: ignore[arg-type]
                bitmap_bytes=raster.bitmap_bytes,
                flood_certificate_bytes=flood_certificate_bytes,
            )
        )
    return tuple(sorted(result, key=lambda row: (row.minimum_column, row.component_rank)))


def _voxel_component_authority(
    raster: _VoxelRaster,
    candidate: _VoxelCandidate,
    triangles: tuple[Triangle, ...],
    audit: OracleAuditCertificate,
) -> HeightFieldCavityAuthority:
    columns = tuple(tuple(int(value) for value in row) for row in np.argwhere(candidate.mask))
    spill_mask = frozenset(columns)
    loops = marching_squares_loops(
        spill_mask, pitch=raster.pitch, origin_xy=raster.origin_xy
    )
    floor_map: dict[tuple[int, int], Fraction] = {}
    face_map: dict[tuple[int, int], int] = {}
    face_ties: dict[tuple[int, int], tuple[int, ...]] = {}
    for y, x in columns:
        try:
            floor_map[(y, x)] = raster.upper_heights[(y, x)]
            face_ties[(y, x)] = raster.upper_face_ids[(y, x)]
            face_map[(y, x)] = face_ties[(y, x)][0]
        except KeyError as exc:
            raise ContractError("cavity-v2 opening column has no material floor") from exc
    floor_z = max(floor_map.values())
    spill_z = raster.z_centers[candidate.spill_index]
    floor = FloorAuthority(
        MappingProxyType(floor_map),
        MappingProxyType(face_map),
        floor_z,
        tuple(
            sorted({face_id for values in face_ties.values() for face_id in values})
        ),
        MappingProxyType(face_ties),
    )
    if spill_z <= floor_z:
        raise ContractError("cavity-v2 spill does not clear its complete floor authority")

    face_index = _face_index(triangles)
    wall_queries: set[Point3] = set()
    for y, x in columns:
        z_start = bisect_left(raster.z_centers, floor_map[(y, x)])
        z_stop = bisect_right(raster.z_centers, spill_z)
        for z in range(z_start, z_stop):
            if raster.occupied[z, y, x]:
                continue
            for dy, dx in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                yy, xx = y + dy, x + dx
                if not (
                    0 <= yy < raster.size
                    and 0 <= xx < raster.size
                    and raster.occupied[z, yy, xx]
                ):
                    continue
                wall_queries.add(
                    (
                        raster.origin_xy[0]
                        + (Fraction(x) + Fraction(dx, 2)) * raster.pitch,
                        raster.origin_xy[1]
                        + (Fraction(y) + Fraction(dy, 2)) * raster.pitch,
                        raster.z_centers[z],
                    )
                )
    if not wall_queries:
        raise ContractError("cavity-v2 wall query set is empty")
    wall_face_ids = tuple(
        sorted(
            {
                face_id
                for face_ids in _nearest_face_ids_many(
                    tuple(sorted(wall_queries)), face_index
                )
                for face_id in face_ids
            }
        )
    )
    segments = tuple(
        (loop[index], loop[(index + 1) % len(loop)])
        for loop in loops
        for index in range(len(loop))
    )
    rim_face_ids = _select_rim_faces_spatial(
        triangles,
        segments,
        spill_z=spill_z,
        pitch=raster.pitch,
    )
    boundary_face_ids = tuple(
        sorted(set(floor.floor_face_ids) | set(wall_face_ids) | set(rim_face_ids))
    )
    return HeightFieldCavityAuthority(
        size=raster.size,
        component_columns=columns,
        grid_pitch=raster.pitch,
        grid_origin_xy=raster.origin_xy,
        spill_z=spill_z,
        spill_mask=spill_mask,
        opening_loops=loops,
        floor=floor,
        wall_face_ids=wall_face_ids,
        boundary_face_ids=boundary_face_ids,
        rim_face_ids=rim_face_ids,
        audit=audit,
        flood_certificate_bytes=candidate.flood_certificate_bytes,
        basin_cell_count=candidate.basin_cell_count,
        maximum_depth_cells=candidate.maximum_depth_cells,
        opening_inradius_cells=candidate.opening_inradius_cells,
        bitmap_bytes=candidate.bitmap_bytes,
    )


def _v2_resolution_authorities(
    triangles: tuple[Triangle, ...],
    size: int,
    asset_id: str,
    stable_pose_id: str,
) -> tuple[HeightFieldCavityAuthority, ...]:
    raster = _voxelize_single_interval(triangles, size)
    candidates = _voxel_basin_candidates(
        raster,
        minimum_cells=64,
        minimum_depth_cells=4,
        minimum_inradius_cells=3,
    )
    if not candidates:
        return ()
    audit = _oracle_audit(raster, triangles, asset_id, stable_pose_id)
    result: list[HeightFieldCavityAuthority] = []
    for candidate in candidates:
        try:
            result.append(
                _voxel_component_authority(raster, candidate, triangles, audit)
            )
        except ContractError:
            continue
    return tuple(result)


def _real_resolution_authorities(
    triangles: tuple[Triangle, ...], size: int
) -> tuple[HeightFieldCavityAuthority, ...]:
    raster = _rasterize_upper_surface(triangles, size)
    candidates = _basin_candidates(
        raster,
        minimum_cells=64,
        minimum_depth_cells=4,
        minimum_inradius_cells=3,
    )
    result: list[HeightFieldCavityAuthority] = []
    for candidate in candidates:
        try:
            result.append(_component_authority(raster, candidate, triangles))
        except ContractError:
            # A grid depression without complete floor/wall/rim mesh authority
            # is conservatively not a container.
            continue
    return tuple(result)


def build_cavity_descriptors(descriptors: AssetDescriptors) -> CavityBuildResult:
    """Route stable poses through 32 -> top four -> 96/192 convergence."""

    if type(descriptors) is not AssetDescriptors:
        raise ContractError("cavity build needs typed asset descriptors")
    verify_cavity_v2_bundle()
    failures: Counter[str] = Counter()
    work_counts: dict[str, int] = {}
    qualifying: list[
        tuple[
            int,
            int,
            int,
            bytes,
            StablePoseDescriptor,
            tuple[Triangle, ...],
            OracleAuditCertificate,
        ]
    ] = []
    for pose in descriptors.stable_poses:
        try:
            oriented = _oriented_triangles(descriptors.triangles, pose)
            scout_raster = _voxelize_single_interval(oriented, SCOUT_SIZE)
            scout = _voxel_basin_candidates(
                scout_raster,
                minimum_cells=8,
                minimum_depth_cells=2,
                minimum_inradius_cells=1,
            )
            if not scout:
                continue
            scout_audit = _oracle_audit(
                scout_raster, oriented, descriptors.asset_id, pose.stable_pose_id
            )
        except CavityWorkCapError as exc:
            failures[f"cavity_32_{exc.kind}"] += 1
            key = f"{pose.stable_pose_id}:N32:{exc.kind}"
            work_counts[key + ":count"] = exc.count
            work_counts[key + ":cap"] = exc.cap
            continue
        except ContractError:
            failures["cavity_scout_invalid"] += 1
            continue
        largest = max(item.basin_cell_count for item in scout)
        deepest = max(item.maximum_depth_cells for item in scout)
        opening_columns = max(int(np.count_nonzero(item.mask)) for item in scout)
        qualifying.append(
            (
                -largest,
                -deepest,
                -opening_columns,
                pose.stable_pose_id.encode("utf-8"),
                pose,
                oriented,
                scout_audit,
            )
        )

    routed = sorted(qualifying, key=lambda item: item[:4])[:ROUTED_POSE_CAP]
    cavities: list[CavityDescriptor] = []
    for _, _, _, _, pose, oriented, scout_audit in routed:
        try:
            coarse = _v2_resolution_authorities(
                oriented, COARSE_SIZE, descriptors.asset_id, pose.stable_pose_id
            )
        except CavityWorkCapError as exc:
            failures[f"cavity_96_{exc.kind}"] += 1
            key = f"{pose.stable_pose_id}:N96:{exc.kind}"
            work_counts[key + ":count"] = exc.count
            work_counts[key + ":cap"] = exc.cap
            continue
        except ContractError:
            failures["cavity_96_invalid"] += 1
            continue
        if not coarse:
            failures["no_cavity_96"] += 1
            continue
        try:
            fine = _v2_resolution_authorities(
                oriented, FINE_SIZE, descriptors.asset_id, pose.stable_pose_id
            )
        except CavityWorkCapError as exc:
            failures[f"cavity_192_{exc.kind}"] += 1
            key = f"{pose.stable_pose_id}:N192:{exc.kind}"
            work_counts[key + ":count"] = exc.count
            work_counts[key + ":cap"] = exc.cap
            continue
        except ContractError:
            failures["cavity_192_invalid"] += 1
            continue
        if not fine:
            failures["no_cavity_192"] += 1
            continue
        try:
            matches = match_cavity_resolutions(
                coarse,
                fine,
                fine_pitch=fine[0].grid_pitch,
            )
        except ContractError:
            failures["cavity_resolution_mismatch"] += 1
            continue
        stable_digest = bytes.fromhex(pose.stable_pose_id[3:])
        for coarse_rank, fine_rank in matches:
            coarse_row = coarse[coarse_rank]
            fine_row = fine[fine_rank]
            identifier = cavity_id_v2(
                descriptors.asset_id,
                stable_digest,
                coarse_rank,
                hashlib.sha256(coarse_row.bitmap_bytes).digest(),
                hashlib.sha256(fine_row.bitmap_bytes).digest(),
            )
            cavities.append(
                CavityDescriptor(
                    cavity_id=identifier,
                    stable_pose_id=pose.stable_pose_id,
                    coarse_component_rank=coarse_rank,
                    coarse=coarse_row,
                    fine=fine_row,
                    scout_audit=scout_audit,
                )
            )
    ordered = tuple(sorted(cavities, key=lambda item: item.cavity_id.encode("ascii")))
    return CavityBuildResult(
        cavities=ordered,
        scout_pose_count=len(descriptors.stable_poses),
        scout_qualifying_pose_count=len(qualifying),
        routed_pose_count=len(routed),
        skipped_qualifying_pose_count=max(0, len(qualifying) - len(routed)),
        failure_counts=MappingProxyType(dict(sorted(failures.items()))),
        work_counts=MappingProxyType(dict(sorted(work_counts.items()))),
    )
