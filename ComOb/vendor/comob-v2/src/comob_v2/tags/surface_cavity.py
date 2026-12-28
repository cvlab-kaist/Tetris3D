"""Geometry-only upper-concavity proposals for open or closed render surfaces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import struct
from typing import Any, Iterable

import numpy as np
from scipy import ndimage

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.tags.general import GRID_DENOMINATOR, GeneralSurface, SCALE_BINS


SURFACE_CAVITY_CONTRACT_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "tags"
    / "surface-cavity-contract-v1.json"
)
GRID_SIZE = 64
SELECTED_FACE_LIMIT = 65_536
PCA_DEGENERACY_RELATIVE_TOLERANCE = 1e-8
DIRECTION_DUPLICATE_COSINE = math.cos(math.radians(1.0))
RIM_HEIGHT_FRACTION_MIN = 0.50
DEPTH_FRACTION_MIN = 0.04
OPENING_FOOTPRINT_FRACTION_MIN = 0.01
OPENING_INRADIUS_CELLS_MIN = 2
APERTURE_DIAMETER_FRACTION_MIN = 0.15
CANDIDATE_LIMIT = 4
READINESS_RADIUS_FRACTION = 0.25
READINESS_RADIUS_CAP = 0.02
READINESS_FLOOR_DEPTH_FRACTION = 0.10
READINESS_TOLERANCE = 1e-8
SURFACE_PROXY_PREPROCESS_RESOLUTION = 20
SURFACE_PROXY_RESOLUTION = 500
SURFACE_PROXY_MCTS_NODES = 5
SURFACE_PROXY_MCTS_ITERATIONS = 20
SURFACE_PROXY_MCTS_MAX_DEPTH = 2
SURFACE_PROXY_THRESHOLD = 0.10
SURFACE_PROXY_MAX_CH_VERTEX = 128
_FRAME_LABELS = (
    "source_pos_x",
    "source_neg_x",
    "source_pos_y",
    "source_neg_y",
    "source_pos_z",
    "source_neg_z",
    "pca_axis0_pos",
    "pca_axis0_neg",
    "pca_axis1_pos",
    "pca_axis1_neg",
    "pca_axis2_pos",
    "pca_axis2_neg",
)


def load_surface_cavity_contract(
    path: Path = SURFACE_CAVITY_CONTRACT_PATH,
) -> dict[str, Any]:
    try:
        record = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError("surface cavity contract is unavailable or invalid") from exc
    expected = {
        "aperture_diameter_horizontal_fraction_min": APERTURE_DIAMETER_FRACTION_MIN,
        "candidate_limit_per_asset": CANDIDATE_LIMIT,
        "depth_object_height_fraction_min": DEPTH_FRACTION_MIN,
        "direction_duplicate_degrees": 1.0,
        "frame_order": list(_FRAME_LABELS),
        "grid_size": GRID_SIZE,
        "opening_footprint_fraction_min": OPENING_FOOTPRINT_FRACTION_MIN,
        "opening_inradius_cells_min": OPENING_INRADIUS_CELLS_MIN,
        "pca_degeneracy_relative_tolerance": PCA_DEGENERACY_RELATIVE_TOLERANCE,
        "readiness_clearance_aperture_fraction": READINESS_RADIUS_FRACTION,
        "readiness_clearance_normalized_cap": READINESS_RADIUS_CAP,
        "readiness_floor_depth_fraction": READINESS_FLOOR_DEPTH_FRACTION,
        "readiness_tolerance": READINESS_TOLERANCE,
        "rim_object_height_fraction_min": RIM_HEIGHT_FRACTION_MIN,
        "schema": "surface-cavity-contract-v1",
        "selected_face_limit": SELECTED_FACE_LIMIT,
        "surface_proxy_max_ch_vertex": SURFACE_PROXY_MAX_CH_VERTEX,
        "surface_proxy_mcts_iterations": SURFACE_PROXY_MCTS_ITERATIONS,
        "surface_proxy_mcts_max_depth": SURFACE_PROXY_MCTS_MAX_DEPTH,
        "surface_proxy_mcts_nodes": SURFACE_PROXY_MCTS_NODES,
        "surface_proxy_preprocess_resolution": SURFACE_PROXY_PREPROCESS_RESOLUTION,
        "surface_proxy_resolution": SURFACE_PROXY_RESOLUTION,
        "surface_proxy_threshold": SURFACE_PROXY_THRESHOLD,
        "tag": "surface_cavity_candidate",
        "version": 1,
    }
    if record != expected:
        raise IntegrityError("surface cavity contract constants differ from v1")
    return record


def surface_cavity_contract_sha256(
    path: Path = SURFACE_CAVITY_CONTRACT_PATH,
) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _f64_bits(value: float) -> str:
    if not math.isfinite(value):
        raise ContractError("surface cavity evidence contains non-finite binary64")
    return struct.pack(">d", float(value)).hex()


def _bits_vector(values: Iterable[float]) -> list[str]:
    return [_f64_bits(float(value)) for value in values]


@dataclass(frozen=True, slots=True)
class CandidateFrame:
    frame_id: str
    label: str
    basis: np.ndarray
    minimum: np.ndarray
    extent: float

    def record(self) -> dict[str, object]:
        return {
            "basis_f64_be_bits": _bits_vector(self.basis.reshape(-1)),
            "extent_f64_be_bits": _f64_bits(self.extent),
            "frame_id": self.frame_id,
            "label": self.label,
            "minimum_f64_be_bits": _bits_vector(self.minimum),
        }

    def frame_to_surface(self, point: np.ndarray) -> np.ndarray:
        projected = self.minimum + np.asarray(point, dtype=np.float64) * self.extent
        return projected @ self.basis


@dataclass(frozen=True, slots=True)
class SurfaceCavityCandidate:
    candidate_id: str
    asset_id: str
    surface_equivalence_id: str
    frame: CandidateFrame
    center_cell_xy: tuple[int, int]
    floor: float
    spill: float
    aperture_inradius: float
    aperture_area_cells: int
    depth: float
    floor_face_set_sha256: str
    rim_face_set_sha256: str
    opening_mask_hex: str

    def record(self) -> dict[str, object]:
        return {
            "aperture_area_cells": self.aperture_area_cells,
            "aperture_inradius_f64_be_bits": _f64_bits(self.aperture_inradius),
            "asset_id": self.asset_id,
            "candidate_id": self.candidate_id,
            "center_cell_xy": list(self.center_cell_xy),
            "depth_f64_be_bits": _f64_bits(self.depth),
            "floor_f64_be_bits": _f64_bits(self.floor),
            "floor_face_set_sha256": self.floor_face_set_sha256,
            "frame": self.frame.record(),
            "opening_mask_hex": self.opening_mask_hex,
            "rim_face_set_sha256": self.rim_face_set_sha256,
            "schema": "surface-cavity-candidate-v1",
            "spill_f64_be_bits": _f64_bits(self.spill),
            "surface_equivalence_id": self.surface_equivalence_id,
            "tag": "surface_cavity_candidate",
        }


def _canonical_axis_sign(vector: np.ndarray) -> np.ndarray:
    result = np.asarray(vector, dtype=np.float64).copy()
    magnitudes = np.abs(result)
    pivot = int(np.flatnonzero(magnitudes == np.max(magnitudes))[0])
    if result[pivot] < 0.0:
        result *= -1.0
    return result


def _basis_for_up(up: np.ndarray) -> np.ndarray:
    up = np.asarray(up, dtype=np.float64)
    norm = float(np.linalg.norm(up))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ContractError("surface cavity frame has an invalid up direction")
    up = up / norm
    source_axes = np.eye(3, dtype=np.float64)
    dots = np.abs(source_axes @ up)
    reference = source_axes[int(np.flatnonzero(dots == np.min(dots))[0])]
    x = reference - float(reference @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    basis = np.ascontiguousarray(np.vstack((x, y, up)), dtype=np.float64)
    basis.setflags(write=False)
    return basis


def _orientation_rows(surface: GeneralSurface) -> tuple[tuple[str, np.ndarray], ...]:
    axes = np.eye(3, dtype=np.float64)
    proposed: list[tuple[str, np.ndarray]] = [
        (_FRAME_LABELS[0], axes[0]),
        (_FRAME_LABELS[1], -axes[0]),
        (_FRAME_LABELS[2], axes[1]),
        (_FRAME_LABELS[3], -axes[1]),
        (_FRAME_LABELS[4], axes[2]),
        (_FRAME_LABELS[5], -axes[2]),
    ]
    points = np.unique(surface.vertices_int, axis=0).astype(np.float64)
    centered = points - np.mean(points, axis=0)
    covariance = centered.T @ centered / max(len(centered), 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    tolerance = PCA_DEGENERACY_RELATIVE_TOLERANCE * max(
        abs(float(values[0])), 1e-30
    )
    for index in range(3):
        degenerate = (
            (index > 0 and abs(float(values[index - 1] - values[index])) <= tolerance)
            or (
                index + 1 < 3
                and abs(float(values[index] - values[index + 1])) <= tolerance
            )
        )
        if degenerate:
            continue
        axis = _canonical_axis_sign(vectors[:, index])
        proposed.append((_FRAME_LABELS[6 + 2 * index], axis))
        proposed.append((_FRAME_LABELS[7 + 2 * index], -axis))

    retained: list[tuple[str, np.ndarray]] = []
    for label, direction in proposed:
        unit = direction / np.linalg.norm(direction)
        if any(float(unit @ previous) >= DIRECTION_DUPLICATE_COSINE for _, previous in retained):
            continue
        retained.append((label, unit))
    return tuple(retained)


def build_candidate_frames(
    asset_id: str, surface: GeneralSurface
) -> tuple[CandidateFrame, ...]:
    points = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR
    result: list[CandidateFrame] = []
    for label, up in _orientation_rows(surface):
        basis = _basis_for_up(up)
        projected = points @ basis.T
        minimum = np.min(projected, axis=0)
        maximum = np.max(projected, axis=0)
        extent = float(np.max(maximum - minimum))
        if not math.isfinite(extent) or extent <= 0.0:
            continue
        payload = canonical_dumps(
            {
                "asset_id": asset_id,
                "basis": _bits_vector(basis.reshape(-1)),
                "extent": _f64_bits(extent),
                "label": label,
                "minimum": _bits_vector(minimum),
                "schema": "surface-cavity-frame-v1",
            }
        )
        frame_id = "scf_" + hashlib.sha256(payload).hexdigest()
        frozen_minimum = np.ascontiguousarray(minimum, dtype=np.float64)
        frozen_minimum.setflags(write=False)
        result.append(CandidateFrame(frame_id, label, basis, frozen_minimum, extent))
    return tuple(result)


def build_canonical_top_frame(
    asset_id: str, surface: GeneralSurface
) -> CandidateFrame:
    """Build the one decoder-canonical Z-up frame used by redesign-v1.

    The legacy detector intentionally searches axis and PCA alternatives.  The
    redesign contract does not: access is from +Z and cavity depth points toward
    -Z in the decoder's canonical coordinates.  Keeping this as a separate
    entry point avoids changing the legacy detector's behavior.
    """

    points = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR
    basis = _basis_for_up(np.asarray((0.0, 0.0, 1.0), dtype=np.float64))
    projected = points @ basis.T
    minimum = np.min(projected, axis=0)
    maximum = np.max(projected, axis=0)
    extent = float(np.max(maximum - minimum))
    if not math.isfinite(extent) or extent <= 0.0:
        raise ContractError("canonical top-down cavity frame has zero extent")
    label = "canonical_pos_z"
    payload = canonical_dumps(
        {
            "asset_id": asset_id,
            "basis": _bits_vector(basis.reshape(-1)),
            "extent": _f64_bits(extent),
            "label": label,
            "minimum": _bits_vector(minimum),
            "schema": "surface-cavity-frame-v1",
        }
    )
    frame_id = "scf_" + hashlib.sha256(payload).hexdigest()
    frozen_minimum = np.ascontiguousarray(minimum, dtype=np.float64)
    frozen_minimum.setflags(write=False)
    return CandidateFrame(frame_id, label, basis, frozen_minimum, extent)


def _raster_top_surface(
    coordinates: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize top Z with bounded vector batches instead of per-face grids."""

    tolerance = 1e-12
    triangles = np.asarray(coordinates[faces], dtype=np.float64)
    xy = triangles[:, :, :2]
    denominators = (
        (xy[:, 1, 1] - xy[:, 2, 1]) * (xy[:, 0, 0] - xy[:, 2, 0])
        + (xy[:, 2, 0] - xy[:, 1, 0]) * (xy[:, 0, 1] - xy[:, 2, 1])
    )
    lows = np.ceil(np.min(xy, axis=1) * GRID_SIZE - 0.5).astype(np.int64)
    highs = np.floor(np.max(xy, axis=1) * GRID_SIZE - 0.5).astype(np.int64)
    lows = np.maximum(lows, 0)
    highs = np.minimum(highs, GRID_SIZE - 1)
    valid_faces = np.flatnonzero(
        (np.abs(denominators) > tolerance)
        & np.all(highs >= lows, axis=1)
    )
    pair_limit = 1 << 20

    def pair_chunks():
        cell_batches: list[np.ndarray] = []
        face_batches: list[np.ndarray] = []
        pair_count = 0
        for face_ordinal in valid_faces:
            low = lows[face_ordinal]
            high = highs[face_ordinal]
            columns = np.arange(low[0], high[0] + 1, dtype=np.int64)
            rows = np.arange(low[1], high[1] + 1, dtype=np.int64)
            cells = (rows[:, None] * GRID_SIZE + columns[None, :]).reshape(-1)
            cell_batches.append(cells)
            face_batches.append(
                np.full(len(cells), face_ordinal, dtype=np.int64)
            )
            pair_count += len(cells)
            if pair_count >= pair_limit:
                yield np.concatenate(cell_batches), np.concatenate(face_batches)
                cell_batches.clear()
                face_batches.clear()
                pair_count = 0
        if pair_count:
            yield np.concatenate(cell_batches), np.concatenate(face_batches)

    def elevations(
        cell_ids: np.ndarray, face_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = (cell_ids % GRID_SIZE + 0.5) / GRID_SIZE
        y = (cell_ids // GRID_SIZE + 0.5) / GRID_SIZE
        face_xy = xy[face_ids]
        denominator = denominators[face_ids]
        first = (
            (face_xy[:, 1, 1] - face_xy[:, 2, 1])
            * (x - face_xy[:, 2, 0])
            + (face_xy[:, 2, 0] - face_xy[:, 1, 0])
            * (y - face_xy[:, 2, 1])
        ) / denominator
        second = (
            (face_xy[:, 2, 1] - face_xy[:, 0, 1])
            * (x - face_xy[:, 2, 0])
            + (face_xy[:, 0, 0] - face_xy[:, 2, 0])
            * (y - face_xy[:, 2, 1])
        ) / denominator
        third = 1.0 - first - second
        inside = (
            (first >= -tolerance)
            & (second >= -tolerance)
            & (third >= -tolerance)
        )
        retained_cells = cell_ids[inside]
        retained_faces = face_ids[inside]
        triangle = triangles[retained_faces]
        z = (
            first[inside] * triangle[:, 0, 2]
            + second[inside] * triangle[:, 1, 2]
            + third[inside] * triangle[:, 2, 2]
        )
        return retained_cells, retained_faces, z

    height = np.full(GRID_SIZE * GRID_SIZE, -np.inf, dtype=np.float64)
    for cell_ids, face_ids in pair_chunks():
        retained_cells, _, z = elevations(cell_ids, face_ids)
        np.maximum.at(height, retained_cells, z)

    owner_sentinel = np.iinfo(np.int64).max
    owner = np.full(GRID_SIZE * GRID_SIZE, owner_sentinel, dtype=np.int64)
    for cell_ids, face_ids in pair_chunks():
        retained_cells, retained_faces, z = elevations(cell_ids, face_ids)
        top = height[retained_cells]
        tied = np.abs(z - top) <= tolerance
        np.minimum.at(owner, retained_cells[tied], retained_faces[tied])
    owner[owner == owner_sentinel] = -1
    return height.reshape((GRID_SIZE, GRID_SIZE)), owner.reshape(
        (GRID_SIZE, GRID_SIZE)
    )


def _priority_fill(height: np.ndarray) -> np.ndarray:
    occupied = np.isfinite(height)
    filled = height.copy()
    visited = np.zeros_like(occupied)
    queue: list[tuple[float, int, int]] = []
    for row, column in np.argwhere(occupied):
        boundary = row in {0, GRID_SIZE - 1} or column in {0, GRID_SIZE - 1}
        if not boundary:
            boundary = any(
                not occupied[row + dr, column + dc]
                for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0))
            )
        if boundary:
            visited[row, column] = True
            heapq.heappush(queue, (float(height[row, column]), int(row), int(column)))
    while queue:
        level, row, column = heapq.heappop(queue)
        for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            next_row = row + dr
            next_column = column + dc
            if (
                not 0 <= next_row < GRID_SIZE
                or not 0 <= next_column < GRID_SIZE
                or visited[next_row, next_column]
                or not occupied[next_row, next_column]
            ):
                continue
            visited[next_row, next_column] = True
            next_level = max(level, float(height[next_row, next_column]))
            filled[next_row, next_column] = next_level
            heapq.heappush(queue, (next_level, next_row, next_column))
    return filled


def _face_set_digest(owner: np.ndarray, mask: np.ndarray, hashes: np.ndarray) -> str:
    ordinals = np.unique(owner[mask])
    ordinals = ordinals[ordinals >= 0]
    rows = hashes[ordinals] if len(ordinals) else np.empty((0, 2), dtype="<u8")
    return hashlib.sha256(np.ascontiguousarray(rows, dtype="<u8").tobytes()).hexdigest()


def _mask_hex(mask: np.ndarray) -> str:
    return np.packbits(mask.reshape(-1), bitorder="little").tobytes().hex()


def _frame_candidates(
    asset_id: str,
    surface: GeneralSurface,
    frame: CandidateFrame,
) -> list[SurfaceCavityCandidate]:
    points = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR
    projected = points @ frame.basis.T
    coordinates = (projected - frame.minimum) / frame.extent
    selected_faces = surface.faces[surface.detector_face_indices]
    height, owner = _raster_top_surface(coordinates, selected_faces)
    occupied = np.isfinite(height)
    occupied_count = int(np.count_nonzero(occupied))
    if occupied_count == 0:
        return []
    filled = _priority_fill(height)
    z_span = float(np.ptp(coordinates[:, 2]))
    if z_span <= 0.0:
        return []
    depth_grid = np.zeros_like(height)
    depth_grid[occupied] = filled[occupied] - height[occupied]
    deep = occupied & (depth_grid >= DEPTH_FRACTION_MIN * z_span)
    labels, count = ndimage.label(
        deep,
        structure=np.asarray(((0, 1, 0), (1, 1, 1), (0, 1, 0)), dtype=np.uint8),
    )
    footprint_rows, footprint_columns = np.nonzero(occupied)
    horizontal_span = max(
        (int(np.max(footprint_columns)) - int(np.min(footprint_columns)) + 1) / GRID_SIZE,
        (int(np.max(footprint_rows)) - int(np.min(footprint_rows)) + 1) / GRID_SIZE,
    )
    result: list[SurfaceCavityCandidate] = []
    for component_index in range(1, count + 1):
        component = labels == component_index
        area = int(np.count_nonzero(component))
        if area < OPENING_FOOTPRINT_FRACTION_MIN * occupied_count:
            continue
        distances = ndimage.distance_transform_cdt(component, metric="taxicab")
        inradius_cells = int(np.max(distances))
        if inradius_cells < OPENING_INRADIUS_CELLS_MIN:
            continue
        aperture_inradius = inradius_cells / GRID_SIZE
        if 2.0 * aperture_inradius < APERTURE_DIAMETER_FRACTION_MIN * horizontal_span:
            continue
        spill = float(np.median(filled[component]))
        floor = float(np.median(height[component]))
        depth = spill - floor
        if spill < RIM_HEIGHT_FRACTION_MIN * z_span or depth < DEPTH_FRACTION_MIN * z_span:
            continue
        centers = np.argwhere(distances == inradius_cells)
        center_row, center_column = (int(value) for value in centers[0])
        rim_mask = ndimage.binary_dilation(
            component,
            structure=np.asarray(((0, 1, 0), (1, 1, 1), (0, 1, 0)), dtype=np.uint8),
        ) & occupied & ~component
        floor_digest = _face_set_digest(
            owner, component, surface.detector_face_hashes
        )
        rim_digest = _face_set_digest(owner, rim_mask, surface.detector_face_hashes)
        base = {
            "aperture_area_cells": area,
            "aperture_inradius": _f64_bits(aperture_inradius),
            "asset_id": asset_id,
            "center_cell_xy": [center_column, center_row],
            "depth": _f64_bits(depth),
            "floor": _f64_bits(floor),
            "floor_face_set_sha256": floor_digest,
            "frame_id": frame.frame_id,
            "opening_mask_hex": _mask_hex(component),
            "rim_face_set_sha256": rim_digest,
            "schema": "surface-cavity-candidate-id-v1",
            "spill": _f64_bits(spill),
            "surface_equivalence_id": surface.surface_equivalence_id,
        }
        candidate_id = "sc_" + hashlib.sha256(canonical_dumps(base)).hexdigest()
        result.append(
            SurfaceCavityCandidate(
                candidate_id=candidate_id,
                asset_id=asset_id,
                surface_equivalence_id=surface.surface_equivalence_id,
                frame=frame,
                center_cell_xy=(center_column, center_row),
                floor=floor,
                spill=spill,
                aperture_inradius=aperture_inradius,
                aperture_area_cells=area,
                depth=depth,
                floor_face_set_sha256=floor_digest,
                rim_face_set_sha256=rim_digest,
                opening_mask_hex=base["opening_mask_hex"],
            )
        )
    return result


def detect_surface_cavities(
    asset_id: str, surface: GeneralSurface
) -> tuple[SurfaceCavityCandidate, ...]:
    """Return at most four deterministic geometry-only upper basin proposals."""

    load_surface_cavity_contract()
    rows: list[SurfaceCavityCandidate] = []
    for frame in build_candidate_frames(asset_id, surface):
        rows.extend(_frame_candidates(asset_id, surface, frame))
    rows.sort(
        key=lambda row: (
            -row.aperture_area_cells,
            -row.depth,
            row.candidate_id.encode("ascii"),
        )
    )
    return tuple(rows[:CANDIDATE_LIMIT])


def detect_canonical_top_cavities(
    asset_id: str, surface: GeneralSurface
) -> tuple[SurfaceCavityCandidate, ...]:
    """Detect only +Z-accessible, -Z-deepening upper basins.

    This is the redesign-v1 unary ``can_contain`` detector.  It deliberately
    performs no PCA, side-axis, or inverted-axis search.
    """

    load_surface_cavity_contract()
    rows = _frame_candidates(asset_id, surface, build_canonical_top_frame(asset_id, surface))
    rows.sort(
        key=lambda row: (
            -row.aperture_area_cells,
            -row.depth,
            row.candidate_id.encode("ascii"),
        )
    )
    return tuple(rows[:CANDIDATE_LIMIT])


def expanded_part_intersects_segment(
    equations: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    *,
    tolerance: float = READINESS_TOLERANCE,
) -> bool:
    """Closed interval clip against a conservative radius-expanded convex part."""

    equations = np.asarray(equations, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if (
        equations.ndim != 2
        or equations.shape[1:] != (4,)
        or p0.shape != (3,)
        or p1.shape != (3,)
        or not np.isfinite(equations).all()
        or not np.isfinite(p0).all()
        or not np.isfinite(p1).all()
        or not math.isfinite(radius)
        or radius <= 0.0
        or not math.isfinite(tolerance)
        or tolerance < 0.0
    ):
        raise ContractError("invalid positive-clearance interval input")
    direction = p1 - p0
    lower = 0.0
    upper = 1.0
    for equation in equations:
        normal = equation[:3]
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 0.0:
            raise ContractError("proxy halfspace has a zero normal")
        coefficient = float(normal @ direction)
        bound = (radius + tolerance) * normal_norm - float(
            normal @ p0 + equation[3]
        )
        if coefficient == 0.0:
            if bound < 0.0:
                return False
            continue
        endpoint = bound / coefficient
        if coefficient > 0.0:
            upper = min(upper, endpoint)
        else:
            lower = max(lower, endpoint)
        if lower > upper:
            return False
    return lower <= upper


def _readiness_geometry(
    candidate: SurfaceCavityCandidate,
) -> tuple[float, np.ndarray, np.ndarray]:
    column, row = candidate.center_cell_xy
    center = np.asarray(
        ((column + 0.5) / GRID_SIZE, (row + 0.5) / GRID_SIZE),
        dtype=np.float64,
    )
    radius = min(
        READINESS_RADIUS_FRACTION * candidate.aperture_inradius,
        READINESS_RADIUS_CAP,
    )
    depth = candidate.spill - candidate.floor
    p0_frame = np.asarray((center[0], center[1], candidate.spill + radius))
    p1_frame = np.asarray(
        (
            center[0],
            center[1],
            candidate.floor + READINESS_FLOOR_DEPTH_FRACTION * depth,
        )
    )
    return radius, p0_frame, p1_frame


def readiness_witness_record(
    candidate: SurfaceCavityCandidate,
    *,
    scale_bin_index: int,
    proxy_hash: str,
) -> dict[str, object]:
    """Bind the approved normalized swept-sphere witness to one scale row."""

    if not 0 <= scale_bin_index < len(SCALE_BINS):
        raise ContractError("surface cavity witness scale index is invalid")
    if not isinstance(proxy_hash, str) or len(proxy_hash) != 64:
        raise ContractError("surface cavity witness proxy hash is invalid")
    radius, p0_frame, p1_frame = _readiness_geometry(candidate)
    identity = {
        "candidate_id": candidate.candidate_id,
        "frame_id": candidate.frame.frame_id,
        "p0_f64_be_bits": _bits_vector(p0_frame),
        "p1_f64_be_bits": _bits_vector(p1_frame),
        "proxy_hash": proxy_hash,
        "radius_f64_be_bits": _f64_bits(radius),
        "scale_bin_index": scale_bin_index,
        "schema": "surface-cavity-readiness-witness-id-v1",
        "tolerance_f64_be_bits": _f64_bits(READINESS_TOLERANCE),
    }
    return {
        **identity,
        "schema": "surface-cavity-readiness-witness-v1",
        "witness_id": "scrw_" + hashlib.sha256(canonical_dumps(identity)).hexdigest(),
    }


def candidate_proxy_ready(candidate: SurfaceCavityCandidate, proxy: Any) -> bool:
    """Conservatively prove a positive-radius entrance corridor in one proxy."""

    if not getattr(proxy, "valid", False) or not getattr(proxy, "proxy_hash", None):
        return False
    radius, p0_frame, p1_frame = _readiness_geometry(candidate)
    p0 = candidate.frame.frame_to_surface(p0_frame)
    p1 = candidate.frame.frame_to_surface(p1_frame)
    radius_surface = radius * candidate.frame.extent
    tolerance_surface = READINESS_TOLERANCE * candidate.frame.extent
    return not any(
        expanded_part_intersects_segment(
            part.equations,
            p0,
            p1,
            radius_surface,
            tolerance=tolerance_surface,
        )
        for part in proxy.parts
    )


def surface_cavity_record(
    asset_id: str,
    surface: GeneralSurface,
    candidates: tuple[SurfaceCavityCandidate, ...],
    *,
    proxy: Any | None,
    proxy_authority: str | None,
) -> dict[str, object]:
    if proxy_authority not in {None, "strict_coacd_v1", "surface_coacd_v1"}:
        raise ContractError("surface cavity proxy authority is invalid")
    if (proxy is None) is not (proxy_authority is None):
        raise ContractError("surface cavity proxy and authority disagree")
    ready_candidates = tuple(
        row
        for row in candidates
        if proxy is not None and candidate_proxy_ready(row, proxy)
    )
    ready_ids = frozenset(row.candidate_id for row in ready_candidates)
    if ready_candidates:
        readiness_reason = None
    elif not candidates:
        readiness_reason = "no_candidate"
    elif proxy is None:
        readiness_reason = "proxy_not_attempted"
    elif not proxy.valid:
        readiness_reason = "proxy_invalid"
    else:
        readiness_reason = "positive_clearance_blocked"
    scale_rows = [
        {
            "candidate_ids": [
                row.candidate_id for row in candidates if row.candidate_id in ready_ids
            ],
            "eligible": bool(ready_ids),
            "proxy_hash": None if proxy is None else proxy.proxy_hash,
            "reason": readiness_reason,
            "scale_bin_index": index,
            "schema": "surface-cavity-readiness-v1",
            "tag": "cavity_simulation_ready",
            "witnesses": [
                readiness_witness_record(
                    row,
                    scale_bin_index=index,
                    proxy_hash=proxy.proxy_hash,
                )
                for row in ready_candidates
            ],
        }
        for index, _ in enumerate(SCALE_BINS)
    ]
    return {
        "asset_id": asset_id,
        "candidate_count": len(candidates),
        "candidates": [row.record() for row in candidates],
        "detector_contract_sha256": surface_cavity_contract_sha256(),
        "eligible": bool(candidates),
        "face_selection_count": len(surface.detector_face_indices),
        "face_selection_truncated": surface.retained_face_count > SELECTED_FACE_LIMIT,
        "quota_object_id": surface.surface_equivalence_id,
        "readiness_proxy": {
            "authority": proxy_authority,
            "failure_reason": None if proxy is None else proxy.reason,
            "part_count": 0 if proxy is None else proxy.part_count,
            "proxy_hash": None if proxy is None else proxy.proxy_hash,
            "valid": False if proxy is None else proxy.valid,
        },
        "reason": None if candidates else "no_upper_concavity",
        "scale_rows": scale_rows,
        "schema": "surface-cavity-tag-v1",
        "surface_equivalence_id": surface.surface_equivalence_id,
        "tag": "surface_cavity_candidate",
    }


__all__ = [
    "CandidateFrame",
    "SurfaceCavityCandidate",
    "SURFACE_CAVITY_CONTRACT_PATH",
    "build_candidate_frames",
    "candidate_proxy_ready",
    "detect_surface_cavities",
    "expanded_part_intersects_segment",
    "load_surface_cavity_contract",
    "readiness_witness_record",
    "surface_cavity_contract_sha256",
    "surface_cavity_record",
]
