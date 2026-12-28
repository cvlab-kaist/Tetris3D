"""Canonical integer-grid closed solids for the C2 core."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import struct
from typing import Iterable

import numpy as np

from comob_v2.contracts.errors import CanonicalizationError
from comob_v2.contracts.hashing import Bytes, H, U64


GRID_DENOMINATOR = 1_000_000_000
MAX_COMPONENTS = 64
MIN_VOLUME6_INTEGER = 6 * 10**19  # 6 * 1e-8 * GRID_DENOMINATOR**3


class AssetRejected(CanonicalizationError):
    """A mesh failed one named C2 geometry rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _reject(code: str, message: str) -> None:
    raise AssetRejected(code, message)


@dataclass(frozen=True, slots=True)
class CanonicalSolid:
    asset_id: str
    vertices_int: np.ndarray
    faces: np.ndarray
    component_ids: np.ndarray
    component_volume6: tuple[int, ...]
    source_center: tuple[float, float, float]
    source_extent: float
    removed_degenerate_faces: int
    removed_duplicate_faces: int

    def __post_init__(self) -> None:
        vertices = np.ascontiguousarray(self.vertices_int, dtype="<i8")
        faces = np.ascontiguousarray(self.faces, dtype="<u4")
        components = np.ascontiguousarray(self.component_ids, dtype="<u4")
        if vertices.ndim != 2 or vertices.shape[1:] != (3,):
            raise CanonicalizationError("canonical vertices must have shape (N,3)")
        if faces.ndim != 2 or faces.shape[1:] != (3,) or len(components) != len(faces):
            raise CanonicalizationError("canonical face/component arrays are invalid")
        vertices.setflags(write=False)
        faces.setflags(write=False)
        components.setflags(write=False)
        object.__setattr__(self, "vertices_int", vertices)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "component_ids", components)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices_int)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def component_count(self) -> int:
        return len(self.component_volume6)


def _cyclic_min_faces(faces: np.ndarray) -> np.ndarray:
    result = np.empty_like(faces)
    positions = np.argmin(faces, axis=1)
    for position in range(3):
        mask = positions == position
        if np.any(mask):
            result[mask] = faces[mask][:, (position, (position + 1) % 3, (position + 2) % 3)]
    return result


def _triangle_cross(vertices: np.ndarray, face: np.ndarray) -> tuple[int, int, int]:
    a = vertices[int(face[0])]
    b = vertices[int(face[1])]
    c = vertices[int(face[2])]
    ab = tuple(int(b[index]) - int(a[index]) for index in range(3))
    ac = tuple(int(c[index]) - int(a[index]) for index in range(3))
    return (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )


def _raw_triangle_is_degenerate(vertices: np.ndarray, face: np.ndarray) -> bool:
    """Return whether one source-space triangle has exactly zero area."""

    a_index, b_index, c_index = (int(value) for value in face)
    if len({a_index, b_index, c_index}) != 3:
        return True
    a = vertices[a_index]
    b = vertices[b_index]
    c = vertices[c_index]
    ab = tuple(float(b[index]) - float(a[index]) for index in range(3))
    ac = tuple(float(c[index]) - float(a[index]) for index in range(3))
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    return cross == (0.0, 0.0, 0.0)


def _volume6(vertices: np.ndarray, faces: np.ndarray, face_ids: Iterable[int]) -> int:
    total = 0
    for face_id in face_ids:
        face = faces[face_id]
        a = tuple(int(value) for value in vertices[int(face[0])])
        b = tuple(int(value) for value in vertices[int(face[1])])
        c = tuple(int(value) for value in vertices[int(face[2])])
        total += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
    return total


def _orient_and_components(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edge_rows: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face_id, face in enumerate(faces):
        a, b, c = (int(value) for value in face)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = (min(start, end), max(start, end))
            direction = 1 if start < end else -1
            edge_rows.setdefault(edge, []).append((face_id, direction))
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(len(faces))]
    if any(len(rows) > 2 for rows in edge_rows.values()):
        _reject("geometry_nonmanifold", "canonical mesh has a nonmanifold edge")
    if any(len(rows) < 2 for rows in edge_rows.values()):
        _reject("geometry_open", "canonical mesh has a boundary edge")
    for edge in sorted(edge_rows):
        rows = edge_rows[edge]
        if len(rows) != 2:
            _reject("geometry_nonmanifold", "canonical mesh has a nonmanifold edge")
        (first, first_direction), (second, second_direction) = rows
        flip_relation = int(first_direction == second_direction)
        adjacency[first].append((second, flip_relation))
        adjacency[second].append((first, flip_relation))

    parity = np.full(len(faces), -1, dtype=np.int8)
    component = np.full(len(faces), -1, dtype=np.int64)
    component_count = 0
    for seed in range(len(faces)):
        if parity[seed] >= 0:
            continue
        parity[seed] = 0
        component[seed] = component_count
        queue: deque[int] = deque((seed,))
        while queue:
            current = queue.popleft()
            for neighbor, relation in sorted(adjacency[current]):
                expected = int(parity[current]) ^ relation
                if parity[neighbor] < 0:
                    parity[neighbor] = expected
                    component[neighbor] = component_count
                    queue.append(neighbor)
                elif int(parity[neighbor]) != expected:
                    _reject("geometry_winding_conflict", "closed mesh is not consistently orientable")
        component_count += 1
        if component_count > MAX_COMPONENTS:
            _reject("geometry_component_cap", "canonical mesh has more than 64 components")
    oriented = faces.copy()
    flip = parity == 1
    oriented[flip] = oriented[flip][:, (0, 2, 1)]
    return oriented, component


def _geometry_digest(vertices: np.ndarray, faces: np.ndarray, component_ids: np.ndarray) -> str:
    q_bytes = struct.pack(">QQ", 1, GRID_DENOMINATOR)
    digest = H(
        "asset-geometry-core-v1",
        Bytes(q_bytes),
        U64(len(vertices)),
        Bytes(np.asarray(vertices, dtype="<i8").tobytes(order="C")),
        U64(len(faces)),
        Bytes(np.asarray(faces, dtype="<u4").tobytes(order="C")),
        U64(int(component_ids.max()) + 1),
        Bytes(np.asarray(component_ids, dtype="<u4").tobytes(order="C")),
    )
    return digest.hex()


def canonicalize_mesh(vertices: np.ndarray, faces: np.ndarray) -> CanonicalSolid:
    """Normalize, close, orient, and content-address one triangle mesh."""

    raw_vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces, dtype=np.int64)
    if raw_vertices.ndim != 2 or raw_vertices.shape[1:] != (3,) or not len(raw_vertices):
        _reject("geometry_empty", "vertices must have shape (N,3)")
    if raw_faces.ndim != 2 or raw_faces.shape[1:] != (3,) or not len(raw_faces):
        _reject("geometry_empty", "faces must have shape (M,3)")
    if not np.isfinite(raw_vertices).all():
        _reject("geometry_nonfinite", "vertices contain non-finite values")
    if np.any(raw_faces < 0) or np.any(raw_faces >= len(raw_vertices)):
        _reject("geometry_index_invalid", "face index is outside the vertex array")

    # A face which will be removed cannot contribute an AABB-only vertex. Start
    # with exact source-space degenerates, then repeat if quantization collapses
    # another face; each repeat normalizes only the still-retained surface.
    raw_degenerate = np.fromiter(
        (_raw_triangle_is_degenerate(raw_vertices, face) for face in raw_faces),
        dtype=bool,
        count=len(raw_faces),
    )
    removed_degenerate = int(np.count_nonzero(raw_degenerate))
    active_faces = raw_faces[~raw_degenerate]
    if not len(active_faces):
        _reject("geometry_degenerate", "all faces are degenerate in source space")

    while True:
        referenced = np.unique(active_faces.reshape(-1))
        old_to_referenced = np.full(len(raw_vertices), -1, dtype=np.int64)
        old_to_referenced[referenced] = np.arange(len(referenced), dtype=np.int64)
        surface_vertices = raw_vertices[referenced]
        surface_faces = old_to_referenced[active_faces]

        minimum = np.min(surface_vertices, axis=0)
        maximum = np.max(surface_vertices, axis=0)
        center = (minimum + maximum) * 0.5
        extent = float(np.max(maximum - minimum))
        if not np.isfinite(extent) or extent <= 0.0:
            _reject("geometry_zero_extent", "mesh has zero maximum extent")
        scaled = (surface_vertices - center) * (GRID_DENOMINATOR / extent)
        if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) > np.iinfo(np.int64).max:
            _reject("geometry_integer_range", "normalized vertex is outside int64")
        grid = np.rint(scaled).astype(np.int64)
        unique_vertices, inverse = np.unique(grid, axis=0, return_inverse=True)
        remapped = inverse[surface_faces]

        grid_degenerate = np.fromiter(
            (
                len({int(face[0]), int(face[1]), int(face[2])}) != 3
                or _triangle_cross(unique_vertices, face) == (0, 0, 0)
                for face in remapped
            ),
            dtype=bool,
            count=len(remapped),
        )
        collapsed_count = int(np.count_nonzero(grid_degenerate))
        if not collapsed_count:
            break
        removed_degenerate += collapsed_count
        active_faces = active_faces[~grid_degenerate]
        if not len(active_faces):
            _reject("geometry_degenerate", "all faces collapse on the canonical grid")

    retained_faces = _cyclic_min_faces(np.asarray(remapped, dtype=np.int64))
    unique_faces = np.unique(retained_faces, axis=0)
    removed_duplicate = len(retained_faces) - len(unique_faces)
    orientationless = np.sort(unique_faces, axis=1)
    _, orientation_counts = np.unique(orientationless, axis=0, return_counts=True)
    if np.any(orientation_counts > 1):
        _reject("geometry_opposite_duplicate", "opposite-oriented duplicate faces are forbidden")

    # Degenerate-face deletion can orphan vertices which were referenced in
    # the raw index buffer. Compact once more so the hash covers only the final
    # retained triangle surface.
    surface_vertices = np.unique(unique_faces.reshape(-1))
    old_to_surface = np.full(len(unique_vertices), -1, dtype=np.int64)
    old_to_surface[surface_vertices] = np.arange(len(surface_vertices), dtype=np.int64)
    unique_vertices = unique_vertices[surface_vertices]
    unique_faces = _cyclic_min_faces(old_to_surface[unique_faces])

    oriented, components = _orient_and_components(unique_faces)
    positive_volumes: list[int] = []
    for component_id in range(int(components.max()) + 1):
        face_ids = np.flatnonzero(components == component_id)
        volume6 = _volume6(unique_vertices, oriented, face_ids)
        if volume6 == 0:
            _reject("geometry_zero_volume", "closed component has zero signed volume")
        if volume6 < 0:
            oriented[face_ids] = oriented[face_ids][:, (0, 2, 1)]
            volume6 = -volume6
        positive_volumes.append(volume6)
    if sum(positive_volumes) < MIN_VOLUME6_INTEGER:
        _reject("geometry_volume_too_small", "canonical material volume is below 1e-8")

    oriented = _cyclic_min_faces(oriented)
    component_keys = [
        min(tuple(int(value) for value in oriented[index]) for index in np.flatnonzero(components == component_id))
        for component_id in range(len(positive_volumes))
    ]
    component_order = sorted(range(len(positive_volumes)), key=lambda value: component_keys[value])
    component_rank = {old: new for new, old in enumerate(component_order)}
    ranked_components = np.asarray([component_rank[int(value)] for value in components], dtype=np.int64)
    ranked_volumes = tuple(positive_volumes[old] for old in component_order)
    order = np.lexsort((oriented[:, 2], oriented[:, 1], oriented[:, 0]))
    canonical_faces = oriented[order]
    canonical_components = ranked_components[order]
    geometry_hash = _geometry_digest(unique_vertices, canonical_faces, canonical_components)
    return CanonicalSolid(
        asset_id="a_" + geometry_hash,
        vertices_int=unique_vertices,
        faces=canonical_faces,
        component_ids=canonical_components,
        component_volume6=ranked_volumes,
        source_center=tuple(float(value) for value in center),
        source_extent=extent,
        removed_degenerate_faces=removed_degenerate,
        removed_duplicate_faces=removed_duplicate,
    )
