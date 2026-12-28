"""Map an original (textured) source asset onto COMOB-v3 scene coordinates.

The materialized cache stores a *canonical* surface, not the source mesh: degenerate
faces are dropped, only referenced vertices are kept and reindexed, the result is
centred on its own AABB, uniformly scaled so the largest extent is exactly 1, and
rounded onto a 1e-9 grid.  None of that is a signed-axis permutation, so searching
for one against an appearance mesh cannot succeed in general.

Consumers that need appearance (materials, UVs, textures) should canonicalize the
source mesh with the *same* routine the pipeline used - re-exported here - and then
confirm the correspondence with the recorded ``surface_id``, which is the content
hash of that canonical mesh.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from comob_v2.tags.general import GRID_DENOMINATOR, _canonical_surface

from .v2_bridge import rotation_matrix


__all__ = [
    "CanonicalSurface",
    "canonicalize_source_mesh",
    "matches_surface_id",
    "place_in_scene",
]


class CanonicalSurface:
    """Canonical surface plus the map back to the caller's source vertices.

    ``vertices`` is the canonical mesh in the same space as the cached
    ``surface_vertices``: centred at the origin with a maximum extent of 1.
    ``source_vertex_indices`` gives, for each canonical vertex, the row it came
    from in the caller's array - use it to carry per-vertex attributes such as
    UVs or colours across.  ``source_face_indices`` does the same for faces, so
    per-face material assignments survive the drop of degenerate triangles.
    """

    __slots__ = (
        "vertices",
        "faces",
        "surface_id",
        "source_vertex_indices",
        "source_face_indices",
        "center",
        "extent",
    )

    def __init__(
        self,
        *,
        vertices: np.ndarray,
        faces: np.ndarray,
        surface_id: str,
        source_vertex_indices: np.ndarray,
        source_face_indices: np.ndarray,
        center: np.ndarray,
        extent: float,
    ) -> None:
        self.vertices = vertices
        self.faces = faces
        self.surface_id = surface_id
        self.source_vertex_indices = source_vertex_indices
        self.source_face_indices = source_face_indices
        self.center = center
        self.extent = extent


def canonicalize_source_mesh(
    vertices: np.ndarray, faces: np.ndarray
) -> CanonicalSurface:
    """Canonicalize a source mesh exactly as the tagging pipeline did.

    ``vertices`` is (N, 3) float and ``faces`` is (M, 3) integer, in whatever
    units and origin the source file uses; the canonical form is invariant to
    both.  It is *not* invariant to rotation, so bake any scene-graph node
    transforms into ``vertices`` before calling.
    """

    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must be (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must be (M, 3)")

    surface = _canonical_surface(vertices, faces)
    canonical = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR

    # Recover the source rows behind the canonical mesh.  The pipeline keeps the
    # referenced vertices in ascending source order, so matching the retained
    # faces back to the source is a direct lookup.
    retained_faces = np.asarray(surface.faces, dtype=np.int64)
    canonical_count = len(canonical)
    source_vertex_indices = np.full(canonical_count, -1, dtype=np.int64)
    source_face_indices = np.full(len(retained_faces), -1, dtype=np.int64)

    keys = _face_keys(faces)
    lookup: dict[tuple[int, int, int], int] = {}
    for index, key in enumerate(keys):
        lookup.setdefault(key, index)

    referenced = _referenced_source_vertices(vertices, faces, surface)
    if len(referenced) == canonical_count:
        source_vertex_indices = referenced
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[referenced] = np.arange(canonical_count, dtype=np.int64)
        for position, face in enumerate(retained_faces):
            source_face = tuple(int(value) for value in referenced[face])
            source_face_indices[position] = lookup.get(
                _normalize_key(source_face), -1
            )

    minimum = canonical.min(axis=0)
    maximum = canonical.max(axis=0)
    return CanonicalSurface(
        vertices=canonical,
        faces=retained_faces.astype(np.int64),
        surface_id=surface.surface_equivalence_id,
        source_vertex_indices=source_vertex_indices,
        source_face_indices=source_face_indices,
        center=(minimum + maximum) * 0.5,
        extent=float(np.max(maximum - minimum)),
    )


def _face_keys(faces: np.ndarray) -> list[tuple[int, int, int]]:
    return [_normalize_key(tuple(int(v) for v in face)) for face in faces]


def _normalize_key(face: tuple[int, ...]) -> tuple[int, int, int]:
    ordered = tuple(sorted(face))
    return (ordered[0], ordered[1], ordered[2])


def _referenced_source_vertices(
    vertices: np.ndarray, faces: np.ndarray, surface: Any
) -> np.ndarray:
    """Reproduce the pipeline's retained-vertex set in ascending source order."""

    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 0] != faces[:, 2])
        & (faces[:, 1] != faces[:, 2])
    )
    candidate = faces if np.all(distinct) else faces[distinct]
    referenced = np.unique(candidate.reshape(-1))
    if len(referenced) == len(surface.vertices_int):
        return referenced.astype(np.int64)
    # Faces can also be dropped for zero area, before and after gridding; in that
    # case the caller gets an empty attribute map rather than a wrong one.
    return np.empty(0, dtype=np.int64)


def matches_surface_id(surface: CanonicalSurface, surface_id: str) -> bool:
    """True when the canonicalized source is the surface the scene refers to."""

    return surface.surface_id == surface_id


def place_in_scene(
    canonical_vertices: np.ndarray, object_record: dict[str, Any]
) -> np.ndarray:
    """Apply one scene record's final pose to canonical vertices.

    ``object_record`` is an entry of a scene's ``objects`` list.  The order is
    scale, then rotation, then translation - the same order the runner used when
    it wrote the pose.
    """

    vertices = np.ascontiguousarray(canonical_vertices, dtype=np.float64)
    scale = float(object_record["scale_m"])
    quaternion: Iterable[float] = object_record["quaternion_wxyz"]
    position = np.asarray(object_record["position_xyz_m"], dtype=np.float64)
    return vertices * scale @ rotation_matrix(quaternion).T + position
