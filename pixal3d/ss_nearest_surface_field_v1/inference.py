"""Inference-side relation tensor builder for nearest-surface SS control."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

import numpy as np

from .config import SSNearestSurfaceFieldSpec
from .geometry import GRID_RESOLUTION, NearestSurfaceField
from .geometry import (
    _PreparedTriangles,
    _local_floor_plane,
    _transform_points,
    _validate_affine,
    build_nearest_surface_field,
)
from .relation import build_nearest_surface_relation_field


class SSNearestSurfaceFieldInferenceError(ValueError):
    """Raised when live world meshes cannot satisfy the training field ABI."""


def build_nearest_surface_field_from_world_meshes(
    *,
    spec: SSNearestSurfaceFieldSpec,
    scene_meshes: Sequence[object],
    target_instance_id: int,
    object_id_by_instance: Mapping[int, str],
    local_to_world: np.ndarray,
    floor_z_world: float | None,
    include_audit_geometry: bool = False,
    allow_missing_target_mesh: bool = False,
) -> NearestSurfaceField:
    """Build the training-identical R16 field from live world-space meshes.

    Only source decoding differs from the dataset adapter: live inference
    already owns validated world vertices/faces.  Exact nearest-triangle
    queries, tie-breaking, T-uSDF truncation, directions, and normals all
    delegate to :func:`build_nearest_surface_field`, the training kernel.
    """

    if not isinstance(spec, SSNearestSurfaceFieldSpec):
        raise TypeError("spec must be SSNearestSurfaceFieldSpec")
    if (
        isinstance(target_instance_id, bool)
        or not isinstance(target_instance_id, int)
        or target_instance_id <= 0
    ):
        raise SSNearestSurfaceFieldInferenceError(
            "target_instance_id must be a positive integer"
        )
    if not isinstance(include_audit_geometry, bool):
        raise TypeError("include_audit_geometry must be bool")
    transform = _validate_affine(local_to_world, label="local_to_world")
    world_to_local = np.linalg.inv(transform)
    rows = []
    seen_labels: set[int] = set()
    for mesh in scene_meshes:
        label = getattr(mesh, "instance_id", None)
        if (
            isinstance(label, bool)
            or not isinstance(label, int)
            or label <= 0
            or label in seen_labels
        ):
            raise SSNearestSurfaceFieldInferenceError(
                "scene mesh instance labels must be unique positive integers"
            )
        seen_labels.add(label)
        if label != target_instance_id:
            rows.append((label, mesh))
    if target_instance_id not in seen_labels and not allow_missing_target_mesh:
        raise SSNearestSurfaceFieldInferenceError(
            "target instance is absent from live mesh inventory"
        )
    mapping = {int(key): str(value) for key, value in object_id_by_instance.items()}
    if set(mapping) != seen_labels or any(not value for value in mapping.values()):
        raise SSNearestSurfaceFieldInferenceError(
            "object ID mapping differs from live mesh inventory"
        )

    triangle_rows: list[np.ndarray] = []
    source_rows: list[np.ndarray] = []
    face_rows: list[np.ndarray] = []
    source_ids: list[str] = []
    available = 0
    unavailable = 0
    input_faces = 0
    dropped_faces = 0
    for ordinal, (label, mesh) in enumerate(rows):
        source_ids.append(f"{ordinal:06d}:{label}:{mapping[label]}")
        vertices = np.asarray(getattr(mesh, "vertices_world", None))
        faces = np.asarray(getattr(mesh, "faces", None))
        if (
            vertices.ndim != 2
            or vertices.shape[1:] != (3,)
            or faces.ndim != 2
            or faces.shape[1:] != (3,)
            or faces.dtype.kind not in "iu"
        ):
            unavailable += 1
            continue
        input_faces += int(len(faces))
        original = np.arange(len(faces), dtype=np.int64)
        valid = np.all(faces >= 0, axis=1) & np.all(faces < len(vertices), axis=1)
        if len(vertices):
            referenced = vertices[np.clip(faces, 0, len(vertices) - 1)]
            valid &= np.isfinite(referenced).all(axis=(1, 2))
        else:
            valid[:] = False
        dropped_faces += int((~valid).sum())
        faces = np.ascontiguousarray(faces[valid], dtype=np.int64)
        original = np.ascontiguousarray(original[valid])
        if not len(faces):
            unavailable += 1
            continue
        vertices_local = _transform_points(vertices, world_to_local)
        triangles = np.ascontiguousarray(vertices_local[faces])
        raw_normal = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        usable = np.isfinite(triangles).all(axis=(1, 2)) & (
            np.linalg.norm(raw_normal, axis=1) > 1.0e-15
        )
        dropped_faces += int((~usable).sum())
        triangles = np.ascontiguousarray(triangles[usable])
        original = np.ascontiguousarray(original[usable])
        if not len(triangles):
            unavailable += 1
            continue
        available += 1
        triangle_rows.append(triangles)
        source_rows.append(np.full(len(triangles), ordinal, dtype=np.int32))
        face_rows.append(original)
    prepared = _PreparedTriangles(
        triangles=(
            np.ascontiguousarray(np.concatenate(triangle_rows))
            if triangle_rows
            else np.zeros((0, 3, 3), dtype=np.float64)
        ),
        source_ordinals=(
            np.ascontiguousarray(np.concatenate(source_rows))
            if source_rows
            else np.zeros(0, dtype=np.int32)
        ),
        face_indices=(
            np.ascontiguousarray(np.concatenate(face_rows))
            if face_rows
            else np.zeros(0, dtype=np.int64)
        ),
        source_ids=tuple(source_ids),
        source_count=len(rows),
        available_source_count=available,
        unavailable_source_count=unavailable,
        input_face_count=input_faces,
        dropped_face_count=dropped_faces,
    )
    floor = (
        None
        if floor_z_world is None
        else _local_floor_plane(transform, float(floor_z_world))
    )
    # Reuse the training BVH for dense context. A support quad alone does
    # not justify building an index or compiling a second query kernel.
    query = None
    if len(prepared.triangles) > GRID_RESOLUTION**3:
        from ..ss_ordered.bvh import query_bvh

        query = query_bvh
    field = build_nearest_surface_field(
        triangle_query=query,
        spec=spec,
        prepared=prepared,
        floor_plane_local=floor,
    )
    if include_audit_geometry:
        return field
    return replace(
        field,
        source_triangles=np.zeros((0, 3, 3), dtype=np.float32),
        source_triangle_ordinals=np.zeros(0, dtype=np.int32),
        source_triangle_face_indices=np.zeros(0, dtype=np.int64),
    )


def build_nearest_surface_relation_inference_tensors(
    *,
    field: NearestSurfaceField,
    relation_by_object_id: Mapping[str, int | str],
) -> dict[str, np.ndarray]:
    """Return full-vocabulary relation tensors aligned to an existing field.

    This successor API intentionally does not call the legacy
    ``onto_support``-only exact-floor inference builder.  It accepts all fixed
    names: ``none``, ``onto``, ``contact``, ``contain``, and ``lean``.
    """
    relation = build_nearest_surface_relation_field(
        field=field,
        relation_by_object_id=relation_by_object_id,
    )
    shape = (GRID_RESOLUTION,) * 3
    return {
        "physical_attribute_ids": relation.ids.reshape(shape).copy(),
        "physical_attribute_valid_mask": relation.valid_mask.reshape(
            shape
        ).copy(),
    }


__all__ = [
    "SSNearestSurfaceFieldInferenceError",
    "build_nearest_surface_field_from_world_meshes",
    "build_nearest_surface_relation_inference_tensors",
]
