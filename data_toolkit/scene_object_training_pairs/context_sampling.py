"""Deterministic full-triangle context surface sampling near a target cube."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from data_toolkit.object_level_scene_preprocessing.contracts import (
    ContextSurfaceInput,
)
from pixal3d.utils.adaptive_scene_conditioning_contract import (
    canonical_json_bytes,
)

from .three_d_front import DecodedWorldMesh, ThreeDFrontAdapterError


CONTEXT_TRIANGLE_SAMPLER_VERSION = (
    "3dfront-full-triangle-barycentric-lattice-v1"
)
STABLE_SAMPLE_ID_ENCODING = "uint64-face-index-high32-lattice-index-low32-v1"


@dataclass(frozen=True)
class ContextSamplingResult:
    """Stage 2 inputs and per-instance pre-voxelization audit."""

    inputs: tuple[ContextSurfaceInput, ...]
    audit: tuple[dict[str, Any], ...]


def _affine(value: object, *, label: str) -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.array_equal(
            transform[3], np.asarray([0.0, 0.0, 0.0, 1.0])
        )
    ):
        raise ValueError(f"{label} must be finite affine [4,4]")
    return transform


def _sample_one_mesh(
    mesh: DecodedWorldMesh,
    *,
    world_to_local: np.ndarray,
    local_to_world: np.ndarray,
    spacing_fraction_of_endpoint_cell: float,
    face_aabb_expansion_cells: float,
) -> tuple[ContextSurfaceInput | None, dict[str, Any]]:
    side = float(np.linalg.norm(local_to_world[:3, 0]))
    if side <= 0.0 or not np.isfinite(side):
        raise ValueError("local_to_world has invalid cube side")
    endpoint_cell_world = side / 15.0
    spacing_world = endpoint_cell_world * spacing_fraction_of_endpoint_cell
    expansion_world = endpoint_cell_world * face_aabb_expansion_cells
    if spacing_world <= 0.0 or expansion_world < 0.0:
        raise ValueError("surface spacing/expansion policy is invalid")

    vertices = np.asarray(mesh.vertices_world, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertex_h = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
    )
    local_vertices = (vertex_h @ world_to_local.T)[:, :3]
    local_triangles = local_vertices[faces]
    expansion_local = expansion_world / side
    triangle_min = local_triangles.min(axis=1)
    triangle_max = local_triangles.max(axis=1)
    selected = (
        (triangle_max >= (-0.5 - expansion_local)).all(axis=1)
        & (triangle_min <= (0.5 + expansion_local)).all(axis=1)
    )
    selected_faces = np.flatnonzero(selected)
    base_audit: dict[str, Any] = {
        "instance_id": int(mesh.instance_id),
        "object_name": mesh.object_name,
        "source_face_count": int(len(faces)),
        "selected_face_count": int(len(selected_faces)),
        "face_selection": "triangle-aabb-vs-expanded-target-cube-v1",
        "endpoint_cell_world": endpoint_cell_world,
        "spacing_fraction_of_endpoint_cell": (
            spacing_fraction_of_endpoint_cell
        ),
        "spacing_world": spacing_world,
        "face_aabb_expansion_cells": face_aabb_expansion_cells,
        "face_aabb_expansion_world": expansion_world,
        "surface_semantics": "full-intersecting-triangle-surface-only-v1",
        "stable_sample_id_encoding": STABLE_SAMPLE_ID_ENCODING,
        "source_mesh_sha256": mesh.artifact.sha256,
    }
    if len(selected_faces) == 0:
        return None, {**base_audit, "sample_count": 0, "omission": "no-face-aabb-overlap"}

    point_chunks: list[np.ndarray] = []
    normal_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    stable_chunks: list[np.ndarray] = []
    maximum_subdivision = 0
    for face_index_value in selected_faces.tolist():
        face_index = int(face_index_value)
        triangle = vertices[faces[face_index]]
        edges = np.asarray(
            [
                triangle[1] - triangle[0],
                triangle[2] - triangle[1],
                triangle[0] - triangle[2],
            ]
        )
        maximum_edge = float(np.linalg.norm(edges, axis=1).max())
        subdivisions = max(1, int(np.ceil(maximum_edge / spacing_world)))
        maximum_subdivision = max(maximum_subdivision, subdivisions)
        barycentric: list[tuple[float, float, float]] = []
        for first in range(subdivisions + 1):
            for second in range(subdivisions + 1 - first):
                third = subdivisions - first - second
                barycentric.append(
                    (
                        third / subdivisions,
                        first / subdivisions,
                        second / subdivisions,
                    )
                )
        weights = np.asarray(barycentric, dtype=np.float64)
        sampled = weights @ triangle
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        length = float(np.linalg.norm(cross))
        normal_valid = np.isfinite(length) and length > 1e-15
        normal = cross / length if normal_valid else np.zeros(3, dtype=np.float64)
        lattice_count = len(sampled)
        if face_index >= 2 ** 32 or lattice_count >= 2 ** 32:
            raise ThreeDFrontAdapterError(
                "context_stable_id_overflow",
                "face/lattice index cannot be encoded in uint64",
            )
        lattice_indices = np.arange(lattice_count, dtype=np.uint64)
        stable = (np.uint64(face_index) << np.uint64(32)) | lattice_indices
        point_chunks.append(sampled)
        normal_chunks.append(np.repeat(normal[None], lattice_count, axis=0))
        valid_chunks.append(np.full(lattice_count, normal_valid, dtype=np.bool_))
        stable_chunks.append(stable)

    points = np.ascontiguousarray(np.concatenate(point_chunks), dtype="<f8")
    normals = np.ascontiguousarray(np.concatenate(normal_chunks), dtype="<f8")
    normal_valid = np.ascontiguousarray(np.concatenate(valid_chunks))
    stable_ids = np.ascontiguousarray(np.concatenate(stable_chunks), dtype="<u8")
    if len(np.unique(stable_ids)) != len(stable_ids):
        raise ThreeDFrontAdapterError(
            "context_stable_id_collision", "encoded surface sample IDs collided"
        )
    sampler_without_hash = {
        "provider_id": CONTEXT_TRIANGLE_SAMPLER_VERSION,
        "face_selection": base_audit["face_selection"],
        "spacing_world": spacing_world,
        "spacing_fraction_of_endpoint_cell": spacing_fraction_of_endpoint_cell,
        "face_aabb_expansion_cells": face_aabb_expansion_cells,
        "stable_sample_id_encoding": STABLE_SAMPLE_ID_ENCODING,
        "source_mesh_sha256": mesh.artifact.sha256,
        "selected_face_count": int(len(selected_faces)),
        "sample_count": int(len(points)),
    }
    provider_sha = hashlib.sha256(
        canonical_json_bytes(sampler_without_hash)
    ).hexdigest()
    sampler_identity = {
        **sampler_without_hash,
        "provider_receipt_sha256": provider_sha,
    }
    identity_sha = hashlib.sha256(
        np.ascontiguousarray(np.eye(4, dtype=np.float64)).tobytes()
    ).hexdigest()
    surface = ContextSurfaceInput(
        instance_id=mesh.instance_id,
        points_world=points,
        normals_world=normals,
        normal_valid=normal_valid,
        stable_sample_id=stable_ids,
        source_mesh_artifact=mesh.artifact,
        sampler_identity=sampler_identity,
        frame_unit_provenance={
            "source_frame": "3dfront-world-z-up-v1",
            "source_unit_to_world_scale": 1.0,
            "source_to_world_sha256": identity_sha,
        },
        topology_status="unknown",
        topology_evidence=None,
    )
    return surface, {
        **base_audit,
        "sample_count": int(len(points)),
        "normal_valid_count": int(normal_valid.sum()),
        "maximum_subdivision": maximum_subdivision,
        "provider_receipt_sha256": provider_sha,
        "omission": None,
    }


def sample_context_surfaces(
    meshes: Sequence[DecodedWorldMesh],
    *,
    world_to_local: object,
    local_to_world: object,
    spacing_fraction_of_endpoint_cell: float = 0.5,
    face_aabb_expansion_cells: float = 0.5,
) -> ContextSamplingResult:
    """Sample all non-target meshes in stable instance/face/lattice order."""
    if (
        isinstance(spacing_fraction_of_endpoint_cell, bool)
        or not isinstance(spacing_fraction_of_endpoint_cell, (int, float))
        or not np.isfinite(spacing_fraction_of_endpoint_cell)
        or spacing_fraction_of_endpoint_cell <= 0.0
    ):
        raise ValueError("spacing fraction must be finite and positive")
    if (
        isinstance(face_aabb_expansion_cells, bool)
        or not isinstance(face_aabb_expansion_cells, (int, float))
        or not np.isfinite(face_aabb_expansion_cells)
        or face_aabb_expansion_cells < 0.0
    ):
        raise ValueError("face AABB expansion must be finite and non-negative")
    world_to_local_f64 = _affine(world_to_local, label="world_to_local")
    local_to_world_f64 = _affine(local_to_world, label="local_to_world")
    if not np.allclose(
        world_to_local_f64 @ local_to_world_f64,
        np.eye(4),
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("world/local transforms are not inverses")
    ordered = sorted(meshes, key=lambda item: item.instance_id)
    if len({item.instance_id for item in ordered}) != len(ordered):
        raise ValueError("context mesh instance IDs must be unique")
    inputs: list[ContextSurfaceInput] = []
    audit: list[dict[str, Any]] = []
    for mesh in ordered:
        surface, record = _sample_one_mesh(
            mesh,
            world_to_local=world_to_local_f64,
            local_to_world=local_to_world_f64,
            spacing_fraction_of_endpoint_cell=float(
                spacing_fraction_of_endpoint_cell
            ),
            face_aabb_expansion_cells=float(face_aabb_expansion_cells),
        )
        audit.append(record)
        if surface is not None:
            inputs.append(surface)
    return ContextSamplingResult(inputs=tuple(inputs), audit=tuple(audit))


__all__ = [
    "CONTEXT_TRIANGLE_SAMPLER_VERSION",
    "STABLE_SAMPLE_ID_ENCODING",
    "ContextSamplingResult",
    "sample_context_surfaces",
]
