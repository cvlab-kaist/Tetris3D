"""Shared deterministic R16 surface voxelizer for training and inference."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class SurfaceMesh(Protocol):
    """Structural mesh interface used by the scene preprocessing cache."""

    instance_id: int
    vertices_world: np.ndarray
    faces: np.ndarray


_BARYCENTRIC_CACHE: dict[int, np.ndarray] = {}


def _barycentric_weights(subdivisions: int) -> np.ndarray:
    cached = _BARYCENTRIC_CACHE.get(subdivisions)
    if cached is not None:
        return cached
    rows: list[tuple[float, float, float]] = []
    for first in range(subdivisions + 1):
        for second in range(subdivisions + 1 - first):
            third = subdivisions - first - second
            rows.append(
                (
                    third / subdivisions,
                    first / subdivisions,
                    second / subdivisions,
                )
            )
    result = np.asarray(rows, dtype=np.float64)
    _BARYCENTRIC_CACHE[subdivisions] = result
    return result


def _sparse_surface_for_mesh(
    mesh: SurfaceMesh,
    *,
    world_to_local: np.ndarray,
    local_to_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample one world mesh and retain its nearest point per local R16 cell."""
    side = float(np.linalg.norm(local_to_world[:3, 0]))
    endpoint_cell_world = side / 15.0
    spacing_world = endpoint_cell_world * 0.5
    expansion_local = (endpoint_cell_world * 0.5) / side
    vertices = mesh.vertices_world
    faces = mesh.faces
    vertex_h = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
    )
    local_vertices = (vertex_h @ world_to_local.T)[:, :3]
    local_triangles = local_vertices[faces]
    selected = (
        (local_triangles.max(axis=1) >= (-0.5 - expansion_local)).all(axis=1)
        & (local_triangles.min(axis=1) <= (0.5 + expansion_local)).all(axis=1)
    )
    selected_faces = np.flatnonzero(selected)
    if len(selected_faces) == 0:
        return (
            np.zeros(0, dtype="<u2"),
            np.zeros(0, dtype="<f4"),
            np.zeros((0, 3), dtype="<f4"),
            np.zeros(0, dtype=np.uint8),
        )

    point_chunks: list[np.ndarray] = []
    normal_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    stable_chunks: list[np.ndarray] = []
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
        subdivisions = max(
            1,
            int(
                np.ceil(
                    float(np.linalg.norm(edges, axis=1).max()) / spacing_world
                )
            ),
        )
        weights = _barycentric_weights(subdivisions)
        sampled = weights @ triangle
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        length = float(np.linalg.norm(cross))
        is_normal_valid = bool(np.isfinite(length) and length > 1e-15)
        normal = (
            cross / length
            if is_normal_valid
            else np.zeros(3, dtype=np.float64)
        )
        count = len(sampled)
        lattice = np.arange(count, dtype=np.uint64)
        stable = (np.uint64(face_index) << np.uint64(32)) | lattice
        point_chunks.append(sampled)
        normal_chunks.append(np.repeat(normal[None], count, axis=0))
        valid_chunks.append(np.full(count, is_normal_valid, dtype=np.bool_))
        stable_chunks.append(stable)

    points = np.ascontiguousarray(np.concatenate(point_chunks), dtype="<f8")
    normals = np.ascontiguousarray(np.concatenate(normal_chunks), dtype="<f8")
    normal_valid = np.ascontiguousarray(np.concatenate(valid_chunks))
    stable_ids = np.ascontiguousarray(np.concatenate(stable_chunks), dtype="<u8")
    point_h = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    local = (point_h @ world_to_local.T)[:, :3]
    accepted = ((local >= -0.500001) & (local <= 0.500001)).all(axis=1)
    if not accepted.any():
        return (
            np.zeros(0, dtype="<u2"),
            np.zeros(0, dtype="<f4"),
            np.zeros((0, 3), dtype="<f4"),
            np.zeros(0, dtype=np.uint8),
        )
    local = local[accepted]
    stable_ids = stable_ids[accepted]
    normals = normals[accepted]
    normal_valid = normal_valid[accepted]
    transformed_normals = np.zeros_like(normals)
    if normal_valid.any():
        transformed = normals[normal_valid] @ local_to_world[:3, :3]
        lengths = np.linalg.norm(transformed, axis=1)
        transformed_normals[normal_valid] = transformed / lengths[:, None]

    coordinates = np.floor(
        np.clip((local + 0.5) * 15.0, 0.0, 15.0) + 0.5
    ).astype(np.int64)
    flat = (coordinates[:, 0] * 16 + coordinates[:, 1]) * 16 + coordinates[:, 2]
    nodes = -0.5 + coordinates.astype(np.float64) / 15.0
    distances = np.linalg.norm(local - nodes, axis=1) * 15.0
    order = np.lexsort((stable_ids, distances, flat))
    ordered_flat = flat[order]
    first = np.concatenate(([True], ordered_flat[1:] != ordered_flat[:-1]))
    winners = order[first]
    winner_order = np.argsort(flat[winners], kind="stable")
    winners = winners[winner_order]
    return (
        np.asarray(flat[winners], dtype="<u2"),
        np.asarray(distances[winners], dtype="<f4"),
        np.asarray(transformed_normals[winners], dtype="<f4"),
        np.asarray(normal_valid[winners], dtype=np.uint8),
    )


def compute_fused_context_surface(
    meshes: Sequence[SurfaceMesh],
    *,
    target_instance_id: int,
    world_to_local: np.ndarray,
    local_to_world: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fuse non-target surfaces; nearest distance then smaller ID wins."""
    occupied = np.zeros(4096, dtype=np.uint8)
    instance_id = np.zeros(4096, dtype=np.int16)
    distance = np.zeros(4096, dtype=np.float32)
    normal = np.zeros((4096, 3), dtype=np.float32)
    normal_valid = np.zeros(4096, dtype=np.uint8)
    for mesh in sorted(meshes, key=lambda value: value.instance_id):
        if mesh.instance_id == target_instance_id:
            continue
        indices, current_distance, current_normal, current_valid = (
            _sparse_surface_for_mesh(
                mesh,
                world_to_local=world_to_local,
                local_to_world=local_to_world,
            )
        )
        if len(indices) == 0:
            continue
        index64 = indices.astype(np.int64)
        replace = (occupied[index64] == 0) | (
            current_distance < distance[index64]
        )
        selected = index64[replace]
        occupied[selected] = 1
        instance_id[selected] = mesh.instance_id
        distance[selected] = current_distance[replace]
        normal[selected] = current_normal[replace]
        normal_valid[selected] = current_valid[replace]
    return {
        "preoccupied_mask": occupied,
        "preoccupied_instance_id": instance_id,
        "preoccupied_distance_cells": distance,
        "preoccupied_normal_local": normal,
        "preoccupied_normal_valid": normal_valid,
    }


__all__ = ["SurfaceMesh", "compute_fused_context_surface"]
