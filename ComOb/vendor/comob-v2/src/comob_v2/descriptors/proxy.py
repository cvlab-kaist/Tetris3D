"""Deterministic CoACD collision proxy and cavity free-space gate."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import struct
from typing import Iterable

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from comob_v2.assets.canonical import CanonicalSolid, GRID_DENOMINATOR
from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.tags.surface_cavity import (
    SURFACE_PROXY_MAX_CH_VERTEX,
    SURFACE_PROXY_MCTS_ITERATIONS,
    SURFACE_PROXY_MCTS_MAX_DEPTH,
    SURFACE_PROXY_MCTS_NODES,
    SURFACE_PROXY_PREPROCESS_RESOLUTION,
    SURFACE_PROXY_RESOLUTION,
    SURFACE_PROXY_THRESHOLD,
)


MAX_PROXY_PARTS = 32
MAX_SURFACE_PROXY_FACES = 200_000


@dataclass(frozen=True, slots=True)
class ProxyPart:
    digest: str
    vertices: np.ndarray
    faces: np.ndarray
    equations: np.ndarray


@dataclass(frozen=True, slots=True)
class ProxyBuildResult:
    valid: bool
    proxy_hash: str | None
    parts: tuple[ProxyPart, ...]
    reason: str | None

    @property
    def part_count(self) -> int:
        return len(self.parts)


def _component_order(solid: CanonicalSolid) -> tuple[int, ...]:
    rows: list[tuple[bytes, int]] = []
    for component in range(solid.component_count):
        face_ids = tuple(int(value) for value in np.flatnonzero(solid.component_ids == component))
        digest = H(
            "material-volume-order-v1",
            Text(solid.asset_id),
            U64(len(face_ids)),
            Bytes(b"".join(struct.pack(">Q", face_id) for face_id in face_ids)),
        )
        rows.append((digest, component))
    return tuple(component for _, component in sorted(rows))


def _component_mesh(solid: CanonicalSolid, component: int) -> tuple[np.ndarray, np.ndarray]:
    faces = np.asarray(solid.faces[solid.component_ids == component], dtype=np.int64)
    used = np.unique(faces.reshape(-1))
    remap = np.full(len(solid.vertices_int), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    vertices = np.asarray(solid.vertices_int[used], dtype=np.float64) / GRID_DENOMINATOR
    return np.ascontiguousarray(vertices), np.ascontiguousarray(remap[faces], dtype=np.int32)


def _canonical_proxy_part(vertices: np.ndarray, faces: np.ndarray) -> ProxyPart:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1:] != (3,)
        or faces.ndim != 2
        or faces.shape[1:] != (3,)
        or len(vertices) < 4
        or len(faces) < 4
        or not np.isfinite(vertices).all()
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise ContractError("CoACD returned an invalid convex part")
    quantized = np.rint(vertices * GRID_DENOMINATOR).astype(np.int64)
    if not np.array_equal(quantized.astype(np.float64) / GRID_DENOMINATOR, vertices):
        # CoACD is a proposal/simulation proxy; its own identity is rounded to
        # the same fixed physical grid rather than changing authoritative mesh.
        vertices = quantized.astype(np.float64) / GRID_DENOMINATOR
    unique, inverse = np.unique(quantized, axis=0, return_inverse=True)
    canonical_faces = inverse[faces]
    if np.any(
        (canonical_faces[:, 0] == canonical_faces[:, 1])
        | (canonical_faces[:, 1] == canonical_faces[:, 2])
        | (canonical_faces[:, 2] == canonical_faces[:, 0])
    ):
        raise ContractError("CoACD returned a quantization-degenerate part")
    positions = np.argmin(canonical_faces, axis=1)
    rotated = np.empty_like(canonical_faces)
    for position in range(3):
        mask = positions == position
        rotated[mask] = canonical_faces[mask][:, (position, (position + 1) % 3, (position + 2) % 3)]
    order = np.lexsort((rotated[:, 2], rotated[:, 1], rotated[:, 0]))
    rotated = np.ascontiguousarray(rotated[order], dtype="<u4")
    unique = np.ascontiguousarray(unique, dtype="<i8")
    if len(np.unique(rotated, axis=0)) != len(rotated):
        raise ContractError("CoACD returned duplicate proxy faces")
    try:
        hull = ConvexHull(unique.astype(np.float64) / GRID_DENOMINATOR)
    except QhullError as exc:
        raise ContractError("CoACD proxy part is not full-dimensional") from exc
    digest = H(
        "coacd-proxy-part-v1",
        U64(len(unique)),
        Bytes(unique.tobytes(order="C")),
        U64(len(rotated)),
        Bytes(rotated.tobytes(order="C")),
    ).hex()
    canonical_vertices = unique.astype(np.float64) / GRID_DENOMINATOR
    canonical_vertices.setflags(write=False)
    rotated.setflags(write=False)
    equations = np.asarray(hull.equations, dtype=np.float64)
    equations.setflags(write=False)
    return ProxyPart(digest, canonical_vertices, rotated, equations)


def _run_once(solid: CanonicalSolid) -> tuple[ProxyPart, ...]:
    try:
        import coacd
    except (ImportError, OSError) as exc:
        raise ContractError("CoACD 1.0.12 is unavailable") from exc
    coacd.set_log_level("off")
    order = _component_order(solid)
    if not order or len(order) > MAX_PROXY_PARTS:
        raise ContractError("CoACD material-volume count exceeds total part budget")
    budget = MAX_PROXY_PARTS
    parts: list[ProxyPart] = []
    for ordinal, component in enumerate(order):
        remaining = len(order) - ordinal
        call_cap = budget - (remaining - 1)
        vertices, faces = _component_mesh(solid, component)
        try:
            raw_parts = coacd.run_coacd(
                coacd.Mesh(vertices, faces),
                threshold=0.05,
                max_convex_hull=call_cap,
                preprocess_mode="auto",
                preprocess_resolution=50,
                resolution=2000,
                mcts_nodes=20,
                mcts_iterations=150,
                mcts_max_depth=3,
                pca=False,
                merge=True,
                decimate=False,
                max_ch_vertex=256,
                extrude=False,
                extrude_margin=0.01,
                apx_mode="ch",
                seed=0,
                real_metric=False,
            )
        except Exception as exc:
            raise ContractError("CoACD decomposition failed") from exc
        if not 1 <= len(raw_parts) <= call_cap:
            raise ContractError("CoACD violated its allocated part budget")
        materialized = tuple(
            _canonical_proxy_part(part_vertices, part_faces)
            for part_vertices, part_faces in raw_parts
        )
        parts.extend(materialized)
        budget -= len(materialized)
    return tuple(sorted(parts, key=lambda row: row.digest))


def _proxy_digest(asset_id: str, parts: Iterable[ProxyPart]) -> str:
    rows = tuple(parts)
    return H(
        "coacd-proxy-set-v1",
        Text(asset_id),
        U64(len(rows)),
        Bytes(b"".join(bytes.fromhex(row.digest) for row in rows)),
    ).hex()


def build_collision_proxy(
    solid: CanonicalSolid, *, repeat_determinism_check: bool = True
) -> ProxyBuildResult:
    """Build the fixed-budget CoACD proxy, returning a closed failure row."""

    try:
        first = _run_once(solid)
        first_hash = _proxy_digest(solid.asset_id, first)
        if repeat_determinism_check:
            second = _run_once(solid)
            if first_hash != _proxy_digest(solid.asset_id, second) or tuple(
                row.digest for row in first
            ) != tuple(row.digest for row in second):
                raise ContractError("CoACD repeated output is not deterministic")
        source_minimum = np.min(solid.vertices_int, axis=0) / GRID_DENOMINATOR
        source_maximum = np.max(solid.vertices_int, axis=0) / GRID_DENOMINATOR
        proxy_vertices = np.concatenate(tuple(row.vertices for row in first), axis=0)
        if np.max(np.abs(np.min(proxy_vertices, axis=0) - source_minimum)) > 0.02 or np.max(
            np.abs(np.max(proxy_vertices, axis=0) - source_maximum)
        ) > 0.02:
            raise ContractError("CoACD global AABB fidelity failed")
        return ProxyBuildResult(True, first_hash, first, None)
    except ContractError as exc:
        return ProxyBuildResult(False, None, (), str(exc))


def _run_surface_once(surface) -> tuple[ProxyPart, ...]:
    """Run one bounded CoACD proposal directly on a topology-tolerant surface."""

    try:
        import coacd
    except (ImportError, OSError) as exc:
        raise ContractError("CoACD 1.0.12 is unavailable") from exc
    if len(surface.faces) > MAX_SURFACE_PROXY_FACES:
        raise ContractError("surface CoACD face count exceeds the bounded limit")
    vertices = np.asarray(surface.vertices_int, dtype=np.float64) / GRID_DENOMINATOR
    faces = np.asarray(surface.faces, dtype=np.int32)
    coacd.set_log_level("off")
    try:
        raw_parts = coacd.run_coacd(
            coacd.Mesh(vertices, faces),
            threshold=SURFACE_PROXY_THRESHOLD,
            max_convex_hull=MAX_PROXY_PARTS,
            preprocess_mode="auto",
            preprocess_resolution=SURFACE_PROXY_PREPROCESS_RESOLUTION,
            resolution=SURFACE_PROXY_RESOLUTION,
            mcts_nodes=SURFACE_PROXY_MCTS_NODES,
            mcts_iterations=SURFACE_PROXY_MCTS_ITERATIONS,
            mcts_max_depth=SURFACE_PROXY_MCTS_MAX_DEPTH,
            pca=False,
            merge=True,
            decimate=False,
            max_ch_vertex=SURFACE_PROXY_MAX_CH_VERTEX,
            extrude=False,
            extrude_margin=0.01,
            apx_mode="ch",
            seed=0,
            real_metric=False,
        )
    except Exception as exc:
        raise ContractError("surface CoACD decomposition failed") from exc
    if not 1 <= len(raw_parts) <= MAX_PROXY_PARTS:
        raise ContractError("surface CoACD violated the part budget")
    return tuple(
        sorted(
            (
                _canonical_proxy_part(part_vertices, part_faces)
                for part_vertices, part_faces in raw_parts
            ),
            key=lambda row: row.digest,
        )
    )


def build_surface_collision_proxy(
    asset_id: str,
    surface,
    *,
    repeat_determinism_check: bool = True,
) -> ProxyBuildResult:
    """Build a candidate-only proxy without imposing closed-solid admission."""

    try:
        first = _run_surface_once(surface)
        first_hash = _proxy_digest(asset_id, first)
        if repeat_determinism_check:
            second = _run_surface_once(surface)
            if first_hash != _proxy_digest(asset_id, second) or tuple(
                row.digest for row in first
            ) != tuple(row.digest for row in second):
                raise ContractError("surface CoACD repeated output is not deterministic")
        source_minimum = np.min(surface.vertices_int, axis=0) / GRID_DENOMINATOR
        source_maximum = np.max(surface.vertices_int, axis=0) / GRID_DENOMINATOR
        proxy_vertices = np.concatenate(tuple(row.vertices for row in first), axis=0)
        if np.max(np.abs(np.min(proxy_vertices, axis=0) - source_minimum)) > 0.02 or np.max(
            np.abs(np.max(proxy_vertices, axis=0) - source_maximum)
        ) > 0.02:
            raise ContractError("surface CoACD global AABB fidelity failed")
        return ProxyBuildResult(True, first_hash, first, None)
    except ContractError as exc:
        return ProxyBuildResult(False, None, (), str(exc))


def point_inside_proxy(point: tuple[float, float, float], proxy: ProxyBuildResult) -> bool:
    query = np.asarray(point, dtype=np.float64)
    return any(
        bool(np.all(part.equations[:, :3] @ query + part.equations[:, 3] <= 1e-9))
        for part in proxy.parts
    )


def cavity_proxy_valid(cavity, proxy: ProxyBuildResult) -> bool:
    """Conservatively reject a proxy that fills the opening-to-basin core."""

    if not proxy.valid or not cavity.fine.component_columns:
        return False
    rows = cavity.fine.component_columns
    y = sum(value[0] for value in rows) / len(rows)
    x = sum(value[1] for value in rows) / len(rows)
    point_x = float(cavity.fine.grid_origin_xy[0] + Fraction.from_float(x) * cavity.fine.grid_pitch)
    point_y = float(cavity.fine.grid_origin_xy[1] + Fraction.from_float(y) * cavity.fine.grid_pitch)
    floor = float(cavity.fine.floor.floor_z)
    spill = float(cavity.fine.spill_z)
    return all(
        not point_inside_proxy((point_x, point_y, floor + alpha * (spill - floor)), proxy)
        for alpha in (0.25, 0.5, 0.75)
    )


__all__ = [
    "ProxyBuildResult",
    "ProxyPart",
    "build_collision_proxy",
    "cavity_proxy_valid",
    "point_inside_proxy",
]
