"""Certified numeric nearest-triangle field builder for Shape SLat.

This module is intentionally outside the model-facing surface-field package.
Only offline preprocessing and inference pipeline boundaries may import it;
denoisers, attention blocks, trainers, and samplers consume materialized data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import unicodedata
from typing import Iterable, Sequence

import numpy as np

from ..modules.slat_surface_field.contract import (
    SURFACE_FIELD_WIDTH,
    SurfaceFieldContractError,
    SurfaceFieldSpec,
    canonical_dropped_face_payload,
    canonical_unoriented_normal,
    coords_to_cell_centers,
)
from ..modules.slat_surface_field.runtime_identity import (
    build_current_query_runtime_identity,
    query_runtime_identity_digest,
)


class SLatSurfaceFieldGeometryError(RuntimeError):
    """Raised when source geometry cannot satisfy the frozen query contract."""


@dataclass(frozen=True)
class SurfaceSourceMesh:
    """One canonical source object expressed by local mesh and world transform."""

    source_id: str
    vertices: np.ndarray
    faces: np.ndarray
    local_to_world: np.ndarray


@dataclass(frozen=True)
class SurfaceFieldBuildResult:

    coords: np.ndarray
    features: np.ndarray
    source_indices: np.ndarray
    face_indices: np.ndarray
    nearest_points: np.ndarray
    nearest_exists: np.ndarray
    winner_distance2: np.ndarray
    winner_offsets: np.ndarray
    winner_normals: np.ndarray
    runtime_grid_resolution: int
    contract_digest: str
    source_ids: tuple[str, ...]
    source_triangle_inventory: tuple[dict[str, object], ...]
    source_payload_sha256: str
    query_runtime_identity: dict[str, object]
    query_runtime_identity_digest: str


@dataclass(frozen=True)
class _TriangleRecord:
    source_ordinal: int
    source_face_index: int
    vertices: np.ndarray
    normal: np.ndarray


def numeric_winner_key(
    distance2: float | np.float64,
    source_ordinal: int,
    source_face_index: int,
) -> tuple[np.float64, int, int]:
    """Canonical authoritative lexicographic key; never compare sqrt(d2)."""
    value = np.float64(distance2)
    if not np.isfinite(value) or value < 0.0:
        raise SLatSurfaceFieldGeometryError("winner d2 must be finite/non-negative")
    if value == 0.0:
        value = np.float64(0.0)
    if source_ordinal < 0 or source_face_index < 0:
        raise SLatSurfaceFieldGeometryError("winner ordinals must be non-negative")
    return value, int(source_ordinal), int(source_face_index)


def _array_payload_bytes(array: np.ndarray) -> bytes:
    value = np.ascontiguousarray(array)
    header = f"{value.dtype.str}|{','.join(map(str, value.shape))}|".encode("ascii")
    return header + value.tobytes(order="C")


def mesh_source_payload_sha256(
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
) -> str:
    """Hash exact source bytes after canonical ID ordering, before querying."""
    digest = hashlib.sha256()
    digest.update(target_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(_array_payload_bytes(np.asarray(target_local_to_world, dtype=np.float64)))
    for source in sorted(sources, key=lambda item: item.source_id.encode("utf-8")):
        digest.update(source.source_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_array_payload_bytes(np.asarray(source.vertices, dtype=np.float64)))
        digest.update(_array_payload_bytes(np.asarray(source.faces, dtype=np.int64)))
        digest.update(_array_payload_bytes(np.asarray(source.local_to_world, dtype=np.float64)))
    return digest.hexdigest()


def _validate_id(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SLatSurfaceFieldGeometryError(f"{label} must be non-empty canonical text")
    try:
        encoded = value.encode("utf-8")
        if encoded.decode("utf-8") != value:
            raise UnicodeError
    except UnicodeError as exc:
        raise SLatSurfaceFieldGeometryError(f"{label} is not canonical UTF-8") from exc
    if unicodedata.normalize("NFC", value) != value:
        raise SLatSurfaceFieldGeometryError(f"{label} must be Unicode NFC")
    return value


def _validate_affine(matrix: np.ndarray, *, label: str) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise SLatSurfaceFieldGeometryError(f"{label} must be finite float64 [4,4]")
    if not np.array_equal(value[3], np.array([0.0, 0.0, 0.0, 1.0])):
        raise SLatSurfaceFieldGeometryError(f"{label} must have affine last row")
    linear = value[:3, :3]
    condition = float(np.linalg.cond(linear))
    if not math.isfinite(condition) or condition > 1e8:
        raise SLatSurfaceFieldGeometryError(
            f"{label} linear transform condition number exceeds 1e8"
        )
    try:
        inverse = np.linalg.inv(value)
    except np.linalg.LinAlgError as exc:
        raise SLatSurfaceFieldGeometryError(f"{label} is not invertible") from exc
    left_error = float(np.max(np.abs(value @ inverse - np.eye(4))))
    right_error = float(np.max(np.abs(inverse @ value - np.eye(4))))
    if max(left_error, right_error) > 1e-10:
        raise SLatSurfaceFieldGeometryError(
            f"{label} inverse product error exceeds 1e-10"
        )
    return value, inverse


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1
    )
    transformed = homogeneous @ matrix.T
    if not np.isfinite(transformed).all() or not np.array_equal(
        transformed[:, 3], np.ones(points.shape[0], dtype=np.float64)
    ):
        raise SLatSurfaceFieldGeometryError("affine point transform became invalid")
    return np.ascontiguousarray(transformed[:, :3], dtype=np.float64)


def _closest_point_triangle(
    query: np.ndarray,
    triangle: np.ndarray,
    triangle_ab: np.ndarray | None = None,
    triangle_ac: np.ndarray | None = None,
    triangle_bc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.float64]:
    """Analytic Ericson-region closest point with optional immutable edges."""
    p = np.asarray(query, dtype=np.float64)
    a, b, c = np.asarray(triangle, dtype=np.float64)
    ab = b - a if triangle_ab is None else triangle_ab
    ac = c - a if triangle_ac is None else triangle_ac
    ap = p - a
    d1 = np.dot(ab, ap)
    d2_ac = np.dot(ac, ap)
    if d1 <= 0.0 and d2_ac <= 0.0:
        closest = a
    else:
        bp = p - b
        d3 = np.dot(ab, bp)
        d4 = np.dot(ac, bp)
        if d3 >= 0.0 and d4 <= d3:
            closest = b
        else:
            vc = d1 * d4 - d3 * d2_ac
            if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                denom = d1 - d3
                if denom <= 0.0 or not np.isfinite(denom):
                    raise SLatSurfaceFieldGeometryError("invalid AB edge denominator")
                closest = a + (d1 / denom) * ab
            else:
                cp = p - c
                d5 = np.dot(ab, cp)
                d6 = np.dot(ac, cp)
                if d6 >= 0.0 and d5 <= d6:
                    closest = c
                else:
                    vb = d5 * d2_ac - d1 * d6
                    if vb <= 0.0 and d2_ac >= 0.0 and d6 <= 0.0:
                        denom = d2_ac - d6
                        if denom <= 0.0 or not np.isfinite(denom):
                            raise SLatSurfaceFieldGeometryError("invalid AC edge denominator")
                        closest = a + (d2_ac / denom) * ac
                    else:
                        va = d3 * d6 - d5 * d4
                        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                            edge_bc = (
                                c - b if triangle_bc is None else triangle_bc
                            )
                            denom = (d4 - d3) + (d5 - d6)
                            if denom <= 0.0 or not np.isfinite(denom):
                                raise SLatSurfaceFieldGeometryError(
                                    "invalid BC edge denominator"
                                )
                            closest = b + ((d4 - d3) / denom) * edge_bc
                        else:
                            denom = va + vb + vc
                            if denom <= 0.0 or not np.isfinite(denom):
                                raise SLatSurfaceFieldGeometryError(
                                    "invalid triangle interior denominator"
                                )
                            v = vb / denom
                            w = vc / denom
                            closest = a + ab * v + ac * w
    delta = np.asarray(closest, dtype=np.float64) - p
    distance2 = np.float64(np.dot(delta, delta))
    if not np.isfinite(distance2) or distance2 < 0.0:
        raise SLatSurfaceFieldGeometryError("closest-point d2 is non-finite or negative")
    if distance2 == 0.0:
        distance2 = np.float64(0.0)
    return np.ascontiguousarray(closest, dtype=np.float64), distance2


class _CertifiedTriangleQuery:
    def __init__(self, triangles: Sequence[_TriangleRecord]):
        if not triangles:
            raise SLatSurfaceFieldGeometryError("query requires at least one triangle")
        try:
            from rtree import index as rtree_index
            from scipy.spatial import cKDTree
        except Exception as exc:
            raise SLatSurfaceFieldGeometryError(
                "certified query requires scipy and rtree"
            ) from exc
        self.triangles = tuple(triangles)
        referenced_vertices = np.concatenate(
            [record.vertices for record in self.triangles], axis=0
        )
        self.vertex_tree = cKDTree(referenced_vertices)
        properties = rtree_index.Property()
        properties.dimension = 3
        self.triangle_index = rtree_index.Index(properties=properties)
        for ordinal, record in enumerate(self.triangles):
            lower = record.vertices.min(axis=0)
            upper = record.vertices.max(axis=0)
            self.triangle_index.insert(
                ordinal,
                tuple(lower.tolist() + upper.tolist()),
            )

    def query(
        self,
        point: np.ndarray,
    ) -> tuple[_TriangleRecord, np.ndarray, np.float64]:
        q = np.asarray(point, dtype=np.float64)
        upper, _ = self.vertex_tree.query(q, k=1)
        upper = np.float64(upper)
        if not np.isfinite(upper) or upper < 0.0:
            raise SLatSurfaceFieldGeometryError("nearest vertex bound is invalid")
        margin = np.float64(8.0 * np.finfo(np.float64).eps) * np.float64(
            max(1.0, float(np.linalg.norm(q)), float(upper))
        )
        upper_box = np.nextafter(upper, np.float64(np.inf)) + margin
        if not np.isfinite(upper_box) or upper_box < upper:
            raise SLatSurfaceFieldGeometryError("candidate cube bound is invalid")
        lower = q - upper_box
        high = q + upper_box
        candidate_ids = sorted(
            set(
                int(value)
                for value in self.triangle_index.intersection(
                    tuple(lower.tolist() + high.tolist())
                )
            ),
            key=lambda value: (
                self.triangles[value].source_ordinal,
                self.triangles[value].source_face_index,
            ),
        )
        if not candidate_ids:
            raise SLatSurfaceFieldGeometryError(
                "certified candidate enumeration returned no triangle"
            )
        winner: _TriangleRecord | None = None
        winner_point: np.ndarray | None = None
        winner_key: tuple[np.float64, int, int] | None = None
        for candidate_id in candidate_ids:
            record = self.triangles[candidate_id]
            closest, distance2 = _closest_point_triangle(q, record.vertices)
            key = numeric_winner_key(
                distance2,
                record.source_ordinal,
                record.source_face_index,
            )
            if winner_key is None or key < winner_key:
                winner = record
                winner_point = closest
                winner_key = key
        assert winner is not None and winner_point is not None and winner_key is not None
        return winner, winner_point, winner_key[0]


def _prepare_triangles(
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    *,
    normal_orientation: str,
) -> tuple[
    tuple[str, ...],
    list[_TriangleRecord],
    str,
    tuple[dict[str, object], ...],
]:
    canonical_target = _validate_id(target_id, label="target_id")
    target_matrix, world_to_target = _validate_affine(
        target_local_to_world,
        label="target_local_to_world",
    )
    del target_matrix
    canonical_sources = sorted(
        list(sources),
        key=lambda item: _validate_id(item.source_id, label="source_id").encode(
            "utf-8"
        ),
    )
    source_ids = tuple(source.source_id for source in canonical_sources)
    if len(set(source_ids)) != len(source_ids):
        raise SLatSurfaceFieldGeometryError("source IDs must be unique")
    if canonical_target in source_ids:
        raise SLatSurfaceFieldGeometryError("target object cannot be a source object")
    triangles: list[_TriangleRecord] = []
    inventories: list[dict[str, object]] = []
    for source_ordinal, source in enumerate(canonical_sources):
        source_matrix, _ = _validate_affine(
            source.local_to_world,
            label=f"source[{source.source_id}].local_to_world",
        )
        vertices = np.asarray(source.vertices, dtype=np.float64)
        faces = np.asarray(source.faces)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
        ):
            raise SLatSurfaceFieldGeometryError(
                f"source {source.source_id} vertices must be [V,3]"
            )
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
            raise SLatSurfaceFieldGeometryError(
                f"source {source.source_id} faces must be integer [F,3]"
            )
        faces = np.ascontiguousarray(faces, dtype=np.int64)
        if faces.size and (faces.min() < 0 or faces.max() >= vertices.shape[0]):
            raise SLatSurfaceFieldGeometryError(
                f"source {source.source_id} has out-of-range faces"
            )
        finite_vertices = np.isfinite(vertices).all(axis=1)
        target_vertices = np.full(vertices.shape, np.nan, dtype=np.float64)
        if finite_vertices.any():
            world_finite = _transform_points(
                vertices[finite_vertices], source_matrix
            )
            target_vertices[finite_vertices] = _transform_points(
                world_finite, world_to_target
            )
        valid_count = 0
        dropped: list[tuple[int, str]] = []
        for source_face_index, face in enumerate(faces):
            triangle = np.ascontiguousarray(target_vertices[face], dtype=np.float64)
            if not np.isfinite(triangle).all():
                dropped.append((source_face_index, "nonfinite_vertex_or_transform"))
                continue
            raw_normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = float(np.linalg.norm(raw_normal))
            if not np.isfinite(length) or length <= 0.0:
                dropped.append((source_face_index, "degenerate_or_nonfinite_normal"))
                continue
            if normal_orientation == "canonical_unoriented":
                normal = canonical_unoriented_normal(raw_normal)
            elif normal_orientation == "raw_winding":
                normal = np.ascontiguousarray(raw_normal / length, dtype=np.float64)
                normal[normal == 0.0] = np.float64(0.0)
            else:
                raise SLatSurfaceFieldGeometryError(
                    "unknown surface normal orientation"
                )
            triangles.append(
                _TriangleRecord(
                    source_ordinal=source_ordinal,
                    source_face_index=source_face_index,
                    vertices=triangle,
                    normal=normal,
                )
            )
            valid_count += 1
        if valid_count == 0:
            raise SLatSurfaceFieldGeometryError(
                f"source {source.source_id} has no valid triangle"
            )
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
                "valid_face_count": int(valid_count),
                "dropped_face_count": int(len(dropped)),
                "dropped_faces": dropped_faces,
                "dropped_face_reason_sha256": hashlib.sha256(
                    dropped_payload
                ).hexdigest(),
            }
        )
    payload_hash = mesh_source_payload_sha256(
        canonical_target,
        np.asarray(target_local_to_world, dtype=np.float64),
        canonical_sources,
    )
    return source_ids, triangles, payload_hash, tuple(inventories)


def query_runtime_identity() -> dict[str, object]:
    """Return the pinned runtime identity used for bitwise cache claims."""
    return build_current_query_runtime_identity()


def build_surface_field(
    *,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    coords: np.ndarray,
    runtime_grid_resolution: int,
    spec: SurfaceFieldSpec,
    allow_empty_context: bool = False,
) -> SurfaceFieldBuildResult:
    """Build one exact row-aligned 10-channel surface field."""
    coords_array = np.ascontiguousarray(coords)
    centers = coords_to_cell_centers(coords_array, runtime_grid_resolution)
    if np.unique(coords_array, axis=0).shape[0] != coords_array.shape[0]:
        raise SLatSurfaceFieldGeometryError("surface query coords contain duplicates")
    runtime = int(runtime_grid_resolution)
    if runtime not in spec.allowed_runtime_grid_resolutions:
        raise SurfaceFieldContractError(
            f"runtime R={runtime} is outside the field contract"
        )
    row_count = coords_array.shape[0]
    features = np.zeros((row_count, SURFACE_FIELD_WIDTH), dtype=np.float32)
    features[:, 0] = np.float32(1.0)
    source_indices = np.full(row_count, -1, dtype=np.int32)
    face_indices = np.full(row_count, -1, dtype=np.int32)
    nearest_points = np.zeros((row_count, 3), dtype=np.float32)
    nearest_exists = np.zeros(row_count, dtype=np.uint8)
    winner_distance2 = np.full(row_count, -1.0, dtype=np.float64)
    winner_offsets = np.zeros((row_count, 3), dtype=np.float64)
    winner_normals = np.zeros((row_count, 3), dtype=np.float64)

    if not sources:
        _validate_id(target_id, label="target_id")
        _validate_affine(target_local_to_world, label="target_local_to_world")
        if not allow_empty_context:
            raise SLatSurfaceFieldGeometryError(
                "empty source context requires allow_empty_context=true"
            )
        payload_hash = mesh_source_payload_sha256(
            target_id,
            np.asarray(target_local_to_world, dtype=np.float64),
            (),
        )
        identity = query_runtime_identity()
        return SurfaceFieldBuildResult(
            coords=coords_array.copy(),
            features=features,
            source_indices=source_indices,
            face_indices=face_indices,
            nearest_points=nearest_points,
            nearest_exists=nearest_exists,
            winner_distance2=winner_distance2,
            winner_offsets=winner_offsets,
            winner_normals=winner_normals,
            runtime_grid_resolution=runtime,
            contract_digest=spec.digest_hex,
            source_ids=(),
            source_triangle_inventory=(),
            source_payload_sha256=payload_hash,
            query_runtime_identity=identity,
            query_runtime_identity_digest=query_runtime_identity_digest(identity),
        )

    source_ids, triangles, payload_hash, source_triangle_inventory = _prepare_triangles(
        target_id,
        target_local_to_world,
        sources,
        normal_orientation=spec.normal_orientation,
    )
    query = _CertifiedTriangleQuery(triangles)
    tau = np.float64(spec.tau_cells)
    runtime64 = np.float64(runtime)
    for row, center in enumerate(centers):
        winner, nearest, winner_d2 = query.query(center)
        nearest_exists[row] = np.uint8(1)
        source_indices[row] = np.int32(winner.source_ordinal)
        face_indices[row] = np.int32(winner.source_face_index)
        offset = nearest - center
        nearest_points[row] = (center + offset).astype(np.float32)
        winner_distance2[row] = winner_d2
        winner_offsets[row] = offset
        winner_normals[row] = winner.normal
        distance_local = np.float64(math.sqrt(float(winner_d2)))
        distance_cells = distance_local * runtime64
        if distance_cells > tau:
            continue
        features[row, 0] = (
            np.float32(min(float(distance_cells / tau), 1.0))
            if spec.use_distance
            else np.float32(0.0)
        )
        if spec.use_direction and winner_d2 != 0.0:
            features[row, 1:4] = (offset / distance_local).astype(np.float32)
        if spec.use_normal:
            features[row, 4:7] = winner.normal.astype(np.float32)
            if spec.use_projected_distance:
                projected = abs(float(np.dot(offset * runtime64, winner.normal)))
                features[row, 7] = np.float32(min(projected / float(tau), 1.0))
            features[row, 8] = np.float32(1.0)
        features[row, 9] = np.float32(1.0)
    features[features == 0.0] = np.float32(0.0)
    nearest_points[nearest_points == 0.0] = np.float32(0.0)
    winner_offsets[winner_offsets == 0.0] = np.float64(0.0)
    winner_normals[winner_normals == 0.0] = np.float64(0.0)
    if not np.isfinite(features).all():
        raise SLatSurfaceFieldGeometryError("descriptor contains NaN or Inf")
    identity = query_runtime_identity()
    return SurfaceFieldBuildResult(
        coords=coords_array.copy(),
        features=np.ascontiguousarray(features),
        source_indices=source_indices,
        face_indices=face_indices,
        nearest_points=nearest_points,
        nearest_exists=nearest_exists,
        winner_distance2=winner_distance2,
        winner_offsets=winner_offsets,
        winner_normals=winner_normals,
        runtime_grid_resolution=runtime,
        contract_digest=spec.digest_hex,
        source_ids=source_ids,
        source_triangle_inventory=source_triangle_inventory,
        source_payload_sha256=payload_hash,
        query_runtime_identity=identity,
        query_runtime_identity_digest=query_runtime_identity_digest(identity),
    )


__all__ = [
    "SLatSurfaceFieldGeometryError",
    "SurfaceFieldBuildResult",
    "SurfaceSourceMesh",
    "build_surface_field",
    "mesh_source_payload_sha256",
    "numeric_winner_key",
    "query_runtime_identity",
]
