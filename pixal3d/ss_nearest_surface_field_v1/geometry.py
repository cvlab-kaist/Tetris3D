"""Exact on-the-fly R16 nearest context-surface field.

The learned descriptor is deliberately unsigned: object triangle soups may be
open, non-manifold, or inconsistently wound.  The builder therefore performs
only closest-triangle queries and never calls containment or watertight tests.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..ss_inner_shell_v1.config import SSInnerShellSpec
from ..ss_inner_shell_v1.geometry import (
    GRID_RESOLUTION,
    TOKEN_COUNT,
    InnerShellBuilder,
)
from ..utils import slat_surface_field_numba_geometry as _numba_geometry
from .config import SSNearestSurfaceFieldSpec


SURFACE_USDF_KEY = "context_surface_usdf"
SURFACE_DIRECTION_KEY = "context_surface_direction"
SURFACE_NORMAL_KEY = "context_surface_normal"
SURFACE_CFG_KEEP_KEY = "context_surface_cfg_keep"
SURFACE_FIELD_KEYS = (
    SURFACE_USDF_KEY,
    SURFACE_DIRECTION_KEY,
    SURFACE_NORMAL_KEY,
)
SURFACE_FIELD_STAT_NAMES = (
    "source_count",
    "available_source_count",
    "unavailable_source_count",
    "input_face_count",
    "usable_face_count",
    "dropped_face_count",
    "near_cell_count",
    "object_winner_count",
    "floor_winner_count",
    "exact_surface_count",
    "tau_boundary_count",
    "scalar_test_count",
    "field_cache_hit",
)


class SSNearestSurfaceFieldGeometryError(RuntimeError):
    """Raised when an invariant, rather than one bad source, is malformed."""


@dataclass(frozen=True)
class _OpenSurfaceMesh:
    vertices: np.ndarray | None
    faces: np.ndarray | None
    original_face_indices: np.ndarray | None
    input_face_count: int
    dropped_face_count: int
    error: str | None


@dataclass(frozen=True)
class _PreparedTriangles:
    triangles: np.ndarray
    source_ordinals: np.ndarray
    face_indices: np.ndarray
    source_ids: tuple[str, ...]
    source_count: int
    available_source_count: int
    unavailable_source_count: int
    input_face_count: int
    dropped_face_count: int


@dataclass(frozen=True)
class NearestSurfaceField:

    surface_usdf: np.ndarray
    surface_direction: np.ndarray
    surface_normal: np.ndarray
    near_mask: np.ndarray
    nearest_points: np.ndarray
    nearest_source_ordinal: np.ndarray
    nearest_face_index: np.ndarray
    source_ids: tuple[str, ...]
    source_triangles: np.ndarray
    source_triangle_ordinals: np.ndarray
    source_triangle_face_indices: np.ndarray
    statistics: np.ndarray


def r16_nodes_local() -> np.ndarray:
    """Return canonical endpoint nodes in the repository's xyz flatten order."""
    axis = np.linspace(-0.5, 0.5, GRID_RESOLUTION, dtype=np.float64)
    return np.ascontiguousarray(
        np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        .reshape(-1, 3)
    )


def _validate_affine(value: np.ndarray, *, label: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[3], np.asarray([0.0, 0.0, 0.0, 1.0]))
    ):
        raise SSNearestSurfaceFieldGeometryError(
            f"{label} must be a finite affine [4,4]"
        )
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise SSNearestSurfaceFieldGeometryError(f"{label} is singular") from exc
    if float(np.max(np.abs(matrix @ inverse - np.eye(4)))) > 1.0e-9:
        raise SSNearestSurfaceFieldGeometryError(f"{label} inverse is unstable")
    return np.ascontiguousarray(matrix)


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        (
            np.asarray(points, dtype=np.float64),
            np.ones((len(points), 1), dtype=np.float64),
        ),
        axis=1,
    )
    transformed = homogeneous @ matrix.T
    if not np.isfinite(transformed).all() or not np.allclose(
        transformed[:, 3], 1.0, rtol=0.0, atol=1.0e-12
    ):
        raise SSNearestSurfaceFieldGeometryError("point transform became invalid")
    return np.ascontiguousarray(transformed[:, :3])


def _local_floor_plane(
    local_to_world: np.ndarray, floor_z_world: float
) -> tuple[np.ndarray, float]:
    """Express the oriented world +Z floor plane in target-local space."""
    transform = _validate_affine(local_to_world, label="local_to_world")
    if not np.isfinite(floor_z_world):
        raise SSNearestSurfaceFieldGeometryError("floor_z_world must be finite")
    raw_normal = transform[:3, :3].T @ np.asarray(
        [0.0, 0.0, 1.0], dtype=np.float64
    )
    length = float(np.linalg.norm(raw_normal))
    if not math.isfinite(length) or length <= 1.0e-12:
        raise SSNearestSurfaceFieldGeometryError("local floor normal is singular")
    normal = np.ascontiguousarray(raw_normal / length)
    offset = float(transform[2, 3] - floor_z_world) / length
    normal[normal == 0.0] = np.float64(0.0)
    return normal, offset


def _winner_normals(
    triangles: np.ndarray, winner_ids: np.ndarray
) -> np.ndarray:
    """Return unit normals with the source triangle's oriented winding."""
    result = np.zeros((len(winner_ids), 3), dtype=np.float64)
    cache: dict[int, np.ndarray] = {}
    for row, winner in enumerate(winner_ids.tolist()):
        face = int(winner)
        normal = cache.get(face)
        if normal is None:
            triangle = triangles[face]
            raw = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = float(np.linalg.norm(raw))
            if not math.isfinite(length) or length <= 0.0:
                raise SSNearestSurfaceFieldGeometryError(
                    "winner triangle has no finite oriented normal"
                )
            normal = np.ascontiguousarray(raw / length)
            normal[normal == 0.0] = np.float64(0.0)
            cache[face] = normal
        result[row] = normal
    return np.ascontiguousarray(result)


def _query_triangles_exact(
    queries: np.ndarray,
    prepared: _PreparedTriangles,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Reuse the strict SLat kernel with an R16-complete broad-phase."""
    kernel = getattr(_numba_geometry, "_query_compiled", None)
    if kernel is None:
        raise SSNearestSurfaceFieldGeometryError(
            "nearest-surface training requires the repository Numba backend"
        )
    triangles = prepared.triangles
    triangles_r64 = np.ascontiguousarray(triangles * np.float64(64.0))
    distance2, winners, nearest, scalar_tests, error_code = kernel(
        np.ascontiguousarray(queries, dtype=np.float64),
        triangles,
        np.ascontiguousarray(triangles_r64.min(axis=1)),
        np.ascontiguousarray(triangles_r64.max(axis=1)),
        prepared.source_ordinals,
        prepared.face_indices,
    )
    if int(error_code) != 0:
        raise SSNearestSurfaceFieldGeometryError(
            f"compiled closest-triangle query failed: code={error_code}"
        )
    return (
        np.ascontiguousarray(distance2),
        np.ascontiguousarray(winners),
        np.ascontiguousarray(nearest),
        int(scalar_tests),
    )


def build_nearest_surface_field(
    *,
    spec: SSNearestSurfaceFieldSpec,
    prepared: _PreparedTriangles,
    queries: np.ndarray | None = None,
    floor_plane_local: tuple[np.ndarray, float] | None = None,
    field_cache_hit: bool = False,
    triangle_query=None,
) -> NearestSurfaceField:
    """Build exact R16 T-uSDF, query-to-surface direction, and normal."""
    points = r16_nodes_local() if queries is None else np.asarray(
        queries, dtype=np.float64
    )
    if points.shape != (TOKEN_COUNT, 3) or not np.isfinite(points).all():
        raise SSNearestSurfaceFieldGeometryError(
            "nearest-surface queries must be finite [4096,3]"
        )
    count = len(points)
    best_distance2 = np.full(count, np.inf, dtype=np.float64)
    best_winner = np.full(count, -1, dtype=np.int64)
    best_point = np.zeros((count, 3), dtype=np.float64)
    scalar_tests = 0
    if len(prepared.triangles):
        (
            best_distance2,
            best_winner,
            best_point,
            scalar_tests,
        ) = (triangle_query or _query_triangles_exact)(points, prepared)

    floor_winner = np.zeros(count, dtype=np.bool_)
    floor_normal = np.zeros(3, dtype=np.float64)
    if floor_plane_local is not None:
        floor_normal = np.asarray(floor_plane_local[0], dtype=np.float64)
        floor_offset = float(floor_plane_local[1])
        if (
            floor_normal.shape != (3,)
            or not np.isfinite(floor_normal).all()
            or not np.isfinite(floor_offset)
            or not np.isclose(
                np.linalg.norm(floor_normal), 1.0, rtol=0.0, atol=1.0e-9
            )
        ):
            raise SSNearestSurfaceFieldGeometryError(
                "floor plane must carry one finite unit normal and offset"
            )
        signed = points @ floor_normal + floor_offset
        distance2 = signed * signed
        floor_winner = distance2 < best_distance2
        best_distance2[floor_winner] = distance2[floor_winner]
        best_point[floor_winner] = (
            points[floor_winner]
            - signed[floor_winner, None] * floor_normal[None]
        )
        best_winner[floor_winner] = -1

    tau_cells = float(spec.tau_cells)
    tau_local = tau_cells / float(GRID_RESOLUTION - 1)
    near = np.isfinite(best_distance2) & (best_distance2 <= tau_local**2)
    distance = np.zeros(count, dtype=np.float64)
    distance[near] = np.sqrt(best_distance2[near])
    usdf = np.zeros(count, dtype=np.float32)
    usdf[near] = (distance[near] / tau_local).astype(np.float32)
    direction = np.zeros((count, 3), dtype=np.float32)
    nonzero = near & (distance > 0.0)
    direction[nonzero] = (
        (best_point[nonzero] - points[nonzero]) / distance[nonzero, None]
    ).astype(np.float32)
    normal = np.zeros((count, 3), dtype=np.float32)
    object_near = near & ~floor_winner & (best_winner >= 0)
    if object_near.any():
        normal[object_near] = _winner_normals(
            prepared.triangles, best_winner[object_near]
        ).astype(np.float32)
    floor_near = near & floor_winner
    if floor_near.any():
        normal[floor_near] = floor_normal.astype(np.float32)

    source = np.full(count, -2, dtype=np.int32)
    face = np.full(count, -1, dtype=np.int64)
    object_rows = np.flatnonzero(object_near)
    if len(object_rows):
        winners = best_winner[object_rows]
        source[object_rows] = prepared.source_ordinals[winners]
        face[object_rows] = prepared.face_indices[winners]
    source[floor_near] = -1
    nearest_points = np.zeros((count, 3), dtype=np.float32)
    nearest_points[near] = best_point[near].astype(np.float32)

    for value in (usdf, direction, normal, nearest_points):
        value[value == 0] = 0
    encoded_active = (
        (usdf > 0.0)
        | np.any(direction != 0.0, axis=1)
        | np.any(normal != 0.0, axis=1)
    )
    proximity = np.zeros(count, dtype=np.float32)
    proximity[near] = np.float32(1.0) - usdf[near]
    exact_surface = near & (distance == 0.0)
    if (
        not np.array_equal(encoded_active, near)
        or np.any(proximity < 0.0)
        or np.any(proximity > 1.0)
        or np.any(proximity[~near] != 0.0)
        or np.any(proximity[exact_surface] != 1.0)
    ):
        raise SSNearestSurfaceFieldGeometryError(
            "nearest-surface proximity/support invariants differ"
        )
    tau_boundary = near & np.isclose(
        distance * float(GRID_RESOLUTION - 1),
        tau_cells,
        rtol=0.0,
        atol=1.0e-7,
    )
    statistics = np.asarray(
        [
            prepared.source_count,
            prepared.available_source_count,
            prepared.unavailable_source_count,
            prepared.input_face_count,
            len(prepared.triangles),
            prepared.dropped_face_count,
            int(near.sum()),
            int(object_near.sum()),
            int(floor_near.sum()),
            int((near & (distance == 0.0)).sum()),
            int(tau_boundary.sum()),
            int(scalar_tests),
            int(field_cache_hit),
        ],
        dtype=np.int64,
    )
    if (
        not np.isfinite(usdf).all()
        or not np.isfinite(direction).all()
        or not np.isfinite(normal).all()
        or np.any(usdf < 0.0)
        or np.any(usdf > 1.0)
        or np.any(direction[~near] != 0.0)
        or np.any(normal[~near] != 0.0)
        or np.any(usdf[~near] != 0.0)
    ):
        raise SSNearestSurfaceFieldGeometryError(
            "nearest-surface output invariants differ"
        )
    return NearestSurfaceField(
        surface_usdf=np.ascontiguousarray(usdf),
        surface_direction=np.ascontiguousarray(direction),
        surface_normal=np.ascontiguousarray(normal),
        near_mask=np.ascontiguousarray(near),
        nearest_points=np.ascontiguousarray(nearest_points),
        nearest_source_ordinal=np.ascontiguousarray(source),
        nearest_face_index=np.ascontiguousarray(face),
        source_ids=prepared.source_ids,
        source_triangles=np.ascontiguousarray(
            prepared.triangles.astype(np.float32)
        ),
        source_triangle_ordinals=np.ascontiguousarray(
            prepared.source_ordinals.copy()
        ),
        source_triangle_face_indices=np.ascontiguousarray(
            prepared.face_indices.copy()
        ),
        statistics=statistics,
    )


class NearestSurfaceFieldBuilder(InnerShellBuilder):
    """Worker-local corpus adapter with mesh and complete-field LRUs."""

    def __init__(
        self,
        *,
        inner_spec: SSInnerShellSpec | None = None,
        field_spec: SSNearestSurfaceFieldSpec,
    ) -> None:
        if inner_spec is None:
            inner_spec = SSInnerShellSpec.from_mapping(
                {
                    "use_object_inner_shell": False,
                    "use_floor_inner_shell": False,
                    "mesh_cache_size": field_spec.mesh_cache_size,
                }
            )
        if inner_spec.mesh_cache_size != field_spec.mesh_cache_size:
            raise SSNearestSurfaceFieldGeometryError(
                "inner-shell and nearest-field mesh cache sizes differ"
            )
        super().__init__(inner_spec)
        self.field_spec = field_spec
        self._open_mesh_cache: OrderedDict[
            tuple[str, str], _OpenSurfaceMesh
        ] = OrderedDict()
        self._field_cache: OrderedDict[tuple[Any, ...], NearestSurfaceField] = (
            OrderedDict()
        )

    def _put_open_mesh(
        self, key: tuple[str, str], value: _OpenSurfaceMesh
    ) -> None:
        self._open_mesh_cache[key] = value
        self._open_mesh_cache.move_to_end(key)
        while len(self._open_mesh_cache) > self.field_spec.mesh_cache_size:
            self._open_mesh_cache.popitem(last=False)

    def _put_field(
        self, key: tuple[Any, ...], value: NearestSurfaceField
    ) -> None:
        self._field_cache[key] = value
        self._field_cache.move_to_end(key)
        while len(self._field_cache) > self.field_spec.field_cache_size:
            self._field_cache.popitem(last=False)

    def _open_mesh(
        self, raw_root: Path, row: Mapping[str, Any]
    ) -> _OpenSurfaceMesh:
        path = self._mesh_path(raw_root, row)
        if path is None:
            return _OpenSurfaceMesh(None, None, None, 0, 0, "mesh_unavailable")
        key = (str(raw_root.resolve(strict=True)), str(path))
        cached = self._open_mesh_cache.pop(key, None)
        if cached is not None:
            self._open_mesh_cache[key] = cached
            return cached
        try:
            geometry = row.get("geometry")
            if not isinstance(geometry, Mapping):
                raise ValueError("geometry row is absent")
            with np.load(path, allow_pickle=False) as arrays:
                if {"vertices", "faces"}.issubset(arrays.files):
                    vertices = np.asarray(arrays["vertices"], dtype=np.float64)
                    faces = np.asarray(arrays["faces"], dtype=np.int64)
                else:
                    vertices_key = str(geometry.get("vertices_key", ""))
                    faces_key = str(geometry.get("faces_key", ""))
                    if (
                        not vertices_key
                        or not faces_key
                        or vertices_key not in arrays.files
                        or faces_key not in arrays.files
                    ):
                        raise ValueError("mesh NPZ keys differ")
                    vertices = np.asarray(arrays[vertices_key])
                    faces = np.asarray(arrays[faces_key], dtype=np.int64)
                    denominator = geometry.get("vertices_grid_denominator")
                    if denominator is not None:
                        vertices = vertices.astype(np.float64) / float(denominator)
                    else:
                        vertices = vertices.astype(np.float64)
            if (
                vertices.ndim != 2
                or vertices.shape[1:] != (3,)
                or faces.ndim != 2
                or faces.shape[1:] != (3,)
            ):
                raise ValueError("mesh arrays are malformed")
            input_face_count = int(len(faces))
            original = np.arange(input_face_count, dtype=np.int64)
            valid = (
                np.all(faces >= 0, axis=1)
                & np.all(faces < len(vertices), axis=1)
            )
            if len(vertices):
                referenced = vertices[
                    np.clip(faces, 0, len(vertices) - 1)
                ]
                valid &= np.isfinite(referenced).all(axis=(1, 2))
            else:
                valid[:] = False
            faces = faces[valid]
            original = original[valid]
            if len(faces):
                triangles = vertices[faces]
                raw_normal = np.cross(
                    triangles[:, 1] - triangles[:, 0],
                    triangles[:, 2] - triangles[:, 0],
                )
                nondegenerate = np.isfinite(raw_normal).all(axis=1) & (
                    np.linalg.norm(raw_normal, axis=1) > 1.0e-15
                )
                faces = faces[nondegenerate]
                original = original[nondegenerate]
            if not len(faces):
                raise ValueError("mesh has no usable triangle")
            value = _OpenSurfaceMesh(
                vertices=np.ascontiguousarray(vertices),
                faces=np.ascontiguousarray(faces),
                original_face_indices=np.ascontiguousarray(original),
                input_face_count=input_face_count,
                dropped_face_count=input_face_count - int(len(faces)),
                error=None,
            )
        except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
            value = _OpenSurfaceMesh(
                None,
                None,
                None,
                0,
                0,
                f"mesh_decode:{type(exc).__name__}",
            )
        self._put_open_mesh(key, value)
        return value

    @staticmethod
    def _inventory_rows(
        rows: Mapping[int, Mapping[str, Any]], target_id: str
    ) -> list[tuple[int, Mapping[str, Any]]]:
        result = [
            (label, row)
            for label, row in rows.items()
            if str(row.get("object_id")) != str(target_id)
        ]
        if len(result) == len(rows):
            raise SSNearestSurfaceFieldGeometryError(
                f"target {target_id!r} is absent from mesh inventory"
            )
        return result

    def _prepare(
        self,
        *,
        root: Path,
        scene_id: str,
        target_id: str,
        local_to_world: np.ndarray,
        inventory: Sequence[tuple[int, Mapping[str, Any]]],
    ) -> _PreparedTriangles:
        del scene_id
        transform = _validate_affine(local_to_world, label="local_to_world")
        try:
            world_to_local = np.linalg.inv(transform)
        except np.linalg.LinAlgError as exc:
            raise SSNearestSurfaceFieldGeometryError(
                "local_to_world is singular"
            ) from exc
        triangle_rows: list[np.ndarray] = []
        source_rows: list[np.ndarray] = []
        face_rows: list[np.ndarray] = []
        source_ids: list[str] = []
        unavailable = 0
        input_faces = 0
        dropped_faces = 0
        available = 0
        for ordinal, (label, row) in enumerate(inventory):
            source_id = f"{ordinal:06d}:{label}:{row.get('object_id', '')}"
            source_ids.append(source_id)
            mesh = self._open_mesh(root, row)
            input_faces += int(mesh.input_face_count)
            dropped_faces += int(mesh.dropped_face_count)
            source_to_world = np.asarray(
                row.get("source_local_to_render_world"), dtype=np.float64
            )
            if (
                mesh.vertices is None
                or mesh.faces is None
                or mesh.original_face_indices is None
                or source_to_world.shape != (4, 4)
                or not np.isfinite(source_to_world).all()
            ):
                unavailable += 1
                continue
            try:
                source_to_local = world_to_local @ _validate_affine(
                    source_to_world, label=f"source_to_world[{source_id}]"
                )
                vertices_local = _transform_points(mesh.vertices, source_to_local)
                triangles = vertices_local[mesh.faces]
                raw_normal = np.cross(
                    triangles[:, 1] - triangles[:, 0],
                    triangles[:, 2] - triangles[:, 0],
                )
                valid = np.isfinite(triangles).all(axis=(1, 2)) & (
                    np.linalg.norm(raw_normal, axis=1) > 1.0e-15
                )
                dropped_faces += int((~valid).sum())
                triangles = triangles[valid]
                original_faces = mesh.original_face_indices[valid]
            except (ValueError, RuntimeError, FloatingPointError):
                unavailable += 1
                continue
            if not len(triangles):
                unavailable += 1
                continue
            available += 1
            triangle_rows.append(np.ascontiguousarray(triangles))
            source_rows.append(
                np.full(len(triangles), ordinal, dtype=np.int32)
            )
            face_rows.append(np.ascontiguousarray(original_faces, dtype=np.int64))
        if triangle_rows:
            triangles_out = np.ascontiguousarray(np.concatenate(triangle_rows))
            sources_out = np.ascontiguousarray(np.concatenate(source_rows))
            faces_out = np.ascontiguousarray(np.concatenate(face_rows))
        else:
            triangles_out = np.zeros((0, 3, 3), dtype=np.float64)
            sources_out = np.zeros(0, dtype=np.int32)
            faces_out = np.zeros(0, dtype=np.int64)
        return _PreparedTriangles(
            triangles=triangles_out,
            source_ordinals=sources_out,
            face_indices=faces_out,
            source_ids=tuple(source_ids),
            source_count=len(inventory),
            available_source_count=available,
            unavailable_source_count=unavailable,
            input_face_count=input_faces,
            dropped_face_count=dropped_faces,
        )

    def build(
        self,
        *,
        raw_root: str | Path,
        scene_id: str,
        target_id: str,
        local_to_world: np.ndarray,
        floor_z_world: float | None,
        include_audit_geometry: bool = False,
    ) -> NearestSurfaceField:
        """Build or reuse one geometry field shared by all image variants."""
        if not isinstance(include_audit_geometry, bool):
            raise TypeError("include_audit_geometry must be bool")
        root = Path(raw_root).expanduser().resolve(strict=True)
        transform = _validate_affine(local_to_world, label="local_to_world")
        rows = self._scene_objects(root, str(scene_id))
        inventory = self._inventory_rows(rows, str(target_id))
        inventory_key = tuple(
            (
                int(label),
                str(row.get("object_id", "")),
                str(row.get("geometry", {}).get("path", ""))
                if isinstance(row.get("geometry"), Mapping)
                else "",
                np.ascontiguousarray(
                    np.asarray(row.get("source_local_to_render_world"), dtype=np.float64)
                ).tobytes(),
            )
            for label, row in inventory
        )
        key = (
            str(root),
            str(scene_id),
            str(target_id),
            transform.tobytes(),
            inventory_key,
            None if floor_z_world is None else float(floor_z_world),
            float(self.field_spec.tau_cells),
        )
        cached = self._field_cache.pop(key, None)
        if cached is not None:
            self._field_cache[key] = cached
            statistics = cached.statistics.copy()
            statistics[SURFACE_FIELD_STAT_NAMES.index("field_cache_hit")] = 1
            result = replace(cached, statistics=statistics)
            if include_audit_geometry:
                prepared = self._prepare(
                    root=root,
                    scene_id=str(scene_id),
                    target_id=str(target_id),
                    local_to_world=transform,
                    inventory=inventory,
                )
                result = replace(
                    result,
                    source_triangles=np.ascontiguousarray(
                        prepared.triangles.astype(np.float32)
                    ),
                    source_triangle_ordinals=np.ascontiguousarray(
                        prepared.source_ordinals.copy()
                    ),
                    source_triangle_face_indices=np.ascontiguousarray(
                        prepared.face_indices.copy()
                    ),
                )
            return result
        prepared = self._prepare(
            root=root,
            scene_id=str(scene_id),
            target_id=str(target_id),
            local_to_world=transform,
            inventory=inventory,
        )
        floor = (
            None
            if floor_z_world is None
            else _local_floor_plane(transform, float(floor_z_world))
        )
        field = build_nearest_surface_field(
            spec=self.field_spec,
            prepared=prepared,
            floor_plane_local=floor,
        )
        cached_field = replace(
            field,
            source_triangles=np.zeros((0, 3, 3), dtype=np.float32),
            source_triangle_ordinals=np.zeros(0, dtype=np.int32),
            source_triangle_face_indices=np.zeros(0, dtype=np.int64),
        )
        self._put_field(key, cached_field)
        return field if include_audit_geometry else cached_field


__all__ = [
    "NearestSurfaceField",
    "NearestSurfaceFieldBuilder",
    "SSNearestSurfaceFieldGeometryError",
    "SURFACE_CFG_KEEP_KEY",
    "SURFACE_DIRECTION_KEY",
    "SURFACE_FIELD_KEYS",
    "SURFACE_FIELD_STAT_NAMES",
    "SURFACE_NORMAL_KEY",
    "SURFACE_USDF_KEY",
    "build_nearest_surface_field",
    "r16_nodes_local",
]
