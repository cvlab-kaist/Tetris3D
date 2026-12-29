"""Shared on-the-fly geometry for an exact one-cell SS inner shell.

The implementation is consumed by training, inference helpers, tests, and the
debug exporter.  A normal-derived neighbor is only a *candidate*: it becomes
an inner-shell cell after a watertight source-mesh strict-interior test.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import trimesh
from trimesh.ray.ray_util import contains_points as ray_contains_points

from .config import SSInnerShellSpec


GRID_RESOLUTION = 16
TOKEN_COUNT = GRID_RESOLUTION**3
INNER_SHELL_STAT_NAMES = (
    "context_surface_cells",
    "object_candidate_cells",
    "object_inner_cells",
    "floor_inner_cells",
    "surface_collision_cells",
    "outside_rejected_cells",
    "boundary_rejected_cells",
    "unavailable_source_cells",
)
_STRICT_INSIDE_DIRECTIONS = np.asarray(
    (
        (0.4395064455, 0.617598629942, 0.652231566745),
        (0.2690691176, -0.5342238723, 0.8013358085),
        (-0.7212184451, 0.3112705143, 0.6187804599),
    ),
    dtype=np.float64,
)
_STRICT_INSIDE_DIRECTIONS /= np.linalg.norm(
    _STRICT_INSIDE_DIRECTIONS, axis=1, keepdims=True
)


class SSInnerShellGeometryError(RuntimeError):
    """Raised when immutable R16 or mesh-instance geometry is malformed."""


@dataclass(frozen=True)
class InnerShellField:
    """R16 surface/inner result and audit masks in canonical flat order."""

    surface_mask: np.ndarray
    surface_normal_local: np.ndarray
    object_inner_mask: np.ndarray
    floor_inner_mask: np.ndarray
    inner_shell_mask: np.ndarray
    object_candidate_mask: np.ndarray
    surface_collision_mask: np.ndarray
    outside_rejected_mask: np.ndarray
    boundary_rejected_mask: np.ndarray
    unavailable_source_mask: np.ndarray
    statistics: np.ndarray


@dataclass(frozen=True)
class InnerShellSolidQuery:
    """One source solid plus target-local -> source-local point transform."""

    mesh: trimesh.Trimesh
    point_transform: np.ndarray
    boundary_epsilon: float


@dataclass(frozen=True)
class _CachedMesh:
    mesh: trimesh.Trimesh | None
    boundary_epsilon: float
    reason: str | None


def _as_flat_bool(value: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (TOKEN_COUNT,):
        raise SSInnerShellGeometryError(f"{label} must be bool [4096]")
    return np.ascontiguousarray(array)


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise SSInnerShellGeometryError("point transform must be finite [4,4]")
    homogeneous = np.concatenate(
        (np.asarray(points, dtype=np.float64), np.ones((len(points), 1))), axis=1
    )
    result = homogeneous @ transform.T
    if not np.isfinite(result).all() or np.any(np.abs(result[:, 3]) < 1.0e-12):
        raise SSInnerShellGeometryError("homogeneous point transform is invalid")
    return np.ascontiguousarray(result[:, :3] / result[:, 3:4])


def _indices_to_local(indices: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        -0.5
        + np.asarray(indices, dtype=np.float64)
        / float(GRID_RESOLUTION - 1)
    )


def _flat_to_indices(flat: np.ndarray) -> np.ndarray:
    values = np.asarray(flat, dtype=np.int64)
    return np.column_stack(
        np.unravel_index(values, (GRID_RESOLUTION,) * 3)
    ).astype(np.int16, copy=False)


def _indices_to_flat(indices: np.ndarray) -> np.ndarray:
    return np.ravel_multi_index(
        np.asarray(indices, dtype=np.int64).T,
        (GRID_RESOLUTION,) * 3,
    )


def _six_neighbor_dilation(mask: np.ndarray) -> np.ndarray:
    grid = _as_flat_bool(mask, "dilation mask").reshape(
        (GRID_RESOLUTION,) * 3
    )
    result = np.zeros_like(grid)
    for axis in range(3):
        leading = [slice(None)] * 3
        trailing = [slice(None)] * 3
        leading[axis] = slice(1, None)
        trailing[axis] = slice(None, -1)
        result[tuple(leading)] |= grid[tuple(trailing)]
        result[tuple(trailing)] |= grid[tuple(leading)]
    return np.ascontiguousarray(result.reshape(-1))


def build_inner_shell_field(
    *,
    spec: SSInnerShellSpec,
    context_surface_mask: np.ndarray,
    context_surface_normal_local: np.ndarray,
    context_normal_valid_mask: np.ndarray,
    context_instance_id: np.ndarray,
    floor_surface_mask: np.ndarray,
    floor_below_mask: np.ndarray,
    solid_query_for_instance: Callable[[int], InnerShellSolidQuery | None],
) -> InnerShellField:
    """Build the shared training/inference surface and strict inner field.

    The callback only resolves geometry ownership. Candidate generation,
    boundary rejection, point-in-solid classification, collision handling,
    and floor dilation are single-sourced here.
    """
    context_surface = _as_flat_bool(
        context_surface_mask, "context_surface_mask"
    )
    normal_valid = _as_flat_bool(
        context_normal_valid_mask, "context_normal_valid_mask"
    )
    floor_surface = _as_flat_bool(floor_surface_mask, "floor_surface_mask")
    floor_below = _as_flat_bool(floor_below_mask, "floor_below_mask")
    normals = np.asarray(context_surface_normal_local)
    instance = np.asarray(context_instance_id)
    if (
        normals.dtype != np.float32
        or normals.shape != (TOKEN_COUNT, 3)
        or not np.isfinite(normals).all()
        or instance.dtype != np.int32
        or instance.shape != (TOKEN_COUNT,)
        or np.any(normal_valid & ~context_surface)
        or np.any(normals[~context_surface] != 0)
        or np.any(instance[~context_surface] != 0)
        or np.any(instance[context_surface] <= 0)
        or np.any(floor_surface & floor_below)
    ):
        raise SSInnerShellGeometryError("R16 inner-shell source contract differs")

    surface = np.ascontiguousarray(context_surface | floor_surface)
    surface_normal = normals.copy()
    surface_normal[~context_surface] = 0.0
    candidate_mask = np.zeros(TOKEN_COUNT, dtype=np.bool_)
    collision_mask = np.zeros(TOKEN_COUNT, dtype=np.bool_)
    outside_mask = np.zeros(TOKEN_COUNT, dtype=np.bool_)
    boundary_mask = np.zeros(TOKEN_COUNT, dtype=np.bool_)
    unavailable_mask = np.zeros(TOKEN_COUNT, dtype=np.bool_)
    object_inner = np.zeros(TOKEN_COUNT, dtype=np.bool_)

    if spec.use_object_inner_shell:
        source_flat = np.flatnonzero(context_surface & normal_valid)
        source_indices = _flat_to_indices(source_flat)
        source_normals = normals[source_flat]
        axes = np.argmax(np.abs(source_normals), axis=1)
        dominant = source_normals[np.arange(len(source_normals)), axes]
        usable = np.abs(dominant) > np.float32(1.0e-6)
        source_flat = source_flat[usable]
        source_indices = source_indices[usable]
        axes = axes[usable]
        dominant = dominant[usable]
        delta = np.zeros_like(source_indices)
        delta[np.arange(len(delta)), axes] = -np.sign(dominant).astype(
            np.int16
        )
        candidates = source_indices + delta
        in_bounds = ((candidates >= 0) & (candidates < GRID_RESOLUTION)).all(
            axis=1
        )
        candidates = candidates[in_bounds]
        source_flat = source_flat[in_bounds]
        candidate_flat = _indices_to_flat(candidates)
        candidate_mask[candidate_flat] = True
        collision = surface[candidate_flat]
        collision_mask[candidate_flat[collision]] = True

        query_candidates = candidates[~collision]
        query_flat = candidate_flat[~collision]
        query_source_flat = source_flat[~collision]
        query_instances = instance[query_source_flat]
        candidate_local = _indices_to_local(query_candidates)
        for label in np.unique(query_instances):
            selected = query_instances == label
            selected_flat = query_flat[selected]
            query = solid_query_for_instance(int(label))
            if query is None:
                unavailable_mask[selected_flat] = True
                continue
            transform = np.asarray(query.point_transform, dtype=np.float64)
            epsilon = float(query.boundary_epsilon)
            if (
                not isinstance(query.mesh, trimesh.Trimesh)
                or not query.mesh.is_watertight
                or transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.isfinite(epsilon)
                or epsilon <= 0.0
            ):
                unavailable_mask[selected_flat] = True
                continue
            points_source = _transform_points(
                candidate_local[selected], transform
            )
            try:
                inside = np.logical_and.reduce(
                    tuple(
                        np.asarray(
                            ray_contains_points(
                                query.mesh.ray,
                                points_source,
                                check_direction=direction,
                            ),
                            dtype=np.bool_,
                        )
                        for direction in _STRICT_INSIDE_DIRECTIONS
                    )
                )
                _, distance, _ = trimesh.proximity.closest_point(
                    query.mesh, points_source
                )
                distance = np.asarray(distance, dtype=np.float64)
                if (
                    inside.shape != (len(points_source),)
                    or distance.shape != (len(points_source),)
                    or not np.isfinite(distance).all()
                ):
                    raise ValueError("solid query shape differs")
            except (ValueError, RuntimeError, ModuleNotFoundError):
                unavailable_mask[selected_flat] = True
                continue
            boundary = distance <= epsilon
            accepted = inside & ~boundary
            object_inner[selected_flat[accepted]] = True
            boundary_mask[selected_flat[boundary]] = True
            outside_mask[selected_flat[~inside & ~boundary]] = True

    if spec.use_floor_inner_shell:
        floor_inner = _six_neighbor_dilation(floor_surface) & floor_below & ~surface
    else:
        floor_inner = np.zeros(TOKEN_COUNT, dtype=np.bool_)
    object_inner &= ~surface
    inner = np.ascontiguousarray((object_inner | floor_inner) & ~surface)
    if (
        np.any(inner & surface)
        or np.any(object_inner & surface)
        or np.any(floor_inner & surface)
    ):
        raise SSInnerShellGeometryError("surface/inner masks overlap")
    statistics = np.asarray(
        [
            int(context_surface.sum()),
            int(candidate_mask.sum()),
            int(object_inner.sum()),
            int(floor_inner.sum()),
            int(collision_mask.sum()),
            int(outside_mask.sum()),
            int(boundary_mask.sum()),
            int(unavailable_mask.sum()),
        ],
        dtype=np.int64,
    )
    return InnerShellField(
        surface_mask=surface,
        surface_normal_local=np.ascontiguousarray(surface_normal),
        object_inner_mask=np.ascontiguousarray(object_inner),
        floor_inner_mask=np.ascontiguousarray(floor_inner),
        inner_shell_mask=inner,
        object_candidate_mask=np.ascontiguousarray(candidate_mask),
        surface_collision_mask=np.ascontiguousarray(collision_mask),
        outside_rejected_mask=np.ascontiguousarray(outside_mask),
        boundary_rejected_mask=np.ascontiguousarray(boundary_mask),
        unavailable_source_mask=np.ascontiguousarray(unavailable_mask),
        statistics=statistics,
    )


class InnerShellBuilder:
    """Worker-local, corpus-aware cached strict-inner builder."""

    def __init__(self, spec: SSInnerShellSpec) -> None:
        self.spec = spec
        self._scene_cache: OrderedDict[
            tuple[str, str], dict[int, Mapping[str, Any]]
        ] = OrderedDict()
        self._mesh_cache: OrderedDict[tuple[str, str], _CachedMesh] = (
            OrderedDict()
        )

    def _put_lru(self, cache: OrderedDict, key: object, value: object) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self.spec.mesh_cache_size:
            cache.popitem(last=False)

    def _scene_objects(
        self, raw_root: Path, scene_id: str
    ) -> dict[int, Mapping[str, Any]]:
        root = raw_root.resolve(strict=True)
        key = (str(root), str(scene_id))
        cached = self._scene_cache.pop(key, None)
        if cached is not None:
            self._scene_cache[key] = cached
            return cached
        path = (
            root
            / "rendering"
            / "comob_render_v1"
            / str(scene_id)
            / "mesh_instances.json"
        )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SSInnerShellGeometryError(
                f"cannot read mesh_instances for scene {scene_id}"
            ) from exc
        objects = payload.get("objects")
        if (
            payload.get("schema") != "comob-compact-render-scene-v1"
            or not isinstance(objects, list)
        ):
            raise SSInnerShellGeometryError("mesh_instances schema differs")
        result: dict[int, Mapping[str, Any]] = {}
        for row in objects:
            if not isinstance(row, Mapping):
                raise SSInnerShellGeometryError("mesh instance row is malformed")
            label = row.get("instance_label")
            if (
                isinstance(label, bool)
                or not isinstance(label, int)
                or label <= 0
                or label in result
            ):
                raise SSInnerShellGeometryError(
                    "mesh instance labels must be unique positive integers"
                )
            result[label] = row
        self._put_lru(self._scene_cache, key, result)
        return result

    def _mesh_path(
        self, raw_root: Path, row: Mapping[str, Any]
    ) -> Path | None:
        geometry = row.get("geometry")
        if not isinstance(geometry, Mapping):
            return None
        value = geometry.get("path")
        if not isinstance(value, str) or not value:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = raw_root / path
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return None
        if not resolved.is_file() or resolved.is_symlink():
            return None
        return resolved

    def _source_mesh(
        self, raw_root: Path, row: Mapping[str, Any]
    ) -> _CachedMesh:
        root = raw_root.resolve(strict=True)
        path = self._mesh_path(root, row)
        if path is None:
            return _CachedMesh(None, 0.0, "mesh_unavailable")
        key = (str(root), str(path))
        cached = self._mesh_cache.pop(key, None)
        if cached is not None:
            self._mesh_cache[key] = cached
            return cached
        try:
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != {"vertices", "faces"}:
                    raise ValueError("mesh NPZ keys differ")
                vertices = np.asarray(arrays["vertices"], dtype=np.float64)
                faces = np.asarray(arrays["faces"], dtype=np.int64)
            if (
                vertices.ndim != 2
                or vertices.shape[1:] != (3,)
                or not len(vertices)
                or not np.isfinite(vertices).all()
                or faces.ndim != 2
                or faces.shape[1:] != (3,)
                or not len(faces)
                or np.any(faces < 0)
                or np.any(faces >= len(vertices))
            ):
                raise ValueError("mesh arrays are malformed")
            mesh = trimesh.Trimesh(
                vertices=vertices, faces=faces, process=False, validate=False
            )
            mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=9)
            mesh.remove_unreferenced_vertices()
            if not mesh.is_watertight:
                value = _CachedMesh(None, 0.0, "mesh_not_watertight")
            else:
                diagonal = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
                epsilon = max(diagonal * 1.0e-9, 1.0e-10)
                value = _CachedMesh(mesh, epsilon, None)
        except (OSError, ValueError, RuntimeError) as exc:
            value = _CachedMesh(None, 0.0, f"mesh_decode:{type(exc).__name__}")
        self._put_lru(self._mesh_cache, key, value)
        return value

    @staticmethod
    def _source_world_inverse(row: Mapping[str, Any]) -> np.ndarray | None:
        value = np.asarray(row.get("source_local_to_render_world"))
        if value.dtype.kind not in "fiu" or value.shape != (4, 4):
            return None
        value = value.astype(np.float64, copy=False)
        if not np.isfinite(value).all():
            return None
        try:
            inverse = np.linalg.inv(value)
        except np.linalg.LinAlgError:
            return None
        return np.ascontiguousarray(inverse)

    def build(
        self,
        *,
        raw_root: str | Path,
        scene_id: str,
        target_id: str,
        local_to_world: np.ndarray,
        context_surface_mask: np.ndarray,
        context_surface_normal_local: np.ndarray,
        context_normal_valid_mask: np.ndarray,
        context_instance_id: np.ndarray,
        floor_surface_mask: np.ndarray,
        floor_below_mask: np.ndarray,
    ) -> InnerShellField:
        """Return surface-only occupancy and a verified disjoint inner band."""
        del target_id
        root = Path(raw_root).expanduser().resolve(strict=True)
        transform = np.asarray(local_to_world, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise SSInnerShellGeometryError("local_to_world must be finite [4,4]")
        scene_objects: dict[int, Mapping[str, Any]] | None = None

        def resolve(label: int) -> InnerShellSolidQuery | None:
            nonlocal scene_objects
            if scene_objects is None:
                scene_objects = self._scene_objects(root, str(scene_id))
            row = scene_objects.get(int(label))
            if row is None:
                return None
            source_inverse = self._source_world_inverse(row)
            mesh_record = self._source_mesh(root, row)
            if source_inverse is None or mesh_record.mesh is None:
                return None
            return InnerShellSolidQuery(
                mesh=mesh_record.mesh,
                point_transform=np.ascontiguousarray(source_inverse @ transform),
                boundary_epsilon=mesh_record.boundary_epsilon,
            )

        return build_inner_shell_field(
            spec=self.spec,
            context_surface_mask=context_surface_mask,
            context_surface_normal_local=context_surface_normal_local,
            context_normal_valid_mask=context_normal_valid_mask,
            context_instance_id=context_instance_id,
            floor_surface_mask=floor_surface_mask,
            floor_below_mask=floor_below_mask,
            solid_query_for_instance=resolve,
        )


__all__ = [
    "GRID_RESOLUTION",
    "INNER_SHELL_STAT_NAMES",
    "InnerShellBuilder",
    "InnerShellField",
    "InnerShellSolidQuery",
    "SSInnerShellGeometryError",
    "TOKEN_COUNT",
    "build_inner_shell_field",
]
