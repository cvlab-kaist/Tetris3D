"""Sealed COMOB render corpus to camera-aligned Pixal R16 geometry."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image

from data_toolkit.object_level_scene_preprocessing.contracts import (
    deterministic_npz_bytes,
)
from pixal3d.exact_depth_floor_v1.geometry import (
    canonical_cell_size_world,
    voxelize_world_plane,
)
from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes

from .bulk_preprocess import (
    CENTERED_POST_SCALE_POLICY,
    MeshArrays,
    PairRejected,
    _build_pair,
    _decode_depth,
    _decode_instance,
    _decode_rgba,
    _webp_bytes,
    compute_fused_context_surface,
)


COMOB_ADAPTER_RUN_SCHEMA = "pixal3d-comob-compact-r16-run-v1"
COMOB_ADAPTER_TARGET_SCHEMA = "pixal3d-comob-compact-r16-target-v1"
COMOB_ADAPTER_PAIR_SCHEMA = "pixal3d-comob-compact-r16-pair-v1"
COMOB_R16_MESH_SCHEMA = "pixal3d-comob-r16-mesh-object-v1"
GRID_RESOLUTION = 16
NORMALIZATION_ORDER = (
    "source-local -> source-world(per-instance affine) -> "
    "normalized-render-world(scene affine) -> camera-aligned-target-R16"
)
R16_CENTERED_POST_SCALES = (
    1.1,
    1.2,
    1.3,
    1.4,
    1.5,
    1.6,
    1.7,
    1.8,
    1.9,
    2.0,
)


class ComobAdapterError(RuntimeError):
    """Raised when a sealed COMOB corpus cannot be adapted exactly."""


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComobAdapterError(f"JSON cannot be read: {path}") from exc
    if not isinstance(value, dict):
        raise ComobAdapterError(f"JSON root must be an object: {path}")
    return value


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_new(path, canonical_json_bytes(dict(value)) + b"\n")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    payload = b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)
    _write_new(path, payload)
    return {
        "path": path.name,
        "sha256": _sha256_bytes(payload),
        "bytes": len(payload),
        "record_count": len(payload.splitlines()),
    }


def _safe_component(value: str, label: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or "\0" in value
        or path.is_absolute()
        or len(path.parts) != 1
        or path.parts[0] in {".", ".."}
    ):
        raise ComobAdapterError(f"unsafe {label}: {value!r}")
    return value


def _canonical_array_hash(vertices: np.ndarray, faces: np.ndarray) -> str:
    digest = hashlib.sha256(b"comob-mesh-arrays-v1\0")
    for value, dtype in ((vertices, "<f8"), (faces, "<i8")):
        array = np.ascontiguousarray(value, dtype=dtype)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _transform(vertices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return vertices @ affine[:3, :3].T + affine[:3, 3]


def _validate_affine(value: Any, label: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12, rtol=0.0)
    ):
        raise ComobAdapterError(f"invalid affine {label}")
    return matrix


def _verify_file_record(
    corpus_root: Path,
    record: Mapping[str, Any],
    *,
    verify_content_sha256: bool = True,
) -> Path:
    path = _resolve_file_record(corpus_root, record)
    if path.stat().st_size != int(record["bytes"]):
        raise ComobAdapterError(f"sealed artifact size drift: {path}")
    sealed_sha = record["sha256"]
    if (
        verify_content_sha256
        and sealed_sha is not None
        and _sha256_file(path) != str(sealed_sha)
    ):
        raise ComobAdapterError(f"sealed artifact SHA drift: {path}")
    return path


def _resolve_file_record(corpus_root: Path, record: Mapping[str, Any]) -> Path:
    """Resolve a declared regular file without hashing or reading its payload."""
    relative = PurePosixPath(str(record["path"]))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ComobAdapterError(f"unsafe sealed artifact path: {relative}")
    path = corpus_root.joinpath(*relative.parts)
    if not path.is_file() or path.is_symlink():
        raise ComobAdapterError(f"sealed artifact missing or symlinked: {path}")
    return path


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ComobAdapterError(
                    f"invalid JSONL row {line_number}: {path}"
                ) from exc
            if not isinstance(row, dict):
                raise ComobAdapterError(
                    f"non-object JSONL row {line_number}: {path}"
                )
            yield row


def _verify_jsonl_inventory(
    corpus_root: Path,
    record: Mapping[str, Any],
    *,
    key_fields: Sequence[str],
    label: str,
) -> Path:
    """Stream one sealed inventory while checking identity and sorted keys."""
    path = _resolve_file_record(corpus_root, record)
    digest = hashlib.sha256()
    byte_count = 0
    record_count = 0
    previous_key: tuple[str, ...] | None = None
    with path.open("rb") as handle:
        for line_number, payload in enumerate(handle, 1):
            digest.update(payload)
            byte_count += len(payload)
            try:
                row = json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ComobAdapterError(
                    f"invalid {label} JSONL row {line_number}: {path}"
                ) from exc
            if not isinstance(row, dict):
                raise ComobAdapterError(
                    f"non-object {label} JSONL row {line_number}: {path}"
                )
            try:
                key = tuple(str(row[field]) for field in key_fields)
            except KeyError as exc:
                raise ComobAdapterError(
                    f"missing {label} key field at row {line_number}: {path}"
                ) from exc
            if previous_key is not None and key <= previous_key:
                problem = "duplicate" if key == previous_key else "unsorted"
                raise ComobAdapterError(
                    f"{problem} sealed {label} key at row {line_number}: {key}"
                )
            previous_key = key
            record_count += 1

    if byte_count != int(record["bytes"]):
        raise ComobAdapterError(f"{label} byte count drift: {path}")
    if record_count != int(record["record_count"]):
        raise ComobAdapterError(f"{label} record count drift: {path}")
    if digest.hexdigest() != str(record["sha256"]):
        raise ComobAdapterError(f"{label} SHA drift: {path}")
    return path


class _PairInventoryCursor:
    """Forward-only lookup for target-grouped rows in a sorted pair JSONL."""

    def __init__(self, path: Path) -> None:
        self._rows = _iter_jsonl(path)
        self._pending: dict[str, Any] | None = None
        self._last_requested: tuple[str, str] | None = None

    @staticmethod
    def _target_key(row: Mapping[str, Any]) -> tuple[str, str]:
        return str(row["scene_id"]), str(row["target_id"])

    def rows_for_target(
        self, scene_id: str, target_id: str
    ) -> dict[str, dict[str, Any]]:
        requested = (scene_id, target_id)
        if self._last_requested is not None and requested <= self._last_requested:
            raise ComobAdapterError(
                f"target inventory is not strictly sorted: {requested}"
            )
        self._last_requested = requested
        if self._pending is None:
            self._pending = next(self._rows, None)
        while (
            self._pending is not None
            and self._target_key(self._pending) < requested
        ):
            self._pending = next(self._rows, None)

        result: dict[str, dict[str, Any]] = {}
        while (
            self._pending is not None
            and self._target_key(self._pending) == requested
        ):
            pair_key = str(self._pending["pair_key"])
            if pair_key in result:
                raise ComobAdapterError(f"duplicate required pair key: {pair_key}")
            result[pair_key] = self._pending
            self._pending = next(self._rows, None)
        return result

    def close(self) -> None:
        self._rows.close()


def _read_jsonl_verified(
    corpus_root: Path, record: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Compatibility helper for small inventories; new large paths stream."""
    path = _verify_file_record(corpus_root, record)
    rows = list(_iter_jsonl(path))
    if len(rows) != int(record["record_count"]):
        raise ComobAdapterError(f"JSONL record count drift: {path}")
    return rows


def _load_local_mesh(
    *,
    row: Mapping[str, Any],
    corpus_root: Path,
    resolver_roots: Mapping[str, Path],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    geometry = row["geometry"]
    kind = str(geometry["kind"])
    if kind == "comob-v2-composition-cache":
        root_key = str(geometry.get("resolver_root_key", "source_cache_root"))
        if root_key not in resolver_roots:
            raise ComobAdapterError(f"geometry resolver root is absent: {root_key}")
        declared_relative = geometry.get("resolver_relative_path")
        if declared_relative is None:
            declared_path = Path(str(geometry["path"])).resolve()
            try:
                declared_relative = declared_path.relative_to(
                    resolver_roots[root_key]
                ).as_posix()
            except ValueError as exc:
                raise ComobAdapterError(
                    f"external mesh is outside resolver root: {declared_path}"
                ) from exc
        relative = PurePosixPath(str(declared_relative))
        if relative.is_absolute() or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            raise ComobAdapterError(f"unsafe external mesh path: {relative}")
        path = resolver_roots[root_key].joinpath(*relative.parts)
        expected_file_sha = str(geometry["sha256"])
        with np.load(path, allow_pickle=False) as archive:
            vertices = np.asarray(
                archive[str(geometry["vertices_key"])], dtype=np.float64
            ) / float(geometry["vertices_grid_denominator"])
            faces = np.asarray(archive[str(geometry["faces_key"])], dtype=np.int64)
    elif kind == "content-addressed-primitive-npz":
        relative = PurePosixPath(str(geometry["path"]))
        if relative.is_absolute() or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            raise ComobAdapterError(f"unsafe primitive mesh path: {relative}")
        path = corpus_root.joinpath(*relative.parts)
        expected_file_sha = None
        with np.load(path, allow_pickle=False) as archive:
            vertices = np.asarray(archive["vertices"], dtype=np.float64)
            faces = np.asarray(archive["faces"], dtype=np.int64)
    else:
        raise ComobAdapterError(f"unsupported geometry kind: {kind}")
    if not path.is_file() or path.is_symlink():
        raise ComobAdapterError(f"geometry missing or symlinked: {path}")
    if expected_file_sha is not None and _sha256_file(path) != expected_file_sha:
        raise ComobAdapterError(f"geometry file SHA drift: {path}")
    if (
        vertices.ndim != 2
        or vertices.shape[1:] != (3,)
        or faces.ndim != 2
        or faces.shape[1:] != (3,)
        or not len(vertices)
        or not len(faces)
        or not np.isfinite(vertices).all()
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise ComobAdapterError(f"invalid geometry arrays: {path}")
    logical_sha = _canonical_array_hash(vertices, faces)
    if logical_sha != str(row["mesh_array_sha256"]):
        raise ComobAdapterError(f"logical mesh SHA drift: {row['object_id']}")
    return (
        np.ascontiguousarray(vertices, dtype="<f8"),
        np.ascontiguousarray(faces, dtype="<i8"),
        {
            "kind": kind,
            "resolver_root_key": str(
                geometry.get(
                    "resolver_root_key",
                    "corpus_root" if kind == "content-addressed-primitive-npz" else "source_cache_root",
                )
            ),
            "resolver_relative_path": str(
                geometry.get("resolver_relative_path", geometry.get("path"))
            ),
            "file_sha256": _sha256_file(path),
            "logical_mesh_sha256": logical_sha,
        },
    )


def _scene_meshes(
    scene: Mapping[str, Any],
    *,
    corpus_root: Path,
    resolver_roots: Mapping[str, Path],
) -> tuple[list[MeshArrays], dict[str, Any], dict[str, dict[str, Any]]]:
    normalization = scene["normalization"]
    source_to_render = _validate_affine(
        normalization["source_to_render_world"], "source_to_render_world"
    )
    meshes: list[MeshArrays] = []
    audits: dict[str, Any] = {}
    identities: dict[str, dict[str, Any]] = {}
    all_vertices: list[np.ndarray] = []
    for row in scene["objects"]:
        object_id = _safe_component(str(row["object_id"]), "object id")
        local, faces, identity = _load_local_mesh(
            row=row, corpus_root=corpus_root, resolver_roots=resolver_roots
        )
        local_to_source = _validate_affine(
            row["source_local_to_source_world"],
            f"{object_id}.source_local_to_source_world",
        )
        declared_local_to_render = _validate_affine(
            row["source_local_to_render_world"],
            f"{object_id}.source_local_to_render_world",
        )
        composed = source_to_render @ local_to_source
        composition_error = float(np.max(np.abs(composed - declared_local_to_render)))
        if composition_error > 2.0e-10:
            raise ComobAdapterError(
                f"normalization order mismatch for {object_id}: {composition_error:.9g}"
            )
        world = _transform(local, declared_local_to_render)
        expected_bounds = np.asarray(row["render_world_bounds"], dtype=np.float64)
        actual_bounds = np.asarray([world.min(axis=0), world.max(axis=0)])
        bounds_error = float(np.max(np.abs(actual_bounds - expected_bounds)))
        if bounds_error > 2.0e-6:
            raise ComobAdapterError(
                f"render-world bounds mismatch for {object_id}: {bounds_error:.9g}"
            )
        meshes.append(
            MeshArrays(
                instance_id=int(row["instance_label"]),
                object_name=object_id,
                vertices_world=np.ascontiguousarray(world, dtype="<f8"),
                faces=faces,
            )
        )
        all_vertices.append(world)
        audits[object_id] = {
            "composition_max_abs_error": composition_error,
            "render_bounds_max_abs_error": bounds_error,
            "normalization_order": NORMALIZATION_ORDER,
        }
        identities[object_id] = identity
    union = np.concatenate(all_vertices, axis=0)
    bounds = np.asarray([union.min(axis=0), union.max(axis=0)])
    longest = float(np.max(bounds[1] - bounds[0]))
    center_error = float(np.max(np.abs((bounds[0] + bounds[1]) / 2.0)))
    if abs(longest - 1.0) > 2.0e-6 or center_error > 2.0e-6:
        raise ComobAdapterError(
            f"scene normalization audit failed: longest={longest}, center={center_error}"
        )
    return meshes, {
        "order": NORMALIZATION_ORDER,
        "scene_longest_extent": longest,
        "scene_aabb_center_max_abs": center_error,
        "objects": audits,
    }, identities


def _grid_centers(resolution: int = GRID_RESOLUTION) -> np.ndarray:
    indices = np.stack(
        np.meshgrid(
            np.arange(resolution),
            np.arange(resolution),
            np.arange(resolution),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    return -0.5 + indices.astype(np.float64) / float(resolution - 1)


def _inject_virtual_floor(
    arrays: dict[str, np.ndarray], *, floor_z_render: float
) -> dict[str, Any]:
    """Merge an analytic floor half-space while preserving audit components."""
    local_to_world = np.asarray(arrays["local_to_world"], dtype=np.float64)
    centers_local = _grid_centers()
    centers_world = _transform(centers_local, local_to_world)
    below = centers_world[:, 2] < float(floor_z_render)
    plane = voxelize_world_plane(
        local_to_world=local_to_world,
        plane_normal_world=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        plane_offset_world=-float(floor_z_render),
        grid_resolution=GRID_RESOLUTION,
    )
    floor_occupied = np.ascontiguousarray(below | plane.surface_mask)
    cell_size = canonical_cell_size_world(
        local_to_world, grid_resolution=GRID_RESOLUTION
    )
    distance = np.abs(centers_world[:, 2] - float(floor_z_render)) / cell_size
    normal_local_unscaled = local_to_world[:3, :3].T @ np.asarray(
        [0.0, 0.0, 1.0], dtype=np.float64
    )
    normal_local = normal_local_unscaled / np.linalg.norm(normal_local_unscaled)

    context_mask = np.asarray(arrays["preoccupied_mask"], dtype=np.uint8).astype(bool)
    context_distance = np.asarray(
        arrays["preoccupied_distance_cells"], dtype=np.float32
    ).copy()
    context_instance = np.asarray(arrays["preoccupied_instance_id"], dtype=np.int32).copy()
    context_normal = np.asarray(
        arrays["preoccupied_normal_local"], dtype=np.float32
    ).copy()
    context_normal_valid = np.asarray(
        arrays["preoccupied_normal_valid"], dtype=np.uint8
    ).copy()
    if any(
        value.shape[0] != GRID_RESOLUTION**3
        for value in (
            context_mask,
            context_distance,
            context_instance,
            context_normal,
            context_normal_valid,
        )
    ):
        raise ComobAdapterError("preoccupied R16 arrays have incompatible shapes")

    floor_wins = floor_occupied & (
        ~context_mask | plane.surface_mask | (distance <= context_distance)
    )
    merged_mask = context_mask | floor_occupied
    merged_distance = context_distance.copy()
    merged_distance[floor_wins] = distance[floor_wins].astype(np.float32)
    merged_instance = context_instance.copy()
    merged_instance[floor_wins] = 0
    merged_normal = context_normal.copy()
    merged_normal[floor_wins] = normal_local.astype(np.float32)
    merged_normal_valid = context_normal_valid.copy()
    merged_normal_valid[floor_wins] = 1

    arrays.update(
        {
            "context_preoccupied_mask": context_mask.astype(np.uint8),
            "context_preoccupied_distance_cells": context_distance,
            "context_preoccupied_instance_id": context_instance,
            "context_preoccupied_normal_local": context_normal,
            "context_preoccupied_normal_valid": context_normal_valid,
            "virtual_floor_below_mask": below.astype(np.uint8),
            "virtual_floor_surface_mask": plane.surface_mask.astype(np.uint8),
            "virtual_floor_occupied_mask": floor_occupied.astype(np.uint8),
            "virtual_floor_selected_mask": floor_wins.astype(np.uint8),
            "virtual_floor_distance_cells": np.asarray(distance, dtype="<f4"),
            "virtual_floor_normal_local": np.tile(
                normal_local.astype(np.float32), (GRID_RESOLUTION**3, 1)
            ),
            "preoccupied_mask": merged_mask.astype(np.uint8),
            "preoccupied_distance_cells": np.asarray(merged_distance, dtype="<f4"),
            "preoccupied_instance_id": np.asarray(merged_instance, dtype="<i4"),
            "preoccupied_normal_local": np.asarray(merged_normal, dtype="<f4"),
            "preoccupied_normal_valid": np.asarray(
                merged_normal_valid, dtype=np.uint8
            ),
        }
    )
    return {
        "floor_z_render": float(floor_z_render),
        "below_voxel_count": int(below.sum()),
        "surface_voxel_count": int(plane.surface_mask.sum()),
        "occupied_union_voxel_count": int(floor_occupied.sum()),
        "floor_selected_voxel_count": int(floor_wins.sum()),
        "context_voxel_count_before_floor": int(context_mask.sum()),
        "preoccupied_voxel_count_after_floor": int(merged_mask.sum()),
        "cell_size_render_world": float(cell_size),
        "below_rule": "R16 node-center render-world z < floor_z_render",
        "surface_rule": "cell AABB intersects analytic infinite plane",
        "instance_id": 0,
    }


def _target_surface_mask(mesh: MeshArrays, arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    local_to_world = np.asarray(arrays["local_to_world"], dtype=np.float64)
    surface = compute_fused_context_surface(
        [mesh],
        target_instance_id=-1,
        world_to_local=np.linalg.inv(local_to_world),
        local_to_world=local_to_world,
    )
    return np.asarray(surface["preoccupied_mask"], dtype=np.uint8).astype(bool)


def _qa_html(
    *,
    title: str,
    mesh: MeshArrays,
    arrays: Mapping[str, np.ndarray],
    pair_metadata: Mapping[str, Any],
) -> bytes:
    local_to_world = np.asarray(arrays["local_to_world"], dtype=np.float64)
    world_to_local = np.linalg.inv(local_to_world)
    vertices_local = _transform(mesh.vertices_world, world_to_local)
    stride = max(1, len(vertices_local) // 10000)
    vertices_local = vertices_local[::stride]
    grid = _grid_centers()
    target_surface = _target_surface_mask(mesh, arrays)
    context = np.asarray(arrays["context_preoccupied_mask"], dtype=np.uint8).astype(bool)
    floor = np.asarray(arrays["virtual_floor_occupied_mask"], dtype=np.uint8).astype(bool)
    traces: list[dict[str, Any]] = [
        {
            "type": "scatter3d",
            "mode": "markers",
            "name": "target mesh vertices",
            "x": vertices_local[:, 0].tolist(),
            "y": vertices_local[:, 1].tolist(),
            "z": vertices_local[:, 2].tolist(),
            "marker": {"size": 1, "color": "#66bfff", "opacity": 0.16},
        }
    ]
    for mask, color, name, size in (
        (target_surface, "#2f9eeb", "target surface R16", 4),
        (context, "#00c878", "non-target context", 5),
        (floor, "#ffb020", "virtual floor occupied", 4),
    ):
        points = grid[mask]
        traces.append(
            {
                "type": "scatter3d",
                "mode": "markers",
                "name": name,
                "x": points[:, 0].tolist(),
                "y": points[:, 1].tolist(),
                "z": points[:, 2].tolist(),
                "marker": {"size": size, "color": color, "opacity": 0.82},
            }
        )
    layout = {
        "title": title,
        "template": "plotly_dark",
        "scene": {
            "aspectmode": "cube",
            "xaxis": {"title": "R16 +X / image right", "range": [-0.55, 0.55]},
            "yaxis": {"title": "R16 +Y / camera up", "range": [-0.55, 0.55]},
            "zaxis": {"title": "R16 +Z / camera backward", "range": [-0.55, 0.55]},
        },
        "margin": {"l": 0, "r": 0, "t": 55, "b": 0},
        "annotations": [
            {
                "text": html.escape(json.dumps(pair_metadata["floor"], sort_keys=True)),
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": 0,
                "showarrow": False,
                "font": {"size": 10, "color": "#ddd"},
            }
        ],
    }
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script></head>"
        "<body style='margin:0;background:#111'><div id='p' style='width:100vw;height:100vh'></div>"
        f"<script>Plotly.newPlot('p',{json.dumps(traces, separators=(',', ':'))},"
        f"{json.dumps(layout, separators=(',', ':'))},{{responsive:true}});</script>"
        "</body></html>"
    ).encode("utf-8")


def _qa_2d(
    *,
    scene_rgb_path: Path,
    target_rgba_path: Path,
    crop_rgb: np.ndarray,
    depth_path: Path,
    instance_path: Path,
    target_label: int,
) -> bytes:
    import io
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Image.open(scene_rgb_path) as image:
        scene_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    with Image.open(target_rgba_path) as image:
        target_rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    depth = _decode_depth(depth_path)
    instance = _decode_instance(instance_path)
    foreground = np.isfinite(depth) & (depth > 0) & (depth < 1e4)
    depth_display = np.zeros_like(depth, dtype=np.float32)
    if foreground.any():
        low, high = np.percentile(depth[foreground], [2.0, 98.0])
        depth_display[foreground] = np.clip(
            (depth[foreground] - low) / max(float(high - low), 1e-8), 0, 1
        )
    visible = instance == int(target_label)
    amodal = target_rgba[..., 3] > 127
    overlay = scene_rgb.copy()
    overlay[amodal] = (0.55 * overlay[amodal] + 0.45 * np.asarray([255, 180, 0])).astype(np.uint8)
    overlay[visible] = (0.35 * overlay[visible] + 0.65 * np.asarray([0, 255, 120])).astype(np.uint8)
    figure, axes = plt.subplots(1, 6, figsize=(24, 4), dpi=110)
    for axis, image, title in zip(
        axes,
        (scene_rgb, target_rgba, crop_rgb, depth_display, instance, overlay),
        ("scene RGB", "target amodal RGBA", "saved R16 crop", "planar-z depth", "instance", "amodal/visible overlay"),
        strict=True,
    ):
        axis.imshow(image, cmap="viridis" if title in {"planar-z depth", "instance"} else None)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="PNG", bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


COMOB_ADAPTER_JOURNAL_SCHEMA = "pixal3d-comob-compact-r16-journal-v1"


def _open_comob_corpus(
    corpus_root: str | Path,
    *,
    verify_inventory_integrity: bool,
) -> dict[str, Any]:
    """Authenticate the sealed corpus once for any adapter driver."""
    corpus = Path(corpus_root).expanduser().resolve(strict=True)
    manifest_path = corpus / "manifest.json"
    manifest = _json(manifest_path)
    if (
        manifest.get("schema") != "comob-render-corpus-manifest-v1"
        or manifest.get("complete") is not True
        or manifest.get("sealed") is not True
    ):
        raise ComobAdapterError("input COMOB corpus is not sealed and complete")
    camera_contract_path = _verify_file_record(
        corpus, manifest["identity"]["camera_contract"]
    )
    camera_contract = _json(camera_contract_path)
    if (
        camera_contract.get("schema") != "comob-camera-model-v1"
        or camera_contract.get("projection_model") != "perspective-pinhole-no-distortion"
        or camera_contract.get("pixel_grid", {}).get("pixel_center")
        != "(column + 0.5, row + 0.5)"
    ):
        raise ComobAdapterError("unsupported COMOB camera contract")
    target_inventory_record = manifest["identity"]["target_inventory"]
    pair_inventory_record = manifest["identity"]["pair_inventory"]
    if verify_inventory_integrity:
        target_inventory_path = _verify_jsonl_inventory(
            corpus,
            target_inventory_record,
            key_fields=("scene_id", "target_id"),
            label="target inventory",
        )
        pair_inventory_path = _verify_jsonl_inventory(
            corpus,
            pair_inventory_record,
            key_fields=("pair_key",),
            label="pair inventory",
        )
    else:
        target_inventory_path = _resolve_file_record(
            corpus, target_inventory_record
        )
        pair_inventory_path = _resolve_file_record(corpus, pair_inventory_record)
    dataset_name = str(manifest["dataset_name"])
    resolver_roots = {
        key: Path(value).expanduser().resolve(strict=True)
        for key, value in manifest["geometry_portability"]["required_resolver_roots"].items()
    }
    resolver_roots["corpus_root"] = corpus
    return {
        "corpus": corpus,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "target_inventory_path": target_inventory_path,
        "pair_inventory_path": pair_inventory_path,
        "rendering": corpus / "rendering" / dataset_name,
        "resolver_roots": resolver_roots,
    }


def _process_accepted_target(
    *,
    corpus: Path,
    rendering: Path,
    resolver_roots: Mapping[str, Path],
    scene_contracts: dict[str, dict[str, Any]],
    scene_contract_records: dict[str, dict[str, Any]],
    pair_cursor: _PairInventoryCursor,
    target_row: Mapping[str, Any],
    target_output: Path,
    qa_dir: Path | None,
) -> dict[str, Any]:
    """Adapt one accepted target and return its complete journal record.

    The per-target write set and every payload byte are identical between the
    serial and sharded drivers; only the destination directories differ.  A
    ``qa_dir`` of ``None`` skips QA rendering without touching data outputs.
    """
    scene_id = _safe_component(str(target_row["scene_id"]), "scene id")
    target_id = _safe_component(str(target_row["target_id"]), "target id")
    raw_scene_contract = target_row.get("scene_contract")
    if not isinstance(raw_scene_contract, Mapping):
        raise ComobAdapterError(
            f"scene contract record is invalid: {scene_id}"
        )
    scene_contract_record = dict(raw_scene_contract)
    previous_record = scene_contract_records.get(scene_id)
    if previous_record is not None:
        if scene_contract_record != previous_record:
            raise ComobAdapterError(
                f"conflicting scene contracts: {scene_id}"
            )
    else:
        scene_contract_path = _verify_file_record(
            corpus, scene_contract_record
        )
        expected = rendering / scene_id / "mesh_instances.json"
        if scene_contract_path != expected:
            raise ComobAdapterError(
                f"scene contract path mismatch: {scene_id}"
            )
        scene_contract_records[scene_id] = scene_contract_record
        scene_contracts[scene_id] = _json(scene_contract_path)
    scene = scene_contracts[scene_id]
    pair_by_key = pair_cursor.rows_for_target(scene_id, target_id)
    scene_root = rendering / scene_id
    target_source = scene_root / "targets" / target_id
    meshes, normalization_audit, geometry_identities = _scene_meshes(
        scene, corpus_root=corpus, resolver_roots=resolver_roots
    )
    mesh_by_name = {mesh.object_name: mesh for mesh in meshes}
    if target_id not in mesh_by_name:
        raise ComobAdapterError(f"target mesh is absent: {scene_id}/{target_id}")
    target_mesh = mesh_by_name[target_id]
    target_source_row = next(
        row for row in scene["objects"] if row["object_id"] == target_id
    )
    if target_source_row.get("source_type") != "real_object":
        raise ComobAdapterError(f"COMOB target is not real: {scene_id}/{target_id}")
    floor_path = _verify_file_record(corpus, target_row["virtual_floor"])
    if floor_path != scene_root / "virtual_floor.json":
        raise ComobAdapterError(f"virtual floor path mismatch: {scene_id}")
    floor = _json(floor_path)
    floor_z = float(floor["floor_value_render"])
    cameras_path = _verify_file_record(corpus, target_row["camera_contract"])
    if cameras_path != target_source / "cameras.json":
        raise ComobAdapterError(
            f"target camera contract path mismatch: {scene_id}/{target_id}"
        )
    cameras = _json(cameras_path)
    if cameras.get("target_object_id") != target_id:
        raise ComobAdapterError(f"camera target mismatch: {scene_id}/{target_id}")
    camera_views = list(cameras.get("views", []))
    if not 1 <= len(camera_views) <= 8:
        raise ComobAdapterError(f"view count outside [1,8]: {scene_id}/{target_id}")
    if int(cameras.get("view_count", -1)) != len(camera_views):
        raise ComobAdapterError(f"camera view count drift: {scene_id}/{target_id}")

    pair_metadata_by_view: dict[str, Any] = {}
    local_to_world_rows: list[np.ndarray] = []
    world_to_local_rows: list[np.ndarray] = []
    successful_views: list[int] = []
    skipped_views: dict[str, str] = {}
    target_rejected_views: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    rejected_pair_rows: list[dict[str, Any]] = []
    qa_link: list[str] | None = None
    for view in camera_views:
        view_index = int(view["view_index"])
        pair_key = f"{scene_id}/{target_id}/{view_index:04d}"
        source_pair = pair_by_key.get(pair_key)
        if source_pair is None or source_pair.get("status") != "accepted":
            raise ComobAdapterError(f"sealed accepted pair missing: {pair_key}")
        artifacts = source_pair["artifacts"]
        scene_rgb_path = _verify_file_record(
            corpus,
            artifacts["scene_rgb"],
            verify_content_sha256=False,
        )
        depth_path = _verify_file_record(
            corpus,
            artifacts["scene_depth"],
            verify_content_sha256=False,
        )
        instance_path = _verify_file_record(
            corpus,
            artifacts["scene_instance"],
            verify_content_sha256=False,
        )
        target_rgba_path = _verify_file_record(
            corpus,
            artifacts["target_rgba"],
            verify_content_sha256=False,
        )
        intrinsics = np.asarray(view["intrinsics_K"], dtype=np.float64)
        cam2world = _validate_affine(view["cam2world"], f"{pair_key}.cam2world")
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ComobAdapterError(f"invalid per-view K: {pair_key}")
        try:
            crop_rgb, arrays, pair_metadata = _build_pair(
                rgba=_decode_rgba(target_rgba_path),
                scene_depth=_decode_depth(depth_path),
                instance_map=_decode_instance(instance_path),
                intrinsics=intrinsics,
                cam2world=cam2world,
                target_mesh=target_mesh,
                meshes=meshes,
                centered_post_scales=R16_CENTERED_POST_SCALES,
            )
        except PairRejected as exc:
            skipped_views[str(view_index)] = exc.code
            rejection = {
                "pair_key": pair_key,
                "scene_id": scene_id,
                "target_id": target_id,
                "view_index": view_index,
                "code": exc.code,
                "message": str(exc),
            }
            if exc.details:
                rejection["details"] = exc.details
            rejected_pair_rows.append(rejection)
            target_rejected_views.append(rejection)
            continue
        floor_audit = _inject_virtual_floor(arrays, floor_z_render=floor_z)
        local_to_world = np.asarray(arrays["local_to_world"], dtype="<f8")
        world_to_local = np.linalg.inv(local_to_world).astype("<f8")
        roundtrip_error = float(
            np.max(np.abs(world_to_local @ local_to_world - np.eye(4)))
        )
        if roundtrip_error > 1e-10:
            raise ComobAdapterError(f"R16 affine round-trip failed: {pair_key}")
        data_root = target_output / "objects" / target_id / "data"
        crop_payload = _webp_bytes(crop_rgb)
        condition_payload = deterministic_npz_bytes(arrays)
        _write_new(data_root / f"{view_index:04d}.webp", crop_payload)
        _write_new(data_root / f"{view_index:04d}.npz", condition_payload)
        scene_view_payload = deterministic_npz_bytes(
            {
                "intrinsics": np.asarray(intrinsics, dtype="<f8"),
                "cam2world": np.asarray(cam2world, dtype="<f8"),
                "scene_grid_to_world": np.asarray(cam2world, dtype="<f8"),
            }
        )
        _write_new(
            target_output / "scene" / "views" / f"{view_index:04d}.npz",
            scene_view_payload,
        )
        pair_metadata = {
            **pair_metadata,
            "schema_version": COMOB_ADAPTER_PAIR_SCHEMA,
            "pair_key": pair_key,
            "source_scene_id": scene_id,
            "target_id": target_id,
            "view_index": view_index,
            "intrinsics_scope": "per-view",
            "normalization_order": NORMALIZATION_ORDER,
            "r16_affine_roundtrip_max_abs_error": roundtrip_error,
            "floor": floor_audit,
            "source_artifacts": artifacts,
            "on_the_fly_dino": {
                "required": True,
                "scene_rgb": artifacts["scene_rgb"],
                "complete_target_rgba": artifacts["target_rgba"],
                "saved_target_crop_sha256": _sha256_bytes(crop_payload),
            },
            "condition_sha256": _sha256_bytes(condition_payload),
            "crop_sha256": _sha256_bytes(crop_payload),
        }
        _write_json(data_root / f"{view_index:04d}.json", pair_metadata)
        if qa_dir is not None and not successful_views:
            qa_base = f"{scene_id}--{target_id}--{view_index:04d}"
            qa_html_path = qa_dir / f"{qa_base}.html"
            qa_png_path = qa_dir / f"{qa_base}.png"
            _write_new(
                qa_html_path,
                _qa_html(
                    title=pair_key,
                    mesh=target_mesh,
                    arrays=arrays,
                    pair_metadata=pair_metadata,
                ),
            )
            _write_new(
                qa_png_path,
                _qa_2d(
                    scene_rgb_path=scene_rgb_path,
                    target_rgba_path=target_rgba_path,
                    crop_rgb=crop_rgb,
                    depth_path=depth_path,
                    instance_path=instance_path,
                    target_label=target_mesh.instance_id,
                ),
            )
            qa_link = [pair_key, qa_png_path.name, qa_html_path.name]
        successful_views.append(view_index)
        local_to_world_rows.append(local_to_world)
        world_to_local_rows.append(world_to_local)
        pair_metadata_by_view[str(view_index)] = pair_metadata
        pair_rows.append(
            {
                "pair_key": pair_key,
                "scene_id": scene_id,
                "target_id": target_id,
                "view_index": view_index,
                "condition_relative_path": (
                    f"{scene_id}/{target_id}/objects/{target_id}/data/{view_index:04d}.npz"
                ),
                "condition_sha256": pair_metadata["condition_sha256"],
                "crop_relative_path": (
                    f"{scene_id}/{target_id}/objects/{target_id}/data/{view_index:04d}.webp"
                ),
                "crop_sha256": pair_metadata["crop_sha256"],
                "source_pair_inventory_sha256": _sha256_bytes(
                    canonical_json_bytes(source_pair)
                ),
            }
        )
    if not successful_views:
        return {
            "schema_version": COMOB_ADAPTER_JOURNAL_SCHEMA,
            "scene_id": scene_id,
            "target_id": target_id,
            "successful": False,
            "target_inventory_row": None,
            "rejected_target_row": {
                "scene_id": scene_id,
                "target_id": target_id,
                "interaction": scene["interaction"],
                "reason": "all-r16-views-rejected",
                "source_view_count": len(camera_views),
                "rejected_views": target_rejected_views,
            },
            "pair_rows": pair_rows,
            "rejected_pair_rows": rejected_pair_rows,
            "qa_link": None,
        }

    mesh_arrays = {
        "vertices_render_world": np.asarray(target_mesh.vertices_world, dtype="<f8"),
        "faces": np.asarray(target_mesh.faces, dtype="<i8"),
        "view_indices": np.asarray(successful_views, dtype=np.uint8),
        "local_to_world": np.stack(local_to_world_rows).astype("<f8"),
        "world_to_local": np.stack(world_to_local_rows).astype("<f8"),
    }
    mesh_payload = deterministic_npz_bytes(mesh_arrays)
    mesh_path = target_output / "objects" / target_id / "mesh_r16.npz"
    _write_new(mesh_path, mesh_payload)
    object_record = {
        "schema_version": COMOB_R16_MESH_SCHEMA,
        "complete": True,
        "source_scene_id": scene_id,
        "target_id": target_id,
        "instance_label": target_mesh.instance_id,
        "successful_views": successful_views,
        "skipped_views": skipped_views,
        "pairs": pair_metadata_by_view,
        "mesh_relative_path": f"objects/{target_id}/mesh_r16.npz",
        "mesh_sha256": _sha256_bytes(mesh_payload),
        "vertex_count": len(target_mesh.vertices_world),
        "face_count": len(target_mesh.faces),
        "geometry_identity": geometry_identities[target_id],
        "persistent_glb": False,
    }
    _write_json(target_output / "objects" / target_id / "object.json", object_record)
    target_manifest = {
        "schema_version": COMOB_ADAPTER_TARGET_SCHEMA,
        "complete": True,
        "source_scene_id": scene_id,
        "target_id": target_id,
        "interaction": scene["interaction"],
        "view_count": len(successful_views),
        "skipped_view_count": len(skipped_views),
        "normalization_audit": normalization_audit,
        "virtual_floor": floor,
        "all_object_geometry_identity": geometry_identities,
        "target_object_manifest_sha256": _sha256_file(
            target_output / "objects" / target_id / "object.json"
        ),
    }
    _write_json(target_output / "manifest.json", target_manifest)
    return {
        "schema_version": COMOB_ADAPTER_JOURNAL_SCHEMA,
        "scene_id": scene_id,
        "target_id": target_id,
        "successful": True,
        "target_inventory_row": {
            "scene_id": scene_id,
            "target_id": target_id,
            "interaction": scene["interaction"],
            "view_count": len(successful_views),
            "skipped_view_count": len(skipped_views),
            "manifest_relative_path": f"{scene_id}/{target_id}/manifest.json",
            "manifest_sha256": _sha256_file(target_output / "manifest.json"),
        },
        "rejected_target_row": None,
        "pair_rows": pair_rows,
        "rejected_pair_rows": rejected_pair_rows,
        "qa_link": qa_link,
    }


def run_comob_compact_adapter(
    *,
    corpus_root: str | Path,
    output_root: str | Path,
    maximum_targets: int = 3,
    verify_inventory_integrity: bool = False,
) -> Path:
    """Adapt a deterministic inventory-order COMOB prefix atomically."""
    if maximum_targets < 1:
        raise ValueError("maximum_targets must be positive")
    destination = Path(output_root).expanduser().resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    opened = _open_comob_corpus(
        corpus_root, verify_inventory_integrity=verify_inventory_integrity
    )
    corpus = opened["corpus"]
    manifest_path = opened["manifest_path"]
    target_inventory_path = opened["target_inventory_path"]
    pair_inventory_path = opened["pair_inventory_path"]
    rendering = opened["rendering"]
    resolver_roots = opened["resolver_roots"]
    scene_contracts: dict[str, dict[str, Any]] = {}
    scene_contract_records: dict[str, dict[str, Any]] = {}

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.stage-", dir=destination.parent))
    pair_output_rows: list[dict[str, Any]] = []
    target_output_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    rejected_target_rows: list[dict[str, Any]] = []
    qa_links: list[tuple[str, str, str]] = []
    considered_target_count = 0
    candidate_source_exhausted = True
    pair_cursor = _PairInventoryCursor(pair_inventory_path)
    try:
        accepted_rows = (
            row
            for row in _iter_jsonl(target_inventory_path)
            if row.get("status") == "accepted"
        )
        for target_row in accepted_rows:
            if len(target_output_rows) == maximum_targets:
                candidate_source_exhausted = False
                break
            considered_target_count += 1
            scene_id = _safe_component(str(target_row["scene_id"]), "scene id")
            target_id = _safe_component(str(target_row["target_id"]), "target id")
            record = _process_accepted_target(
                corpus=corpus,
                rendering=rendering,
                resolver_roots=resolver_roots,
                scene_contracts=scene_contracts,
                scene_contract_records=scene_contract_records,
                pair_cursor=pair_cursor,
                target_row=target_row,
                target_output=stage / scene_id / target_id,
                qa_dir=stage / "qa",
            )
            pair_output_rows.extend(record["pair_rows"])
            rejected_rows.extend(record["rejected_pair_rows"])
            if record["successful"]:
                target_output_rows.append(record["target_inventory_row"])
                if record["qa_link"] is not None:
                    qa_links.append(tuple(record["qa_link"]))
            else:
                rejected_target_rows.append(record["rejected_target_row"])

        pair_inventory = _write_jsonl(
            stage / "pair_inventory.jsonl",
            sorted(pair_output_rows, key=lambda row: row["pair_key"]),
        )
        target_inventory = _write_jsonl(
            stage / "target_inventory.jsonl",
            sorted(target_output_rows, key=lambda row: (row["scene_id"], row["target_id"])),
        )
        rejected_inventory = _write_jsonl(
            stage / "rejected_pair_inventory.jsonl",
            sorted(rejected_rows, key=lambda row: row["pair_key"]),
        )
        rejected_target_inventory = _write_jsonl(
            stage / "rejected_target_inventory.jsonl",
            sorted(
                rejected_target_rows,
                key=lambda row: (row["scene_id"], row["target_id"]),
            ),
        )
        qa_rows = "\n".join(
            f"<tr><td>{html.escape(key)}</td><td><a href='{html.escape(png)}'>2D QA</a></td>"
            f"<td><a href='{html.escape(viewer)}'>interactive 3D R16</a></td></tr>"
            for key, png, viewer in qa_links
        )
        _write_new(
            stage / "qa" / "index.html",
            (
                "<!doctype html><html><head><meta charset='utf-8'><title>ComOb R16 preview</title>"
                "<style>body{font-family:sans-serif;background:#151515;color:#eee;padding:24px}"
                "table{border-collapse:collapse}td,th{border:1px solid #555;padding:10px}a{color:#69b7ff}</style>"
                "</head><body><h1>COMOB compact → Pixal R16 pilot</h1>"
                f"<p>Normalization: {html.escape(NORMALIZATION_ORDER)}</p>"
                "<table><tr><th>pair</th><th>2D</th><th>3D</th></tr>"
                f"{qa_rows}</table></body></html>"
            ).encode("utf-8"),
        )
        implementation_path = Path(__file__).resolve()
        root_manifest = {
            "schema_version": COMOB_ADAPTER_RUN_SCHEMA,
            "complete": bool(pair_output_rows)
            and (
                len(target_output_rows) == maximum_targets
                or candidate_source_exhausted
            ),
            "training_ready": False,
            "training_ready_reason": (
                "R16 preview. The training index is incomplete."
            ),
            "source_corpus_root": str(corpus),
            "source_corpus_manifest_sha256": _sha256_file(manifest_path),
            "adapter_source": {
                "path": str(implementation_path),
                "sha256": _sha256_file(implementation_path),
            },
            "normalization_order": NORMALIZATION_ORDER,
            "source_inventory_read": {
                "policy": "sorted-forward-stream-v1",
                "integrity_verification": (
                    "sha256-bytes-record-count-sorted-unique"
                    if verify_inventory_integrity
                    else "skipped"
                ),
                "integrity_verification_requested": verify_inventory_integrity,
                "candidate_selection": "accepted-targets-in-sealed-inventory-order",
                "stopped_after_requested_success_count": (
                    not candidate_source_exhausted
                ),
            },
            "r16_centered_post_scale": {
                "policy": CENTERED_POST_SCALE_POLICY,
                "candidates": list(R16_CENTERED_POST_SCALES),
                "selection": "first-target-containment-pass",
                "center_policy": "preserve-visible-derived-center",
                "target_mesh_dependent_fallback": True,
                "inference_matched": False,
            },
            "target_count": len(target_output_rows),
            "requested_target_count": maximum_targets,
            "accepted_candidate_target_count": (
                considered_target_count if candidate_source_exhausted else None
            ),
            "accepted_candidate_count_is_complete": candidate_source_exhausted,
            "considered_target_count": considered_target_count,
            "rejected_target_count": len(rejected_target_rows),
            "pair_count": len(pair_output_rows),
            "rejected_pair_count": len(rejected_rows),
            "pair_inventory": pair_inventory,
            "target_inventory": target_inventory,
            "rejected_pair_inventory": rejected_inventory,
            "rejected_target_inventory": rejected_target_inventory,
            "qa_index": "qa/index.html",
            "on_the_fly_dino": True,
            "persistent_glb": False,
            "split_assignment": "deferred until all preprocessing is complete",
        }
        _write_json(stage / "manifest.json", root_manifest)
        os.replace(stage, destination)
        return destination
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    finally:
        pair_cursor.close()


def _load_adapter_journals(journal_dir: Path) -> dict[str, dict[str, Any]]:
    """Read every worker journal record; the last record per target wins.

    Only the final line of a journal may be torn (the append crashed); a
    malformed line anywhere else is corruption and refuses the run.
    """
    records: dict[str, dict[str, Any]] = {}
    if not journal_dir.is_dir():
        return records
    for path in sorted(journal_dir.glob("worker-*.jsonl")):
        lines = path.read_bytes().splitlines()
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line_number == len(lines):
                    continue
                raise ComobAdapterError(
                    f"corrupt journal line {line_number}: {path}"
                ) from None
            if (
                not isinstance(row, dict)
                or row.get("schema_version") != COMOB_ADAPTER_JOURNAL_SCHEMA
            ):
                raise ComobAdapterError(f"unknown journal record: {path}")
            records[f'{row["scene_id"]}/{row["target_id"]}'] = row
    return records


def run_comob_compact_adapter_shard(
    *,
    corpus_root: str | Path,
    output_root: str | Path,
    maximum_targets: int,
    shard_index: int,
    shard_count: int,
    journal_dir: str | Path,
    verify_inventory_integrity: bool = False,
) -> dict[str, Any]:
    """Adapt this worker's deterministic slice of the accepted prefix."""
    if maximum_targets < 1:
        raise ValueError("maximum_targets must be positive")
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard_index/shard_count")
    opened = _open_comob_corpus(
        corpus_root, verify_inventory_integrity=verify_inventory_integrity
    )
    corpus = opened["corpus"]
    rendering = opened["rendering"]
    resolver_roots = opened["resolver_roots"]
    destination = Path(output_root).expanduser().resolve()
    if destination.is_symlink() or (
        destination.exists() and not destination.is_dir()
    ):
        raise ComobAdapterError(f"unsafe shard output root: {destination}")
    if (destination / "manifest.json").exists():
        raise ComobAdapterError(f"output root is already finalized: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    journal_root = Path(journal_dir).expanduser().resolve()
    journal_root.mkdir(parents=True, exist_ok=True)
    done = set(_load_adapter_journals(journal_root))
    journal_path = (
        journal_root / f"worker-{shard_index:03d}-of-{shard_count:03d}.jsonl"
    )
    scene_contracts: dict[str, dict[str, Any]] = {}
    scene_contract_records: dict[str, dict[str, Any]] = {}
    pair_cursor = _PairInventoryCursor(opened["pair_inventory_path"])
    processed = 0
    skipped = 0
    started = time.perf_counter()
    accepted_order = -1
    try:
        with journal_path.open("a", encoding="utf-8") as journal:
            for target_row in _iter_jsonl(opened["target_inventory_path"]):
                if target_row.get("status") != "accepted":
                    continue
                accepted_order += 1
                if accepted_order >= maximum_targets:
                    break
                if accepted_order % shard_count != shard_index:
                    continue
                scene_id = _safe_component(
                    str(target_row["scene_id"]), "scene id"
                )
                target_id = _safe_component(
                    str(target_row["target_id"]), "target id"
                )
                key = f"{scene_id}/{target_id}"
                if key in done:
                    skipped += 1
                    continue
                final_dir = destination / scene_id / target_id
                if final_dir.exists() or final_dir.is_symlink():
                    shutil.rmtree(final_dir)
                scene_dir = destination / scene_id
                scene_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir = scene_dir / f".stage-{target_id}-{os.getpid()}"
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                record = _process_accepted_target(
                    corpus=corpus,
                    rendering=rendering,
                    resolver_roots=resolver_roots,
                    scene_contracts=scene_contracts,
                    scene_contract_records=scene_contract_records,
                    pair_cursor=pair_cursor,
                    target_row=target_row,
                    target_output=tmp_dir,
                    qa_dir=None,
                )
                if record["successful"]:
                    os.replace(tmp_dir, final_dir)
                else:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                record["accepted_order"] = accepted_order
                journal.write(
                    canonical_json_bytes(record).decode("utf-8") + "\n"
                )
                journal.flush()
                os.fsync(journal.fileno())
                processed += 1
                if processed % 100 == 0:
                    elapsed = time.perf_counter() - started
                    print(
                        f"[r16-shard {shard_index:03d}/{shard_count:03d}] "
                        f"{processed} done, {skipped} resumed, "
                        f"{processed / elapsed:.2f} targets/s",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        pair_cursor.close()
    return {
        "schema_version": COMOB_ADAPTER_JOURNAL_SCHEMA,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "processed_target_count": processed,
        "resumed_target_count": skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "journal_path": str(journal_path),
    }


def run_comob_compact_adapter_qa_pass(
    *,
    corpus_root: str | Path,
    output_root: str | Path,
    maximum_targets: int,
    journal_dir: str | Path,
    qa_limit: int | None = None,
    verify_inventory_integrity: bool = False,
) -> dict[str, Any]:
    """Build the bounded QA sample from already-published shard payloads.

    One process renders Plotly/Matplotlib QA for the first ``qa_limit``
    accepted targets (inventory order) after the shard workers finish.  All
    QA inputs are read back from the published target directories, so no R16
    computation is repeated; the crop panel therefore shows the published
    (lossy) WebP rather than the pre-encode array.  Appends one record per
    target to ``qa-pass.jsonl``; ``finalize_comob_compact_adapter`` builds
    ``qa/index.html`` from that journal.
    """
    if maximum_targets < 1:
        raise ValueError("maximum_targets must be positive")
    if qa_limit is not None and qa_limit < 0:
        raise ValueError("qa_limit must be non-negative")
    opened = _open_comob_corpus(
        corpus_root, verify_inventory_integrity=verify_inventory_integrity
    )
    corpus = opened["corpus"]
    rendering = opened["rendering"]
    resolver_roots = opened["resolver_roots"]
    destination = Path(output_root).expanduser().resolve(strict=True)
    journal_root = Path(journal_dir).expanduser().resolve()
    journal_root.mkdir(parents=True, exist_ok=True)
    journal_path = journal_root / "qa-pass.jsonl"
    done: set[str] = set()
    if journal_path.is_file():
        for line in journal_path.read_bytes().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(f'{row["scene_id"]}/{row["target_id"]}')
    quota = maximum_targets if qa_limit is None else min(maximum_targets, qa_limit)
    scene_contracts: dict[str, dict[str, Any]] = {}
    scene_contract_records: dict[str, dict[str, Any]] = {}
    built = 0
    skipped = 0
    started = time.perf_counter()
    with journal_path.open("a", encoding="utf-8") as journal:
        accepted_order = -1
        for target_row in _iter_jsonl(opened["target_inventory_path"]):
            if target_row.get("status") != "accepted":
                continue
            accepted_order += 1
            if accepted_order >= quota:
                break
            scene_id = _safe_component(str(target_row["scene_id"]), "scene id")
            target_id = _safe_component(str(target_row["target_id"]), "target id")
            key = f"{scene_id}/{target_id}"
            if key in done:
                skipped += 1
                continue
            target_dir = destination / scene_id / target_id
            if not (target_dir / "manifest.json").is_file():
                continue
            object_record = _json(
                target_dir / "objects" / target_id / "object.json"
            )
            successful_views = [
                int(value) for value in object_record["successful_views"]
            ]
            view_index = successful_views[0]
            pair_key = f"{scene_id}/{target_id}/{view_index:04d}"
            data_root = target_dir / "objects" / target_id / "data"
            pair_metadata = _json(data_root / f"{view_index:04d}.json")
            with np.load(data_root / f"{view_index:04d}.npz") as payload:
                arrays = {name: payload[name] for name in payload.files}
            crop_rgb = np.asarray(
                Image.open(data_root / f"{view_index:04d}.webp").convert("RGB")
            )
            artifacts = pair_metadata["source_artifacts"]
            scene_rgb_path = _verify_file_record(
                corpus, artifacts["scene_rgb"], verify_content_sha256=False
            )
            depth_path = _verify_file_record(
                corpus, artifacts["scene_depth"], verify_content_sha256=False
            )
            instance_path = _verify_file_record(
                corpus, artifacts["scene_instance"], verify_content_sha256=False
            )
            target_rgba_path = _verify_file_record(
                corpus, artifacts["target_rgba"], verify_content_sha256=False
            )
            raw_scene_contract = target_row.get("scene_contract")
            if not isinstance(raw_scene_contract, Mapping):
                raise ComobAdapterError(
                    f"scene contract record is invalid: {scene_id}"
                )
            if scene_id not in scene_contracts:
                scene_contract_path = _verify_file_record(
                    corpus, dict(raw_scene_contract)
                )
                scene_contract_records[scene_id] = dict(raw_scene_contract)
                scene_contracts[scene_id] = _json(scene_contract_path)
            meshes, _, _ = _scene_meshes(
                scene_contracts[scene_id],
                corpus_root=corpus,
                resolver_roots=resolver_roots,
            )
            target_mesh = next(
                mesh for mesh in meshes if mesh.object_name == target_id
            )
            target_started = time.perf_counter()
            qa_dir = destination / "qa"
            qa_dir.mkdir(parents=True, exist_ok=True)
            qa_base = f"{scene_id}--{target_id}--{view_index:04d}"
            qa_html_path = qa_dir / f"{qa_base}.html"
            qa_png_path = qa_dir / f"{qa_base}.png"
            qa_html_path.unlink(missing_ok=True)
            qa_png_path.unlink(missing_ok=True)
            _write_new(
                qa_html_path,
                _qa_html(
                    title=pair_key,
                    mesh=target_mesh,
                    arrays=arrays,
                    pair_metadata=pair_metadata,
                ),
            )
            _write_new(
                qa_png_path,
                _qa_2d(
                    scene_rgb_path=scene_rgb_path,
                    target_rgba_path=target_rgba_path,
                    crop_rgb=crop_rgb,
                    depth_path=depth_path,
                    instance_path=instance_path,
                    target_label=target_mesh.instance_id,
                ),
            )
            target_elapsed = time.perf_counter() - target_started
            journal.write(
                canonical_json_bytes(
                    {
                        "schema_version": COMOB_ADAPTER_JOURNAL_SCHEMA,
                        "kind": "qa-pass",
                        "scene_id": scene_id,
                        "target_id": target_id,
                        "accepted_order": accepted_order,
                        "pair_key": pair_key,
                        "png": qa_png_path.name,
                        "html": qa_html_path.name,
                    }
                ).decode("utf-8")
                + "\n"
            )
            journal.flush()
            os.fsync(journal.fileno())
            built += 1
            if target_elapsed > 30.0:
                print(
                    f"[r16-qa-pass] slow QA target {key}: "
                    f"{target_elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
            if built % 10 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"[r16-qa-pass] {built} built, {skipped} resumed, "
                    f"{built / elapsed:.2f} targets/s",
                    file=sys.stderr,
                    flush=True,
                )
    return {
        "schema_version": COMOB_ADAPTER_JOURNAL_SCHEMA,
        "qa_built_count": built,
        "qa_resumed_count": skipped,
        "qa_quota": quota,
        "elapsed_seconds": time.perf_counter() - started,
        "journal_path": str(journal_path),
    }


def finalize_comob_compact_adapter(
    *,
    corpus_root: str | Path,
    output_root: str | Path,
    maximum_targets: int,
    journal_dir: str | Path,
    verify_inventory_integrity: bool = False,
) -> Path:
    """Assemble the canonical root from complete shard journals.

    The four inventories, the QA index, and the root manifest are byte
    identical to what a serial ``run_comob_compact_adapter`` over the same
    prefix would publish; ``manifest.json`` is written last as the commit
    marker.
    """
    if maximum_targets < 1:
        raise ValueError("maximum_targets must be positive")
    opened = _open_comob_corpus(
        corpus_root, verify_inventory_integrity=verify_inventory_integrity
    )
    manifest_path = opened["manifest_path"]
    destination = Path(output_root).expanduser().resolve(strict=True)
    if (destination / "manifest.json").exists():
        raise ComobAdapterError(f"output root is already finalized: {destination}")
    records = _load_adapter_journals(Path(journal_dir).expanduser().resolve())

    expected: list[str] = []
    candidate_source_exhausted = True
    accepted_order = -1
    for row in _iter_jsonl(opened["target_inventory_path"]):
        if row.get("status") != "accepted":
            continue
        accepted_order += 1
        if accepted_order >= maximum_targets:
            candidate_source_exhausted = False
            break
        scene_id = _safe_component(str(row["scene_id"]), "scene id")
        target_id = _safe_component(str(row["target_id"]), "target id")
        expected.append(f"{scene_id}/{target_id}")
    considered_target_count = len(expected)
    missing = [key for key in expected if key not in records]
    if missing:
        raise ComobAdapterError(
            f"{len(missing)} selected targets have no journal record; "
            f"first missing: {missing[0]}"
        )
    extra = set(records) - set(expected)
    if extra:
        raise ComobAdapterError(
            f"journal contains {len(extra)} records outside the selected prefix"
        )
    unsuccessful = [key for key in expected if not records[key]["successful"]]
    if not candidate_source_exhausted and unsuccessful:
        raise ComobAdapterError(
            "a prefix quota combined with rejected targets cannot reproduce "
            "serial selection semantics; run with maximum_targets covering "
            f"all accepted targets ({len(unsuccessful)} rejected in prefix)"
        )

    pair_output_rows: list[dict[str, Any]] = []
    target_output_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    rejected_target_rows: list[dict[str, Any]] = []
    qa_links: list[tuple[str, str, str]] = []
    for key in expected:
        record = records[key]
        pair_output_rows.extend(record["pair_rows"])
        rejected_rows.extend(record["rejected_pair_rows"])
        if record["successful"]:
            inventory_row = record["target_inventory_row"]
            published_manifest = destination / str(
                inventory_row["manifest_relative_path"]
            )
            if (
                not published_manifest.is_file()
                or _sha256_file(published_manifest)
                != str(inventory_row["manifest_sha256"])
            ):
                raise ComobAdapterError(
                    f"published target manifest drift: {key}"
                )
            target_output_rows.append(inventory_row)
        else:
            rejected_target_rows.append(record["rejected_target_row"])

    qa_journal_path = (
        Path(journal_dir).expanduser().resolve() / "qa-pass.jsonl"
    )
    if qa_journal_path.is_file():
        qa_rows: dict[str, dict[str, Any]] = {}
        for line in qa_journal_path.read_bytes().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qa_rows[f'{row["scene_id"]}/{row["target_id"]}'] = row
        unknown = set(qa_rows) - set(expected)
        if unknown:
            raise ComobAdapterError(
                f"QA journal covers {len(unknown)} targets outside the prefix"
            )
        for row in sorted(
            qa_rows.values(), key=lambda value: int(value["accepted_order"])
        ):
            for name in (row["png"], row["html"]):
                if not (destination / "qa" / str(name)).is_file():
                    raise ComobAdapterError(
                        f"QA journal references a missing file: {name}"
                    )
            qa_links.append(
                (str(row["pair_key"]), str(row["png"]), str(row["html"]))
            )

    for stale in destination.glob("*/.stage-*"):
        shutil.rmtree(stale, ignore_errors=True)
    for name in (
        "pair_inventory.jsonl",
        "target_inventory.jsonl",
        "rejected_pair_inventory.jsonl",
        "rejected_target_inventory.jsonl",
    ):
        (destination / name).unlink(missing_ok=True)
    (destination / "qa" / "index.html").unlink(missing_ok=True)

    pair_inventory = _write_jsonl(
        destination / "pair_inventory.jsonl",
        sorted(pair_output_rows, key=lambda row: row["pair_key"]),
    )
    target_inventory = _write_jsonl(
        destination / "target_inventory.jsonl",
        sorted(target_output_rows, key=lambda row: (row["scene_id"], row["target_id"])),
    )
    rejected_inventory = _write_jsonl(
        destination / "rejected_pair_inventory.jsonl",
        sorted(rejected_rows, key=lambda row: row["pair_key"]),
    )
    rejected_target_inventory = _write_jsonl(
        destination / "rejected_target_inventory.jsonl",
        sorted(
            rejected_target_rows,
            key=lambda row: (row["scene_id"], row["target_id"]),
        ),
    )
    qa_rows = "\n".join(
        f"<tr><td>{html.escape(key)}</td><td><a href='{html.escape(png)}'>2D QA</a></td>"
        f"<td><a href='{html.escape(viewer)}'>interactive 3D R16</a></td></tr>"
        for key, png, viewer in qa_links
    )
    _write_new(
        destination / "qa" / "index.html",
        (
            "<!doctype html><html><head><meta charset='utf-8'><title>ComOb R16 preview</title>"
            "<style>body{font-family:sans-serif;background:#151515;color:#eee;padding:24px}"
            "table{border-collapse:collapse}td,th{border:1px solid #555;padding:10px}a{color:#69b7ff}</style>"
            "</head><body><h1>COMOB compact → Pixal R16 pilot</h1>"
            f"<p>Normalization: {html.escape(NORMALIZATION_ORDER)}</p>"
            "<table><tr><th>pair</th><th>2D</th><th>3D</th></tr>"
            f"{qa_rows}</table></body></html>"
        ).encode("utf-8"),
    )
    implementation_path = Path(__file__).resolve()
    root_manifest = {
        "schema_version": COMOB_ADAPTER_RUN_SCHEMA,
        "complete": bool(pair_output_rows)
        and (
            len(target_output_rows) == maximum_targets
            or candidate_source_exhausted
        ),
        "training_ready": False,
        "training_ready_reason": (
            "R16 preview. The training index is incomplete."
        ),
        "source_corpus_root": str(opened["corpus"]),
        "source_corpus_manifest_sha256": _sha256_file(manifest_path),
        "adapter_source": {
            "path": str(implementation_path),
            "sha256": _sha256_file(implementation_path),
        },
        "normalization_order": NORMALIZATION_ORDER,
        "source_inventory_read": {
            "policy": "sorted-forward-stream-v1",
            "integrity_verification": (
                "sha256-bytes-record-count-sorted-unique"
                if verify_inventory_integrity
                else "skipped"
            ),
            "integrity_verification_requested": verify_inventory_integrity,
            "candidate_selection": "accepted-targets-in-sealed-inventory-order",
            "stopped_after_requested_success_count": (
                not candidate_source_exhausted
            ),
        },
        "r16_centered_post_scale": {
            "policy": CENTERED_POST_SCALE_POLICY,
            "candidates": list(R16_CENTERED_POST_SCALES),
            "selection": "first-target-containment-pass",
            "center_policy": "preserve-visible-derived-center",
            "target_mesh_dependent_fallback": True,
            "inference_matched": False,
        },
        "target_count": len(target_output_rows),
        "requested_target_count": maximum_targets,
        "accepted_candidate_target_count": (
            considered_target_count if candidate_source_exhausted else None
        ),
        "accepted_candidate_count_is_complete": candidate_source_exhausted,
        "considered_target_count": considered_target_count,
        "rejected_target_count": len(rejected_target_rows),
        "pair_count": len(pair_output_rows),
        "rejected_pair_count": len(rejected_rows),
        "pair_inventory": pair_inventory,
        "target_inventory": target_inventory,
        "rejected_pair_inventory": rejected_inventory,
        "rejected_target_inventory": rejected_target_inventory,
        "qa_index": "qa/index.html",
        "on_the_fly_dino": True,
        "persistent_glb": False,
        "split_assignment": "deferred until all preprocessing is complete",
    }
    _write_json(destination / "manifest.json", root_manifest)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--maximum-targets", type=int, default=3)
    parser.add_argument(
        "--verify-inventory-integrity",
        action="store_true",
        help=(
            "stream both full source inventories and verify their SHA, byte/row "
            "counts, sorted order, and unique keys before preprocessing"
        ),
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="run as one shard worker over accepted_order %% shard-count",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=None,
        help="total worker count for the deterministic modulo shard split",
    )
    parser.add_argument(
        "--journal-dir",
        type=Path,
        default=None,
        help="per-target resume journal directory (shard and finalize modes)",
    )
    parser.add_argument(
        "--qa-limit",
        type=int,
        default=None,
        help=(
            "qa-pass mode: build QA HTML/PNG only for the first N accepted "
            "targets in inventory order (omit for QA on every target)"
        ),
    )
    parser.add_argument(
        "--qa-pass",
        action="store_true",
        help=(
            "render the bounded QA sample from published shard payloads in "
            "one process (shard workers never build QA)"
        ),
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="assemble the canonical inventories/manifest from shard journals",
    )
    args = parser.parse_args()
    if args.finalize or args.qa_pass:
        if args.finalize and args.qa_pass:
            parser.error("--finalize and --qa-pass are separate steps")
        if args.journal_dir is None:
            parser.error("--finalize/--qa-pass require --journal-dir")
        if args.shard_index is not None or args.shard_count is not None:
            parser.error(
                "--finalize/--qa-pass exclude --shard-index/--shard-count"
            )
    if args.qa_pass:
        summary = run_comob_compact_adapter_qa_pass(
            corpus_root=args.corpus_root,
            output_root=args.output_root,
            maximum_targets=args.maximum_targets,
            journal_dir=args.journal_dir,
            qa_limit=args.qa_limit,
            verify_inventory_integrity=args.verify_inventory_integrity,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.qa_limit is not None:
        parser.error("--qa-limit is only meaningful with --qa-pass")
    if args.finalize:
        result = finalize_comob_compact_adapter(
            corpus_root=args.corpus_root,
            output_root=args.output_root,
            maximum_targets=args.maximum_targets,
            journal_dir=args.journal_dir,
            verify_inventory_integrity=args.verify_inventory_integrity,
        )
        print(result)
        return 0
    if (args.shard_index is None) != (args.shard_count is None):
        parser.error("--shard-index and --shard-count must be given together")
    if args.shard_index is not None:
        if args.journal_dir is None:
            parser.error("shard mode requires --journal-dir")
        summary = run_comob_compact_adapter_shard(
            corpus_root=args.corpus_root,
            output_root=args.output_root,
            maximum_targets=args.maximum_targets,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            journal_dir=args.journal_dir,
            verify_inventory_integrity=args.verify_inventory_integrity,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    print(
        "Source inventory: "
        + (
            "full streaming integrity verification enabled"
            if args.verify_inventory_integrity
            else "integrity verification skipped; reading required prefix only"
        ),
        flush=True,
    )
    result = run_comob_compact_adapter(
        corpus_root=args.corpus_root,
        output_root=args.output_root,
        maximum_targets=args.maximum_targets,
        verify_inventory_integrity=args.verify_inventory_integrity,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "COMOB_ADAPTER_JOURNAL_SCHEMA",
    "COMOB_ADAPTER_PAIR_SCHEMA",
    "COMOB_ADAPTER_RUN_SCHEMA",
    "COMOB_ADAPTER_TARGET_SCHEMA",
    "COMOB_R16_MESH_SCHEMA",
    "ComobAdapterError",
    "R16_CENTERED_POST_SCALES",
    "NORMALIZATION_ORDER",
    "finalize_comob_compact_adapter",
    "run_comob_compact_adapter",
    "run_comob_compact_adapter_qa_pass",
    "run_comob_compact_adapter_shard",
]
