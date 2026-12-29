"""Build a root-pinned exact visible-depth R16 sidecar for 3D-FRONT."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from data_toolkit.object_level_scene_preprocessing.contracts import (
    deterministic_npz_bytes,
)
from pixal3d.amodal_robustness_v1 import record_index as record_index_module
from pixal3d.amodal_robustness_v1.record_index import (
    PINNED_RECORD_INDEX_FILENAME,
    build_pinned_record_index,
    pinned_record_index_manifest,
)
from pixal3d.exact_depth_floor_v1 import geometry as exact_geometry
from pixal3d.exact_depth_floor_v1.geometry import build_exact_surface_field
from pixal3d.utils.adaptive_scene_conditioning_contract import (
    canonical_json_bytes,
)

from .bulk_preprocess import (
    BULK_OBJECT_SCHEMA,
    BULK_PAIR_SCHEMA,
    PAIR_ARRAY_NAMES,
    _decode_depth,
)
from .training_index import (
    RECORDS_FILENAME,
    TRAINING_INDEX_SCHEMA,
    TRAINING_RECORD_SCHEMA,
)


EXACT_DEPTH_3DFRONT_ROOT_SCHEMA = "pixal3d-3dfront-exact-depth-root-v1"
EXACT_DEPTH_3DFRONT_ROOM_SCHEMA = "pixal3d-3dfront-exact-depth-room-v1"
EXACT_DEPTH_3DFRONT_OBJECT_SCHEMA = "pixal3d-3dfront-exact-depth-object-v1"
EXACT_DEPTH_ARRAY_NAMES = (
    "exact_depth_valid_mask",
    "ray_direction_local",
    "source_pixel_id",
    "surface_offset_cells",
    "surface_point_local",
)
GRID_RESOLUTION = 16
DEPTH_LIMIT = 1.0e4
FLATTEN_ORDER = "x-major-y-middle-z-minor-v1"
SPLAT_POLICY = (
    "visible-metric-point-nearest-r16-half-cell-both-"
    "distance2-then-source-pixel-v1"
)


class ThreeDFrontExactDepthSidecarError(RuntimeError):
    """Stable failure for source drift or an incomplete sidecar build."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative(value: object, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ThreeDFrontExactDepthSidecarError(f"invalid {label}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ThreeDFrontExactDepthSidecarError(f"unsafe {label}: {value!r}")
    return path


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ThreeDFrontExactDepthSidecarError(f"cannot decode {label}") from exc
    if not isinstance(value, dict):
        raise ThreeDFrontExactDepthSidecarError(f"{label} is not an object")
    return value


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_new(path, canonical_json_bytes(dict(value)))


def _decode_instance(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError("instance raster is not PNG")
            value = np.asarray(image).copy()
    except (OSError, ValueError) as exc:
        raise ThreeDFrontExactDepthSidecarError(
            f"cannot decode instance raster: {path}"
        ) from exc
    if value.shape != (768, 768) or value.dtype.kind not in "iu":
        raise ThreeDFrontExactDepthSidecarError(
            f"instance raster contract differs: {path}"
        )
    return np.ascontiguousarray(value)


def _decode_local_to_world(path: Path) -> np.ndarray:
    payload = path.read_bytes()
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if tuple(sorted(archive.files)) != PAIR_ARRAY_NAMES:
                raise ValueError("condition array schema differs")
            value = np.asarray(archive["local_to_world"])
    except (OSError, ValueError, KeyError) as exc:
        raise ThreeDFrontExactDepthSidecarError(
            f"cannot decode condition transform: {path}"
        ) from exc
    if value.dtype != np.float64 or value.shape != (4, 4) or not np.isfinite(
        value
    ).all():
        raise ThreeDFrontExactDepthSidecarError(
            f"condition local_to_world contract differs: {path}"
        )
    return np.ascontiguousarray(value)


def _camera_contract(path: Path) -> tuple[np.ndarray, tuple[str, ...], list[np.ndarray]]:
    value = _read_json(path, label="3D-FRONT camera")
    objects = value.get("objects_rendered")
    views = value.get("views")
    intrinsics = np.asarray(value.get("intrinsics_K"), dtype=np.float64)
    if (
        value.get("resolution") != [768, 768]
        or not isinstance(objects, list)
        or not objects
        or len(objects) != len(set(objects))
        or any(not isinstance(item, str) or not item or "/" in item for item in objects)
        or not isinstance(views, list)
        or len(views) != 8
        or intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
    ):
        raise ThreeDFrontExactDepthSidecarError("camera contract differs")
    transforms: list[np.ndarray] = []
    for index, row in enumerate(views):
        transform = np.asarray(
            row.get("cam2world") if isinstance(row, Mapping) else None,
            dtype=np.float64,
        )
        if (
            not isinstance(row, Mapping)
            or row.get("index") != index
            or transform.shape != (4, 4)
            or not np.isfinite(transform).all()
        ):
            raise ThreeDFrontExactDepthSidecarError("camera view contract differs")
        transforms.append(np.ascontiguousarray(transform))
    return np.ascontiguousarray(intrinsics), tuple(objects), transforms


def _read_training_index(
    root: Path, expected_manifest_sha256: str
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    manifest_path = root / "manifest.json"
    manifest_payload = manifest_path.read_bytes()
    if _sha256_bytes(manifest_payload) != expected_manifest_sha256:
        raise ThreeDFrontExactDepthSidecarError(
            "training-index manifest differs from caller pin"
        )
    manifest = json.loads(manifest_payload)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != TRAINING_INDEX_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("split") != "train"
        or manifest.get("records_filename") != RECORDS_FILENAME
        or not _is_sha256(manifest.get("records_sha256"))
        or not isinstance(manifest.get("record_count"), int)
    ):
        raise ThreeDFrontExactDepthSidecarError("training index is incomplete")
    records_path = root / RECORDS_FILENAME
    records_payload = records_path.read_bytes()
    records_sha256 = _sha256_bytes(records_payload)
    if records_sha256 != manifest["records_sha256"]:
        raise ThreeDFrontExactDepthSidecarError("training records SHA differs")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, line in enumerate(records_payload.splitlines()):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ThreeDFrontExactDepthSidecarError(
                f"training record {index} cannot decode"
            ) from exc
        if (
            not isinstance(record, dict)
            or record.get("schema_version") != TRAINING_RECORD_SCHEMA
            or not isinstance(record.get("pair_key"), str)
            or record["pair_key"] in seen
            or not isinstance(record.get("object_id"), str)
            or "/" in record["object_id"]
            or isinstance(record.get("view_index"), bool)
            or not isinstance(record.get("view_index"), int)
            or not 0 <= record["view_index"] < 8
            or not _is_sha256(record.get("condition_sha256"))
        ):
            raise ThreeDFrontExactDepthSidecarError(
                f"training record {index} contract differs"
            )
        _safe_relative(record.get("scene_id"), label="scene id")
        seen.add(record["pair_key"])
        records.append(record)
    if len(records) != manifest["record_count"]:
        raise ThreeDFrontExactDepthSidecarError("training record count differs")
    return manifest, records, records_sha256


def _validate_field(field, *, pair_key: str) -> None:
    valid = field.depth_valid_mask
    offsets = field.surface_offset_cells
    rays = field.ray_direction_local
    points = field.surface_point_local
    source_ids = field.source_pixel_id
    if (
        valid.dtype != np.bool_
        or valid.shape != (GRID_RESOLUTION**3,)
        or offsets.dtype != np.float32
        or offsets.shape != (GRID_RESOLUTION**3, 3)
        or rays.dtype != np.float32
        or rays.shape != (GRID_RESOLUTION**3, 3)
        or points.dtype != np.float32
        or points.shape != (GRID_RESOLUTION**3, 3)
        or source_ids.dtype != np.int64
        or source_ids.shape != (GRID_RESOLUTION**3,)
        or not np.isfinite(offsets).all()
        or not np.isfinite(rays).all()
        or not np.isfinite(points).all()
        or np.any(offsets[~valid] != 0)
        or np.any(rays[~valid] != 0)
        or np.any(points[~valid] != 0)
        or np.any(source_ids[~valid] != -1)
        or np.any(np.abs(offsets[valid]) > 0.500001)
    ):
        raise ThreeDFrontExactDepthSidecarError(
            f"exact field contract differs: {pair_key}"
        )
    if valid.any() and not np.allclose(
        np.linalg.norm(rays[valid], axis=1), 1.0, rtol=0.0, atol=2.0e-6
    ):
        raise ThreeDFrontExactDepthSidecarError(
            f"exact rays are not unit: {pair_key}"
        )


def _publish_room(
    *,
    raw_root_text: str,
    geometry_root_text: str,
    stage_root_text: str,
    scene_id: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Publish one room; shared view rasters are decoded exactly once."""
    started = time.perf_counter()
    raw_root = Path(raw_root_text)
    geometry_root = Path(geometry_root_text)
    stage_root = Path(stage_root_text)
    scene = _safe_relative(scene_id, label="scene id")
    raw_scene = raw_root.joinpath(*scene.parts)
    geometry_scene = geometry_root.joinpath(*scene.parts)
    intrinsics, objects, transforms = _camera_contract(raw_scene / "cameras.json")
    camera_sha256 = _sha256_file(raw_scene / "cameras.json")
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for record in records:
        grouped.setdefault(int(record["view_index"]), []).append(record)

    object_pairs: dict[str, list[dict[str, Any]]] = {}
    object_manifests: dict[str, dict[str, Any]] = {}
    indexed: list[tuple[str, str]] = []
    decode_seconds = 0.0
    splat_seconds = 0.0
    for view, view_records in sorted(grouped.items()):
        decode_started = time.perf_counter()
        depth_path = raw_scene / "scene" / f"depth_{view:04d}.exr"
        instance_path = raw_scene / "scene" / f"instance_{view:04d}.png"
        depth_sha256 = _sha256_file(depth_path)
        instance_sha256 = _sha256_file(instance_path)
        depth = np.asarray(_decode_depth(depth_path), dtype=np.float32)
        instance = _decode_instance(instance_path)
        decode_seconds += time.perf_counter() - decode_started
        if depth.shape != (768, 768) or not np.isfinite(depth).all():
            raise ThreeDFrontExactDepthSidecarError(
                f"scene depth contract differs: {scene_id}/{view:04d}"
            )

        for record in view_records:
            object_id = str(record["object_id"])
            pair_key = str(record["pair_key"])
            object_root = geometry_scene / "objects" / object_id
            object_manifest_path = object_root / "object.json"
            object_manifest = object_manifests.get(object_id)
            if object_manifest is None:
                object_manifest = _read_json(
                    object_manifest_path, label="geometry object manifest"
                )
                object_manifests[object_id] = object_manifest
            pair_metadata = object_manifest.get("pairs", {}).get(str(view))
            expected_instance = objects.index(object_id) + 1 if object_id in objects else -1
            if (
                object_manifest.get("schema_version") != BULK_OBJECT_SCHEMA
                or object_manifest.get("object_id") != object_id
                or object_manifest.get("instance_label") != expected_instance
                or not isinstance(pair_metadata, Mapping)
                or pair_metadata.get("schema_version") != BULK_PAIR_SCHEMA
                or pair_metadata.get("condition_sha256")
                != record["condition_sha256"]
            ):
                raise ThreeDFrontExactDepthSidecarError(
                    f"camera/object/condition join differs: {pair_key}"
                )
            condition_path = object_root / "data" / f"{view:04d}.npz"
            if (
                condition_path.stat().st_size
                != pair_metadata.get("condition_size_bytes")
                or _sha256_file(condition_path) != record["condition_sha256"]
            ):
                raise ThreeDFrontExactDepthSidecarError(
                    f"condition bytes differ: {pair_key}"
                )
            local_to_world = _decode_local_to_world(condition_path)
            target_instance_mask = np.ascontiguousarray(
                instance == expected_instance, dtype=np.bool_
            )
            physical_visible = np.ascontiguousarray(
                target_instance_mask
                & np.isfinite(depth)
                & (depth > 0.0)
                & (depth < DEPTH_LIMIT),
                dtype=np.bool_,
            )
            splat_started = time.perf_counter()
            field = build_exact_surface_field(
                scene_depth=depth,
                visible_mask=physical_visible,
                intrinsics=intrinsics,
                cam2world=transforms[view],
                local_to_world=local_to_world,
                grid_resolution=GRID_RESOLUTION,
                depth_limit=DEPTH_LIMIT,
            )
            splat_seconds += time.perf_counter() - splat_started
            _validate_field(field, pair_key=pair_key)
            if physical_visible.any() and not field.depth_valid_mask.any():
                raise ThreeDFrontExactDepthSidecarError(
                    f"visible pair produced no exact R16 cell: {pair_key}"
                )
            arrays = {
                "exact_depth_valid_mask": field.depth_valid_mask.astype(np.uint8),
                "surface_offset_cells": field.surface_offset_cells,
                "ray_direction_local": field.ray_direction_local,
                "surface_point_local": field.surface_point_local,
                "source_pixel_id": field.source_pixel_id,
            }
            if tuple(sorted(arrays)) != EXACT_DEPTH_ARRAY_NAMES:
                raise ThreeDFrontExactDepthSidecarError("exact array schema drift")
            payload = deterministic_npz_bytes(arrays)
            relative = scene.joinpath(
                "objects", object_id, "exact_depth", f"{view:04d}.npz"
            )
            output_path = stage_root.joinpath(*relative.parts)
            _write_new(output_path, payload)
            payload_sha256 = _sha256_bytes(payload)
            indexed.append((relative.as_posix(), payload_sha256))
            object_pairs.setdefault(object_id, []).append(
                {
                    "pair_key": pair_key,
                    "view_index": view,
                    "npz_path": f"exact_depth/{view:04d}.npz",
                    "npz_sha256": payload_sha256,
                    "npz_size_bytes": len(payload),
                    "grid_resolution": GRID_RESOLUTION,
                    "flatten_order": FLATTEN_ORDER,
                    "splat_policy": SPLAT_POLICY,
                    "source_condition_sha256": record["condition_sha256"],
                    "source_local_to_world_sha256": _sha256_bytes(
                        local_to_world.tobytes(order="C")
                    ),
                    "source_camera_sha256": camera_sha256,
                    "source_scene_depth_sha256": depth_sha256,
                    "source_scene_instance_sha256": instance_sha256,
                    "instance_label": expected_instance,
                    "target_instance_pixel_count": int(
                        target_instance_mask.sum()
                    ),
                    "physical_visible_pixel_count": int(physical_visible.sum()),
                    "source_visible_pixel_count": int(
                        field.source_visible_pixel_count
                    ),
                    "valid_cell_count": int(field.depth_valid_mask.sum()),
                }
            )

    object_rows = []
    for object_id in sorted(object_pairs, key=lambda value: value.encode("utf-8")):
        pairs = sorted(object_pairs[object_id], key=lambda row: row["view_index"])
        object_path = stage_root.joinpath(
            *scene.parts, "objects", object_id, "manifest.json"
        )
        _write_json(
            object_path,
            {
                "schema_version": EXACT_DEPTH_3DFRONT_OBJECT_SCHEMA,
                "complete": True,
                "scene_id": scene_id,
                "object_id": object_id,
                "pair_count": len(pairs),
                "pairs": pairs,
            },
        )
        object_rows.append(
            {
                "object_id": object_id,
                "pair_count": len(pairs),
                "manifest_sha256": _sha256_file(object_path),
            }
        )
    room_path = stage_root.joinpath(*scene.parts, "manifest.json")
    _write_json(
        room_path,
        {
            "schema_version": EXACT_DEPTH_3DFRONT_ROOM_SCHEMA,
            "complete": True,
            "scene_id": scene_id,
            "object_count": len(object_rows),
            "pair_count": len(indexed),
            "objects": object_rows,
        },
    )
    return {
        "scene_id": scene_id,
        "pair_count": len(indexed),
        "manifest_sha256": _sha256_file(room_path),
        "indexed": indexed,
        "decode_seconds": decode_seconds,
        "splat_seconds": splat_seconds,
        "wall_seconds": time.perf_counter() - started,
    }


def run_3dfront_exact_depth_sidecar(
    *,
    training_index_root: str | Path,
    expected_training_index_manifest_sha256: str,
    output_root: str | Path,
    workers: int = 16,
    max_in_flight: int | None = None,
    maximum_records: int | None = None,
) -> Path:
    """Publish a deterministic exact-depth corpus without touching sources."""
    if not _is_sha256(expected_training_index_manifest_sha256):
        raise ValueError("expected training-index manifest SHA must be lowercase")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be positive")
    if max_in_flight is None:
        max_in_flight = max(1, workers * 2)
    if (
        isinstance(max_in_flight, bool)
        or not isinstance(max_in_flight, int)
        or max_in_flight <= 0
    ):
        raise ValueError("max_in_flight must be positive")
    index_root = Path(training_index_root).expanduser().resolve(strict=True)
    manifest, records, records_sha256 = _read_training_index(
        index_root, expected_training_index_manifest_sha256
    )
    if maximum_records is not None:
        if (
            isinstance(maximum_records, bool)
            or not isinstance(maximum_records, int)
            or maximum_records <= 0
        ):
            raise ValueError("maximum_records must be positive")
        records = records[:maximum_records]
    raw_root = Path(str(manifest["dataset_root"])).resolve(strict=True)
    geometry_root = Path(str(manifest["geometry_root"])).resolve(strict=True)
    destination = Path(output_root).expanduser().resolve(strict=False)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.stage-", dir=destination.parent)
    )
    producer_source = Path(__file__).resolve()
    geometry_source = Path(exact_geometry.__file__).resolve()
    membership_source = Path(record_index_module.__file__).resolve()
    source_hashes = {
        "producer_source_sha256": _sha256_file(producer_source),
        "geometry_source_sha256": _sha256_file(geometry_source),
        "record_index_source_sha256": _sha256_file(membership_source),
    }
    started = time.perf_counter()
    try:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            grouped.setdefault(str(record["scene_id"]), []).append(record)
        scene_ids = sorted(grouped, key=lambda value: value.encode("utf-8"))
        results: dict[str, dict[str, Any]] = {}
        pending = {}
        iterator = iter(scene_ids)
        exhausted = False
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            while pending or not exhausted:
                while len(pending) < max_in_flight and not exhausted:
                    try:
                        scene_id = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    future = executor.submit(
                        _publish_room,
                        raw_root_text=str(raw_root),
                        geometry_root_text=str(geometry_root),
                        stage_root_text=str(stage),
                        scene_id=scene_id,
                        records=grouped[scene_id],
                    )
                    pending[future] = scene_id
                if not pending:
                    continue
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    scene_id = pending.pop(future)
                    result = future.result()
                    if result["scene_id"] != scene_id:
                        raise ThreeDFrontExactDepthSidecarError(
                            "worker scene identity drift"
                        )
                    results[scene_id] = result
                    completed = len(results)
                    if completed % 100 == 0 or completed == len(scene_ids):
                        elapsed = max(time.perf_counter() - started, 1.0e-9)
                        rate = completed / elapsed
                        print(
                            f"[3dfront-exact-depth] {completed}/{len(scene_ids)} "
                            f"rooms, {rate:.2f}/s, "
                            f"eta={(len(scene_ids)-completed)/rate/60.0:.1f}m",
                            flush=True,
                        )

        ordered = [results[scene_id] for scene_id in scene_ids]
        pair_count = sum(int(row["pair_count"]) for row in ordered)
        if pair_count != len(records):
            raise ThreeDFrontExactDepthSidecarError(
                "published pair count differs from selected training records"
            )
        indexed_pairs: list[tuple[str, str]] = []
        for row in ordered:
            room_relative = _safe_relative(row["scene_id"], label="room id")
            room_path = stage.joinpath(*room_relative.parts, "manifest.json")
            if _sha256_file(room_path) != row["manifest_sha256"]:
                raise ThreeDFrontExactDepthSidecarError("staged room manifest drift")
            for relative_text, worker_sha256 in row["indexed"]:
                relative = _safe_relative(relative_text, label="exact NPZ path")
                observed = _sha256_file(stage.joinpath(*relative.parts))
                if observed != worker_sha256:
                    raise ThreeDFrontExactDepthSidecarError(
                        "staged exact-depth NPZ drift"
                    )
                indexed_pairs.append((relative.as_posix(), observed))
        index_payload, index_count = build_pinned_record_index(indexed_pairs)
        if index_count != pair_count:
            raise ThreeDFrontExactDepthSidecarError("membership count differs")
        _write_new(stage / PINNED_RECORD_INDEX_FILENAME, index_payload)
        performance = {
            "schema_version": "pixal3d-3dfront-exact-depth-performance-v1",
            "workers": workers,
            "room_count": len(ordered),
            "pair_count": pair_count,
            "decode_seconds_sum": sum(row["decode_seconds"] for row in ordered),
            "splat_seconds_sum": sum(row["splat_seconds"] for row in ordered),
            "wall_seconds": time.perf_counter() - started,
        }
        _write_json(stage / "performance.json", performance)
        if source_hashes != {
            "producer_source_sha256": _sha256_file(producer_source),
            "geometry_source_sha256": _sha256_file(geometry_source),
            "record_index_source_sha256": _sha256_file(membership_source),
        }:
            raise ThreeDFrontExactDepthSidecarError(
                "producer/shared source changed before final publication"
            )
        root_manifest = {
            "schema_version": EXACT_DEPTH_3DFRONT_ROOT_SCHEMA,
            "complete": True,
            **source_hashes,
            "training_index_root": str(index_root),
            "training_index_manifest_sha256": expected_training_index_manifest_sha256,
            "training_records_sha256": records_sha256,
            "geometry_manifest_sha256": manifest["geometry_manifest_sha256"],
            "raw_root": str(raw_root),
            "geometry_root": str(geometry_root),
            "selection_mode": "all" if maximum_records is None else "prefix-smoke",
            "selected_record_count": len(records),
            "grid_resolution": GRID_RESOLUTION,
            "depth_limit": DEPTH_LIMIT,
            "flatten_order": FLATTEN_ORDER,
            "splat_policy": SPLAT_POLICY,
            "visibility": "physical-target-instance-and-valid-metric-depth-v1",
            "synthetic_occlusion_policy": (
                "cache physical visibility; re-splat final effective visibility"
            ),
            "room_count": len(ordered),
            "pair_count": pair_count,
            "rooms": [
                {
                    "scene_id": row["scene_id"],
                    "pair_count": row["pair_count"],
                    "manifest_sha256": row["manifest_sha256"],
                }
                for row in ordered
            ],
            "record_index": pinned_record_index_manifest(
                index_payload, row_count=index_count
            ),
            "performance_path": "performance.json",
            "performance_sha256": _sha256_file(stage / "performance.json"),
        }
        _write_json(stage / "manifest.json", root_manifest)
        os.replace(stage, destination)
        return destination
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-index-root", type=Path, required=True)
    parser.add_argument(
        "--expected-training-index-manifest-sha256", required=True
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-in-flight", type=int)
    parser.add_argument("--maximum-records", type=int)
    args = parser.parse_args()
    output = run_3dfront_exact_depth_sidecar(
        training_index_root=args.training_index_root,
        expected_training_index_manifest_sha256=(
            args.expected_training_index_manifest_sha256
        ),
        output_root=args.output_root,
        workers=args.workers,
        max_in_flight=args.max_in_flight,
        maximum_records=args.maximum_records,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEPTH_LIMIT",
    "EXACT_DEPTH_3DFRONT_OBJECT_SCHEMA",
    "EXACT_DEPTH_3DFRONT_ROOM_SCHEMA",
    "EXACT_DEPTH_3DFRONT_ROOT_SCHEMA",
    "FLATTEN_ORDER",
    "GRID_RESOLUTION",
    "SPLAT_POLICY",
    "ThreeDFrontExactDepthSidecarError",
    "run_3dfront_exact_depth_sidecar",
]
