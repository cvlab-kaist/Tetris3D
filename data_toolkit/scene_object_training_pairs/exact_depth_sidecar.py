"""Exact forward point-splat depth conditioning sidecar for COMOB R16."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import hashlib
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from typing import Any, Iterator, Mapping

import numpy as np

from data_toolkit.object_level_scene_preprocessing.contracts import (
    deterministic_npz_bytes,
)
from data_toolkit.scene_object_training_pairs.bulk_preprocess import (
    _decode_depth,
    _decode_instance,
    _decode_rgba,
)
from data_toolkit.scene_object_training_pairs.comob_compact_adapter import (
    COMOB_ADAPTER_PAIR_SCHEMA,
    COMOB_ADAPTER_RUN_SCHEMA,
    COMOB_ADAPTER_TARGET_SCHEMA,
    COMOB_R16_MESH_SCHEMA,
)
from pixal3d.amodal_robustness_v1 import record_index as pinned_record_index_module
from pixal3d.exact_depth_floor_v1 import geometry as exact_geometry
from pixal3d.exact_depth_floor_v1.geometry import build_exact_surface_field
from pixal3d.amodal_robustness_v1.record_index import (
    PINNED_RECORD_INDEX_FILENAME,
    build_pinned_record_index,
    pinned_record_index_manifest,
)

EXACT_DEPTH_RUN_SCHEMA = "pixal3d-comob-exact-depth-sidecar-run-v3"
EXACT_DEPTH_ROOM_SCHEMA = "pixal3d-comob-exact-depth-sidecar-room-v1"
EXACT_DEPTH_OBJECT_SCHEMA = "pixal3d-comob-exact-depth-sidecar-object-v1"
GRID_RESOLUTION = 16
DEPTH_LIMIT = 1.0e4
SPLAT_POLICY = "visible-pixel-backproject-nearest-node-splat-v1"
FLATTEN_ORDER = "x-major-y-middle-z-minor"


class ExactDepthSidecarError(RuntimeError):
    """Stable failure for source drift or splat contract violations."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExactDepthSidecarError(f"JSON cannot be read: {path}") from exc
    if not isinstance(value, dict):
        raise ExactDepthSidecarError(f"JSON root must be an object: {path}")
    return value


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_new(
        path,
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True).encode("utf-8")
        + b"\n",
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_artifact(corpus_root: Path, record: Mapping[str, Any]) -> Path:
    relative = PurePosixPath(str(record["path"]))
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise ExactDepthSidecarError(f"unsafe sealed artifact path: {relative}")
    path = corpus_root.joinpath(*relative.parts)
    if not path.is_file() or path.is_symlink():
        raise ExactDepthSidecarError(f"sealed artifact missing: {path}")
    if path.stat().st_size != int(record["bytes"]):
        raise ExactDepthSidecarError(f"sealed artifact size drift: {path}")
    expected_sha256 = record.get("sha256")
    if expected_sha256 is not None and _sha256_file(path) != expected_sha256:
        raise ExactDepthSidecarError(f"sealed artifact SHA-256 drift: {path}")
    return path


def _iter_target_rows(inventory_path: Path) -> Iterator[dict[str, Any]]:
    with inventory_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExactDepthSidecarError(
                    f"invalid target inventory row {line_number}"
                ) from exc
            yield row


def _raw_camera_references(
    corpus_root: Path,
    corpus_manifest: Mapping[str, Any],
    wanted: set[tuple[str, str]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Select authenticated camera records from the sealed raw inventory."""
    identity = corpus_manifest.get("identity")
    if not isinstance(identity, dict) or not isinstance(
        identity.get("target_inventory"), dict
    ):
        raise ExactDepthSidecarError("raw target-inventory identity is missing")
    reference = identity["target_inventory"]
    inventory_path = _resolve_artifact(corpus_root, reference)
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    with inventory_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExactDepthSidecarError(
                    f"invalid raw target inventory row {line_number}"
                ) from exc
            key = (str(row.get("scene_id")), str(row.get("target_id")))
            if key not in wanted:
                continue
            camera = row.get("camera_contract")
            if (
                row.get("status") != "accepted"
                or not isinstance(camera, dict)
                or camera.get("sha256") is None
            ):
                raise ExactDepthSidecarError(
                    f"raw camera identity is invalid: {key[0]}/{key[1]}"
                )
            if key in selected:
                raise ExactDepthSidecarError(
                    f"duplicate raw target inventory key: {key[0]}/{key[1]}"
                )
            selected[key] = dict(camera)
            if len(selected) == len(wanted):
                break
    missing = wanted - set(selected)
    if missing:
        scene_id, target_id = sorted(missing)[0]
        raise ExactDepthSidecarError(
            f"raw target inventory lacks adapter target: {scene_id}/{target_id}"
        )
    return selected


def publish_exact_depth_target(
    *,
    adapter_root: str,
    corpus_root: str,
    stage_root: str,
    target_order: int,
    scene_id: str,
    target_id: str,
    target_manifest_relative_path: str,
    target_manifest_sha256: str,
    camera_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute and stage every view's exact depth splat for one target."""
    started = time.perf_counter()
    adapter = Path(adapter_root)
    corpus = Path(corpus_root)
    stage = Path(stage_root)
    target_dir = adapter / scene_id / target_id
    expected_target_manifest = f"{scene_id}/{target_id}/manifest.json"
    if target_manifest_relative_path != expected_target_manifest:
        raise ExactDepthSidecarError(
            f"R16 target manifest path drift: {scene_id}/{target_id}"
        )
    target_manifest_path = target_dir / "manifest.json"
    if (
        not target_manifest_path.is_file()
        or target_manifest_path.is_symlink()
        or _sha256_file(target_manifest_path) != target_manifest_sha256
    ):
        raise ExactDepthSidecarError(
            f"R16 target manifest identity drift: {scene_id}/{target_id}"
        )
    target_manifest = _read_json(target_manifest_path)
    if (
        target_manifest.get("schema_version") != COMOB_ADAPTER_TARGET_SCHEMA
        or target_manifest.get("complete") is not True
        or target_manifest.get("source_scene_id") != scene_id
        or target_manifest.get("target_id") != target_id
    ):
        raise ExactDepthSidecarError(
            f"R16 target manifest contract drift: {scene_id}/{target_id}"
        )
    object_path = target_dir / "objects" / target_id / "object.json"
    if (
        not object_path.is_file()
        or object_path.is_symlink()
        or _sha256_file(object_path)
        != target_manifest.get("target_object_manifest_sha256")
    ):
        raise ExactDepthSidecarError(
            f"R16 object manifest identity drift: {scene_id}/{target_id}"
        )
    object_record = _read_json(object_path)
    if (
        object_record.get("schema_version") != COMOB_R16_MESH_SCHEMA
        or object_record.get("complete") is not True
    ):
        raise ExactDepthSidecarError(
            f"R16 object is incomplete: {scene_id}/{target_id}"
        )
    instance_label = int(object_record["instance_label"])
    successful_views = [int(value) for value in object_record["successful_views"]]
    data_root = target_dir / "objects" / target_id / "data"
    object_stage = stage / scene_id / target_id / "objects" / target_id
    camera_path = _resolve_artifact(corpus, camera_record)
    camera = _read_json(camera_path)
    if (
        camera.get("schema") != "comob-target-cameras-v1"
        or camera.get("scene_id") != scene_id
        or camera.get("target_object_id") != target_id
        or camera.get("resolution") != [768, 768]
        or not isinstance(camera.get("views"), list)
    ):
        raise ExactDepthSidecarError(
            f"raw camera contract drift: {scene_id}/{target_id}"
        )

    pairs = []
    decode_seconds = 0.0
    splat_seconds = 0.0
    for view_index in successful_views:
        pair_key = f"{scene_id}/{target_id}/{view_index:04d}"
        pair_metadata = _read_json(data_root / f"{view_index:04d}.json")
        if (
            pair_metadata.get("schema_version") != COMOB_ADAPTER_PAIR_SCHEMA
            or pair_metadata.get("pair_key") != pair_key
            or object_record.get("pairs", {}).get(str(view_index))
            != pair_metadata
        ):
            raise ExactDepthSidecarError(f"pair metadata drift: {pair_key}")
        artifacts = pair_metadata["source_artifacts"]
        depth_path = _resolve_artifact(corpus, artifacts["scene_depth"])
        instance_path = _resolve_artifact(corpus, artifacts["scene_instance"])
        target_rgba_path = _resolve_artifact(corpus, artifacts["target_rgba"])
        condition_path = data_root / f"{view_index:04d}.npz"
        if (
            not condition_path.is_file()
            or condition_path.is_symlink()
            or _sha256_file(condition_path) != pair_metadata["condition_sha256"]
        ):
            raise ExactDepthSidecarError(f"condition identity drift: {pair_key}")
        with np.load(condition_path) as condition:
            local_to_world = np.asarray(
                condition["local_to_world"], dtype=np.float64
            )
        if view_index >= len(camera["views"]):
            raise ExactDepthSidecarError(f"camera view is absent: {pair_key}")
        view = camera["views"][view_index]
        if view.get("view_index") != view_index:
            raise ExactDepthSidecarError(f"camera view index drift: {pair_key}")
        intrinsics = np.asarray(view["intrinsics_K"], dtype=np.float64)
        cam2world = np.asarray(view["cam2world"], dtype=np.float64)

        decode_started = time.perf_counter()
        scene_depth = _decode_depth(depth_path).astype(np.float32)
        instance_map = _decode_instance(instance_path)
        target_rgba = _decode_rgba(target_rgba_path)
        decode_seconds += time.perf_counter() - decode_started

        visible = (
            (instance_map == instance_label)
            & (target_rgba[..., 3] > 127)
            & np.isfinite(scene_depth)
            & (scene_depth > 0.0)
            & (scene_depth < DEPTH_LIMIT)
        )
        if int(visible.sum()) != int(pair_metadata["visible_support_count"]):
            raise ExactDepthSidecarError(
                f"producer roi_valid visibility drift: {pair_key}"
            )
        splat_started = time.perf_counter()
        field = build_exact_surface_field(
            scene_depth=scene_depth,
            visible_mask=visible,
            intrinsics=intrinsics,
            cam2world=cam2world,
            local_to_world=local_to_world,
            grid_resolution=GRID_RESOLUTION,
            depth_limit=DEPTH_LIMIT,
        )
        splat_seconds += time.perf_counter() - splat_started

        valid = np.asarray(field.depth_valid_mask, dtype=bool)
        offsets = np.asarray(field.surface_offset_cells, dtype=np.float32)
        rays = np.asarray(field.ray_direction_local, dtype=np.float32)
        points = np.asarray(field.surface_point_local, dtype=np.float32)
        source_ids = np.asarray(field.source_pixel_id, dtype=np.int64)
        if valid.shape != (GRID_RESOLUTION**3,):
            raise ExactDepthSidecarError(f"bad mask shape: {pair_key}")
        if valid.any():
            if float(np.abs(offsets[valid]).max()) > 0.5 + 1.0e-5:
                raise ExactDepthSidecarError(f"offset outside half cell: {pair_key}")
            norms = np.linalg.norm(rays[valid], axis=1)
            if float(np.abs(norms - 1.0).max()) > 1.0e-4:
                raise ExactDepthSidecarError(f"non-unit ray: {pair_key}")
        if (
            np.any(offsets[~valid] != 0.0)
            or np.any(rays[~valid] != 0.0)
            or np.any(points[~valid] != 0.0)
            or np.any(source_ids[~valid] != -1)
        ):
            raise ExactDepthSidecarError(f"invalid cells are not zeroed: {pair_key}")
        if int(visible.sum()) != int(field.source_visible_pixel_count):
            raise ExactDepthSidecarError(f"visible pixel accounting drift: {pair_key}")

        payload = deterministic_npz_bytes(
            {
                "exact_depth_valid_mask": valid.astype(np.uint8),
                "surface_offset_cells": offsets,
                "ray_direction_local": rays,
                "surface_point_local": points,
                "source_pixel_id": source_ids,
            }
        )
        relative = Path("exact_depth") / f"{view_index:04d}.npz"
        _write_new(object_stage / relative, payload)
        pairs.append(
            {
                "pair_key": pair_key,
                "view_index": view_index,
                "npz_path": relative.as_posix(),
                "npz_sha256": _sha256_bytes(payload),
                "npz_size_bytes": len(payload),
                "flatten_order": FLATTEN_ORDER,
                "grid_resolution": GRID_RESOLUTION,
                "visible_pixel_count": int(visible.sum()),
                "valid_cell_count": int(valid.sum()),
                "splat_policy": SPLAT_POLICY,
                "source_condition_sha256": pair_metadata["condition_sha256"],
                "source_scene_depth": dict(artifacts["scene_depth"]),
                "source_scene_instance": dict(artifacts["scene_instance"]),
                "source_target_rgba": dict(artifacts["target_rgba"]),
                "source_camera": dict(camera_record),
                "instance_label": instance_label,
            }
        )

    object_manifest = {
        "schema_version": EXACT_DEPTH_OBJECT_SCHEMA,
        "complete": True,
        "scene_id": f"{scene_id}/{target_id}",
        "object_id": target_id,
        "splat_policy": SPLAT_POLICY,
        "synthetic_occlusion_policy": (
            "physical-visibility-cache; training-time synthetic occlusion must "
            "re-splat from the effective visible mask"
        ),
        "pair_count": len(pairs),
        "pairs": pairs,
    }
    _write_json(object_stage / "manifest.json", object_manifest)
    room_manifest = {
        "schema_version": EXACT_DEPTH_ROOM_SCHEMA,
        "complete": True,
        "scene_id": f"{scene_id}/{target_id}",
        "object_count": 1,
        "pair_count": len(pairs),
        "objects": [
            {
                "object_id": target_id,
                "pair_count": len(pairs),
                "manifest_sha256": _sha256_file(object_stage / "manifest.json"),
            }
        ],
    }
    room_path = stage / scene_id / target_id / "manifest.json"
    _write_json(room_path, room_manifest)
    return {
        "target_order": target_order,
        "pair_count": len(pairs),
        "room": {
            "scene_id": f"{scene_id}/{target_id}",
            "manifest_sha256": _sha256_file(room_path),
            "pair_count": len(pairs),
        },
        "timings": {
            "target_seconds": time.perf_counter() - started,
            "decode_seconds": decode_seconds,
            "splat_seconds": splat_seconds,
        },
    }


def run_comob_exact_depth_sidecar(
    *,
    adapter_root: str | Path,
    corpus_root: str | Path,
    output_root: str | Path,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> Path:
    """Publish the exact depth splat for every accepted R16 target."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if max_in_flight is None:
        max_in_flight = workers * 2
    if max_in_flight < workers:
        raise ValueError("max_in_flight must be >= workers")
    started = time.perf_counter()
    adapter = Path(adapter_root).expanduser().resolve(strict=True)
    corpus = Path(corpus_root).expanduser().resolve(strict=True)
    adapter_manifest_path = adapter / "manifest.json"
    adapter_manifest = _read_json(adapter_manifest_path)
    if (
        adapter_manifest.get("schema_version") != COMOB_ADAPTER_RUN_SCHEMA
        or adapter_manifest.get("complete") is not True
    ):
        raise ExactDepthSidecarError("R16 adapter root is not complete/sealed")
    target_inventory_reference = adapter_manifest.get("target_inventory")
    if not isinstance(target_inventory_reference, dict):
        raise ExactDepthSidecarError("R16 target inventory identity is missing")
    target_inventory_path = _resolve_artifact(
        adapter, target_inventory_reference
    )
    target_row_values = list(_iter_target_rows(target_inventory_path))
    if (
        not target_row_values
        or len(target_row_values)
        != int(target_inventory_reference.get("record_count", -1))
        or len(target_row_values) != int(adapter_manifest.get("target_count", -1))
    ):
        raise ExactDepthSidecarError("R16 target inventory count drift")
    target_rows = []
    for target_order, row in enumerate(target_row_values):
        scene_id = str(row.get("scene_id"))
        target_id = str(row.get("target_id"))
        manifest_relative_path = row.get("manifest_relative_path")
        manifest_sha256 = row.get("manifest_sha256")
        if (
            not scene_id
            or not target_id
            or not isinstance(manifest_relative_path, str)
            or not isinstance(manifest_sha256, str)
            or len(manifest_sha256) != 64
        ):
            raise ExactDepthSidecarError(
                f"R16 target inventory row drift: {target_order}"
            )
        target_rows.append(
            (
                target_order,
                scene_id,
                target_id,
                manifest_relative_path,
                manifest_sha256,
            )
        )
    corpus_manifest_path = corpus / "manifest.json"
    if not corpus_manifest_path.is_file():
        raise ExactDepthSidecarError("raw corpus manifest is missing")
    corpus_manifest = _read_json(corpus_manifest_path)
    corpus_manifest_sha256 = _sha256_file(corpus_manifest_path)
    if (
        corpus_manifest.get("complete") is not True
        or adapter_manifest.get("source_corpus_manifest_sha256")
        != corpus_manifest_sha256
    ):
        raise ExactDepthSidecarError(
            "raw corpus identity differs from the sealed R16 adapter"
        )
    camera_references = _raw_camera_references(
        corpus,
        corpus_manifest,
        {(row[1], row[2]) for row in target_rows},
    )
    destination = Path(output_root).expanduser().resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.stage-", dir=destination.parent)
    )
    try:
        sidecar_source = Path(__file__).resolve()
        geometry_source = Path(exact_geometry.__file__).resolve()
        record_index_source = Path(pinned_record_index_module.__file__).resolve()
        run_identity = {
            "schema_version": EXACT_DEPTH_RUN_SCHEMA,
            "sidecar_source_sha256": _sha256_file(sidecar_source),
            "geometry_source_sha256": _sha256_file(geometry_source),
            "record_index_source_sha256": _sha256_file(record_index_source),
            "source_adapter_root": str(adapter),
            "source_adapter_manifest_sha256": _sha256_file(adapter_manifest_path),
            "source_corpus_root": str(corpus),
            "source_corpus_manifest_sha256": corpus_manifest_sha256,
            "grid_resolution": GRID_RESOLUTION,
            "depth_limit": DEPTH_LIMIT,
            "splat_policy": SPLAT_POLICY,
            "flatten_order": FLATTEN_ORDER,
            "visibility": "producer-roi-valid-visible-pixels-only",
            "source_identity_policy": (
                "sealed-adapter-target/object/condition + sealed-raw-camera-v2"
            ),
            "workers": workers,
            "worker_model": "process" if workers > 1 else "thread",
        }
        _write_json(stage / "run_identity.json", run_identity)
        results: dict[int, dict[str, Any]] = {}
        iterator = iter(target_rows)
        pending: dict[Future, int] = {}
        exhausted = False
        if workers > 1:
            executor_context: Any = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        else:
            from concurrent.futures import ThreadPoolExecutor

            executor_context = ThreadPoolExecutor(max_workers=1)
        completed_count = 0
        progress_started = time.perf_counter()
        with executor_context as executor:
            while pending or not exhausted:
                while len(pending) < max_in_flight and not exhausted:
                    try:
                        (
                            target_order,
                            scene_id,
                            target_id,
                            target_manifest_relative_path,
                            target_manifest_sha256,
                        ) = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    future = executor.submit(
                        publish_exact_depth_target,
                        adapter_root=str(adapter),
                        corpus_root=str(corpus),
                        stage_root=str(stage),
                        target_order=target_order,
                        scene_id=scene_id,
                        target_id=target_id,
                        target_manifest_relative_path=(
                            target_manifest_relative_path
                        ),
                        target_manifest_sha256=target_manifest_sha256,
                        camera_record=camera_references[(scene_id, target_id)],
                    )
                    pending[future] = target_order
                if not pending:
                    continue
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    target_order = pending.pop(future)
                    result = future.result()
                    if int(result["target_order"]) != target_order:
                        raise ExactDepthSidecarError("target order drift")
                    results[target_order] = result
                    completed_count += 1
                    if completed_count % 2000 == 0:
                        elapsed = time.perf_counter() - progress_started
                        rate = completed_count / elapsed
                        remaining = len(target_rows) - completed_count
                        print(
                            f"[exact-depth] {completed_count}/{len(target_rows)} "
                            f"targets, {rate:.1f}/s, "
                            f"eta {remaining / rate / 3600.0:.2f}h",
                            flush=True,
                        )
        ordered = [results[index] for index in range(len(target_rows))]
        pair_count = sum(int(row["pair_count"]) for row in ordered)
        indexed_pairs: list[tuple[str, str]] = []
        for result in ordered:
            room = result["room"]
            room_relative = PurePosixPath(str(room["scene_id"]))
            room_path = stage.joinpath(*room_relative.parts, "manifest.json")
            if _sha256_file(room_path) != room["manifest_sha256"]:
                raise ExactDepthSidecarError("staged room manifest drift")
            room_manifest = _read_json(room_path)
            objects = room_manifest.get("objects")
            if not isinstance(objects, list) or len(objects) != 1:
                raise ExactDepthSidecarError("staged room object inventory drift")
            object_id = str(objects[0]["object_id"])
            object_relative = room_relative.joinpath(
                "objects", object_id, "manifest.json"
            )
            object_path = stage.joinpath(*object_relative.parts)
            if _sha256_file(object_path) != objects[0]["manifest_sha256"]:
                raise ExactDepthSidecarError("staged object manifest drift")
            object_manifest = _read_json(object_path)
            for pair in object_manifest.get("pairs", []):
                npz_relative = room_relative.joinpath(
                    "objects", object_id, str(pair["npz_path"])
                )
                npz_path = stage.joinpath(*npz_relative.parts)
                observed_sha256 = _sha256_file(npz_path)
                if observed_sha256 != pair["npz_sha256"]:
                    raise ExactDepthSidecarError("staged exact-depth NPZ drift")
                indexed_pairs.append((npz_relative.as_posix(), observed_sha256))
        index_payload, index_count = build_pinned_record_index(indexed_pairs)
        if index_count != pair_count:
            raise ExactDepthSidecarError("root record-index pair count drift")
        _write_new(stage / PINNED_RECORD_INDEX_FILENAME, index_payload)
        performance = {
            "schema_version": "pixal3d-comob-exact-depth-performance-v1",
            "workers": workers,
            "target_count": len(ordered),
            "pair_count": pair_count,
            "decode_seconds_sum": sum(
                float(row["timings"]["decode_seconds"]) for row in ordered
            ),
            "splat_seconds_sum": sum(
                float(row["timings"]["splat_seconds"]) for row in ordered
            ),
            "wall_seconds": time.perf_counter() - started,
        }
        _write_json(stage / "performance.json", performance)
        if (
            _sha256_file(sidecar_source) != run_identity["sidecar_source_sha256"]
            or _sha256_file(geometry_source)
            != run_identity["geometry_source_sha256"]
            or _sha256_file(record_index_source)
            != run_identity["record_index_source_sha256"]
        ):
            raise ExactDepthSidecarError(
                "producer source changed before root manifest publication"
            )
        manifest = {
            **run_identity,
            "complete": True,
            "room_count": len(ordered),
            "pair_count": pair_count,
            "rooms": [dict(row["room"]) for row in ordered],
            "performance_path": "performance.json",
            "performance_sha256": _sha256_file(stage / "performance.json"),
            "record_index": pinned_record_index_manifest(
                index_payload,
                row_count=index_count,
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(stage / "manifest.json", manifest)
        os.replace(stage, destination)
        return destination
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-in-flight", type=int, default=None)
    args = parser.parse_args()
    result = run_comob_exact_depth_sidecar(
        adapter_root=args.adapter_root,
        corpus_root=args.corpus_root,
        output_root=args.output_root,
        workers=args.workers,
        max_in_flight=args.max_in_flight,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXACT_DEPTH_OBJECT_SCHEMA",
    "EXACT_DEPTH_ROOM_SCHEMA",
    "EXACT_DEPTH_RUN_SCHEMA",
    "ExactDepthSidecarError",
    "publish_exact_depth_target",
    "run_comob_exact_depth_sidecar",
]
