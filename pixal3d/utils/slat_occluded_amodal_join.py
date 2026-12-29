"""Build and validate the sealed Shape-SLat occluded-amodal source join."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import threading
import time
from typing import Any, Iterable, Mapping

import numpy as np

from ..datasets.fixed_grid_complete_partial import _validate_receipt_object
from ..datasets.fixed_grid_occluded_amodal import (
    _camera_contract,
    _decode_amodal_rgba,
    _decode_instance,
    _decode_rgb,
    _read_base_index,
)
from ..datasets.slat_surface_field_bounded_sidecar import (
    BoundedPairLogicalKey,
    load_bounded_pair_from_loaded_scene,
    load_bounded_scene_arrays_for_join,
)
from ..inference.atomic_io import read_stable_regular_file
from ..modules.slat_surface_field import SurfaceFieldSpec
from ..modules.slat_surface_field.bounded_cache import (
    materialize_bounded_surface_field,
)
from .slat_3dfront_training import project_sparse_coords_original_camera
from .slat_occluded_amodal_contract import (
    JOIN_ROOT_SCHEMA,
    JOIN_ROW_SCHEMA,
    array_payload_sha256,
    canonical_json_bytes,
    make_pair_key,
    split_pair_key,
    square_crop_affine,
    validate_join_root_record,
    validate_join_row_record,
)


class SLatOccludedAmodalJoinError(RuntimeError):
    """Raised before publication when any source/join identity differs."""


def _read_json(path: Path) -> dict[str, Any]:
    snapshot = read_stable_regular_file(path)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalJoinError(f"cannot parse JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SLatOccludedAmodalJoinError(f"JSON root is not an object: {path}")
    return value


def _file_identity(path: Path) -> dict[str, Any]:
    """Bind size/hash/device to one descriptor-stable source snapshot."""
    snapshot = read_stable_regular_file(path)
    return {
        "size_bytes": snapshot.size_bytes,
        "sha256": snapshot.sha256,
        "st_dev": snapshot.device,
    }


def _stable_snapshot(path: Path):
    """Return bytes and the identity derived from those exact bytes."""
    snapshot = read_stable_regular_file(path)
    identity = {
        "size_bytes": snapshot.size_bytes,
        "sha256": snapshot.sha256,
        "st_dev": snapshot.device,
    }
    return snapshot, identity


def _relative(path: Path, root: Path) -> str:
    try:
        value = path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise SLatOccludedAmodalJoinError("source path escaped declared root") from exc
    text = PurePosixPath(value).as_posix()
    if not text or any(part in {"", ".", ".."} for part in PurePosixPath(text).parts):
        raise SLatOccludedAmodalJoinError("source path is not canonical relative POSIX")
    return text


def _verify_reference(path: Path, row: Mapping[str, Any], *, size_key: str, sha_key: str) -> dict[str, Any]:
    identity = _file_identity(path)
    if identity["size_bytes"] != int(row[size_key]) or identity["sha256"] != row[sha_key]:
        raise SLatOccludedAmodalJoinError(f"source evidence changed: {path}")
    return identity


def _decode_npz(
    path: Path,
    expected: set[str],
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    snapshot, identity = _stable_snapshot(path)
    if expected_identity is not None and identity != dict(expected_identity):
        raise SLatOccludedAmodalJoinError(
            f"NPZ bytes differ from bound source identity: {path}"
        )
    try:
        with np.load(io.BytesIO(snapshot.payload), allow_pickle=False) as archive:
            if set(archive.files) != expected:
                raise SLatOccludedAmodalJoinError(f"NPZ schema differs: {path}")
            arrays = {
                name: np.ascontiguousarray(archive[name]) for name in archive.files
            }
            return arrays, identity
    except SLatOccludedAmodalJoinError:
        raise
    except Exception as exc:
        raise SLatOccludedAmodalJoinError(f"cannot decode NPZ: {path}") from exc


def _latent_payload_identities(
    coords: np.ndarray,
    feats: np.ndarray,
) -> dict[str, str]:
    """Bridge the upstream raw-byte and active ABI-aware hash domains."""

    contiguous_coords = np.ascontiguousarray(coords)
    contiguous_feats = np.ascontiguousarray(feats)
    coords_bytes = contiguous_coords.tobytes(order="C")
    feats_bytes = contiguous_feats.tobytes(order="C")
    return {
        "manifest_coords_raw_sha256": hashlib.sha256(coords_bytes).hexdigest(),
        "manifest_payload_raw_sha256": hashlib.sha256(
            coords_bytes + feats_bytes
        ).hexdigest(),
        "contract_coords_sha256": array_payload_sha256(contiguous_coords),
        "contract_feats_sha256": array_payload_sha256(contiguous_feats),
        "contract_payload_sha256": array_payload_sha256(
            contiguous_coords,
            contiguous_feats,
        ),
    }


def _ordered_string_set_sha256(values: Iterable[str]) -> str:
    ordered = sorted(set(values), key=lambda value: value.encode("utf-8"))
    return hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()


def _confined_child(root: Path, *parts: str) -> Path:
    """Resolve one hierarchy path without permitting symlink/root escape."""

    candidate = root.joinpath(*parts)
    if candidate.is_symlink():
        raise SLatOccludedAmodalJoinError(
            f"source hierarchy path cannot be a symlink: {candidate}"
        )
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise SLatOccludedAmodalJoinError(
            f"source hierarchy path escaped its root: {candidate}"
        ) from exc
    return resolved


def _json_with_identity(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshot, identity = _stable_snapshot(path)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalJoinError(f"cannot parse JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SLatOccludedAmodalJoinError(f"JSON root is not an object: {path}")
    return value, identity


def _load_latent_inventory(
    snapshot_manifest: Path,
) -> tuple[
    Path,
    dict[str, dict[str, Any]],
    dict[Path, dict[str, Any]],
]:
    """Authenticate the snapshot -> room -> object latent hierarchy."""

    snapshot, snapshot_identity = _json_with_identity(snapshot_manifest)
    snapshot_fields = {
        "schema_version",
        "complete",
        "snapshot_scope",
        "source_latent_root",
        "source_run_identity_sha256",
        "source_run_schema_version",
        "source_progress_files_used",
        "completed_room_count",
        "object_count",
        "source_manifest_accepted_pair_count",
        "accepted_pair_count",
        "accepted_pair_set_sha256",
        "rejected_pair_count",
        "skipped_pair_count",
        "poc_excluded_pair_count",
        "poc_max_tokens",
        "poc_exclusion_inventory",
        "rejection_inventory",
        "rooms",
    }
    if (
        set(snapshot) != snapshot_fields
        or snapshot.get("schema_version")
        != "3dfront-camera-r16-shape-latent-partial-poc-v1"
        or snapshot.get("complete") is not True
        or snapshot.get("source_progress_files_used") is not False
        or not isinstance(snapshot.get("rooms"), list)
        or int(snapshot.get("poc_max_tokens", -1)) <= 0
    ):
        raise SLatOccludedAmodalJoinError(
            "latent accepted snapshot schema is incomplete or foreign"
        )
    root_input = Path(snapshot["source_latent_root"])
    if root_input.is_symlink():
        raise SLatOccludedAmodalJoinError("latent source root cannot be a symlink")
    root = root_input.resolve(strict=True)
    if not root.is_dir():
        raise SLatOccludedAmodalJoinError("latent source root is not a directory")

    hierarchy: dict[Path, dict[str, Any]] = {
        snapshot_manifest.resolve(strict=True): snapshot_identity,
    }
    run_identity_path = _confined_child(root, "run_identity.json")
    run_identity, run_file_identity = _json_with_identity(run_identity_path)
    if (
        run_file_identity["sha256"] != snapshot["source_run_identity_sha256"]
        or run_identity.get("schema_version")
        != snapshot["source_run_schema_version"]
    ):
        raise SLatOccludedAmodalJoinError(
            "latent run identity differs from accepted snapshot"
        )
    hierarchy[run_identity_path] = run_file_identity

    room_fields = {
        "accepted_pair_count",
        "complete",
        "dual_grid_resolution",
        "enc_pretrained",
        "latent_channels",
        "latent_grid_resolution",
        "object_count",
        "objects",
        "rejected_pair_count",
        "scene_id",
        "schema_version",
        "skipped_pair_count",
        "source_glb_run_identity_sha256",
        "ss_iou_accept_threshold",
    }
    object_fields = {
        "accepted_pair_count",
        "complete",
        "dual_grid_resolution",
        "enc_pretrained",
        "latent_channels",
        "latent_grid_resolution",
        "object_id",
        "pairs",
        "rejected_pair_count",
        "rejected_pairs",
        "scene_id",
        "schema_version",
        "skipped_pair_count",
        "skipped_pairs",
        "source_glb_run_identity_sha256",
        "ss_iou_accept_threshold",
    }
    object_reference_fields = {
        "accepted_pair_count",
        "manifest_sha256",
        "object_id",
        "rejected_pair_count",
        "skipped_pair_count",
    }
    result: dict[str, dict[str, Any]] = {}
    all_pair_keys: set[str] = set()
    accepted_keys: list[str] = []
    oversized: list[dict[str, Any]] = []
    rejection_inventory: list[dict[str, Any]] = []
    room_scene_ids: list[str] = []
    object_total = 0
    manifest_accepted_total = 0
    rejected_total = 0
    skipped_total = 0
    max_tokens = int(snapshot["poc_max_tokens"])

    for room_reference in snapshot["rooms"]:
        if not isinstance(room_reference, Mapping) or set(room_reference) != {
            "scene_id", "manifest_sha256"
        }:
            raise SLatOccludedAmodalJoinError(
                "latent snapshot room reference schema differs"
            )
        scene_id = str(room_reference["scene_id"])
        make_pair_key(scene_id, "__latent_hierarchy_audit__", 0)
        room_path = _confined_child(root, *PurePosixPath(scene_id).parts, "manifest.json")
        room, room_identity = _json_with_identity(room_path)
        if room_identity["sha256"] != room_reference["manifest_sha256"]:
            raise SLatOccludedAmodalJoinError(
                f"latent room manifest differs from snapshot: {scene_id}"
            )
        hierarchy[room_path] = room_identity
        if (
            set(room) != room_fields
            or room.get("schema_version")
            != "3dfront-camera-r16-shape-latent-sidecar-room-v2"
            or room.get("complete") is not True
            or room.get("scene_id") != scene_id
            or not isinstance(room.get("objects"), list)
        ):
            raise SLatOccludedAmodalJoinError(
                f"latent room schema/identity differs: {scene_id}"
            )
        room_scene_ids.append(scene_id)
        room_accepted = 0
        room_rejected = 0
        room_skipped = 0
        object_ids: set[str] = set()
        for object_reference in room["objects"]:
            if (
                not isinstance(object_reference, Mapping)
                or set(object_reference) != object_reference_fields
            ):
                raise SLatOccludedAmodalJoinError(
                    "latent object reference schema differs"
                )
            object_id = str(object_reference["object_id"])
            make_pair_key(scene_id, object_id, 0)
            if object_id in object_ids:
                raise SLatOccludedAmodalJoinError(
                    "duplicate latent object reference"
                )
            object_ids.add(object_id)
            object_path = _confined_child(
                root,
                *PurePosixPath(scene_id).parts,
                "objects",
                object_id,
                "manifest.json",
            )
            object_manifest, object_identity = _json_with_identity(object_path)
            if object_identity["sha256"] != object_reference["manifest_sha256"]:
                raise SLatOccludedAmodalJoinError(
                    f"latent object manifest differs from room: {scene_id}/{object_id}"
                )
            hierarchy[object_path] = object_identity
            if (
                set(object_manifest) != object_fields
                or object_manifest.get("schema_version")
                != "3dfront-camera-r16-shape-latent-sidecar-object-v2"
                or object_manifest.get("complete") is not True
                or object_manifest.get("scene_id") != scene_id
                or object_manifest.get("object_id") != object_id
                or object_manifest.get("source_glb_run_identity_sha256")
                != room.get("source_glb_run_identity_sha256")
            ):
                raise SLatOccludedAmodalJoinError(
                    f"latent object schema/identity differs: {scene_id}/{object_id}"
                )
            pairs = object_manifest["pairs"]
            rejected_pairs = object_manifest["rejected_pairs"]
            skipped_pairs = object_manifest["skipped_pairs"]
            if not all(
                isinstance(value, list)
                for value in (pairs, rejected_pairs, skipped_pairs)
            ):
                raise SLatOccludedAmodalJoinError(
                    "latent object pair inventories differ"
                )
            counts = {
                "accepted_pair_count": len(pairs),
                "rejected_pair_count": len(rejected_pairs),
                "skipped_pair_count": len(skipped_pairs),
            }
            if any(
                int(object_manifest[name]) != count
                or int(object_reference[name]) != count
                for name, count in counts.items()
            ):
                raise SLatOccludedAmodalJoinError(
                    "latent object/reference pair counts differ"
                )
            for pair in pairs:
                key = str(pair["pair_key"])
                pair_scene, pair_target, pair_view = split_pair_key(key)
                if (
                    pair_scene != scene_id
                    or pair_target != object_id
                    or int(pair.get("view_index", -1)) != pair_view
                    or key in all_pair_keys
                ):
                    raise SLatOccludedAmodalJoinError(
                        "latent pair identity is duplicate or foreign"
                    )
                all_pair_keys.add(key)
                token_count = int(pair.get("token_count", -1))
                if token_count < 0:
                    raise SLatOccludedAmodalJoinError(
                        "latent pair token count is invalid"
                    )
                latent_relative = PurePosixPath(str(pair.get("latent_path", "")))
                if (
                    not latent_relative.parts
                    or latent_relative.is_absolute()
                    or any(part in {"", ".", ".."} for part in latent_relative.parts)
                ):
                    raise SLatOccludedAmodalJoinError(
                        "latent pair payload path is unsafe"
                    )
                if token_count > max_tokens:
                    oversized.append(
                        {
                            "pair_key": key,
                            "reason": "token_count_exceeds_poc_policy",
                            "token_count": token_count,
                            "max_tokens": max_tokens,
                        }
                    )
                    continue
                accepted_keys.append(key)
                result[key] = {
                    **dict(pair),
                    "object_manifest_path": object_path,
                }
            for rejected in rejected_pairs:
                rejection_inventory.append(
                    {
                        "pair_key": str(rejected["pair_key"]),
                        "reason": str(rejected["reason"]),
                        "iou": float(rejected["ss_gate"]["iou"]),
                        "scene_id": scene_id,
                        "object_id": object_id,
                    }
                )
            room_accepted += len(pairs)
            room_rejected += len(rejected_pairs)
            room_skipped += len(skipped_pairs)
        if (
            len(object_ids) != int(room["object_count"])
            or room_accepted != int(room["accepted_pair_count"])
            or room_rejected != int(room["rejected_pair_count"])
            or room_skipped != int(room["skipped_pair_count"])
        ):
            raise SLatOccludedAmodalJoinError(
                f"latent room/object aggregate differs: {scene_id}"
            )
        object_total += len(object_ids)
        manifest_accepted_total += room_accepted
        rejected_total += room_rejected
        skipped_total += room_skipped

    if room_scene_ids != sorted(
        set(room_scene_ids), key=lambda value: value.encode("utf-8")
    ):
        raise SLatOccludedAmodalJoinError(
            "latent snapshot room inventory is duplicate or non-canonical"
        )
    expected_oversized = sorted(
        oversized, key=lambda row: row["pair_key"].encode("utf-8")
    )
    expected_rejections = sorted(
        rejection_inventory, key=lambda row: row["pair_key"].encode("utf-8")
    )
    if (
        len(room_scene_ids) != int(snapshot["completed_room_count"])
        or object_total != int(snapshot["object_count"])
        or manifest_accepted_total
        != int(snapshot["source_manifest_accepted_pair_count"])
        or len(accepted_keys) != int(snapshot["accepted_pair_count"])
        or _ordered_string_set_sha256(accepted_keys)
        != snapshot["accepted_pair_set_sha256"]
        or rejected_total != int(snapshot["rejected_pair_count"])
        or skipped_total != int(snapshot["skipped_pair_count"])
        or len(oversized) != int(snapshot["poc_excluded_pair_count"])
        or expected_oversized != snapshot["poc_exclusion_inventory"]
        or expected_rejections != snapshot["rejection_inventory"]
        or len(result) != len(accepted_keys)
    ):
        raise SLatOccludedAmodalJoinError(
            "latent accepted snapshot aggregate or pair-set digest differs"
        )
    return root, result, hierarchy


def _load_surface_inventory(index_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    root = _read_json(index_path)
    result: dict[str, dict[str, Any]] = {}
    for row in root.get("entries", []):
        key = str(row["pair_key"])
        scene_id, target_id, view_index = split_pair_key(key)
        logical = row.get("logical_key", {})
        if (
            logical.get("scene_id") != scene_id
            or logical.get("target_id") != target_id
            or int(logical.get("view_idx", -1)) != view_index
        ):
            raise SLatOccludedAmodalJoinError("surface pair identity differs")
        if key in result:
            raise SLatOccludedAmodalJoinError(
                "duplicate/colliding surface pair key"
            )
        result[key] = dict(row)
    if len(result) != int(root.get("pair_count", -1)):
        raise SLatOccludedAmodalJoinError("surface index count differs")
    return root, result


def _load_receipt_bound_base_index(
    root: Path,
    receipt: Mapping[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[Path, dict[str, Any]],
]:
    """Read base rows using the receipt's parent identities, never current SHA."""

    expected_manifest = str(receipt.get("base_manifest_sha256", ""))
    expected_records = str(receipt.get("base_records_sha256", ""))
    if len(expected_manifest) != 64 or len(expected_records) != 64:
        raise SLatOccludedAmodalJoinError(
            "eligibility receipt lacks base-index SHA identities"
        )
    manifest, records, records_sha = _read_base_index(
        root,
        expected_manifest_sha256=expected_manifest,
    )
    if records_sha != expected_records:
        raise SLatOccludedAmodalJoinError(
            "base records differ from eligibility receipt"
        )
    records_relative = PurePosixPath(
        str(manifest.get("records_filename", "records.jsonl"))
    )
    if (
        records_relative.is_absolute()
        or not records_relative.parts
        or any(part in {"", ".", ".."} for part in records_relative.parts)
    ):
        raise SLatOccludedAmodalJoinError("base records path is unsafe")
    manifest_path = _confined_child(root, "manifest.json")
    records_path = _confined_child(root, *records_relative.parts)
    identities = {
        manifest_path: _file_identity(manifest_path),
        records_path: _file_identity(records_path),
    }
    if (
        identities[manifest_path]["sha256"] != expected_manifest
        or identities[records_path]["sha256"] != expected_records
    ):
        raise SLatOccludedAmodalJoinError(
            "base index changed between receipt-bound read and hierarchy bind"
        )
    return manifest, records, identities


def _load_geometry_inventory(
    manifest_path: Path,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Parse the fourth source rather than treating its root hash as decoration."""

    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema_version") != "3dfront-camera-r16-bulk-run-v1"
        or manifest.get("complete") is not True
    ):
        raise SLatOccludedAmodalJoinError("geometry root manifest is incomplete")
    root = Path(manifest["output_root"]).resolve(strict=True)
    if root != manifest_path.parent.resolve(strict=True):
        raise SLatOccludedAmodalJoinError("geometry manifest output root differs")
    result: dict[str, dict[str, Any]] = {}
    room_count = 0
    object_count = 0
    for room_path in sorted(root.glob("*/*/manifest.json"), key=lambda p: os.fsencode(p)):
        room = _read_json(room_path)
        if room.get("schema_version") != "3dfront-scene-objects-data-room-v1":
            continue
        if room.get("complete") is not True:
            raise SLatOccludedAmodalJoinError("geometry room is incomplete")
        scene_id = str(room["scene_id"])
        if room_path.parent.relative_to(root).as_posix() != scene_id:
            raise SLatOccludedAmodalJoinError("geometry room path/scene ID differs")
        room_count += 1
        object_paths = sorted(
            (room_path.parent / "objects").glob("*/object.json"),
            key=lambda p: os.fsencode(p),
        )
        if len(object_paths) != int(room["object_count"]):
            raise SLatOccludedAmodalJoinError(
                "geometry room object inventory differs"
            )
        for object_path in object_paths:
            snapshot, object_identity = _stable_snapshot(object_path)
            try:
                object_row = json.loads(snapshot.payload.decode("utf-8"))
            except Exception as exc:
                raise SLatOccludedAmodalJoinError(
                    f"cannot parse geometry object: {object_path}"
                ) from exc
            if (
                not isinstance(object_row, Mapping)
                or object_row.get("schema_version")
                != "3dfront-camera-r16-object-v1"
            ):
                raise SLatOccludedAmodalJoinError(
                    "geometry object manifest schema differs"
                )
            target_id = str(object_row["object_id"])
            if object_path.parent.name != target_id:
                raise SLatOccludedAmodalJoinError(
                    "geometry object path/ID differs"
                )
            pairs = object_row.get("pairs")
            if not isinstance(pairs, Mapping):
                raise SLatOccludedAmodalJoinError(
                    "geometry object pair inventory differs"
                )
            object_count += 1
            for view_text, raw_pair in pairs.items():
                if (
                    not isinstance(view_text, str)
                    or not view_text.isdigit()
                    or str(int(view_text)) != view_text
                    or not isinstance(raw_pair, Mapping)
                    or raw_pair.get("schema_version")
                    != "3dfront-camera-r16-pair-v1"
                ):
                    raise SLatOccludedAmodalJoinError(
                        "geometry pair schema differs"
                    )
                view_index = int(view_text)
                key = make_pair_key(scene_id, target_id, view_index)
                if key in result:
                    raise SLatOccludedAmodalJoinError(
                        "duplicate/colliding geometry pair key"
                    )
                condition_path = object_path.parent / "data" / f"{view_index:04d}.npz"
                result[key] = {
                    "scene_id": scene_id,
                    "target_id": target_id,
                    "view_index": view_index,
                    "pair": dict(raw_pair),
                    "pair_payload_sha256": hashlib.sha256(
                        canonical_json_bytes(dict(raw_pair))
                    ).hexdigest(),
                    "object_manifest_path": object_path,
                    "object_manifest_file": object_identity,
                    "condition_path": condition_path,
                }
    if (
        room_count != int(manifest.get("room_count", -1))
        or object_count != int(manifest.get("object_count", -1))
        or len(result) != int(manifest.get("pair_count", -1))
    ):
        raise SLatOccludedAmodalJoinError(
            "geometry root aggregate inventory differs"
        )
    return root, result


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise SLatOccludedAmodalJoinError("Linux renameat2 is unavailable")
    at_fdcwd = -100
    result = renameat2(
        ctypes.c_int(at_fdcwd),
        ctypes.c_char_p(os.fsencode(source)),
        ctypes.c_int(at_fdcwd),
        ctypes.c_char_p(os.fsencode(destination)),
        ctypes.c_uint(1),
    )
    if result != 0:
        error = ctypes.get_errno()
        raise SLatOccludedAmodalJoinError(
            f"renameat2(RENAME_NOREPLACE) failed: errno={error}"
        )


def _quarantine_interrupted_staging(
    output: Path,
    *,
    run_id: str,
) -> tuple[Path, ...]:
    """Atomically quarantine every prior writer before a fresh source audit."""

    parent_stat = os.stat(output.parent, follow_symlinks=False)
    interrupted = sorted(
        output.parent.glob(f"{output.name}.staging.*"),
        key=lambda path: os.fsencode(path.name),
    )
    quarantined: list[Path] = []
    for ordinal, candidate in enumerate(interrupted):
        candidate_stat = os.lstat(candidate)
        if (
            stat.S_ISLNK(candidate_stat.st_mode)
            or not stat.S_ISDIR(candidate_stat.st_mode)
            or int(candidate_stat.st_dev) != int(parent_stat.st_dev)
            or candidate.parent.resolve(strict=True)
            != output.parent.resolve(strict=True)
        ):
            raise SLatOccludedAmodalJoinError(
                "interrupted staging candidate is unsafe"
            )
        destination = output.parent / (
            f"{output.name}.quarantine.interrupted.{run_id}.{ordinal:04d}"
        )
        _rename_noreplace(candidate, destination)
        _fsync_directory(output.parent)
        quarantined.append(destination)
    return tuple(quarantined)


def build_slat_occluded_amodal_join(
    *,
    base_index_root: str | Path,
    eligibility_receipt: str | Path,
    latent_snapshot_manifest: str | Path,
    surface_index: str | Path,
    geometry_manifest: str | Path,
    component_expectation: str | Path,
    behavior_contract_sha256: str,
    planning_freeze_receipt_sha256: str,
    builder_source_closure_sha256: str,
    output_root: str | Path,
    workers: int = 8,
    _two_cohort: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Materialize the sealed row join and publish atomically."""
    roots = {
        "base_index": Path(base_index_root).resolve(strict=True),
        "eligibility": Path(eligibility_receipt).resolve(strict=True),
        "latent_snapshot": Path(latent_snapshot_manifest).resolve(strict=True),
        "surface": Path(surface_index).resolve(strict=True),
        "geometry": Path(geometry_manifest).resolve(strict=True),
        "component": Path(component_expectation).resolve(strict=True),
    }
    frozen_source_sha256 = {
        "eligibility": "88f0e3758e3f8c8044d1e62d72f5efbb7eee9a1840ad1e4e0f367a8fc6447471",
        "latent_snapshot": "b3c04420d3b533ad5b637a068af19db874d1be9ced96ec3978e5483ce76c2a05",
        "surface": "3bf5023c190f62d4d32e4a4d24e695bc551525eec7d0abc48e02a276fa44a7b0",
        "geometry": "3539162a5f868cdb6a0c50448f004d73c2b5be756431669905047dbde8715c1e",
    }
    for name, expected_sha256 in frozen_source_sha256.items():
        if _file_identity(roots[name])["sha256"] != expected_sha256:
            raise SLatOccludedAmodalJoinError(
                f"frozen join source SHA differs: {name}"
            )
    output = Path(output_root)
    if output.exists() or output.is_symlink():
        raise SLatOccludedAmodalJoinError("existing output root cannot be replaced")
    if int(workers) <= 0:
        raise SLatOccludedAmodalJoinError("workers must be positive")
    free = shutil.disk_usage(output.parent).free
    if free < 20 * 1024 ** 3:
        raise SLatOccludedAmodalJoinError("less than 20 GiB free before join")

    receipt_snapshot = read_stable_regular_file(roots["eligibility"])
    receipt = json.loads(receipt_snapshot.payload.decode("utf-8"))
    if not isinstance(receipt, Mapping):
        raise SLatOccludedAmodalJoinError(
            "eligibility receipt root is not an object"
        )
    if receipt_snapshot.sha256 != frozen_source_sha256["eligibility"]:
        raise SLatOccludedAmodalJoinError("eligibility receipt SHA differs")
    base_manifest, base_records, base_hierarchy = (
        _load_receipt_bound_base_index(roots["base_index"], receipt)
    )
    _validate_receipt_object(receipt, records=base_records)
    if _two_cohort is None:
        selected_values = [int(value) for value in receipt["selected_base_indices"]]
        if len(selected_values) != len(set(selected_values)):
            raise SLatOccludedAmodalJoinError("duplicate selected eligibility index")
        selected_indices = set(selected_values)
        eligible: dict[str, dict[str, Any]] = {}
        for raw_row in receipt["raw_source_evidence"]["science_eligible_pairs"]:
            if int(raw_row["base_index"]) not in selected_indices:
                continue
            row = dict(raw_row)
            key = str(row["pair_key"])
            scene_id, target_id, view_index = split_pair_key(key)
            if make_pair_key(scene_id, target_id, view_index) != key or key in eligible:
                raise SLatOccludedAmodalJoinError(
                    "duplicate/colliding eligibility pair key"
                )
            eligible[key] = row
    else:
        required_adapter = {
            "eligible", "expected_count", "expected_key_lf_sha256",
            "row_transform", "row_validator", "audit_payload",
            "audit_identity_sha256", "root_factory",
        }
        if set(_two_cohort) != required_adapter:
            raise SLatOccludedAmodalJoinError("v2 internal adapter fields differ")
        eligible = {
            str(key): dict(value)
            for key, value in _two_cohort["eligible"].items()
        }
    scene_views: dict[tuple[str, int], dict[str, Any]] = {}
    for raw_row in receipt["raw_source_evidence"]["scene_views"]:
        row = dict(raw_row)
        scene_view = (str(row["scene_id"]), int(row["view_index"]))
        make_pair_key(scene_view[0], "__scene_view_audit__", scene_view[1])
        if scene_view in scene_views:
            raise SLatOccludedAmodalJoinError("duplicate scene-view evidence")
        scene_views[scene_view] = row
    latent_root, latent, latent_hierarchy = _load_latent_inventory(
        roots["latent_snapshot"]
    )
    surface_root, surfaces = _load_surface_inventory(roots["surface"])
    geometry_root, geometry_pairs = _load_geometry_inventory(roots["geometry"])
    geometry_array_names = set(_read_json(roots["geometry"])["pair_array_names"])
    keys = sorted(
        set(eligible) & set(latent) & set(surfaces) & set(geometry_pairs),
        key=lambda value: value.encode("utf-8"),
    )
    expected_count = (
        120_624 if _two_cohort is None else int(_two_cohort["expected_count"])
    )
    if len(keys) != expected_count:
        raise SLatOccludedAmodalJoinError(
            f"joined pair count differs: {len(keys)} != {expected_count}"
        )
    key_lf_digest = hashlib.sha256(
        "".join(f"{key}\n" for key in keys).encode("utf-8")
    ).hexdigest()
    expected_key_lf = (
        "cee8a1f1b156bb6d7514aab98b4981ab50fa642a0c999485bd0c14ad40924cda"
        if _two_cohort is None
        else str(_two_cohort["expected_key_lf_sha256"])
    )
    if key_lf_digest != expected_key_lf:
        raise SLatOccludedAmodalJoinError("joined pair-key digest differs")

    raw_root = Path(base_manifest["dataset_root"]).resolve(strict=True)
    if geometry_root != Path(base_manifest["geometry_root"]).resolve(strict=True):
        raise SLatOccludedAmodalJoinError(
            "base-index and geometry-manifest roots differ"
        )
    surface_dir = roots["surface"].parent
    record_by_index = {index: row for index, row in enumerate(base_records)}
    cache_lock = threading.Lock()
    camera_cache: dict[tuple[str, int], tuple[dict[str, Any], tuple[str, ...], np.ndarray, np.ndarray]] = {}
    raster_cache: dict[
        tuple[str, int],
        tuple[tuple[int, ...], str, str, tuple[int, ...], str, str],
    ] = {}
    identity_cache: dict[Path, dict[str, Any]] = {
        **base_hierarchy,
        **latent_hierarchy,
    }
    surface_spec = SurfaceFieldSpec.from_value(
        {
            "tau_cells": 4.0,
            "use_distance": True,
            "use_direction": True,
            "use_normal": True,
            "use_projected_distance": False,
            "normal_orientation": "raw_winding",
            "allowed_runtime_grid_resolutions": [64],
            "allow_runtime_grid_override": False,
        },
        nominal_grid_resolution=64,
    )

    def cached_identity(path: Path) -> dict[str, Any]:
        if path.is_symlink():
            raise SLatOccludedAmodalJoinError(
                f"source cannot be symlink: {path}"
            )
        resolved = path.resolve(strict=True)
        with cache_lock:
            cached = identity_cache.get(resolved)
        if cached is not None:
            return dict(cached)
        observed = _file_identity(path)
        with cache_lock:
            previous = identity_cache.setdefault(resolved, observed)
        if previous != observed:
            raise SLatOccludedAmodalJoinError(
                f"source identity raced during join: {resolved}"
            )
        return dict(previous)

    def stable_bound_snapshot(path: Path, expected: Mapping[str, Any]):
        snapshot, identity = _stable_snapshot(path)
        if identity != dict(expected):
            raise SLatOccludedAmodalJoinError(
                f"decoded source differs from bound identity: {path}"
            )
        return snapshot

    @functools.lru_cache(maxsize=max(8, int(workers) * 2))
    def cached_surface_scene(
        path_text: str, scene_sha256: str
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        return load_bounded_scene_arrays_for_join(
            scene_path=path_text,
            scene_sha256=scene_sha256,
        )

    def verify_cached(
        path: Path,
        row: Mapping[str, Any],
        *,
        size_key: str,
        sha_key: str,
    ) -> dict[str, Any]:
        identity = cached_identity(path)
        if (
            identity["size_bytes"] != int(row[size_key])
            or identity["sha256"] != row[sha_key]
        ):
            raise SLatOccludedAmodalJoinError(
                f"source evidence changed: {path}"
            )
        return identity

    def build_row(key: str) -> dict[str, Any]:
        scene_id, target_id, view_index = split_pair_key(key)
        evidence = eligible[key]
        record = record_by_index[int(evidence["base_index"])]
        if (
            record["pair_key"] != key
            or record["scene_id"] != scene_id
            or record["object_id"] != target_id
            or int(record["view_index"]) != view_index
        ):
            raise SLatOccludedAmodalJoinError("base/eligibility pair join differs")
        latent_row = latent[key]
        latent_path = (
            latent_row["object_manifest_path"].parent
            / str(latent_row["latent_path"])
        ).resolve(strict=True)
        latent_identity = cached_identity(latent_path)
        if (
            latent_identity["sha256"] != latent_row["latent_sha256"]
            or latent_identity["size_bytes"] != int(latent_row["latent_size_bytes"])
        ):
            raise SLatOccludedAmodalJoinError("latent file identity differs")
        latent_arrays, decoded_latent_identity = _decode_npz(
            latent_path,
            {"coords", "feats"},
            expected_identity=latent_identity,
        )
        if decoded_latent_identity != latent_identity:
            raise SLatOccludedAmodalJoinError(
                "latent decode/source identity differs"
            )
        coords = latent_arrays["coords"]
        feats = latent_arrays["feats"]
        if (
            coords.dtype != np.int32
            or coords.ndim != 2
            or coords.shape[1] != 3
            or feats.dtype != np.float32
            or feats.shape != (coords.shape[0], 32)
            or int(coords.shape[0]) != int(latent_row["token_count"])
        ):
            raise SLatOccludedAmodalJoinError("latent array ABI differs")
        payload_identities = _latent_payload_identities(coords, feats)
        if (
            payload_identities["manifest_coords_raw_sha256"]
            != latent_row["coords_payload_sha256"]
            or payload_identities["manifest_payload_raw_sha256"]
            != latent_row["coords_feats_payload_sha256"]
        ):
            raise SLatOccludedAmodalJoinError(
                f"latent manifest raw payload identity differs: {key}"
            )
        coords_hash = payload_identities["contract_coords_sha256"]
        feats_hash = payload_identities["contract_feats_sha256"]
        latent_payload_hash = payload_identities["contract_payload_sha256"]

        scene_evidence = scene_views[(scene_id, view_index)]
        camera_path = raw_root / scene_evidence["camera_relative_path"]
        scene_rgb_path = raw_root / scene_evidence["scene_rgb_relative_path"]
        owner_path = raw_root / scene_evidence["instance_relative_path"]
        target_path = raw_root / evidence["full_rgba_relative_path"]
        verify_cached(camera_path, scene_evidence, size_key="camera_size", sha_key="camera_sha256")
        verify_cached(scene_rgb_path, scene_evidence, size_key="scene_rgb_size", sha_key="scene_rgb_sha256")
        verify_cached(owner_path, scene_evidence, size_key="instance_size", sha_key="instance_sha256")
        verify_cached(target_path, evidence, size_key="full_rgba_size", sha_key="full_rgba_sha256")
        cache_key = (scene_id, view_index)
        with cache_lock:
            cached_camera = camera_cache.get(cache_key)
        if cached_camera is None:
            camera_identity = cached_identity(camera_path)
            camera_payload = stable_bound_snapshot(
                camera_path, camera_identity
            ).payload
            camera_document, declared_objects = _camera_contract(camera_payload)
            intrinsics = np.ascontiguousarray(
                camera_document["intrinsics_K"], dtype=np.float64
            )
            cam2world = np.ascontiguousarray(
                camera_document["views"][view_index]["cam2world"],
                dtype=np.float64,
            )
            cached_camera = (
                camera_document,
                declared_objects,
                intrinsics,
                cam2world,
            )
            with cache_lock:
                camera_cache.setdefault(cache_key, cached_camera)
        _, declared_objects, intrinsics, cam2world = cached_camera
        if target_id not in declared_objects or (
            declared_objects.index(target_id) + 1
        ) != int(evidence["target_instance_id"]):
            raise SLatOccludedAmodalJoinError("target camera owner ID differs")
        with cache_lock:
            cached_rasters = raster_cache.get(cache_key)
        if cached_rasters is None:
            scene_identity = cached_identity(scene_rgb_path)
            owner_identity = cached_identity(owner_path)
            scene_rgb = _decode_rgb(
                stable_bound_snapshot(scene_rgb_path, scene_identity).payload
            )
            owner = _decode_instance(
                stable_bound_snapshot(owner_path, owner_identity).payload
            )
            cached_rasters = (
                tuple(scene_rgb.shape),
                str(scene_rgb.dtype),
                array_payload_sha256(scene_rgb),
                tuple(owner.shape),
                str(owner.dtype),
                array_payload_sha256(owner),
            )
            with cache_lock:
                previous = raster_cache.setdefault(cache_key, cached_rasters)
            if previous != cached_rasters:
                raise SLatOccludedAmodalJoinError(
                    "scene-view raster decode raced during join"
                )
            cached_rasters = previous
        (
            scene_shape,
            scene_dtype,
            scene_decoded_sha,
            owner_shape,
            owner_dtype,
            owner_decoded_sha,
        ) = cached_rasters
        target_identity = cached_identity(target_path)
        target_rgb, target_alpha, amodal = _decode_amodal_rgba(
            stable_bound_snapshot(target_path, target_identity).payload
        )
        target_rgba = np.ascontiguousarray(
            np.concatenate([target_rgb, target_alpha[..., None]], axis=-1)
        )
        if scene_shape != tuple(target_rgb.shape) or owner_shape != tuple(amodal.shape):
            raise SLatOccludedAmodalJoinError("raw raster alignment differs")
        _, full_to_crop = square_crop_affine(amodal)
        local_to_world = np.ascontiguousarray(
            latent_row["local_to_world"], dtype=np.float64
        )
        projection = project_sparse_coords_original_camera(
            coords,
            local_to_world=local_to_world,
            cam2world=cam2world,
            intrinsics=intrinsics,
            full_to_crop=full_to_crop,
            grid_resolution=64,
            crop_size=512,
        )
        finite = np.isfinite(projection["feature_queries_ndc"]).all(axis=1) & np.isfinite(
            projection["camera_depth"]
        )
        front = np.ascontiguousarray(
            finite & (projection["camera_depth"] > np.float32(0.0)),
            dtype=np.uint8,
        )
        in_crop = np.ascontiguousarray(projection["in_crop_mask"], dtype=np.uint8)
        geometry_pair = geometry_pairs[key]
        geometry_condition = Path(geometry_pair["condition_path"])
        geometry_identity = cached_identity(geometry_condition)
        pair_source = geometry_pair["pair"]
        if (
            geometry_identity["sha256"] != record["condition_sha256"]
            or geometry_identity["sha256"] != pair_source["condition_sha256"]
            or geometry_identity["size_bytes"]
            != int(pair_source["condition_size_bytes"])
        ):
            raise SLatOccludedAmodalJoinError("geometry condition SHA differs")
        geometry_arrays, _ = _decode_npz(
            geometry_condition,
            geometry_array_names,
            expected_identity=geometry_identity,
        )
        if (
            not np.array_equal(geometry_arrays["local_to_world"], local_to_world)
            or not np.array_equal(geometry_arrays["full_to_crop"], full_to_crop)
        ):
            raise SLatOccludedAmodalJoinError(
                "geometry condition/canonical crop transform differs"
            )

        surface = surfaces[key]
        if (
            surface["latent_coords_sha256"] != coords_hash
            or surface["latent_payload_sha256"] != latent_payload_hash
        ):
            raise SLatOccludedAmodalJoinError("surface/latent payload join differs")
        shard_path = surface_dir / surface["relative_scene_shard"]
        shard_identity = cached_identity(shard_path)
        if shard_identity["sha256"] != surface["scene_shard_sha256"]:
            raise SLatOccludedAmodalJoinError("surface shard SHA differs")
        surface_arrays, surface_metadata = cached_surface_scene(
            str(shard_path.resolve(strict=True)), shard_identity["sha256"]
        )
        bounded_cache, row_start, row_stop = load_bounded_pair_from_loaded_scene(
            arrays=surface_arrays,
            metadata=surface_metadata,
            pair_ordinal=int(surface["pair_ordinal"]),
            expected_logical_key=BoundedPairLogicalKey.from_mapping(
                surface["logical_key"]
            ),
            expected_pair_key=key,
            expected_query_runtime_identity_digest=surface_root[
                "query_runtime_identity_digest"
            ],
            expected_latent_file_identity={
                "path": str(latent_path),
                "size_bytes": latent_identity["size_bytes"],
                "sha256": latent_identity["sha256"],
                "st_dev": latent_identity["st_dev"],
            },
            expected_latent_coords_sha256=surface["latent_coords_sha256"],
            expected_latent_payload_sha256=surface["latent_payload_sha256"],
            expected_target_transform_sha256=surface[
                "target_transform_sha256"
            ],
            expected_context_closure_sha256=surface[
                "context_closure_sha256"
            ],
        )
        surface_features = materialize_bounded_surface_field(
            coords=coords,
            cache=bounded_cache,
            spec=surface_spec,
        )
        object_manifest_path = Path(geometry_pair["object_manifest_path"])
        object_identity = verify_cached(
            object_manifest_path,
            evidence,
            size_key="object_manifest_size",
            sha_key="object_manifest_sha256",
        )
        if object_identity != geometry_pair["object_manifest_file"]:
            raise SLatOccludedAmodalJoinError(
                "geometry/eligibility object manifest identity differs"
            )
        row = {
            "schema_version": JOIN_ROW_SCHEMA,
            "pair_key": key,
            "scene_id": scene_id,
            "room_id": scene_id.split("/", 1)[1],
            "target_id": target_id,
            "view_index": view_index,
            "target_instance_id": int(evidence["target_instance_id"]),
            "latent": {
                "relative_path": _relative(latent_path, latent_root),
                "file": latent_identity,
                "coords_dtype": "int32",
                "coords_shape": list(coords.shape),
                "feats_dtype": "float32",
                "feats_shape": list(feats.shape),
                "coords_payload_sha256": coords_hash,
                "feats_payload_sha256": feats_hash,
                "coords_feats_payload_sha256": latent_payload_hash,
            },
            "surface": {
                "relative_path": _relative(shard_path, surface_dir),
                "file": shard_identity,
                "pair_ordinal": int(surface["pair_ordinal"]),
                "logical_key": surface["logical_key"],
                "row_start": row_start,
                "row_stop": row_stop,
                "coords_dtype": "int32",
                "coords_shape": list(coords.shape),
                "coords_payload_sha256": coords_hash,
                "features_dtype": "float32",
                "features_shape": list(surface_features.shape),
                "features_payload_sha256": array_payload_sha256(
                    surface_features
                ),
                "cache_payload_sha256": surface["cache_payload_sha256"],
                "target_transform_sha256": surface["target_transform_sha256"],
                "context_closure_sha256": surface["context_closure_sha256"],
                "latent_coords_sha256": surface["latent_coords_sha256"],
                "latent_payload_sha256": surface["latent_payload_sha256"],
            },
            "geometry": {
                "pair_identity": {
                    "scene_id": scene_id,
                    "target_id": target_id,
                    "view_index": view_index,
                    "pair_schema_version": pair_source["schema_version"],
                    "pair_payload_sha256": geometry_pair[
                        "pair_payload_sha256"
                    ],
                },
                "condition_relative_path": _relative(geometry_condition, geometry_root),
                "condition_file": geometry_identity,
                "object_manifest_relative_path": _relative(object_manifest_path, geometry_root),
                "object_manifest_file": object_identity,
                "full_to_crop": full_to_crop.tolist(),
                "full_to_crop_dtype": "float64",
                "full_to_crop_shape": list(full_to_crop.shape),
                "full_to_crop_payload_sha256": array_payload_sha256(full_to_crop),
                "feature_queries_ndc_dtype": "float32",
                "feature_queries_ndc_shape": list(projection["feature_queries_ndc"].shape),
                "feature_queries_ndc_payload_sha256": array_payload_sha256(projection["feature_queries_ndc"]),
                "front_mask_dtype": "uint8",
                "front_mask_shape": list(front.shape),
                "front_mask_payload_sha256": array_payload_sha256(front),
                "in_crop_mask_dtype": "uint8",
                "in_crop_mask_shape": list(in_crop.shape),
                "in_crop_mask_payload_sha256": array_payload_sha256(in_crop),
                "local_to_world": local_to_world.tolist(),
                "local_to_world_dtype": "float64",
                "local_to_world_shape": list(local_to_world.shape),
                "local_to_world_payload_sha256": array_payload_sha256(local_to_world),
            },
            "camera": {
                "relative_path": _relative(camera_path, raw_root),
                "file": cached_identity(camera_path),
                "intrinsics_K": intrinsics.tolist(),
                "intrinsics_dtype": "float64",
                "intrinsics_shape": list(intrinsics.shape),
                "intrinsics_payload_sha256": array_payload_sha256(intrinsics),
                "cam2world": cam2world.tolist(),
                "cam2world_dtype": "float64",
                "cam2world_shape": list(cam2world.shape),
                "cam2world_payload_sha256": array_payload_sha256(cam2world),
            },
            "image_sources": {
                "scene_rgb": {
                    "relative_path": _relative(scene_rgb_path, raw_root),
                    "file": cached_identity(scene_rgb_path),
                    "decoded_dtype": scene_dtype,
                    "decoded_shape": list(scene_shape),
                    "decoded_payload_sha256": scene_decoded_sha,
                },
                "owner": {
                    "relative_path": _relative(owner_path, raw_root),
                    "file": cached_identity(owner_path),
                    "decoded_dtype": owner_dtype,
                    "decoded_shape": list(owner_shape),
                    "decoded_payload_sha256": owner_decoded_sha,
                },
                "target_rgba": {
                    "relative_path": _relative(target_path, raw_root),
                    "file": cached_identity(target_path),
                    "decoded_dtype": str(target_rgba.dtype),
                    "decoded_shape": list(target_rgba.shape),
                    "decoded_payload_sha256": array_payload_sha256(
                        target_rgba
                    ),
                },
            },
            "eligibility": {
                "visible_pixels": int(evidence["visible_pixels"]),
                "amodal_pixels": int(evidence["amodal_pixels"]),
                "known_occluder_pixels": int(evidence["known_occluder_pixels"]),
                "status": "selected-visible-ge-10pct-v1",
                "base_index": int(evidence["base_index"]),
                "receipt_row_sha256": hashlib.sha256(canonical_json_bytes(evidence)).hexdigest(),
            },
            "source_artifact_sha256": {
                "eligibility_receipt": receipt_snapshot.sha256,
                "latent_snapshot": frozen_source_sha256["latent_snapshot"],
                "surface_index": frozen_source_sha256["surface"],
                "geometry_manifest": frozen_source_sha256["geometry"],
            },
        }
        validate_join_row_record(row)
        if _two_cohort is not None:
            row = _two_cohort["row_transform"](row, evidence)
            _two_cohort["row_validator"](row)
        return row

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    _quarantine_interrupted_staging(output, run_id=run_id)
    staging = output.parent / f"{output.name}.staging.{run_id}"
    quarantine = output.parent / f"{output.name}.quarantine.{run_id}"
    staging.mkdir(parents=False, exist_ok=False)
    rows_path = staging / "rows.ndjson"
    if _two_cohort is not None:
        audit_path = staging / "complete_source_audit.json"
        audit_payload = bytes(_two_cohort["audit_payload"])
        with audit_path.open("xb") as handle:
            handle.write(audit_payload)
            handle.flush()
            os.fsync(handle.fileno())
    row_digest = hashlib.sha256()
    scenes: set[str] = set()
    objects: set[tuple[str, str]] = set()
    views: set[tuple[str, int]] = set()
    try:
        started = time.monotonic()
        with rows_path.open("wb") as handle, ThreadPoolExecutor(max_workers=int(workers)) as pool:
            for row_index, row in enumerate(
                pool.map(build_row, keys, chunksize=1), start=1
            ):
                payload = canonical_json_bytes(row)
                handle.write(payload)
                row_digest.update(payload)
                scenes.add(row["scene_id"])
                objects.add((row["scene_id"], row["target_id"]))
                views.add((row["scene_id"], row["view_index"]))
                if row_index == 1 or row_index % 1000 == 0 or row_index == len(keys):
                    elapsed = max(time.monotonic() - started, 1e-6)
                    rate = row_index / elapsed
                    eta = (len(keys) - row_index) / max(rate, 1e-9)
                    print(
                        "[SLAT OCCLUSION JOIN] "
                        f"{row_index:,}/{len(keys):,} rows "
                        f"({rate:.2f} row/s, ETA {eta / 60:.1f} min)",
                        flush=True,
                    )
            handle.flush()
            os.fsync(handle.fileno())
        rows_identity = _file_identity(rows_path)
        if rows_identity["sha256"] != row_digest.hexdigest():
            raise SLatOccludedAmodalJoinError("rows file digest differs")
        cached_sources = sorted(identity_cache.items(), key=lambda item: str(item[0]))
        for source_index, (source_path, expected_identity) in enumerate(
            cached_sources, start=1
        ):
            if _file_identity(source_path) != expected_identity:
                raise SLatOccludedAmodalJoinError(
                    f"row source changed before join publication: {source_path}"
                )
            if source_index % 5000 == 0 or source_index == len(cached_sources):
                print(
                    "[SLAT OCCLUSION JOIN REHASH] "
                    f"{source_index:,}/{len(cached_sources):,} unique files",
                    flush=True,
                )
        root_source_paths = {
            "eligibility": roots["eligibility"],
            "latent_snapshot": roots["latent_snapshot"],
            "surface": roots["surface"],
            "geometry": roots["geometry"],
        }
        root_source_artifacts = {
            name: {"path": str(path), **_file_identity(path)}
            for name, path in root_source_paths.items()
        }
        for name, expected_sha256 in frozen_source_sha256.items():
            if root_source_artifacts[name]["sha256"] != expected_sha256:
                raise SLatOccludedAmodalJoinError(
                    f"root source changed before publication: {name}"
                )
        component_identity = _file_identity(roots["component"])
        root_body = {
            "schema_version": JOIN_ROOT_SCHEMA,
            "status": "complete",
            "canonical_encoding": "utf8-sort_keys-compact-one-terminal-lf-v1",
            "row_schema_version": JOIN_ROW_SCHEMA,
            "rows_file": {
                "relative_path": "rows.ndjson",
                "size_bytes": rows_identity["size_bytes"],
                "sha256": rows_identity["sha256"],
            },
            "row_count": len(keys),
            "ordered_row_sha256": row_digest.hexdigest(),
            "ordered_pair_key_lf_sha256": key_lf_digest,
            "counts": {
                "pairs": len(keys),
                "scenes": len(scenes),
                "scene_objects": len(objects),
                "scene_views": len(views),
            },
            "source_roots": {
                "raw": str(raw_root),
                "geometry": str(geometry_root),
                "latent": str(latent_root),
                "surface": str(surface_dir),
            },
            "source_artifacts": root_source_artifacts,
            "active_behavior_contract_sha256": behavior_contract_sha256,
            "planning_freeze_receipt_sha256": planning_freeze_receipt_sha256,
            "runtime_component_expectation_sha256": component_identity[
                "sha256"
            ],
            "join_builder_source_closure_sha256": builder_source_closure_sha256,
            "publication_protocol": "same-fs-fsync-root-last-renameat2-noreplace-parent-fsync-v1",
        }
        if _two_cohort is None:
            root = {**root_body, "identity_sha256": hashlib.sha256(canonical_json_bytes(root_body)).hexdigest()}
            validate_join_root_record(root)
        else:
            root = _two_cohort["root_factory"](
                v1_root_body=root_body,
                rows_identity=rows_identity,
                keys=keys,
                scenes=scenes,
                objects=objects,
                views=views,
                output=output,
                audit_path=audit_path,
                audit_identity_sha256=_two_cohort["audit_identity_sha256"],
                component_identity=component_identity,
            )
            if shutil.disk_usage(output.parent).free < 20 * 1024 ** 3:
                raise SLatOccludedAmodalJoinError(
                    "less than 20 GiB free at v2 commit boundary"
                )
        root_path = staging / "manifest.json"
        with root_path.open("xb") as handle:
            handle.write(canonical_json_bytes(root))
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(staging)
        _rename_noreplace(staging, output)
        _fsync_directory(output.parent)
        return root
    except BaseException:
        if staging.exists():
            try:
                _rename_noreplace(staging, quarantine)
                _fsync_directory(output.parent)
            except Exception:
                pass
        raise


__all__ = [
    "SLatOccludedAmodalJoinError",
    "build_slat_occluded_amodal_join",
]
