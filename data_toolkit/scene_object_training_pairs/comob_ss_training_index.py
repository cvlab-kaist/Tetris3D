"""Seal COMOB Stage-2 sparse-structure inputs before SLat surface fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Any, Callable, Hashable, Iterable, Mapping

import numpy as np


COMOB_SS_INDEX_SCHEMA = "pixal3d-comob-ss-training-index-v1"
COMOB_SS_RECORD_SCHEMA = "pixal3d-comob-ss-training-record-v1"
COMOB_SCENE_SPLIT_SCHEMA = "pixal3d-comob-scene-split-v1"
SHARED_COORDINATE_CONTRACT = "pixal3d-shape-slat-derived-ss-r64-xyz-v1"
RAW_SOURCE_PAYLOAD_IDENTITY_POLICY = (
    "regular-file-path-byte-size-no-content-hash-v1"
)
ALLOWED_SPLITS = frozenset({"train", "validation", "evaluation", "test"})


class ComobSSTrainingIndexError(RuntimeError):
    """Stable failure for an incomplete, drifting, or mismatched Stage-2 join."""


def canonical_json_line(value: Mapping[str, Any]) -> bytes:
    """Encode one mapping using the immutable newline-terminated JSON ABI."""
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) for key in value
    ):
        raise ComobSSTrainingIndexError(
            "canonical JSON requires a string-keyed mapping"
        )
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComobSSTrainingIndexError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ComobSSTrainingIndexError(f"{label} root is not an object")
    return value


def _safe_relative(value: object, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ComobSSTrainingIndexError(f"invalid {label}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ComobSSTrainingIndexError(f"unsafe {label}: {value!r}")
    return path


def _safe_join(root: Path, relative: object, *, label: str) -> Path:
    rel = _safe_relative(relative, label=label)
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ComobSSTrainingIndexError(
                f"{label} contains a symlink component: {rel}"
            )
    try:
        path = (root / Path(*rel.parts)).resolve(strict=True)
        path.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ComobSSTrainingIndexError(f"{label} escapes its root: {rel}") from exc
    if path.is_symlink() or not path.is_file():
        raise ComobSSTrainingIndexError(f"{label} is not a regular file: {rel}")
    return path


def _artifact(path: Path, *, root: Path) -> dict[str, Any]:
    absolute = path.resolve(strict=True)
    try:
        relative = absolute.relative_to(root).as_posix()
    except ValueError as exc:
        raise ComobSSTrainingIndexError(
            f"artifact escapes declared root: {absolute}"
        ) from exc
    if absolute.is_symlink() or not absolute.is_file():
        raise ComobSSTrainingIndexError(
            f"artifact is not a regular file: {absolute}"
        )
    return {
        "path": relative,
        "sha256": _sha256_file(absolute),
        "bytes": absolute.stat().st_size,
    }


def _artifact_from_declared(
    root: Path, value: object, *, label: str
) -> tuple[Path, dict[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256", "bytes"}:
        raise ComobSSTrainingIndexError(f"{label} artifact schema mismatch")
    path = _safe_join(root, value["path"], label=label)
    actual = _artifact(path, root=root)
    if actual != dict(value):
        raise ComobSSTrainingIndexError(f"{label} artifact content drift")
    return path, actual


def _raw_artifact_from_declared(
    root: Path, value: object, *, label: str
) -> tuple[Path, dict[str, Any]]:
    """Validate a large raw payload without reading or hashing its contents."""
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256", "bytes"}:
        raise ComobSSTrainingIndexError(f"{label} artifact schema mismatch")
    expected_bytes = value.get("bytes")
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or expected_bytes <= 0
    ):
        raise ComobSSTrainingIndexError(f"{label} byte count is invalid")
    path = _safe_join(root, value.get("path"), label=label)
    if path.stat().st_size != expected_bytes:
        raise ComobSSTrainingIndexError(f"{label} artifact byte drift")
    return path, {
        "path": str(value["path"]),
        "sha256": None,
        "bytes": expected_bytes,
    }


def _inventory_reference_without_content_hash(
    root: Path, reference: object, *, label: str
) -> tuple[Path, dict[str, Any]]:
    expected = {"path", "sha256", "bytes", "record_count"}
    if not isinstance(reference, Mapping) or set(reference) != expected:
        raise ComobSSTrainingIndexError(f"{label} inventory schema mismatch")
    expected_bytes = reference.get("bytes")
    expected_count = reference.get("record_count")
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or expected_bytes <= 0
        or isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count <= 0
    ):
        raise ComobSSTrainingIndexError(f"{label} inventory counts are invalid")
    path = _safe_join(root, reference.get("path"), label=label)
    if path.stat().st_size != expected_bytes:
        raise ComobSSTrainingIndexError(f"{label} inventory byte drift")
    return path, dict(reference)


def _selected_inventory_rows(
    root: Path,
    reference: object,
    *,
    label: str,
    wanted: set[Hashable],
    key_from_row: Callable[[Mapping[str, Any]], Hashable],
) -> tuple[dict[Hashable, dict[str, Any]], dict[str, Any]]:
    """Stream only until every requested row is found; never hash the JSONL."""
    if not wanted:
        raise ComobSSTrainingIndexError(f"{label} selection is empty")
    path, declared = _inventory_reference_without_content_hash(
        root, reference, label=label
    )
    selected: dict[Hashable, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ComobSSTrainingIndexError(
                    f"cannot decode {label} row {index}"
                ) from exc
            if not isinstance(row, dict):
                raise ComobSSTrainingIndexError(
                    f"{label} row {index} is not an object"
                )
            key = key_from_row(row)
            if key in wanted:
                if key in selected:
                    raise ComobSSTrainingIndexError(
                        f"duplicate selected {label} key: {key}"
                    )
                selected[key] = row
                if len(selected) == len(wanted):
                    break
    missing = wanted - set(selected)
    if missing:
        raise ComobSSTrainingIndexError(
            f"{label} lacks {len(missing)} selected rows"
        )
    return selected, declared


def _inventory_rows(
    root: Path, reference: object, *, label: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(reference, Mapping) or set(reference) != {
        "path",
        "sha256",
        "bytes",
        "record_count",
    }:
        raise ComobSSTrainingIndexError(f"{label} inventory schema mismatch")
    artifact_value = {
        key: reference[key] for key in ("path", "sha256", "bytes")
    }
    path, actual = _artifact_from_declared(root, artifact_value, label=label)
    payload = path.read_bytes()
    expected_count = reference["record_count"]
    if isinstance(expected_count, bool) or not isinstance(expected_count, int):
        raise ComobSSTrainingIndexError(f"{label} record_count is not integer")
    if payload and not payload.endswith(b"\n"):
        raise ComobSSTrainingIndexError(f"{label} is not newline terminated")
    rows = []
    for index, line in enumerate(payload.splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ComobSSTrainingIndexError(
                f"cannot decode {label} row {index}"
            ) from exc
        if not isinstance(row, dict):
            raise ComobSSTrainingIndexError(
                f"{label} row {index} is not an object"
            )
        rows.append(row)
    if len(rows) != expected_count:
        raise ComobSSTrainingIndexError(f"{label} record count mismatch")
    return rows, {**actual, "record_count": len(rows)}


def _record_from_path(path: Path, *, root: Path) -> dict[str, Any]:
    return _artifact(path, root=root)


def _object_pair_map(root: Path, stage: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for manifest_path in sorted(root.glob("*/*/objects/*/manifest.json")):
        manifest = _read_json(manifest_path, label=f"{stage} object manifest")
        pairs = manifest.get("pairs")
        if not isinstance(pairs, list):
            raise ComobSSTrainingIndexError(
                f"{stage} object manifest lacks pairs: {manifest_path}"
            )
        for row in pairs:
            if not isinstance(row, dict) or not isinstance(row.get("pair_key"), str):
                raise ComobSSTrainingIndexError(f"invalid {stage} pair row")
            key = row["pair_key"]
            if key in result:
                raise ComobSSTrainingIndexError(f"duplicate {stage} pair: {key}")
            path_key = "latent_path" if stage == "shape_slat" else "npz_path"
            sha_key = "latent_sha256" if stage == "shape_slat" else "npz_sha256"
            path = _safe_join(
                manifest_path.parent,
                row.get(path_key),
                label=f"{stage} pair artifact",
            )
            artifact = _record_from_path(path, root=root)
            if artifact["sha256"] != row.get(sha_key):
                raise ComobSSTrainingIndexError(f"{stage} SHA drift: {key}")
            if stage != "shape_slat" and artifact["bytes"] != row.get(
                "npz_size_bytes"
            ):
                raise ComobSSTrainingIndexError(f"{stage} size drift: {key}")
            result[key] = {
                "artifact": artifact,
                "metadata": row,
                "path": path,
            }
    return result


def _camera_and_real_target(
    raw_root: Path,
    target_row: Mapping[str, Any],
    *,
    scene_id: str,
    target_id: str,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    if (
        target_row.get("status") != "accepted"
        or target_row.get("scene_id") != scene_id
        or target_row.get("target_id") != target_id
    ):
        raise ComobSSTrainingIndexError(
            f"raw target inventory join mismatch: {scene_id}/{target_id}"
        )
    declared_camera = target_row.get("camera_contract")
    declared_scene = target_row.get("scene_contract")
    if not isinstance(declared_camera, Mapping) or not isinstance(
        declared_scene, Mapping
    ):
        raise ComobSSTrainingIndexError("raw target references are malformed")
    camera_path, camera_artifact = _artifact_from_declared(
        raw_root, declared_camera, label="target camera"
    )
    scene_path, _ = _artifact_from_declared(
        raw_root, declared_scene, label="scene contract"
    )
    camera = _read_json(camera_path, label="target camera")
    scene = _read_json(scene_path, label="scene contract")
    views = camera.get("views")
    objects = camera.get("objects_rendered")
    labels = camera.get("instance_labels")
    if (
        camera.get("schema") != "comob-target-cameras-v1"
        or camera.get("scene_id") != scene_id
        or camera.get("target_object_id") != target_id
        or camera.get("resolution") != [768, 768]
        or not isinstance(views, list)
        or not 1 <= len(views) <= 8
        or camera.get("view_count") != len(views)
        or target_row.get("selected_view_count") != len(views)
        or not isinstance(objects, list)
        or not objects
        or len(objects) != len(set(objects))
        or not isinstance(labels, dict)
        or set(labels) != set(objects)
        or sorted(labels.values()) != list(range(1, len(objects) + 1))
        or target_id not in objects
    ):
        raise ComobSSTrainingIndexError(
            f"camera inventory contract mismatch: {scene_id}/{target_id}"
        )
    for index, view in enumerate(views):
        if not isinstance(view, dict) or view.get("view_index") != index:
            raise ComobSSTrainingIndexError("camera view order mismatch")
        intrinsics = np.asarray(view.get("intrinsics_K"), dtype=np.float64)
        cam2world = np.asarray(view.get("cam2world"), dtype=np.float64)
        if (
            intrinsics.shape != (3, 3)
            or cam2world.shape != (4, 4)
            or not np.isfinite(intrinsics).all()
            or not np.isfinite(cam2world).all()
            or not np.allclose(cam2world[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12)
            or not np.allclose(
                cam2world[:3, :3].T @ cam2world[:3, :3],
                np.eye(3),
                atol=1e-9,
            )
            or not np.isclose(np.linalg.det(cam2world[:3, :3]), 1.0, atol=1e-9)
        ):
            raise ComobSSTrainingIndexError(
                f"invalid camera matrix: {scene_id}/{target_id}/{index:04d}"
            )
    scene_objects = scene.get("objects")
    targets = scene.get("target_object_ids")
    if (
        scene.get("schema") != "comob-compact-render-scene-v1"
        or scene.get("scene_id") != scene_id
        or not isinstance(scene_objects, list)
        or not isinstance(targets, list)
        or target_id not in targets
    ):
        raise ComobSSTrainingIndexError("scene/target contract mismatch")
    matches = [value for value in scene_objects if value.get("object_id") == target_id]
    if (
        len(matches) != 1
        or matches[0].get("source_type") != "real_object"
        or matches[0].get("role") != "target"
        or matches[0].get("instance_label") != labels[target_id]
    ):
        raise ComobSSTrainingIndexError(
            f"target is not one real-object target: {scene_id}/{target_id}"
        )
    return camera, camera_artifact, int(labels[target_id])


def _shared_coordinate_identity(
    *,
    pair_key: str,
    shape_row: Mapping[str, Any],
    voxel_row: Mapping[str, Any],
) -> dict[str, Any]:
    shape_path = Path(str(shape_row["path"]))
    voxel_path = Path(str(voxel_row["path"]))
    try:
        with np.load(shape_path, allow_pickle=False) as archive:
            if tuple(sorted(archive.files)) != ("coords", "feats"):
                raise ComobSSTrainingIndexError("Shape-SLat NPZ schema mismatch")
            shape_coords = np.asarray(archive["coords"])
            shape_feats = np.asarray(archive["feats"])
        with np.load(voxel_path, allow_pickle=False) as archive:
            if tuple(archive.files) != ("coords",):
                raise ComobSSTrainingIndexError("SS R64 NPZ schema mismatch")
            voxel_coords = np.asarray(archive["coords"])
    except (OSError, KeyError, ValueError) as exc:
        raise ComobSSTrainingIndexError(
            f"cannot decode shared coordinates: {pair_key}"
        ) from exc
    if (
        shape_coords.dtype != np.int32
        or shape_coords.ndim != 2
        or shape_coords.shape[1:] != (3,)
        or len(shape_coords) == 0
        or shape_feats.dtype != np.float32
        or shape_feats.shape != (len(shape_coords), 32)
        or not np.isfinite(shape_feats).all()
        or voxel_coords.dtype != np.uint8
        or not np.array_equal(shape_coords, voxel_coords.astype(np.int32))
    ):
        raise ComobSSTrainingIndexError(
            f"Shape-SLat/SS coordinate rows differ: {pair_key}"
        )
    shape_meta = shape_row["metadata"]
    voxel_meta = voxel_row["metadata"]
    coordinate_sha = shape_meta.get("coordinate_set_sha256")
    if (
        shape_meta.get("shared_ss_coordinate_contract")
        != SHARED_COORDINATE_CONTRACT
        or shape_meta.get("authoritative_ss_support") is not True
        or voxel_meta.get("shared_coordinate_contract")
        != SHARED_COORDINATE_CONTRACT
        or voxel_meta.get("coordinate_set_sha256") != coordinate_sha
        or voxel_meta.get("source_shape_coordinate_set_sha256") != coordinate_sha
        or voxel_meta.get("coords_set_equal_shape_slat") is not True
        or voxel_meta.get("coordinate_derivation")
        != "exact-copy-from-shape-slat-coords"
        or voxel_meta.get("source_shape_slat_sha256")
        != shape_row["artifact"]["sha256"]
    ):
        raise ComobSSTrainingIndexError(
            f"shared coordinate provenance mismatch: {pair_key}"
        )
    return {
        "contract": SHARED_COORDINATE_CONTRACT,
        "coordinate_set_sha256": coordinate_sha,
        "row_count": int(len(shape_coords)),
        "rows_exactly_equal": True,
        "independent_ss_mesh_voxelization": False,
    }


def _validate_ss_latent(
    pair_key: str,
    latent_row: Mapping[str, Any],
    voxel_row: Mapping[str, Any],
) -> None:
    if latent_row["metadata"].get("source_voxel_npz_sha256") != voxel_row[
        "artifact"
    ]["sha256"]:
        raise ComobSSTrainingIndexError(f"SS latent source mismatch: {pair_key}")
    try:
        with np.load(Path(str(latent_row["path"])), allow_pickle=False) as archive:
            if tuple(archive.files) != ("z",):
                raise ComobSSTrainingIndexError("SS latent NPZ schema mismatch")
            latent = np.asarray(archive["z"])
    except (OSError, KeyError, ValueError) as exc:
        raise ComobSSTrainingIndexError(
            f"cannot decode SS latent: {pair_key}"
        ) from exc
    if (
        latent.dtype != np.float32
        or latent.shape != (8, 16, 16, 16)
        or not np.isfinite(latent).all()
    ):
        raise ComobSSTrainingIndexError(
            f"SS latent tensor contract mismatch: {pair_key}"
        )


def _scene_splits(
    split_map_path: str | Path | None, scenes: set[str]
) -> tuple[dict[str, str | None], dict[str, Any] | None]:
    if split_map_path is None:
        return {scene: None for scene in scenes}, None
    path = Path(split_map_path).expanduser().resolve(strict=True)
    value = _read_json(path, label="scene split map")
    assignments = value.get("scene_splits")
    if (
        value.get("schema_version") != COMOB_SCENE_SPLIT_SCHEMA
        or not isinstance(assignments, dict)
        or set(assignments) != scenes
        or any(split not in ALLOWED_SPLITS for split in assignments.values())
    ):
        raise ComobSSTrainingIndexError(
            "scene split map must assign every and only indexed scene"
        )
    return dict(assignments), {
        "path": str(path),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
        "schema_version": COMOB_SCENE_SPLIT_SCHEMA,
    }


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _stage_identity(root: Path, filename: str = "manifest.json") -> dict[str, Any]:
    path = root / filename
    return {
        "path": str(path.resolve(strict=True)),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
    }


def build_comob_ss_training_index(
    *,
    r16_root: str | Path,
    shape_slat_root: str | Path,
    ss_voxel_root: str | Path,
    ss_latent_root: str | Path,
    output_root: str | Path,
    scene_split_map: str | Path | None = None,
) -> Path:
    """Validate exact Stage-2 joins and atomically publish the SS-only index."""
    r16 = Path(r16_root).expanduser().resolve(strict=True)
    shape = Path(shape_slat_root).expanduser().resolve(strict=True)
    voxel = Path(ss_voxel_root).expanduser().resolve(strict=True)
    latent = Path(ss_latent_root).expanduser().resolve(strict=True)
    destination = Path(output_root).expanduser().resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)

    stage_manifests = {
        "r16": _read_json(r16 / "manifest.json", label="R16 manifest"),
        "shape_slat": _read_json(
            shape / "manifest.json", label="Shape-SLat manifest"
        ),
        "ss_voxel": _read_json(voxel / "manifest.json", label="SS R64 manifest"),
        "ss_latent": _read_json(latent / "manifest.json", label="SS latent manifest"),
    }
    if any(value.get("complete") is not True for value in stage_manifests.values()):
        raise ComobSSTrainingIndexError("one or more Stage-2 roots are incomplete")
    r16_manifest = stage_manifests["r16"]
    raw_root = Path(str(r16_manifest.get("source_corpus_root"))).resolve(strict=True)
    raw_manifest = _read_json(raw_root / "manifest.json", label="raw manifest")
    raw_manifest_sha = _sha256_file(raw_root / "manifest.json")
    if (
        raw_manifest.get("schema") != "comob-render-corpus-manifest-v1"
        or raw_manifest.get("complete") is not True
        or raw_manifest.get("sealed") is not True
        or r16_manifest.get("source_corpus_manifest_sha256") != raw_manifest_sha
    ):
        raise ComobSSTrainingIndexError("raw/R16 source identity mismatch")
    shape_manifest = stage_manifests["shape_slat"]
    voxel_manifest = stage_manifests["ss_voxel"]
    if (
        shape_manifest.get("shape_slat_coords_are_authoritative_ss_support")
        is not True
        or shape_manifest.get("shared_ss_coordinate_contract")
        != SHARED_COORDINATE_CONTRACT
        or voxel_manifest.get("independent_mesh_voxelization") is not False
        or voxel_manifest.get("coordinate_derivation")
        != "exact-copy-from-shape-slat-coords"
        or voxel_manifest.get("shared_coordinate_contract")
        != SHARED_COORDINATE_CONTRACT
    ):
        raise ComobSSTrainingIndexError("shared Shape-SLat/SS root contract drift")

    raw_identity = raw_manifest.get("identity")
    if not isinstance(raw_identity, Mapping):
        raise ComobSSTrainingIndexError("raw manifest lacks identity inventory")
    r16_rows, r16_pair_ref = _inventory_rows(
        r16, r16_manifest.get("pair_inventory"), label="R16 pair inventory"
    )
    r16_row_map = {
        str(row.get("pair_key")): row for row in r16_rows
    }
    r16_keys = set(r16_row_map)
    if len(r16_keys) != len(r16_rows) or "None" in r16_keys:
        raise ComobSSTrainingIndexError("duplicate/invalid R16 pair key")
    parsed_keys = []
    for key in r16_keys:
        try:
            scene_id, target_id, view_text = key.rsplit("/", 2)
            view_index = int(view_text)
        except (ValueError, TypeError) as exc:
            raise ComobSSTrainingIndexError(f"invalid pair key: {key}") from exc
        if view_text != f"{view_index:04d}" or view_index < 0:
            raise ComobSSTrainingIndexError(f"noncanonical pair view: {key}")
        parsed_keys.append((scene_id, target_id, view_index, key))
    target_keys = {(scene_id, target_id) for scene_id, target_id, _, _ in parsed_keys}
    raw_pair_map, raw_pair_ref = _selected_inventory_rows(
        raw_root,
        raw_identity.get("pair_inventory"),
        label="raw pair inventory",
        wanted=r16_keys,
        key_from_row=lambda row: str(row.get("pair_key")),
    )
    target_map, raw_target_ref = _selected_inventory_rows(
        raw_root,
        raw_identity.get("target_inventory"),
        label="raw target inventory",
        wanted=target_keys,
        key_from_row=lambda row: (row.get("scene_id"), row.get("target_id")),
    )

    shape_map = _object_pair_map(shape, "shape_slat")
    voxel_map = _object_pair_map(voxel, "ss_voxel")
    latent_map = _object_pair_map(latent, "ss_latent")
    for label, mapping in (
        ("Shape-SLat", shape_map),
        ("SS R64", voxel_map),
        ("SS latent", latent_map),
    ):
        if set(mapping) != r16_keys:
            raise ComobSSTrainingIndexError(
                f"{label} pair join mismatch: "
                f"missing={len(r16_keys - set(mapping))}, "
                f"extra={len(set(mapping) - r16_keys)}"
            )
    scenes = {value[0] for value in parsed_keys}
    split_by_scene, split_identity = _scene_splits(scene_split_map, scenes)

    camera_cache: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any], int]] = {}
    records = []
    for scene_id, target_id, view_index, key in sorted(
        parsed_keys, key=lambda value: value[3].encode("utf-8")
    ):
        raw_row = raw_pair_map[key]
        if (
            raw_row.get("status") != "accepted"
            or raw_row.get("scene_id") != scene_id
            or raw_row.get("target_id") != target_id
            or raw_row.get("view_index") != view_index
            or raw_row.get("visible_outside_amodal_pixels") != 0
            or not isinstance(raw_row.get("visible_pixels"), int)
            or raw_row["visible_pixels"] < 64
            or not isinstance(raw_row.get("amodal_pixels"), int)
            or raw_row["amodal_pixels"] < raw_row["visible_pixels"]
        ):
            raise ComobSSTrainingIndexError(f"raw pair gate mismatch: {key}")
        target_key = (scene_id, target_id)
        if target_key not in camera_cache:
            target_row = target_map.get(target_key)
            if target_row is None:
                raise ComobSSTrainingIndexError(f"missing raw target: {key}")
            camera_cache[target_key] = _camera_and_real_target(
                raw_root,
                target_row,
                scene_id=scene_id,
                target_id=target_id,
            )
        camera, camera_artifact, target_instance = camera_cache[target_key]
        if view_index >= len(camera["views"]):
            raise ComobSSTrainingIndexError(f"pair view is absent from camera: {key}")

        raw_artifacts = raw_row.get("artifacts")
        if not isinstance(raw_artifacts, Mapping) or set(raw_artifacts) != {
            "scene_depth",
            "scene_instance",
            "scene_rgb",
            "target_rgba",
        }:
            raise ComobSSTrainingIndexError(f"raw artifact schema mismatch: {key}")
        verified_raw = {}
        for label, declared in raw_artifacts.items():
            _, verified_raw[label] = _raw_artifact_from_declared(
                raw_root, declared, label=f"raw {label}"
            )

        r16_row = r16_row_map[key]
        if (
            r16_row.get("scene_id") != scene_id
            or r16_row.get("target_id") != target_id
            or r16_row.get("view_index") != view_index
        ):
            raise ComobSSTrainingIndexError(f"R16 pair metadata mismatch: {key}")
        condition_path = _safe_join(
            r16,
            r16_row.get("condition_relative_path"),
            label="R16 condition",
        )
        crop_path = _safe_join(
            r16, r16_row.get("crop_relative_path"), label="R16 crop"
        )
        condition_artifact = _record_from_path(condition_path, root=r16)
        crop_artifact = _record_from_path(crop_path, root=r16)
        if (
            condition_artifact["sha256"] != r16_row.get("condition_sha256")
            or crop_artifact["sha256"] != r16_row.get("crop_sha256")
        ):
            raise ComobSSTrainingIndexError(f"R16 artifact SHA drift: {key}")
        metadata_path = condition_path.with_suffix(".json")
        metadata = _read_json(metadata_path, label="R16 pair metadata")
        if (
            metadata.get("schema_version")
            != "pixal3d-comob-compact-r16-pair-v1"
            or metadata.get("pair_key") != key
            or metadata.get("intrinsics_scope") != "per-view"
            or metadata.get("source_artifacts") != dict(raw_artifacts)
            or metadata.get("condition_sha256") != condition_artifact["sha256"]
            or metadata.get("crop_sha256") != crop_artifact["sha256"]
        ):
            raise ComobSSTrainingIndexError(f"R16/raw closure mismatch: {key}")
        object_path = condition_path.parents[1] / "object.json"
        object_value = _read_json(object_path, label="R16 object manifest")
        if (
            object_value.get("complete") is not True
            or object_value.get("target_id") != target_id
            or object_value.get("instance_label") != target_instance
            or object_value.get("pairs", {}).get(str(view_index), {}).get(
                "condition_sha256"
            )
            != condition_artifact["sha256"]
        ):
            raise ComobSSTrainingIndexError(f"R16 object join mismatch: {key}")

        shared = _shared_coordinate_identity(
            pair_key=key,
            shape_row=shape_map[key],
            voxel_row=voxel_map[key],
        )
        _validate_ss_latent(key, latent_map[key], voxel_map[key])
        if (
            shape_map[key]["metadata"].get("condition_npz_sha256")
            != condition_artifact["sha256"]
            or voxel_map[key]["metadata"].get("source_condition_sha256")
            != condition_artifact["sha256"]
        ):
            raise ComobSSTrainingIndexError(f"R16/Shape/SS join mismatch: {key}")

        records.append(
            {
                "schema_version": COMOB_SS_RECORD_SCHEMA,
                "pair_key": key,
                "scene_id": scene_id,
                "target_id": target_id,
                "view_index": view_index,
                "split": split_by_scene[scene_id],
                "target_instance_label": target_instance,
                "objects_rendered": list(camera["objects_rendered"]),
                "visibility": {
                    "visible_pixels": raw_row["visible_pixels"],
                    "amodal_pixels": raw_row["amodal_pixels"],
                    "visible_outside_amodal_pixels": 0,
                    "selection": raw_row.get("visibility"),
                },
                "raw": {
                    "camera": camera_artifact,
                    **verified_raw,
                },
                "r16": {
                    "condition": condition_artifact,
                    "condition_metadata": _record_from_path(
                        metadata_path, root=r16
                    ),
                    "target_crop": crop_artifact,
                    "object_manifest": _record_from_path(object_path, root=r16),
                },
                "shape_slat": shape_map[key]["artifact"],
                "ss_r64_voxel": voxel_map[key]["artifact"],
                "ss_latent": latent_map[key]["artifact"],
                "shared_coordinate_identity": shared,
                "virtual_floor": metadata.get("floor"),
            }
        )

    if not records:
        raise ComobSSTrainingIndexError("cannot publish an empty SS index")
    pair_counts = {
        "r16": int(r16_manifest.get("pair_count", -1)),
        "shape_slat": int(shape_manifest.get("accepted_pair_count", -1)),
        "ss_voxel": int(voxel_manifest.get("pair_count", -1)),
        "ss_latent": int(stage_manifests["ss_latent"].get("pair_count", -1)),
    }
    if any(count != len(records) for count in pair_counts.values()):
        raise ComobSSTrainingIndexError(
            f"stage manifest pair counts differ: {pair_counts}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.stage-", dir=destination.parent
        )
    )
    try:
        records_payload = b"".join(canonical_json_line(row) for row in records)
        records_path = stage / "records.jsonl"
        _write_new(records_path, records_payload)
        split_counts = {
            split: sum(row["split"] == split for row in records)
            for split in sorted(ALLOWED_SPLITS)
            if any(row["split"] == split for row in records)
        }
        training_ready = split_identity is not None and split_counts.get("train", 0) > 0
        manifest = {
            "schema_version": COMOB_SS_INDEX_SCHEMA,
            "record_schema_version": COMOB_SS_RECORD_SCHEMA,
            "complete": True,
            "training_ready": training_ready,
            "training_ready_reason": (
                "scene-level split is sealed and train records are present"
                if training_ready
                else "scene-level split assignment is deferred"
            ),
            "split_assignment": "sealed-scene-level" if split_identity else "deferred",
            "scene_split_identity": split_identity,
            "dino_mode": "on-the-fly",
            "static_dino_cache_required": False,
            "raw_source_payload_identity_policy": (
                RAW_SOURCE_PAYLOAD_IDENTITY_POLICY
            ),
            "raw_source_inventory_read_policy": (
                "selected-row-forward-stream-no-content-hash-v1"
            ),
            "nearest_surface_field_required": False,
            "pair_unit": "target-object/view",
            "scene_count": len(scenes),
            "target_count": len(camera_cache),
            "pair_count": len(records),
            "split_pair_counts": split_counts,
            "r16_rejected_pair_count": int(
                r16_manifest.get("rejected_pair_count", 0)
            ),
            "shared_coordinate_contract": SHARED_COORDINATE_CONTRACT,
            "all_targets_are_real_objects": True,
            "all_shape_ss_coordinate_rows_equal": True,
            "independent_ss_mesh_voxelization": False,
            "normalization_after_r16": "none",
            "records": {
                "path": records_path.name,
                "sha256": hashlib.sha256(records_payload).hexdigest(),
                "bytes": len(records_payload),
                "record_count": len(records),
            },
            "roots": {
                "raw": str(raw_root),
                "r16": str(r16),
                "shape_slat": str(shape),
                "ss_voxel": str(voxel),
                "ss_latent": str(latent),
            },
            "stage_identities": {
                "raw": _stage_identity(raw_root),
                "raw_pair_inventory": raw_pair_ref,
                "raw_target_inventory": raw_target_ref,
                "r16": _stage_identity(r16),
                "r16_pair_inventory": r16_pair_ref,
                "shape_slat": _stage_identity(shape),
                "ss_voxel": _stage_identity(voxel),
                "ss_latent": _stage_identity(latent),
            },
            "sealer_source": {
                "path": str(Path(__file__).resolve()),
                "sha256": _sha256_file(Path(__file__).resolve()),
            },
        }
        _write_new(stage / "manifest.json", canonical_json_line(manifest))
        os.replace(stage, destination)
        return destination
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seal COMOB sparse-structure training inputs without SLat fields."
    )
    parser.add_argument("--r16-root", type=Path, required=True)
    parser.add_argument("--shape-slat-root", type=Path, required=True)
    parser.add_argument("--ss-voxel-root", type=Path, required=True)
    parser.add_argument("--ss-latent-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--scene-split-map",
        type=Path,
        help=(
            "Optional pixal3d-comob-scene-split-v1 JSON. Omit during the "
            "pre-split pilot; the sealed result remains training_ready=false."
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(
        build_comob_ss_training_index(
            r16_root=args.r16_root,
            shape_slat_root=args.shape_slat_root,
            ss_voxel_root=args.ss_voxel_root,
            ss_latent_root=args.ss_latent_root,
            output_root=args.output_root,
            scene_split_map=args.scene_split_map,
        )
    )
    return 0


__all__ = [
    "ALLOWED_SPLITS",
    "COMOB_SCENE_SPLIT_SCHEMA",
    "COMOB_SS_INDEX_SCHEMA",
    "COMOB_SS_RECORD_SCHEMA",
    "RAW_SOURCE_PAYLOAD_IDENTITY_POLICY",
    "ComobSSTrainingIndexError",
    "SHARED_COORDINATE_CONTRACT",
    "build_comob_ss_training_index",
    "canonical_json_line",
    "main",
]
