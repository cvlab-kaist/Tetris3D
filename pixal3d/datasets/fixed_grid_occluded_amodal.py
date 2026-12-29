"""Independent fixed-R16 dataset with online occluded-image DINO inputs.

This loader intentionally never imports or opens the cached dual-DINO corpus.
It joins the original scene RGB/instance/amodal-alpha inputs to the already
sealed geometry and SS latent from the base 3D-FRONT training index.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from data_toolkit.scene_object_training_pairs.bulk_preprocess import (
    PAIR_ARRAY_NAMES,
)
from data_toolkit.scene_object_training_pairs.training_index import (
    TRAINING_INDEX_SCHEMA,
    TRAINING_RECORD_SCHEMA,
)

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    fsync_directory,
    read_stable_regular_file,
)
from ..utils.fixed_grid_occluded_amodal import (
    FIXED_GRID_TOKEN_COUNT,
    augmentation_contract,
    canonical_json_line,
    conditioning_contract,
    reconstruct_r16_projection,
    runtime_visible_depth_support,
    sha256_canonical_json,
    static_mask_augmentation,
)
from ..utils.occluded_amodal_conditioning import (
    build_occluded_dino_inputs,
    derive_pixel_roles,
    patch_valid_fraction,
    sample_query_valid_weight,
    visible_square_crop_affine,
)


FIXED_GRID_RECEIPT_SCHEMA = "fixed-grid-occluded-amodal-filter-receipt-v1"
FIXED_GRID_FILTER_SCHEMA = "fixed-grid-occluded-amodal-filter-identity-v1"
FIXED_GRID_RAW_EVIDENCE_SCHEMA = "fixed-grid-raw-source-evidence-v1"
FIXED_GRID_RESUME_SCHEMA = "fixed-grid-occluded-amodal-resume-v1"
FIXED_GRID_DATASET_NAME = "fixed-grid-occluded-amodal"
BASE_RECORD_KEYS = {
    "condition_sha256",
    "crop_sha256",
    "latent_sha256",
    "latent_size_bytes",
    "object_id",
    "pair_key",
    "scene_id",
    "schema_version",
    "split",
    "view_index",
}
RECEIPT_KEYS = {
    "schema_version",
    "base_manifest_sha256",
    "base_records_sha256",
    "base_record_count",
    "eligible_base_indices",
    "eligible_alpha_sha256_hex",
    "ordered_eligible_base_index_sha256",
    "ordered_eligible_pair_key_sha256",
    "filter_identity_sha256",
    "filtered_length",
    "status_counts",
    "raw_source_evidence",
    "raw_source_closure_sha256",
    "condition_latent_closure_sha256",
    "online_dino_runtime_identity_sha256",
    "conditioning_contract_sha256",
    "augmentation_contract_sha256",
    "receipt_identity_sha256",
}
RAW_EVIDENCE_KEYS = {
    "schema_version",
    "scene_views",
    "eligible_pairs",
    "all_record_evidence_sha256",
}
SCENE_VIEW_ROW_KEYS = {
    "scene_id",
    "view_index",
    "camera_size_bytes",
    "camera_sha256",
    "rgb_size_bytes",
    "rgb_sha256",
    "instance_size_bytes",
    "instance_sha256",
}
PAIR_EVIDENCE_ROW_KEYS = {
    "base_index",
    "alpha_size_bytes",
    "object_manifest_size_bytes",
    "object_manifest_sha256",
    "target_instance_id",
    "visible_pixels",
    "amodal_pixels",
}


class FixedGridOccludedAmodalDatasetError(RuntimeError):
    """Stable failure for receipt, source, pair, or tensor drift."""


class FixedGridDatasetCollectiveError(FixedGridOccludedAmodalDatasetError):
    """Canonical lowest-rank error raised identically on every DDP rank."""

    def __init__(self, code: str, message_digest: str) -> None:
        super().__init__(f"{code}: message_sha256={message_digest}")
        self.code = code
        self.message_digest = message_digest


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise FixedGridOccludedAmodalDatasetError(f"{name} must be integer")
    result = int(value)
    if result < minimum:
        raise FixedGridOccludedAmodalDatasetError(
            f"{name} must be at least {minimum}"
        )
    return result


def _safe_relative(value: object, *, name: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise FixedGridOccludedAmodalDatasetError(
            f"{name} must be a non-empty POSIX relative path"
        )
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or any(ord(character) < 32 for character in value)
    ):
        raise FixedGridOccludedAmodalDatasetError(f"unsafe {name}")
    return path


def _safe_join(root: Path, relative: PurePosixPath) -> Path:
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise FixedGridOccludedAmodalDatasetError(
                f"path contains a symlink component: {relative}"
            )
    path = (root / Path(*relative.parts)).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise FixedGridOccludedAmodalDatasetError(
            f"path escapes root: {relative}"
        ) from exc
    if not path.is_file() or path.is_symlink():
        raise FixedGridOccludedAmodalDatasetError(
            f"artifact is not a regular file: {relative}"
        )
    return path


def _read_json(payload: bytes, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FixedGridOccludedAmodalDatasetError(
            f"cannot decode JSON: {label}"
        ) from exc
    if not isinstance(value, dict):
        raise FixedGridOccludedAmodalDatasetError(
            f"JSON root is not an object: {label}"
        )
    return value


def _file_reference(path: Path) -> tuple[bytes, dict[str, object]]:
    snapshot = read_stable_regular_file(path)
    return snapshot.payload, {
        "size_bytes": snapshot.size_bytes,
        "sha256": snapshot.sha256,
    }


def _decode_rgb(payload: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "WEBP":
                raise ValueError("scene RGB is not WEBP")
            value = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        raise FixedGridOccludedAmodalDatasetError(
            "cannot decode scene RGB"
        ) from exc
    if value.shape != (768, 768, 3):
        raise FixedGridOccludedAmodalDatasetError(
            "scene RGB must be uint8 [768,768,3]"
        )
    return np.ascontiguousarray(value)


def _decode_instance(payload: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "PNG":
                raise ValueError("instance raster is not PNG")
            value = np.asarray(image).copy()
    except (OSError, ValueError) as exc:
        raise FixedGridOccludedAmodalDatasetError(
            "cannot decode instance raster"
        ) from exc
    if value.shape != (768, 768) or value.dtype.kind not in "iu":
        raise FixedGridOccludedAmodalDatasetError(
            "instance raster must be integer [768,768]"
        )
    return np.ascontiguousarray(value)


def _decode_amodal_rgba(
    payload: bytes,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode straight RGB, byte alpha, and the canonical ``alpha>127`` mask."""
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "WEBP" or image.mode != "RGBA":
                raise ValueError("amodal render is not RGBA WEBP")
            value = np.asarray(image, dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        raise FixedGridOccludedAmodalDatasetError(
            "cannot decode target amodal render"
        ) from exc
    if value.shape != (768, 768, 4):
        raise FixedGridOccludedAmodalDatasetError(
            "amodal render must be uint8 [768,768,4]"
        )
    alpha = np.ascontiguousarray(value[..., 3])
    return (
        np.ascontiguousarray(value[..., :3]),
        alpha,
        np.ascontiguousarray(alpha > 127),
    )


def _decode_amodal(payload: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Preserve the original RGB/bool-mask API for R8 receipt generation."""
    rgb, _, mask = _decode_amodal_rgba(payload)
    return rgb, mask


def _decode_npz(payload: bytes, *, expected: Sequence[str]) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if tuple(sorted(archive.files)) != tuple(sorted(expected)):
                raise FixedGridOccludedAmodalDatasetError(
                    "NPZ array schema mismatch"
                )
            return {
                name: np.array(archive[name], copy=True, order="C")
                for name in archive.files
            }
    except (OSError, ValueError) as exc:
        raise FixedGridOccludedAmodalDatasetError(
            "cannot decode NPZ artifact"
        ) from exc


def _base_record(value: object, *, index: int) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != BASE_RECORD_KEYS:
        raise FixedGridOccludedAmodalDatasetError(
            f"base record schema mismatch at index {index}"
        )
    if (
        value["schema_version"] != TRAINING_RECORD_SCHEMA
        or value["split"] != "train"
        or not isinstance(value["pair_key"], str)
        or not value["pair_key"]
        or not isinstance(value["object_id"], str)
        or not value["object_id"]
        or "/" in value["object_id"]
        or _strict_int(value["view_index"], "view_index") >= 8
        or not all(
            _is_sha256(value[name])
            for name in (
                "condition_sha256",
                "crop_sha256",
                "latent_sha256",
            )
        )
        or _strict_int(value["latent_size_bytes"], "latent_size_bytes", minimum=1)
        <= 0
    ):
        raise FixedGridOccludedAmodalDatasetError(
            f"base record value mismatch at index {index}"
        )
    _safe_relative(value["scene_id"], name="scene_id")
    return dict(value)


def _read_base_index(
    root: Path, *, expected_manifest_sha256: str
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    manifest_snapshot = read_stable_regular_file(root / "manifest.json")
    if manifest_snapshot.sha256 != expected_manifest_sha256:
        raise FixedGridOccludedAmodalDatasetError(
            "base manifest differs from caller-pinned SHA"
        )
    manifest = _read_json(manifest_snapshot.payload, label="base manifest")
    if (
        manifest.get("schema_version") != TRAINING_INDEX_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("split") != "train"
        or not _is_sha256(manifest.get("records_sha256"))
        or not isinstance(manifest.get("record_count"), int)
        or manifest["record_count"] <= 0
    ):
        raise FixedGridOccludedAmodalDatasetError(
            "base training index is incomplete or foreign"
        )
    records_name = _safe_relative(
        manifest.get("records_filename", "records.jsonl"),
        name="records_filename",
    )
    records_snapshot = read_stable_regular_file(_safe_join(root, records_name))
    if records_snapshot.sha256 != manifest["records_sha256"]:
        raise FixedGridOccludedAmodalDatasetError("base records SHA mismatch")
    if not records_snapshot.payload.endswith(b"\n"):
        raise FixedGridOccludedAmodalDatasetError(
            "base records are not newline terminated"
        )
    records = []
    seen = set()
    for index, line in enumerate(records_snapshot.payload.splitlines()):
        record = _base_record(_read_json(line, label=f"record:{index}"), index=index)
        if record["pair_key"] in seen:
            raise FixedGridOccludedAmodalDatasetError("duplicate base pair key")
        seen.add(record["pair_key"])
        records.append(record)
    if len(records) != manifest["record_count"]:
        raise FixedGridOccludedAmodalDatasetError(
            "base record count mismatch"
        )
    return manifest, records, records_snapshot.sha256


def _artifact_roots(manifest: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    roots = []
    for key in ("dataset_root", "geometry_root", "latent_root"):
        raw = manifest.get(key)
        if not isinstance(raw, str) or not raw:
            raise FixedGridOccludedAmodalDatasetError(
                f"base manifest lacks {key}"
            )
        path = Path(raw).expanduser()
        if path.is_symlink():
            raise FixedGridOccludedAmodalDatasetError(
                f"artifact root cannot be symlink: {key}"
            )
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise FixedGridOccludedAmodalDatasetError(
                f"artifact root is not a directory: {key}"
            )
        roots.append(resolved)
    return roots[0], roots[1], roots[2]


def _pair_paths(
    record: Mapping[str, Any],
    raw_root: Path,
    geometry_root: Path,
    latent_root: Path,
) -> dict[str, Path]:
    scene = _safe_relative(record["scene_id"], name="scene_id")
    object_id = str(record["object_id"])
    view = int(record["view_index"])
    scene_base = PurePosixPath(*scene.parts)
    return {
        "camera": _safe_join(raw_root, scene_base / "cameras.json"),
        "rgb": _safe_join(
            raw_root, scene_base / "scene" / f"rgb_{view:04d}.webp"
        ),
        "instance": _safe_join(
            raw_root, scene_base / "scene" / f"instance_{view:04d}.png"
        ),
        "alpha": _safe_join(
            raw_root,
            scene_base / "objects" / object_id / f"rgb_{view:04d}.webp",
        ),
        "object_manifest": _safe_join(
            geometry_root,
            scene_base / "objects" / object_id / "object.json",
        ),
        "condition": _safe_join(
            geometry_root,
            scene_base / "objects" / object_id / "data" / f"{view:04d}.npz",
        ),
        "latent": _safe_join(
            latent_root,
            scene_base
            / "objects"
            / object_id
            / "ss_latent"
            / f"{view:04d}.npz",
        ),
    }


def _scene_paths(
    record: Mapping[str, Any], raw_root: Path
) -> dict[str, Path]:
    """Resolve only room/view-shared inputs before per-pair validation."""
    scene = _safe_relative(record["scene_id"], name="scene_id")
    view = int(record["view_index"])
    scene_base = PurePosixPath(*scene.parts)
    return {
        "camera": _safe_join(raw_root, scene_base / "cameras.json"),
        "rgb": _safe_join(
            raw_root, scene_base / "scene" / f"rgb_{view:04d}.webp"
        ),
        "instance": _safe_join(
            raw_root, scene_base / "scene" / f"instance_{view:04d}.png"
        ),
    }


def _camera_contract(payload: bytes) -> tuple[dict[str, Any], tuple[str, ...]]:
    camera = _read_json(payload, label="cameras.json")
    objects = camera.get("objects_rendered")
    views = camera.get("views")
    intrinsics = np.asarray(camera.get("intrinsics_K"), dtype=np.float64)
    if (
        camera.get("resolution") != [768, 768]
        or not isinstance(objects, list)
        or not objects
        or len(objects) != len(set(objects))
        or any(
            not isinstance(value, str) or not value or "/" in value
            for value in objects
        )
        or not isinstance(views, list)
        or len(views) != 8
        or intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
    ):
        raise FixedGridOccludedAmodalDatasetError("camera contract mismatch")
    for index, row in enumerate(views):
        transform = np.asarray(row.get("cam2world"), dtype=np.float64)
        if (
            row.get("index") != index
            or transform.shape != (4, 4)
            or not np.isfinite(transform).all()
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "camera view contract mismatch"
            )
    return camera, tuple(objects)


def _condition_latent_closure(records: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for index, record in enumerate(records):
        digest.update(index.to_bytes(8, "big"))
        digest.update(bytes.fromhex(record["condition_sha256"]))
        digest.update(bytes.fromhex(record["latent_sha256"]))
        digest.update(int(record["latent_size_bytes"]).to_bytes(8, "big"))
    return digest.hexdigest()


def _evaluate_group(
    group: Sequence[tuple[int, Mapping[str, Any]]],
    *,
    raw_root: Path,
    geometry_root: Path,
    latent_root: Path,
) -> tuple[
    dict[str, object] | None,
    list[tuple[int, dict[str, object], str | None]],
]:
    _, first = group[0]
    try:
        paths = _scene_paths(first, raw_root)
        camera_payload, camera_ref = _file_reference(paths["camera"])
        rgb_payload, rgb_ref = _file_reference(paths["rgb"])
        instance_payload, instance_ref = _file_reference(paths["instance"])
        camera, objects = _camera_contract(camera_payload)
        _decode_rgb(rgb_payload)
        segmentation = _decode_instance(instance_payload)
        unique = set(int(value) for value in np.unique(segmentation))
        declared = set(range(len(objects) + 1))
        if not unique.issubset(declared):
            raise FixedGridOccludedAmodalDatasetError(
                "instance raster contains undeclared labels"
            )
    except Exception as exc:
        status = "invalid_scene_view:" + type(exc).__name__
        return None, [
            (
                base_index,
                {
                    "base_index": base_index,
                    "pair_key": record["pair_key"],
                    "status": status,
                    "visible_pixels": 0,
                    "amodal_pixels": 0,
                    "visible_outside_amodal_pixels": 0,
                },
                None,
            )
            for base_index, record in group
        ]
    scene_row = {
        "scene_id": str(first["scene_id"]),
        "view_index": int(first["view_index"]),
        "camera_size_bytes": camera_ref["size_bytes"],
        "camera_sha256": camera_ref["sha256"],
        "rgb_size_bytes": rgb_ref["size_bytes"],
        "rgb_sha256": rgb_ref["sha256"],
        "instance_size_bytes": instance_ref["size_bytes"],
        "instance_sha256": instance_ref["sha256"],
    }
    rows = []
    for base_index, record in group:
        status = "eligible"
        evidence: dict[str, object] = {
            "base_index": base_index,
            "pair_key": record["pair_key"],
            "status": status,
            "visible_pixels": 0,
            "amodal_pixels": 0,
            "visible_outside_amodal_pixels": 0,
        }
        alpha_sha = None
        try:
            pair_paths = _pair_paths(
                record, raw_root, geometry_root, latent_root
            )
            if record["object_id"] not in objects:
                raise FixedGridOccludedAmodalDatasetError(
                    "target object is absent from camera inventory"
                )
            target_label = objects.index(record["object_id"]) + 1
            object_payload, object_ref = _file_reference(
                pair_paths["object_manifest"]
            )
            object_manifest = _read_json(
                object_payload, label="geometry object manifest"
            )
            pair_metadata = object_manifest.get("pairs", {}).get(
                str(record["view_index"])
            )
            if (
                object_manifest.get("object_id") != record["object_id"]
                or object_manifest.get("instance_label") != target_label
                or not isinstance(pair_metadata, Mapping)
                or pair_metadata.get("condition_sha256")
                != record["condition_sha256"]
            ):
                raise FixedGridOccludedAmodalDatasetError(
                    "camera/object/condition join mismatch"
                )
            condition_stat = pair_paths["condition"].stat()
            latent_stat = pair_paths["latent"].stat()
            if (
                condition_stat.st_size != pair_metadata.get("condition_size_bytes")
                or latent_stat.st_size != record["latent_size_bytes"]
            ):
                raise FixedGridOccludedAmodalDatasetError(
                    "condition/latent size mismatch"
                )
            alpha_payload, alpha_ref = _file_reference(pair_paths["alpha"])
            _, amodal = _decode_amodal(alpha_payload)
            visible = segmentation == target_label
            visible_count = int(visible.sum())
            amodal_count = int(amodal.sum())
            outside_count = int((visible & ~amodal).sum())
            evidence.update(
                {
                    "visible_pixels": visible_count,
                    "amodal_pixels": amodal_count,
                    "visible_outside_amodal_pixels": outside_count,
                }
            )
            if amodal_count <= 0:
                status = "empty_amodal_mask"
            elif visible_count < 64:
                status = "insufficient_visible_support"
            elif outside_count:
                status = "instance_amodal_alignment_mismatch"
            elif 10 * visible_count < amodal_count:
                status = "below_minimum_visible_fraction"
            if status == "eligible":
                evidence.update(
                    {
                        "alpha_size_bytes": alpha_ref["size_bytes"],
                        "object_manifest_size_bytes": object_ref["size_bytes"],
                        "object_manifest_sha256": object_ref["sha256"],
                        "target_instance_id": target_label,
                    }
                )
                alpha_sha = str(alpha_ref["sha256"])
        except Exception as exc:
            status = "invalid_pair:" + type(exc).__name__
        evidence["status"] = status
        rows.append((base_index, evidence, alpha_sha))
    return scene_row, rows


def build_filter_receipt(
    index_root: str | Path,
    *,
    expected_manifest_sha256: str,
    online_dino_runtime_identity: Mapping[str, object],
    augmentation: Mapping[str, object],
    workers: int = 32,
    maximum_records: int | None = None,
) -> dict[str, Any]:
    """Scan raw eligibility and build one immutable filter receipt object."""
    worker_count = _strict_int(workers, "workers", minimum=1)
    if not _is_sha256(expected_manifest_sha256):
        raise ValueError("expected_manifest_sha256 must be lowercase SHA-256")
    if not isinstance(online_dino_runtime_identity, Mapping):
        raise TypeError("online_dino_runtime_identity must be a mapping")
    runtime_identity = dict(online_dino_runtime_identity)
    runtime_identity_sha = sha256_canonical_json(runtime_identity)
    expected_augmentation = augmentation_contract(
        enabled=augmentation.get("augmentation_enabled"),
        probability_numerator=augmentation.get("probability_numerator"),
        probability_denominator=augmentation.get("probability_denominator"),
        launch_seed=augmentation.get("launch_seed"),
    )
    if dict(augmentation) != expected_augmentation:
        raise FixedGridOccludedAmodalDatasetError(
            "augmentation contract drifted"
        )
    augmentation_sha = sha256_canonical_json(expected_augmentation)
    conditioning_sha = sha256_canonical_json(conditioning_contract())

    raw_index = Path(index_root).expanduser()
    if raw_index.is_symlink() or not raw_index.is_dir():
        raise FixedGridOccludedAmodalDatasetError(
            "base index root must be a real directory"
        )
    root = raw_index.resolve(strict=True)
    manifest, all_records, records_sha = _read_base_index(
        root, expected_manifest_sha256=expected_manifest_sha256
    )
    if maximum_records is not None:
        limit = _strict_int(maximum_records, "maximum_records", minimum=1)
        all_records = all_records[:limit]
    raw_root, geometry_root, latent_root = _artifact_roots(manifest)
    groups: dict[tuple[str, int], list[tuple[int, Mapping[str, Any]]]] = {}
    for index, record in enumerate(all_records):
        key = (str(record["scene_id"]), int(record["view_index"]))
        groups.setdefault(key, []).append((index, record))

    audit_rows: list[dict[str, object] | None] = [None] * len(all_records)
    alpha_by_index: dict[int, str] = {}
    scene_rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = executor.map(
            lambda group: _evaluate_group(
                group,
                raw_root=raw_root,
                geometry_root=geometry_root,
                latent_root=latent_root,
            ),
            groups.values(),
        )
        for scene_row, pair_rows in results:
            if scene_row is not None:
                scene_rows.append(scene_row)
            for index, row, alpha_sha in pair_rows:
                audit_rows[index] = row
                if alpha_sha is not None:
                    alpha_by_index[index] = alpha_sha
    if any(row is None for row in audit_rows):
        raise RuntimeError("eligibility scan did not visit every base record")

    audit_digest = hashlib.sha256()
    status_counts: Counter[str] = Counter()
    eligible_indices = []
    pair_digest = hashlib.sha256()
    index_digest = hashlib.sha256()
    alpha_hex = []
    pair_evidence = []
    for index, row_or_none in enumerate(audit_rows):
        assert row_or_none is not None
        row = row_or_none
        audit_digest.update(canonical_json_line(row))
        status_counts[str(row["status"])] += 1
        alpha_sha = alpha_by_index.get(index)
        if alpha_sha is None:
            continue
        eligible_indices.append(index)
        record = all_records[index]
        index_digest.update(index.to_bytes(8, "big"))
        pair_digest.update(record["pair_key"].encode("utf-8") + b"\n")
        alpha_hex.append(alpha_sha)
        pair_evidence.append(
            {
                key: row[key]
                for key in PAIR_EVIDENCE_ROW_KEYS
            }
        )
    if not eligible_indices:
        raise FixedGridOccludedAmodalDatasetError(
            "visibility filter removed every base record"
        )
    scene_rows.sort(key=lambda row: (row["scene_id"].encode("utf-8"), row["view_index"]))
    raw_evidence = {
        "schema_version": FIXED_GRID_RAW_EVIDENCE_SCHEMA,
        "scene_views": scene_rows,
        "eligible_pairs": pair_evidence,
        "all_record_evidence_sha256": audit_digest.hexdigest(),
    }
    raw_closure = sha256_canonical_json(raw_evidence)
    condition_latent_closure = _condition_latent_closure(all_records)
    filter_identity = {
        "schema_version": FIXED_GRID_FILTER_SCHEMA,
        "base_record_count": len(all_records),
        "filtered_length": len(eligible_indices),
        "status_counts": dict(sorted(status_counts.items())),
        "ordered_eligible_base_index_sha256": index_digest.hexdigest(),
        "ordered_eligible_pair_key_sha256": pair_digest.hexdigest(),
        "all_record_evidence_sha256": audit_digest.hexdigest(),
        "raw_source_closure_sha256": raw_closure,
        "condition_latent_closure_sha256": condition_latent_closure,
    }
    receipt_without_identity = {
        "schema_version": FIXED_GRID_RECEIPT_SCHEMA,
        "base_manifest_sha256": expected_manifest_sha256,
        "base_records_sha256": records_sha,
        "base_record_count": len(all_records),
        "eligible_base_indices": eligible_indices,
        "eligible_alpha_sha256_hex": "".join(alpha_hex),
        "ordered_eligible_base_index_sha256": index_digest.hexdigest(),
        "ordered_eligible_pair_key_sha256": pair_digest.hexdigest(),
        "filter_identity_sha256": sha256_canonical_json(filter_identity),
        "filtered_length": len(eligible_indices),
        "status_counts": dict(sorted(status_counts.items())),
        "raw_source_evidence": raw_evidence,
        "raw_source_closure_sha256": raw_closure,
        "condition_latent_closure_sha256": condition_latent_closure,
        "online_dino_runtime_identity_sha256": runtime_identity_sha,
        "conditioning_contract_sha256": conditioning_sha,
        "augmentation_contract_sha256": augmentation_sha,
    }
    receipt = dict(receipt_without_identity)
    receipt["receipt_identity_sha256"] = sha256_canonical_json(
        receipt_without_identity
    )
    return receipt


def publish_filter_receipt(
    destination: str | Path,
    receipt: Mapping[str, object],
) -> dict[str, object]:
    """Durably publish or idempotently reopen one exact receipt."""
    output = Path(destination).expanduser().resolve(strict=False)
    parent_existed = output.parent.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        fsync_directory(output.parent)
        if output.parent.parent != output.parent:
            fsync_directory(output.parent.parent)
    payload = canonical_json_line(receipt)
    expected_file_sha = _sha256_bytes(payload)
    expected_identity = receipt.get("receipt_identity_sha256")
    try:
        atomic_write_bytes_noreplace(output, payload)
    except FileExistsError:
        existing = read_stable_regular_file(output)
        parsed = _read_json(existing.payload, label="existing filter receipt")
        if (
            existing.sha256 != expected_file_sha
            or parsed.get("receipt_identity_sha256") != expected_identity
            or existing.payload != payload
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "refusing to replace a different filter receipt"
            )
    snapshot = read_stable_regular_file(output)
    if snapshot.sha256 != expected_file_sha or snapshot.payload != payload:
        raise FixedGridOccludedAmodalDatasetError(
            "published filter receipt bytes drifted"
        )
    return {
        "path": str(output),
        "size_bytes": snapshot.size_bytes,
        "receipt_file_sha256": snapshot.sha256,
        "receipt_identity_sha256": expected_identity,
    }


def _validate_receipt(
    payload: bytes,
    *,
    expected_file_sha256: str,
    expected_identity_sha256: str,
    expected_filter_identity_sha256: str,
    expected_filtered_length: int,
    expected_manifest_sha256: str,
    expected_augmentation_sha256: str,
    expected_conditioning_sha256: str,
    expected_dino_sha256: str,
) -> dict[str, Any]:
    if _sha256_bytes(payload) != expected_file_sha256:
        raise FixedGridOccludedAmodalDatasetError("receipt file SHA mismatch")
    receipt = _read_json(payload, label="fixed-grid receipt")
    if set(receipt) != RECEIPT_KEYS:
        raise FixedGridOccludedAmodalDatasetError("receipt exact-key schema mismatch")
    sha_fields = (
        "base_manifest_sha256",
        "base_records_sha256",
        "ordered_eligible_base_index_sha256",
        "ordered_eligible_pair_key_sha256",
        "filter_identity_sha256",
        "raw_source_closure_sha256",
        "condition_latent_closure_sha256",
        "online_dino_runtime_identity_sha256",
        "conditioning_contract_sha256",
        "augmentation_contract_sha256",
        "receipt_identity_sha256",
    )
    if any(not _is_sha256(receipt.get(key)) for key in sha_fields):
        raise FixedGridOccludedAmodalDatasetError(
            "receipt SHA field schema mismatch"
        )
    base_count = _strict_int(
        receipt["base_record_count"], "base_record_count", minimum=1
    )
    length = _strict_int(
        receipt["filtered_length"], "filtered_length", minimum=1
    )
    if length > base_count:
        raise FixedGridOccludedAmodalDatasetError(
            "filtered length exceeds base record count"
        )
    unsigned = dict(receipt)
    identity = unsigned.pop("receipt_identity_sha256")
    if (
        receipt["schema_version"] != FIXED_GRID_RECEIPT_SCHEMA
        or identity != expected_identity_sha256
        or sha256_canonical_json(unsigned) != identity
        or receipt["filter_identity_sha256"]
        != expected_filter_identity_sha256
        or receipt["filtered_length"] != expected_filtered_length
        or receipt["base_manifest_sha256"] != expected_manifest_sha256
        or receipt["augmentation_contract_sha256"]
        != expected_augmentation_sha256
        or receipt["conditioning_contract_sha256"]
        != expected_conditioning_sha256
        or receipt["online_dino_runtime_identity_sha256"]
        != expected_dino_sha256
    ):
        raise FixedGridOccludedAmodalDatasetError(
            "receipt pinned identity mismatch"
        )
    indices = receipt["eligible_base_indices"]
    alpha_hex = receipt["eligible_alpha_sha256_hex"]
    if (
        not isinstance(indices, list)
        or len(indices) != length
        or indices != sorted(set(indices))
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in indices
        )
        or any(value >= base_count for value in indices)
        or not isinstance(alpha_hex, str)
        or len(alpha_hex) != 64 * length
        or any(character not in "0123456789abcdef" for character in alpha_hex)
    ):
        raise FixedGridOccludedAmodalDatasetError(
            "receipt eligible-index/alpha schema mismatch"
        )
    status_counts = receipt["status_counts"]
    if (
        not isinstance(status_counts, dict)
        or not status_counts
        or any(not isinstance(key, str) or not key for key in status_counts)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in status_counts.values()
        )
        or sum(status_counts.values()) != base_count
        or status_counts.get("eligible") != length
    ):
        raise FixedGridOccludedAmodalDatasetError(
            "receipt status-count schema mismatch"
        )
    index_digest = hashlib.sha256()
    for value in indices:
        index_digest.update(value.to_bytes(8, "big"))
    if (
        index_digest.hexdigest()
        != receipt["ordered_eligible_base_index_sha256"]
    ):
        raise FixedGridOccludedAmodalDatasetError(
            "eligible base-index digest mismatch"
        )

    raw = receipt["raw_source_evidence"]
    if not isinstance(raw, dict) or set(raw) != RAW_EVIDENCE_KEYS:
        raise FixedGridOccludedAmodalDatasetError(
            "raw-source evidence exact-key schema mismatch"
        )
    if (
        raw["schema_version"] != FIXED_GRID_RAW_EVIDENCE_SCHEMA
        or not isinstance(raw["scene_views"], list)
        or not isinstance(raw["eligible_pairs"], list)
        or len(raw["eligible_pairs"]) != length
        or not _is_sha256(raw["all_record_evidence_sha256"])
        or sha256_canonical_json(raw) != receipt["raw_source_closure_sha256"]
    ):
        raise FixedGridOccludedAmodalDatasetError(
            "raw-source evidence identity mismatch"
        )
    scene_order = []
    for row in raw["scene_views"]:
        if (
            not isinstance(row, dict)
            or set(row) != SCENE_VIEW_ROW_KEYS
            or not isinstance(row["scene_id"], str)
            or not row["scene_id"]
            or _strict_int(row["view_index"], "view_index") >= 8
            or any(
                _strict_int(row[key], key, minimum=1) < 1
                for key in (
                    "camera_size_bytes",
                    "rgb_size_bytes",
                    "instance_size_bytes",
                )
            )
            or any(
                not _is_sha256(row[key])
                for key in (
                    "camera_sha256",
                    "rgb_sha256",
                    "instance_sha256",
                )
            )
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "scene-view evidence schema mismatch"
            )
        scene_order.append((row["scene_id"].encode("utf-8"), row["view_index"]))
    if scene_order != sorted(set(scene_order)):
        raise FixedGridOccludedAmodalDatasetError(
            "scene-view evidence order/uniqueness mismatch"
        )
    for index, row in enumerate(raw["eligible_pairs"]):
        if (
            not isinstance(row, dict)
            or set(row) != PAIR_EVIDENCE_ROW_KEYS
            or row["base_index"] != indices[index]
            or _strict_int(row["alpha_size_bytes"], "alpha_size_bytes", minimum=1)
            < 1
            or _strict_int(
                row["object_manifest_size_bytes"],
                "object_manifest_size_bytes",
                minimum=1,
            )
            < 1
            or not _is_sha256(row["object_manifest_sha256"])
            or _strict_int(
                row["target_instance_id"], "target_instance_id", minimum=1
            )
            < 1
            or _strict_int(row["visible_pixels"], "visible_pixels", minimum=64)
            < 64
            or _strict_int(row["amodal_pixels"], "amodal_pixels", minimum=1)
            < 1
            or 10 * row["visible_pixels"] < row["amodal_pixels"]
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "eligible-pair evidence schema/order mismatch"
            )
    filter_identity = {
        "schema_version": FIXED_GRID_FILTER_SCHEMA,
        "base_record_count": base_count,
        "filtered_length": length,
        "status_counts": status_counts,
        "ordered_eligible_base_index_sha256": receipt[
            "ordered_eligible_base_index_sha256"
        ],
        "ordered_eligible_pair_key_sha256": receipt[
            "ordered_eligible_pair_key_sha256"
        ],
        "all_record_evidence_sha256": raw[
            "all_record_evidence_sha256"
        ],
        "raw_source_closure_sha256": receipt[
            "raw_source_closure_sha256"
        ],
        "condition_latent_closure_sha256": receipt[
            "condition_latent_closure_sha256"
        ],
    }
    if sha256_canonical_json(filter_identity) != receipt[
        "filter_identity_sha256"
    ]:
        raise FixedGridOccludedAmodalDatasetError(
            "filter identity canonical preimage mismatch"
        )
    return receipt


class FixedGridOccludedAmodalDataset(Dataset):
    """Load fixed O1 geometry/latent and build occluded DINO inputs online."""

    dataset_name = FIXED_GRID_DATASET_NAME
    requires_exact_unprefetched_resume = True
    allows_strict_native_resume_after_topology_migration = True

    def __init__(
        self,
        root: str | Path,
        *,
        receipt_path: str | Path,
        expected_manifest_sha256: str,
        expected_receipt_sha256: str,
        expected_receipt_identity_sha256: str,
        expected_filter_identity_sha256: str,
        expected_filtered_length: int,
        online_dino_runtime_identity: Mapping[str, object],
        augmentation_enabled: bool,
        augmentation_probability_numerator: int,
        augmentation_probability_denominator: int,
        augmentation_launch_seed: int,
        verify_pair_sha256: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root).expanduser().resolve(strict=True)
        self.receipt_path = Path(receipt_path).expanduser().resolve(strict=True)
        if not all(
            _is_sha256(value)
            for value in (
                expected_manifest_sha256,
                expected_receipt_sha256,
                expected_receipt_identity_sha256,
                expected_filter_identity_sha256,
            )
        ):
            raise ValueError("all expected identities must be lowercase SHA-256")
        self.augmentation = augmentation_contract(
            enabled=augmentation_enabled,
            probability_numerator=augmentation_probability_numerator,
            probability_denominator=augmentation_probability_denominator,
            launch_seed=augmentation_launch_seed,
        )
        self.augmentation_sha256 = sha256_canonical_json(self.augmentation)
        self.conditioning_identity = conditioning_contract()
        self.conditioning_sha256 = sha256_canonical_json(
            self.conditioning_identity
        )
        self.online_dino_runtime_identity = dict(online_dino_runtime_identity)
        self.online_dino_sha256 = sha256_canonical_json(
            self.online_dino_runtime_identity
        )
        expected_length = _strict_int(
            expected_filtered_length, "expected_filtered_length", minimum=1
        )
        self._expected = {
            "manifest": expected_manifest_sha256,
            "receipt_file": expected_receipt_sha256,
            "receipt_identity": expected_receipt_identity_sha256,
            "filter_identity": expected_filter_identity_sha256,
            "length": expected_length,
        }
        if verify_pair_sha256 is not True:
            raise ValueError(
                "fixed-grid training requires condition/latent SHA verification"
            )
        self.verify_pair_sha256 = True

        self._initialize_collectively()
        self.header = {
            "dino_identity": dict(self.online_dino_runtime_identity),
            "fixed_grid_receipt_identity_sha256": self._expected[
                "receipt_identity"
            ],
        }
        self._reader_process_id: int | None = None
        self._record_handle = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_reader_process_id"] = None
        state["_record_handle"] = None
        return state

    @staticmethod
    def _error_envelope(rank: int, exc: BaseException) -> dict[str, object]:
        message = str(exc).encode("utf-8", errors="replace")
        return {
            "rank": rank,
            "code": type(exc).__name__,
            "message_digest": hashlib.sha256(message).hexdigest(),
        }

    def _load_local_state(self) -> dict[str, Any]:
        receipt_snapshot = read_stable_regular_file(self.receipt_path)
        receipt = _validate_receipt(
            receipt_snapshot.payload,
            expected_file_sha256=self._expected["receipt_file"],
            expected_identity_sha256=self._expected["receipt_identity"],
            expected_filter_identity_sha256=self._expected["filter_identity"],
            expected_filtered_length=self._expected["length"],
            expected_manifest_sha256=self._expected["manifest"],
            expected_augmentation_sha256=self.augmentation_sha256,
            expected_conditioning_sha256=self.conditioning_sha256,
            expected_dino_sha256=self.online_dino_sha256,
        )
        manifest, records, records_sha = _read_base_index(
            self.root,
            expected_manifest_sha256=self._expected["manifest"],
        )
        if (
            receipt["base_records_sha256"] != records_sha
            or receipt["base_record_count"] > len(records)
            or receipt["condition_latent_closure_sha256"]
            != _condition_latent_closure(records[: receipt["base_record_count"]])
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "receipt/base record closure mismatch"
            )
        raw_root, geometry_root, latent_root = _artifact_roots(manifest)
        indices = tuple(receipt["eligible_base_indices"])
        filtered_records = tuple(records[index] for index in indices)
        pair_digest = hashlib.sha256()
        index_digest = hashlib.sha256()
        for index, record in zip(indices, filtered_records):
            index_digest.update(index.to_bytes(8, "big"))
            pair_digest.update(record["pair_key"].encode("utf-8") + b"\n")
        if (
            index_digest.hexdigest()
            != receipt["ordered_eligible_base_index_sha256"]
            or pair_digest.hexdigest()
            != receipt["ordered_eligible_pair_key_sha256"]
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "receipt eligible order mismatch"
            )
        scene_evidence = {}
        for row in receipt["raw_source_evidence"]["scene_views"]:
            key = (str(row["scene_id"]), int(row["view_index"]))
            if key in scene_evidence:
                raise FixedGridOccludedAmodalDatasetError(
                    "duplicate scene-view evidence"
                )
            scene_evidence[key] = dict(row)
        pair_evidence = tuple(
            dict(row)
            for row in receipt["raw_source_evidence"]["eligible_pairs"]
        )
        alpha_blob = bytes.fromhex(receipt["eligible_alpha_sha256_hex"])
        return {
            "receipt": receipt,
            "manifest": manifest,
            "records": filtered_records,
            "base_indices": indices,
            "scene_evidence": scene_evidence,
            "pair_evidence": pair_evidence,
            "alpha_blob": alpha_blob,
            "raw_root": raw_root,
            "geometry_root": geometry_root,
            "latent_root": latent_root,
        }

    def _initialize_collectively(self) -> None:
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        phase_one: list[dict[str, object] | None] = [None]
        if rank == 0:
            try:
                snapshot = read_stable_regular_file(self.receipt_path)
                if snapshot.sha256 != self._expected["receipt_file"]:
                    raise FixedGridOccludedAmodalDatasetError(
                        "rank-zero receipt SHA mismatch"
                    )
                phase_one[0] = {
                    "ok": True,
                    "receipt_file_sha256": snapshot.sha256,
                    "size_bytes": snapshot.size_bytes,
                }
            except Exception as exc:
                phase_one[0] = {
                    "ok": False,
                    **self._error_envelope(rank, exc),
                }
        if distributed:
            dist.broadcast_object_list(phase_one, src=0)
        if not isinstance(phase_one[0], Mapping) or phase_one[0].get("ok") is not True:
            value = phase_one[0] if isinstance(phase_one[0], Mapping) else {}
            raise FixedGridDatasetCollectiveError(
                str(value.get("code", "ReceiptPublicationError")),
                str(value.get("message_digest", hashlib.sha256(b"invalid-envelope").hexdigest())),
            )

        local_state = None
        local_error = None
        try:
            local_state = self._load_local_state()
        except Exception as exc:
            local_error = self._error_envelope(rank, exc)
        if distributed:
            errors: list[dict[str, object] | None] = [
                None for _ in range(dist.get_world_size())
            ]
            dist.all_gather_object(errors, local_error)
        else:
            errors = [local_error]
        failures = sorted(
            (value for value in errors if value is not None),
            key=lambda value: int(value["rank"]),
        )
        if failures:
            failure = failures[0]
            raise FixedGridDatasetCollectiveError(
                str(failure["code"]), str(failure["message_digest"])
            )
        assert local_state is not None
        for key, value in local_state.items():
            setattr(self, key, value)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def resume_identity(self) -> dict[str, Any]:
        mode = (
            "static_per_pair"
            if self.augmentation["augmentation_enabled"]
            else "off"
        )
        return {
            "version": FIXED_GRID_RESUME_SCHEMA,
            "base_manifest_sha256": self._expected["manifest"],
            "base_records_sha256": self.receipt["base_records_sha256"],
            "receipt_file_sha256": self._expected["receipt_file"],
            "receipt_identity_sha256": self._expected["receipt_identity"],
            "filter_identity_sha256": self._expected["filter_identity"],
            "ordered_eligible_base_index_sha256": self.receipt[
                "ordered_eligible_base_index_sha256"
            ],
            "ordered_eligible_pair_key_sha256": self.receipt[
                "ordered_eligible_pair_key_sha256"
            ],
            "filtered_length": len(self),
            "raw_source_closure_sha256": self.receipt[
                "raw_source_closure_sha256"
            ],
            "condition_latent_closure_sha256": self.receipt[
                "condition_latent_closure_sha256"
            ],
            "online_dino_runtime_identity_sha256": self.online_dino_sha256,
            "conditioning_contract_sha256": self.conditioning_sha256,
            "augmentation_contract_sha256": self.augmentation_sha256,
            "augmentation_mode": mode,
            "augmentation_launch_seed": self.augmentation["launch_seed"],
            "augmentation_probability_numerator": self.augmentation[
                "probability_numerator"
            ],
            "augmentation_probability_denominator": self.augmentation[
                "probability_denominator"
            ],
            "dataset_length": len(self),
            "prefetch_data": False,
            "exact_resume_policy": "unprefetched-static-pair-v1",
        }

    def _record(self, index: int) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.records[index], self.pair_evidence[index]

    @staticmethod
    def _verified_payload(path: Path, *, size: int, digest: str, label: str) -> bytes:
        snapshot = read_stable_regular_file(path)
        if snapshot.size_bytes != size or snapshot.sha256 != digest:
            raise FixedGridOccludedAmodalDatasetError(
                f"raw source drift: {label}"
            )
        return snapshot.payload

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, pair_evidence = self._record(index)
        pair_key = str(record["pair_key"])
        try:
            return self._load_pair(index, record, pair_evidence)
        except Exception as exc:
            if isinstance(exc, FixedGridOccludedAmodalDatasetError) and str(
                exc
            ).startswith("index="):
                raise
            raise FixedGridOccludedAmodalDatasetError(
                f"index={index} pair_key={pair_key}: {exc}"
            ) from exc

    def _build_variant_images(
        self,
        *,
        index: int,
        record: Mapping[str, Any],
        scene_rgb8: np.ndarray,
        target_rgb8: np.ndarray,
        target_alpha8: np.ndarray,
        amodal_mask: np.ndarray,
        segmentation: np.ndarray,
        target_instance_id: int,
        physical_roles,
    ):
        del index, target_rgb8, target_alpha8
        augmentation = static_mask_augmentation(
            physical_roles,
            amodal_mask,
            pair_key=str(record["pair_key"]),
            contract=self.augmentation,
        )
        _, full_to_crop = visible_square_crop_affine(
            augmentation.roles.target_visible
        )
        images = build_occluded_dino_inputs(
            scene_rgb8,
            segmentation,
            augmentation.roles,
            target_instance_id=target_instance_id,
            full_to_crop=full_to_crop,
            masked=True,
            effective_role_audit=True,
        )
        return augmentation, images, "partial", scene_rgb8

    def _load_pair(
        self,
        index: int,
        record: Mapping[str, Any],
        pair_evidence: Mapping[str, Any],
        *,
        include_debug: bool = False,
    ) -> dict[str, Any]:
        paths = _pair_paths(
            record, self.raw_root, self.geometry_root, self.latent_root
        )
        scene_key = (str(record["scene_id"]), int(record["view_index"]))
        scene = self.scene_evidence.get(scene_key)
        if scene is None:
            raise FixedGridOccludedAmodalDatasetError(
                "receipt lacks scene-view evidence"
            )
        camera_payload = self._verified_payload(
            paths["camera"],
            size=scene["camera_size_bytes"],
            digest=scene["camera_sha256"],
            label="camera",
        )
        rgb_payload = self._verified_payload(
            paths["rgb"],
            size=scene["rgb_size_bytes"],
            digest=scene["rgb_sha256"],
            label="scene RGB",
        )
        instance_payload = self._verified_payload(
            paths["instance"],
            size=scene["instance_size_bytes"],
            digest=scene["instance_sha256"],
            label="instance raster",
        )
        alpha_digest = self.alpha_blob[index * 32 : (index + 1) * 32].hex()
        alpha_payload = self._verified_payload(
            paths["alpha"],
            size=pair_evidence["alpha_size_bytes"],
            digest=alpha_digest,
            label="target amodal alpha",
        )
        object_payload = self._verified_payload(
            paths["object_manifest"],
            size=pair_evidence["object_manifest_size_bytes"],
            digest=pair_evidence["object_manifest_sha256"],
            label="geometry object manifest",
        )
        camera, objects = _camera_contract(camera_payload)
        target = int(pair_evidence["target_instance_id"])
        if (
            target != objects.index(record["object_id"]) + 1
            or _read_json(object_payload, label="object manifest").get(
                "instance_label"
            )
            != target
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "runtime target label join mismatch"
            )
        rgb = _decode_rgb(rgb_payload)
        segmentation = _decode_instance(instance_payload)
        target_rgb8, target_alpha8, amodal = _decode_amodal_rgba(alpha_payload)
        roles = derive_pixel_roles(
            segmentation,
            target_instance_id=target,
            instance_inventory=range(1, len(objects) + 1),
            minimum_visible_support=64,
        )
        if (
            int(roles.target_visible.sum()) != pair_evidence["visible_pixels"]
            or int(amodal.sum()) != pair_evidence["amodal_pixels"]
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "runtime visibility evidence differs from receipt"
            )
        (
            augmentation,
            images,
            input_variant,
            appearance_source_rgb8,
        ) = self._build_variant_images(
            index=index,
            record=record,
            scene_rgb8=rgb,
            target_rgb8=target_rgb8,
            target_alpha8=target_alpha8,
            amodal_mask=amodal,
            segmentation=segmentation,
            target_instance_id=target,
            physical_roles=roles,
        )

        condition_snapshot = read_stable_regular_file(paths["condition"])
        if (
            self.verify_pair_sha256
            and condition_snapshot.sha256 != record["condition_sha256"]
        ):
            raise FixedGridOccludedAmodalDatasetError("condition SHA drift")
        arrays = _decode_npz(condition_snapshot.payload, expected=PAIR_ARRAY_NAMES)
        queries = arrays["feature_queries_ndc"]
        in_camera_u8 = arrays["in_camera_mask"]
        sampled_depth = arrays["sampled_surface_depth"]
        depth_delta = arrays["depth_delta_cells"]
        depth_support_u8 = arrays["depth_surface_valid_mask"]
        local_to_world = arrays["local_to_world"]
        if (
            queries.dtype != np.float32
            or queries.shape != (FIXED_GRID_TOKEN_COUNT, 2)
            or in_camera_u8.dtype != np.uint8
            or in_camera_u8.shape != (FIXED_GRID_TOKEN_COUNT,)
            or not np.isin(in_camera_u8, [0, 1]).all()
            or sampled_depth.dtype != np.float32
            or sampled_depth.shape != (FIXED_GRID_TOKEN_COUNT,)
            or depth_delta.dtype != np.float32
            or depth_delta.shape != (FIXED_GRID_TOKEN_COUNT,)
            or depth_support_u8.dtype != np.uint8
            or depth_support_u8.shape != (FIXED_GRID_TOKEN_COUNT,)
            or local_to_world.dtype != np.float64
            or local_to_world.shape != (4, 4)
            or not np.isfinite(queries).all()
            or not np.isfinite(depth_delta).all()
            or not np.isfinite(local_to_world).all()
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "fixed cached geometry/depth contract mismatch"
            )
        in_camera = in_camera_u8.astype(np.bool_)
        cached_support = depth_support_u8.astype(np.bool_)
        if not np.array_equal(cached_support, sampled_depth > 0):
            raise FixedGridOccludedAmodalDatasetError(
                "cached depth support/sample mismatch"
            )
        intrinsics = np.asarray(camera["intrinsics_K"], dtype=np.float64)
        cam2world = np.asarray(
            camera["views"][int(record["view_index"])]["cam2world"],
            dtype=np.float64,
        )
        reconstructed = reconstruct_r16_projection(
            local_to_world, intrinsics, cam2world
        )
        if not np.array_equal(reconstructed.feature_queries_ndc, queries):
            maximum = float(
                np.abs(reconstructed.feature_queries_ndc - queries).max()
            )
            raise FixedGridOccludedAmodalDatasetError(
                f"feature-query reconstruction mismatch: max={maximum}"
            )
        if not np.array_equal(reconstructed.in_camera_mask, in_camera):
            raise FixedGridOccludedAmodalDatasetError(
                "in-camera reconstruction mismatch"
            )
        runtime_support, removed_depth_winner = runtime_visible_depth_support(
            augmentation.mask_a,
            reconstructed.depth_queries_ndc,
            cached_support,
        )

        crop_patch_valid_ratio = patch_valid_fraction(
            images.crop.ignore_resample_support
        )
        scene_patch_valid_ratio = patch_valid_fraction(
            images.scene.ignore_resample_support
        )
        image_valid_weight = sample_query_valid_weight(
            scene_patch_valid_ratio, queries, in_camera
        )
        occupied_u8 = arrays["preoccupied_mask"]
        normal = arrays["preoccupied_normal_local"]
        if (
            occupied_u8.dtype != np.uint8
            or occupied_u8.shape != (FIXED_GRID_TOKEN_COUNT,)
            or not np.isin(occupied_u8, [0, 1]).all()
            or normal.dtype != np.float32
            or normal.shape != (FIXED_GRID_TOKEN_COUNT, 3)
            or not np.isfinite(normal).all()
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "preoccupied tensor contract mismatch"
            )
        occupied = occupied_u8.astype(np.bool_)
        if np.any(normal[~occupied] != 0) or np.any(
            np.linalg.norm(normal, axis=1) > 1.0001
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "preoccupied normal contract mismatch"
            )

        latent_snapshot = read_stable_regular_file(paths["latent"])
        if (
            latent_snapshot.size_bytes != record["latent_size_bytes"]
            or (
                self.verify_pair_sha256
                and latent_snapshot.sha256 != record["latent_sha256"]
            )
        ):
            raise FixedGridOccludedAmodalDatasetError("latent content drift")
        latent = _decode_npz(latent_snapshot.payload, expected=("z",))["z"]
        if (
            latent.dtype != np.float32
            or latent.shape != (8, 16, 16, 16)
            or not np.isfinite(latent).all()
        ):
            raise FixedGridOccludedAmodalDatasetError(
                "SS latent tensor contract mismatch"
            )
        fractions = np.asarray(
            [
                images.crop.ignore_resample_support.mean(),
                images.scene.ignore_resample_support.mean(),
                crop_patch_valid_ratio.mean(),
                scene_patch_valid_ratio.mean(),
                image_valid_weight[in_camera].mean() if in_camera.any() else 0.0,
            ],
            dtype=np.float32,
        )
        sample = {
            "x_0": torch.from_numpy(latent.copy()),
            "cond": torch.from_numpy(images.crop.rgb8.copy()),
            "scene_cond": torch.from_numpy(images.scene.rgb8.copy()),
            "scene_feature_queries_ndc": torch.from_numpy(queries.copy()),
            "scene_in_camera_mask": torch.from_numpy(in_camera.copy()),
            "cached_sampled_depth": torch.from_numpy(sampled_depth.copy()),
            "cached_depth_delta_cells": torch.from_numpy(depth_delta.copy()),
            "cached_depth_support_mask": torch.from_numpy(cached_support.copy()),
            "runtime_visible_depth_support_mask": torch.from_numpy(
                runtime_support.copy()
            ),
            "crop_patch_valid_ratio": torch.from_numpy(
                crop_patch_valid_ratio.copy()
            ),
            "scene_patch_valid_ratio": torch.from_numpy(
                scene_patch_valid_ratio.copy()
            ),
            "preoccupied_mask": torch.from_numpy(
                occupied.reshape(16, 16, 16).copy()
            ),
            "preoccupied_surface_normal": torch.from_numpy(
                normal.reshape(16, 16, 16, 3).copy()
            ),
            "scene_local_to_world": torch.from_numpy(local_to_world.copy()),
            "occlusion_mixing_stats": torch.from_numpy(fractions),
            "occluded_amodal_input": torch.tensor(True),
            "fixed_grid_occluded_amodal_input": torch.tensor(True),
            "pair_key": self._model_pair_key(
                index=index, record=record, variant=input_variant
            ),
            "_dataset_name": self.dataset_name,
            "_sha256": str(record["pair_key"]),
        }
        if include_debug:
            fixed_arrays = {
                "x_0": latent,
                "local_to_world": local_to_world,
                "feature_queries_ndc": queries,
                "in_camera_mask": in_camera,
                "cached_sampled_depth": sampled_depth,
                "cached_depth_delta_cells": depth_delta,
                "cached_depth_support_mask": cached_support,
                "preoccupied_mask": occupied,
                "preoccupied_surface_normal": normal,
            }
            fixed_sha = {
                name: hashlib.sha256(
                    np.ascontiguousarray(value).tobytes(order="C")
                ).hexdigest()
                for name, value in fixed_arrays.items()
            }
            query_weight = image_valid_weight.astype(np.float32, copy=False)
            sample["_fixed_grid_debug"] = {
                "base_index": int(self.base_indices[index]),
                "pair_key": str(record["pair_key"]),
                "source_rgb8": rgb,
                "appearance_source_rgb8": appearance_source_rgb8,
                "target_amodal_rgb8": target_rgb8,
                "target_alpha8": target_alpha8,
                "input_variant": input_variant,
                "physical_segmentation": segmentation,
                "amodal_mask": amodal,
                "base_target_visible": roles.target_visible,
                "base_background": roles.background,
                "base_ignore": roles.ignore,
                "augmentation_mask": augmentation.mask_a,
                "augmentation_applied": augmentation.applied,
                "augmentation_candidate_index": augmentation.candidate_index,
                "augmentation_mask_sha256": augmentation.mask_sha256,
                "effective_target_visible": augmentation.roles.target_visible,
                "effective_background": augmentation.roles.background,
                "effective_ignore": augmentation.roles.ignore,
                "crop_rgb8": images.crop.rgb8,
                "scene_rgb8": images.scene.rgb8,
                "crop_ignore_support": images.crop.ignore_resample_support,
                "scene_ignore_support": images.scene.ignore_resample_support,
                "crop_target_visible": images.crop.target_visible,
                "scene_target_visible": images.scene.target_visible,
                "crop_patch_valid_ratio": crop_patch_valid_ratio,
                "crop_affine": images.crop_affine,
                "scene_affine": images.scene_affine,
                "node_pixels": reconstructed.node_pixels,
                "feature_queries_ndc": queries,
                "depth_queries_ndc": reconstructed.depth_queries_ndc,
                "in_camera_mask": in_camera,
                "cached_depth_support_mask": cached_support,
                "runtime_depth_support_mask": runtime_support,
                "removed_depth_winner_mask": removed_depth_winner,
                "scene_patch_valid_ratio": scene_patch_valid_ratio,
                "image_valid_weight": query_weight,
                "preoccupied_mask": occupied.reshape(16, 16, 16),
                "preoccupied_surface_normal": normal.reshape(
                    16, 16, 16, 3
                ),
                "x_0": latent,
                "local_to_world": local_to_world,
                "fixed_evidence_sha256": fixed_sha,
                "runtime_depth_gate_sha256": hashlib.sha256(
                    runtime_support.tobytes(order="C")
                ).hexdigest(),
                "query_valid_class_counts": {
                    "full_null": int((query_weight == 0).sum()),
                    "mixed": int(
                        ((query_weight > 0) & (query_weight < 1)).sum()
                    ),
                    "full_valid": int((query_weight == 1).sum()),
                },
            }
        return sample

    def _model_pair_key(
        self,
        *,
        index: int,
        record: Mapping[str, Any],
        variant: str,
    ) -> str:
        """Return the DINO receipt key; R8 keeps its original physical key."""
        del index, variant
        return str(record["pair_key"])

    def debug_sample(self, index: int) -> dict[str, Any]:
        """Load one synchronized debug bundle outside the DataLoader ABI."""
        record, pair_evidence = self._record(index)
        sample = self._load_pair(
            index,
            record,
            pair_evidence,
            include_debug=True,
        )
        debug = sample.pop("_fixed_grid_debug")
        debug["model_sample"] = sample
        return debug

    def __str__(self) -> str:
        mode = self.resume_identity["augmentation_mode"]
        return (
            f"{self.__class__.__name__}\n"
            f"  - Samples: {len(self):,}\n"
            f"  - Grid: fixed O1 R16\n"
            f"  - Online DINO: crop + scene\n"
            f"  - Mask augmentation: {mode}\n"
            f"  - Receipt: {self._expected['receipt_identity']}"
        )


__all__ = [
    "FIXED_GRID_DATASET_NAME",
    "FIXED_GRID_FILTER_SCHEMA",
    "FIXED_GRID_RECEIPT_SCHEMA",
    "FixedGridDatasetCollectiveError",
    "FixedGridOccludedAmodalDataset",
    "FixedGridOccludedAmodalDatasetError",
    "build_filter_receipt",
    "publish_filter_receipt",
]
