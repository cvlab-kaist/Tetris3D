"""Storage-safe DINO sidecars for camera-aligned 3D-FRONT pairs."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.scene_roi_provenance import DEFAULT_SCENE_ROI_DINO_IDENTITY


DINO_SIDECAR_RUN_SCHEMA = "3dfront-dino-sidecar-run-v1"
DINO_SIDECAR_ROOM_SCHEMA = "3dfront-dino-sidecar-room-v1"
DINO_SIDECAR_CODEC_SCHEMA = "dino-scene-map-symmetric-int8-per-map-channel-v1"
DINO_SIDECAR_METRIC_SCHEMA = "dino-feature-error-metrics-v1"
DINO_SIDECAR_PAIR_KEY_SCHEMA = "scene-us-object-us-view4-v1"
DINO_SIDECAR_CONSUMER_SCHEMA = "dino-sidecar-condition-builder-v1"

PAIR_KEY_SEPARATOR = "\x1f"
SCENE_IMAGE_SIZE = 1024
CROP_IMAGE_SIZE = 512
PATCH_SIZE = 16
PATCH_GRID_SIZE = SCENE_IMAGE_SIZE // PATCH_SIZE
FEATURE_DIMENSION = 1024
GLOBAL_TOKEN_COUNT = 5
R16_TOKEN_COUNT = 16 ** 3
MIN_FREE_SPACE_GIB = 20.0

SCENE_MAP_PAYLOAD_BYTES = PATCH_GRID_SIZE ** 2 * FEATURE_DIMENSION
SCENE_SCALE_PAYLOAD_BYTES = FEATURE_DIMENSION * np.dtype(np.float32).itemsize
CROP_GLOBAL_PAYLOAD_BYTES = (
    GLOBAL_TOKEN_COUNT * FEATURE_DIMENSION * np.dtype(np.float16).itemsize
)

_SAFETENSORS_MANIFEST_DTYPES = {
    "F16": "float16",
    "F32": "float32",
    "I8": "int8",
}

CODEC_CONTRACT: dict[str, Any] = {
    "schema_version": DINO_SIDECAR_CODEC_SCHEMA,
    "input_shape": [PATCH_GRID_SIZE, PATCH_GRID_SIZE, FEATURE_DIMENSION],
    "input_dtype": "little-endian-float32",
    "channel_axis": 2,
    "reduction_axes": [0, 1],
    "reduction_dtype": "float32",
    "scale": "max_abs_per_channel/float32(127)",
    "zero_channel_scale": 1.0,
    "rounding": "round-to-nearest-ties-to-even",
    "clamp": [-127, 127],
    "zero_point": 0,
    "forbidden_quantized_value": -128,
    "quantized_dtype": "int8",
    "scale_dtype": "little-endian-float32",
    "decoded_dtype": "little-endian-float32",
    "decoded_device": "cpu",
}

METRIC_CONTRACT: dict[str, Any] = {
    "schema_version": DINO_SIDECAR_METRIC_SCHEMA,
    "accumulation_dtype": "float64",
    "vector_axis": -1,
    "norm_epsilon": 1e-12,
    "both_zero": {"cosine": 1.0, "relative_l2": 0.0},
    "one_zero": {"cosine": 0.0},
    "percentile_method": "linear",
    "scene_map": {
        "aggregate_relative_l2_max": 0.02,
        "token_cosine_p0_1_min": 0.999,
        "token_cosine_min": 0.98,
        "token_relative_l2_max": 0.10,
    },
    "pair_query": {
        "aggregate_relative_l2_max": 0.02,
        "token_cosine_p1_min": 0.999,
        "nonzero_token_cosine_min": 0.98,
        "nonzero_token_relative_l2_max": 0.10,
        "out_of_camera": "exact-zero",
    },
    "crop_global": {
        "aggregate_relative_l2_max": 0.001,
        "token_cosine_min": 0.9999,
    },
}


class DinoSidecarError(RuntimeError):
    """Stable failure for sidecar inventory, codec, join, or validation."""


@dataclass(frozen=True)
class GeometryPairSpec:
    """One successful geometry pair and its immutable byte identities."""

    pair_key: str
    scene_id: str
    object_id: str
    view_index: int
    split: str
    crop_path: Path
    condition_path: Path
    crop_sha256: str
    condition_sha256: str


@dataclass(frozen=True)
class GeometryRoomSpec:
    """Validated room-level join used by preprocessing and consumption."""

    scene_id: str
    split: str
    room_root: Path
    source_room_root: Path
    room_manifest_sha256: str
    pairs: tuple[GeometryPairSpec, ...]
    active_views: tuple[int, ...]
    pair_set_sha256: str


@dataclass(frozen=True)
class GeometryInventory:

    geometry_root: Path
    dataset_root: Path
    geometry_manifest_sha256: str
    geometry_run_config_sha256: str
    rooms: tuple[GeometryRoomSpec, ...]
    room_set_sha256: str
    pair_set_sha256: str
    room_digest_aggregate_sha256: str
    pair_count: int
    active_view_count: int
    train_room_count: int
    evaluation_room_count: int

    @property
    def estimated_tensor_payload_bytes(self) -> int:
        return (
            self.active_view_count
            * (SCENE_MAP_PAYLOAD_BYTES + SCENE_SCALE_PAYLOAD_BYTES)
            + self.pair_count * CROP_GLOBAL_PAYLOAD_BYTES
        )


def sha256_bytes(payload: bytes) -> str:
    """Return a lowercase SHA-256 digest."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a regular file without loading it all into memory."""
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_array_sha256(value: np.ndarray, *, dtype: str) -> str:
    """Hash a contiguous canonical-endian array."""
    array = np.ascontiguousarray(np.asarray(value), dtype=np.dtype(dtype))
    return sha256_bytes(array.tobytes(order="C"))


def _validate_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DinoSidecarError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DinoSidecarError(f"cannot read JSON: {path}") from exc
    if not isinstance(value, dict):
        raise DinoSidecarError(f"JSON root must be an object: {path}")
    return value


def _digest_text_rows(rows: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        if not isinstance(row, str) or "\n" in row:
            raise DinoSidecarError("digest rows must be newline-free strings")
        digest.update(row.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def make_pair_key(scene_id: str, object_id: str, view_index: int) -> str:
    """Build the closed `(scene, object, view)` join key."""
    if (
        not isinstance(scene_id, str)
        or not scene_id
        or PAIR_KEY_SEPARATOR in scene_id
        or "\n" in scene_id
    ):
        raise DinoSidecarError("scene_id is unsafe for a pair key")
    if (
        not isinstance(object_id, str)
        or not object_id
        or PAIR_KEY_SEPARATOR in object_id
        or "\n" in object_id
    ):
        raise DinoSidecarError("object_id is unsafe for a pair key")
    if isinstance(view_index, bool) or not isinstance(view_index, int):
        raise DinoSidecarError("view_index must be an integer")
    if not 0 <= view_index <= 7:
        raise DinoSidecarError("view_index must be in [0,7]")
    return PAIR_KEY_SEPARATOR.join((scene_id, object_id, f"{view_index:04d}"))


def _pair_identity_row(pair: GeometryPairSpec) -> str:
    return PAIR_KEY_SEPARATOR.join(
        (
            pair.pair_key,
            pair.split,
            pair.crop_sha256,
            pair.condition_sha256,
        )
    )


def load_geometry_room_spec(
    geometry_root: str | Path,
    dataset_root: str | Path,
    scene_id: str,
    *,
    verify_pair_files: bool = False,
) -> GeometryRoomSpec:
    """Load one room and reject every ambiguous pair or split mapping."""
    root = Path(geometry_root).expanduser().resolve()
    source_root = Path(dataset_root).expanduser().resolve()
    scene_path = Path(scene_id)
    if len(scene_path.parts) != 2 or any(
        part in ("", ".", "..") for part in scene_path.parts
    ):
        raise DinoSidecarError(f"invalid scene_id: {scene_id}")
    room_root = (root / scene_path).resolve()
    source_room_root = (source_root / scene_path).resolve()
    if room_root.parent.parent != root or source_room_root.parent.parent != source_root:
        raise DinoSidecarError(f"scene_id escapes an expected root: {scene_id}")
    manifest_path = room_root / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("complete") is not True or manifest.get("scene_id") != scene_id:
        raise DinoSidecarError(f"incomplete or mismatched room manifest: {scene_id}")
    split = manifest.get("split")
    if split not in ("train", "evaluation"):
        raise DinoSidecarError(f"invalid room split: {scene_id}: {split!r}")

    object_root = room_root / "objects"
    object_json_paths = sorted(object_root.glob("*/object.json"), key=lambda p: p.as_posix().encode("utf-8"))
    pairs: list[GeometryPairSpec] = []
    seen_keys: set[str] = set()
    for object_json_path in object_json_paths:
        record = _read_json(object_json_path)
        object_id = record.get("object_id")
        if object_id != object_json_path.parent.name:
            raise DinoSidecarError(f"object_id/path mismatch: {object_json_path}")
        pair_records = record.get("pairs")
        successful = record.get("successful_views")
        if not isinstance(pair_records, dict) or not isinstance(successful, list):
            raise DinoSidecarError(f"invalid pair table: {object_json_path}")
        try:
            successful_views = sorted(int(value) for value in successful)
            pair_views = sorted(int(value) for value in pair_records)
        except (TypeError, ValueError) as exc:
            raise DinoSidecarError(f"invalid view index: {object_json_path}") from exc
        if successful_views != pair_views or len(set(pair_views)) != len(pair_views):
            raise DinoSidecarError(f"successful view/pair mismatch: {object_json_path}")
        for view_index in pair_views:
            pair_record = pair_records[str(view_index)]
            if not isinstance(pair_record, Mapping):
                raise DinoSidecarError(f"pair record is not a mapping: {object_json_path}")
            crop_sha = _validate_sha256(
                pair_record.get("crop_sha256"), label="geometry crop"
            )
            condition_sha = _validate_sha256(
                pair_record.get("condition_sha256"), label="geometry condition"
            )
            pair_key = make_pair_key(scene_id, str(object_id), view_index)
            if pair_key in seen_keys:
                raise DinoSidecarError(f"duplicate pair key: {pair_key!r}")
            seen_keys.add(pair_key)
            data_root = object_json_path.parent / "data"
            crop_path = data_root / f"{view_index:04d}.webp"
            condition_path = data_root / f"{view_index:04d}.npz"
            if not crop_path.is_file() or not condition_path.is_file():
                raise DinoSidecarError(f"pair payload is missing: {pair_key!r}")
            if verify_pair_files:
                if sha256_file(crop_path) != crop_sha:
                    raise DinoSidecarError(f"crop SHA drift: {pair_key!r}")
                if sha256_file(condition_path) != condition_sha:
                    raise DinoSidecarError(f"condition SHA drift: {pair_key!r}")
            pairs.append(
                GeometryPairSpec(
                    pair_key=pair_key,
                    scene_id=scene_id,
                    object_id=str(object_id),
                    view_index=view_index,
                    split=str(split),
                    crop_path=crop_path,
                    condition_path=condition_path,
                    crop_sha256=crop_sha,
                    condition_sha256=condition_sha,
                )
            )

    pairs.sort(key=lambda item: item.pair_key.encode("utf-8"))
    if int(manifest.get("pair_count", -1)) != len(pairs):
        raise DinoSidecarError(f"room pair_count mismatch: {scene_id}")
    active_views = tuple(sorted({pair.view_index for pair in pairs}))
    for view_index in active_views:
        source_scene = source_room_root / "scene" / f"rgb_{view_index:04d}.webp"
        if not source_scene.is_file():
            raise DinoSidecarError(f"source scene RGB is missing: {source_scene}")
    pair_digest = _digest_text_rows(_pair_identity_row(pair) for pair in pairs)
    return GeometryRoomSpec(
        scene_id=scene_id,
        split=str(split),
        room_root=room_root,
        source_room_root=source_room_root,
        room_manifest_sha256=sha256_file(manifest_path),
        pairs=tuple(pairs),
        active_views=active_views,
        pair_set_sha256=pair_digest,
    )


def _room_ids_from_results(geometry_root: Path) -> tuple[str, ...]:
    results_path = geometry_root / "room_results.jsonl"
    room_ids: list[str] = []
    try:
        with results_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                value = json.loads(line)
                if not isinstance(value, dict) or value.get("status") != "completed":
                    raise DinoSidecarError(
                        f"room_results row {line_number} is not completed"
                    )
                room_id = value.get("room_id")
                if not isinstance(room_id, str):
                    raise DinoSidecarError(
                        f"room_results row {line_number} has no room_id"
                    )
                room_ids.append(room_id)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DinoSidecarError(f"cannot read {results_path}") from exc
    if len(room_ids) != len(set(room_ids)):
        raise DinoSidecarError("room_results contains duplicate room IDs")
    return tuple(sorted(room_ids, key=lambda value: value.encode("utf-8")))


def build_geometry_inventory(
    geometry_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
    verify_pair_files: bool = False,
) -> GeometryInventory:
    """Build the deterministic room/pair expected set for a sidecar run."""
    root = Path(geometry_root).expanduser().resolve()
    root_manifest_path = root / "manifest.json"
    run_config_path = root / "run_config.json"
    root_manifest = _read_json(root_manifest_path)
    run_config = _read_json(run_config_path)
    if root_manifest.get("complete") is not True:
        raise DinoSidecarError("geometry root is not complete")
    dataset_root_value = run_config.get("dataset_root")
    if not isinstance(dataset_root_value, str) or not dataset_root_value:
        raise DinoSidecarError("geometry run_config lacks dataset_root")
    dataset_root = Path(dataset_root_value).expanduser().resolve()

    full_room_ids = _room_ids_from_results(root)
    if int(root_manifest.get("completed_rooms", -1)) != len(full_room_ids):
        raise DinoSidecarError("geometry completed_rooms mismatch")
    if room_ids is None:
        selected = full_room_ids
    else:
        requested = tuple(sorted(set(room_ids), key=lambda value: value.encode("utf-8")))
        unknown = sorted(set(requested) - set(full_room_ids))
        if unknown:
            raise DinoSidecarError(f"unknown requested rooms: {unknown[:3]}")
        selected = requested

    rooms = tuple(
        load_geometry_room_spec(
            root,
            dataset_root,
            room_id,
            verify_pair_files=verify_pair_files,
        )
        for room_id in selected
    )
    pair_rows = [
        _pair_identity_row(pair)
        for room in rooms
        for pair in room.pairs
    ]
    if len(pair_rows) != len(set(pair.pair_key for room in rooms for pair in room.pairs)):
        raise DinoSidecarError("inventory contains duplicate pair keys")
    room_rows = [
        PAIR_KEY_SEPARATOR.join(
            (
                room.scene_id,
                room.split,
                room.room_manifest_sha256,
                room.pair_set_sha256,
                ",".join(f"{view:04d}" for view in room.active_views),
            )
        )
        for room in rooms
    ]
    inventory = GeometryInventory(
        geometry_root=root,
        dataset_root=dataset_root,
        geometry_manifest_sha256=sha256_file(root_manifest_path),
        geometry_run_config_sha256=sha256_file(run_config_path),
        rooms=rooms,
        room_set_sha256=_digest_text_rows(room.scene_id for room in rooms),
        pair_set_sha256=_digest_text_rows(pair_rows),
        room_digest_aggregate_sha256=_digest_text_rows(room_rows),
        pair_count=sum(len(room.pairs) for room in rooms),
        active_view_count=sum(len(room.active_views) for room in rooms),
        train_room_count=sum(room.split == "train" for room in rooms),
        evaluation_room_count=sum(room.split == "evaluation" for room in rooms),
    )
    if room_ids is None and int(root_manifest.get("pair_count", -1)) != inventory.pair_count:
        raise DinoSidecarError("geometry root pair_count mismatch")
    return inventory


def inventory_summary(inventory: GeometryInventory) -> dict[str, Any]:
    """Return a JSON-safe dry-run summary with deterministic byte bounds."""
    payload = inventory.estimated_tensor_payload_bytes
    return {
        "schema_version": DINO_SIDECAR_RUN_SCHEMA,
        "geometry_root": str(inventory.geometry_root),
        "dataset_root": str(inventory.dataset_root),
        "room_count": len(inventory.rooms),
        "pair_count": inventory.pair_count,
        "active_view_count": inventory.active_view_count,
        "train_room_count": inventory.train_room_count,
        "evaluation_room_count": inventory.evaluation_room_count,
        "tensor_payload_bytes": payload,
        "tensor_payload_gib": payload / 1024 ** 3,
        "conservative_output_upper_bound_bytes": payload + 5 * 1024 ** 3,
        "room_set_sha256": inventory.room_set_sha256,
        "pair_set_sha256": inventory.pair_set_sha256,
        "room_digest_aggregate_sha256": inventory.room_digest_aggregate_sha256,
    }


def quantize_scene_map(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the sealed per-map/per-channel symmetric int8 codec."""
    array = np.asarray(value)
    expected = (PATCH_GRID_SIZE, PATCH_GRID_SIZE, FEATURE_DIMENSION)
    if array.shape != expected or array.dtype != np.float32:
        raise DinoSidecarError(
            f"scene map must be float32 {expected}, got {array.shape} {array.dtype}"
        )
    if not array.flags.c_contiguous:
        raise DinoSidecarError("scene map must be C-contiguous")
    if not np.isfinite(array).all():
        raise DinoSidecarError("scene map contains NaN or Inf")
    canonical = np.asarray(array, dtype="<f4", order="C")
    max_abs = np.max(np.abs(canonical), axis=(0, 1)).astype("<f4", copy=False)
    scale = (max_abs / np.float32(127.0)).astype("<f4", copy=False)
    zero = max_abs == np.float32(0.0)
    scale = np.ascontiguousarray(scale)
    scale[zero] = np.float32(1.0)
    divided = canonical / scale[None, None, :]
    rounded = np.rint(divided)
    clipped = np.clip(rounded, -127.0, 127.0)
    quantized = np.ascontiguousarray(clipped.astype(np.int8))
    if bool((quantized == np.int8(-128)).any()):
        raise DinoSidecarError("codec produced forbidden -128")
    if not np.isfinite(scale).all() or not bool((scale > 0).all()):
        raise DinoSidecarError("codec produced an invalid scale")
    return quantized, np.ascontiguousarray(scale, dtype="<f4")


def dequantize_scene_map(
    quantized: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Decode one scene map to canonical CPU float32."""
    q = np.asarray(quantized)
    s = np.asarray(scale)
    expected = (PATCH_GRID_SIZE, PATCH_GRID_SIZE, FEATURE_DIMENSION)
    if q.shape != expected or q.dtype != np.int8:
        raise DinoSidecarError("quantized scene map shape/dtype mismatch")
    if s.shape != (FEATURE_DIMENSION,) or s.dtype != np.float32:
        raise DinoSidecarError("scene scale shape/dtype mismatch")
    if bool((q == np.int8(-128)).any()):
        raise DinoSidecarError("quantized scene map contains forbidden -128")
    if not np.isfinite(s).all() or not bool((s > 0).all()):
        raise DinoSidecarError("scene scale must be finite and positive")
    decoded = q.astype("<f4") * np.asarray(s, dtype="<f4")[None, None, :]
    return np.ascontiguousarray(decoded, dtype="<f4")


def feature_error_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, Any]:
    """Compute the closed token-wise cosine and relative-L2 metrics."""
    source = np.asarray(reference)
    result = np.asarray(candidate)
    if source.shape != result.shape or source.ndim < 2:
        raise DinoSidecarError("feature metric inputs must share shape [...,C]")
    if source.shape[-1] <= 0:
        raise DinoSidecarError("feature vectors cannot be empty")
    if not np.isfinite(source).all() or not np.isfinite(result).all():
        raise DinoSidecarError("feature metric input contains NaN or Inf")
    x = source.reshape(-1, source.shape[-1]).astype(np.float64)
    y = result.reshape(-1, result.shape[-1]).astype(np.float64)
    x_norm = np.linalg.norm(x, axis=1)
    y_norm = np.linalg.norm(y, axis=1)
    difference_norm = np.linalg.norm(y - x, axis=1)
    epsilon = float(METRIC_CONTRACT["norm_epsilon"])
    x_zero = x_norm <= epsilon
    y_zero = y_norm <= epsilon
    both_zero = x_zero & y_zero
    one_zero = x_zero ^ y_zero
    regular = ~(both_zero | one_zero)
    cosine = np.empty(len(x), dtype=np.float64)
    cosine[both_zero] = 1.0
    cosine[one_zero] = 0.0
    cosine[regular] = np.sum(x[regular] * y[regular], axis=1) / (
        x_norm[regular] * y_norm[regular]
    )
    cosine = np.clip(cosine, -1.0, 1.0)
    relative = difference_norm / np.maximum(x_norm, epsilon)
    relative[both_zero] = 0.0
    aggregate = float(
        np.linalg.norm(y - x) / max(float(np.linalg.norm(x)), epsilon)
    )
    nonzero = ~x_zero
    nonzero_cosine = cosine[nonzero]
    nonzero_relative = relative[nonzero]
    return {
        "schema_version": DINO_SIDECAR_METRIC_SCHEMA,
        "token_count": int(len(x)),
        "reference_nonzero_token_count": int(nonzero.sum()),
        "aggregate_relative_l2": aggregate,
        "token_cosine_min": float(cosine.min(initial=1.0)),
        "token_cosine_mean": float(cosine.mean()) if len(cosine) else 1.0,
        "token_cosine_p0_1": float(
            np.percentile(cosine, 0.1, method="linear")
        ) if len(cosine) else 1.0,
        "token_cosine_p1": float(
            np.percentile(cosine, 1.0, method="linear")
        ) if len(cosine) else 1.0,
        "token_relative_l2_max": float(relative.max(initial=0.0)),
        "token_relative_l2_mean": float(relative.mean()) if len(relative) else 0.0,
        "nonzero_token_cosine_min": float(
            nonzero_cosine.min(initial=1.0)
        ),
        "nonzero_token_relative_l2_max": float(
            nonzero_relative.max(initial=0.0)
        ),
    }


def feature_error_metrics_torch(
    reference: torch.Tensor,
    candidate: torch.Tensor,
) -> dict[str, Any]:
    """GPU-capable float64 metric path with the same closed semantics.

    Only the two scalar arrays (cosine and relative error per token) return to
    NumPy for the sealed ``method='linear'`` percentiles. Feature vectors never
    leave the accelerator during a bulk query gate.
    """
    if reference.shape != candidate.shape or reference.ndim < 2:
        raise DinoSidecarError("feature metric tensors must share shape [...,C]")
    if reference.shape[-1] <= 0:
        raise DinoSidecarError("feature vectors cannot be empty")
    if reference.device != candidate.device:
        raise DinoSidecarError("feature metric tensors must share a device")
    if not torch.is_floating_point(reference) or not torch.is_floating_point(candidate):
        raise DinoSidecarError("feature metric tensors must be floating point")
    if not bool(torch.isfinite(reference).all()) or not bool(torch.isfinite(candidate).all()):
        raise DinoSidecarError("feature metric tensor contains NaN or Inf")
    x = reference.reshape(-1, reference.shape[-1]).to(torch.float64)
    y = candidate.reshape(-1, candidate.shape[-1]).to(torch.float64)
    x_norm = torch.linalg.vector_norm(x, dim=1)
    y_norm = torch.linalg.vector_norm(y, dim=1)
    difference = y - x
    difference_norm = torch.linalg.vector_norm(difference, dim=1)
    epsilon = float(METRIC_CONTRACT["norm_epsilon"])
    x_zero = x_norm <= epsilon
    y_zero = y_norm <= epsilon
    both_zero = x_zero & y_zero
    one_zero = x_zero ^ y_zero
    regular = ~(both_zero | one_zero)
    cosine = torch.empty_like(x_norm)
    cosine[both_zero] = 1.0
    cosine[one_zero] = 0.0
    cosine[regular] = torch.sum(x[regular] * y[regular], dim=1) / (
        x_norm[regular] * y_norm[regular]
    )
    cosine.clamp_(-1.0, 1.0)
    relative = difference_norm / torch.clamp_min(x_norm, epsilon)
    relative[both_zero] = 0.0
    aggregate = torch.linalg.vector_norm(difference) / torch.clamp_min(
        torch.linalg.vector_norm(x), epsilon
    )
    nonzero = ~x_zero
    cosine_np = cosine.cpu().numpy()
    relative_np = relative.cpu().numpy()
    nonzero_np = nonzero.cpu().numpy()
    nonzero_cosine = cosine_np[nonzero_np]
    nonzero_relative = relative_np[nonzero_np]
    return {
        "schema_version": DINO_SIDECAR_METRIC_SCHEMA,
        "token_count": int(len(cosine_np)),
        "reference_nonzero_token_count": int(nonzero_np.sum()),
        "aggregate_relative_l2": float(aggregate.item()),
        "token_cosine_min": float(cosine_np.min(initial=1.0)),
        "token_cosine_mean": float(cosine_np.mean()) if len(cosine_np) else 1.0,
        "token_cosine_p0_1": float(
            np.percentile(cosine_np, 0.1, method="linear")
        ) if len(cosine_np) else 1.0,
        "token_cosine_p1": float(
            np.percentile(cosine_np, 1.0, method="linear")
        ) if len(cosine_np) else 1.0,
        "token_relative_l2_max": float(relative_np.max(initial=0.0)),
        "token_relative_l2_mean": float(relative_np.mean()) if len(relative_np) else 0.0,
        "nonzero_token_cosine_min": float(
            nonzero_cosine.min(initial=1.0)
        ),
        "nonzero_token_relative_l2_max": float(
            nonzero_relative.max(initial=0.0)
        ),
    }


def validate_scene_map_metrics(metrics: Mapping[str, Any]) -> None:
    threshold = METRIC_CONTRACT["scene_map"]
    checks = (
        ("aggregate_relative_l2", "<=", threshold["aggregate_relative_l2_max"]),
        ("token_cosine_p0_1", ">=", threshold["token_cosine_p0_1_min"]),
        ("token_cosine_min", ">=", threshold["token_cosine_min"]),
        ("token_relative_l2_max", "<=", threshold["token_relative_l2_max"]),
    )
    _validate_metric_checks(metrics, checks, label="scene map")


def validate_pair_query_metrics(metrics: Mapping[str, Any]) -> None:
    threshold = METRIC_CONTRACT["pair_query"]
    checks = (
        ("aggregate_relative_l2", "<=", threshold["aggregate_relative_l2_max"]),
        ("token_cosine_p1", ">=", threshold["token_cosine_p1_min"]),
        (
            "nonzero_token_cosine_min",
            ">=",
            threshold["nonzero_token_cosine_min"],
        ),
        (
            "nonzero_token_relative_l2_max",
            "<=",
            threshold["nonzero_token_relative_l2_max"],
        ),
    )
    _validate_metric_checks(metrics, checks, label="pair query")


def validate_crop_global_metrics(metrics: Mapping[str, Any]) -> None:
    """Hard-reject fp16 crop globals outside their loss envelope."""
    threshold = METRIC_CONTRACT["crop_global"]
    checks = (
        ("aggregate_relative_l2", "<=", threshold["aggregate_relative_l2_max"]),
        ("token_cosine_min", ">=", threshold["token_cosine_min"]),
    )
    _validate_metric_checks(metrics, checks, label="crop global")


def _validate_metric_checks(
    metrics: Mapping[str, Any],
    checks: Sequence[tuple[str, str, float]],
    *,
    label: str,
) -> None:
    for name, operator, threshold in checks:
        value = metrics.get(name)
        if not isinstance(value, (float, int)) or not math.isfinite(float(value)):
            raise DinoSidecarError(f"{label} metric {name} is invalid")
        passed = float(value) <= threshold if operator == "<=" else float(value) >= threshold
        if not passed:
            raise DinoSidecarError(
                f"{label} metric gate failed: {name}={float(value):.9g} "
                f"must be {operator}{threshold:.9g}"
            )


def scene_quantization_diagnostics(
    reference: np.ndarray,
    quantized: np.ndarray,
    scale: np.ndarray,
) -> dict[str, Any]:
    """Record outlier-sensitive codec diagnostics without weakening gates."""
    value = np.asarray(reference, dtype=np.float32)
    rms = np.sqrt(np.mean(np.square(value), axis=(0, 1), dtype=np.float64))
    max_abs = np.max(np.abs(value), axis=(0, 1)).astype(np.float64)
    ratio = max_abs / np.maximum(rms, 1e-12)
    q = np.asarray(quantized)
    s = np.asarray(scale)
    return {
        "saturation_count": int((np.abs(q.astype(np.int16)) == 127).sum()),
        "forbidden_minus_128_count": int((q == np.int8(-128)).sum()),
        "zero_channel_count": int((max_abs == 0).sum()),
        "max_abs_over_rms_min": float(ratio.min()),
        "max_abs_over_rms_median": float(np.median(ratio)),
        "max_abs_over_rms_max": float(ratio.max(initial=0.0)),
        "scale_min": float(s.min()),
        "scale_median": float(np.median(s)),
        "scale_max": float(s.max(initial=0.0)),
        "worst_ratio_channel": int(np.argmax(ratio)),
    }


def sample_scene_map_torch(
    scene_map: torch.Tensor,
    feature_queries_ndc: torch.Tensor,
    in_camera_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply the released scene-ROI sampling and exact out-of-camera mask."""
    value = scene_map
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.ndim != 4 or tuple(value.shape[1:3]) != (
        PATCH_GRID_SIZE,
        PATCH_GRID_SIZE,
    ) or value.shape[-1] != FEATURE_DIMENSION:
        raise DinoSidecarError("scene_map must have shape [B,64,64,1024]")
    queries = feature_queries_ndc
    mask = in_camera_mask
    if queries.ndim == 2:
        queries = queries.unsqueeze(0)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    batch = value.shape[0]
    if tuple(queries.shape) != (batch, R16_TOKEN_COUNT, 2):
        raise DinoSidecarError("feature queries must have shape [B,4096,2]")
    if tuple(mask.shape) != (batch, R16_TOKEN_COUNT):
        raise DinoSidecarError("in_camera_mask must have shape [B,4096]")
    if mask.dtype != torch.bool:
        raise DinoSidecarError("in_camera_mask must be bool")
    if not torch.is_floating_point(value) or not torch.is_floating_point(queries):
        raise DinoSidecarError("scene map and queries must be floating point")
    if value.device != queries.device or value.device != mask.device:
        raise DinoSidecarError("sampling inputs must share a device")
    if not bool(torch.isfinite(value).all()) or not bool(torch.isfinite(queries).all()):
        raise DinoSidecarError("sampling inputs must be finite")
    sampled = F.grid_sample(
        value.permute(0, 3, 1, 2),
        queries.to(dtype=value.dtype).reshape(batch, R16_TOKEN_COUNT, 1, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(-1).permute(0, 2, 1)
    return sampled * mask[..., None].to(sampled.dtype)


class DinoSidecarConditionBuilder(torch.nn.Module):
    """Reconstruct `(global, proj)` without loading an online DINO model."""

    sidecar_conditioning = True
    schema_version = DINO_SIDECAR_CONSUMER_SCHEMA

    def forward(
        self,
        crop_global: torch.Tensor,
        scene_patch_q: torch.Tensor,
        scene_patch_scale: torch.Tensor,
        feature_queries_ndc: torch.Tensor,
        in_camera_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_tokens = crop_global
        quantized = scene_patch_q
        scale = scene_patch_scale
        if global_tokens.ndim == 2:
            global_tokens = global_tokens.unsqueeze(0)
        if quantized.ndim == 3:
            quantized = quantized.unsqueeze(0)
        if scale.ndim == 1:
            scale = scale.unsqueeze(0)
        batch = quantized.shape[0]
        if tuple(global_tokens.shape) != (batch, GLOBAL_TOKEN_COUNT, FEATURE_DIMENSION):
            raise DinoSidecarError("crop_global must have shape [B,5,1024]")
        if tuple(quantized.shape) != (
            batch,
            PATCH_GRID_SIZE,
            PATCH_GRID_SIZE,
            FEATURE_DIMENSION,
        ) or quantized.dtype != torch.int8:
            raise DinoSidecarError("scene_patch_q must be int8 [B,64,64,1024]")
        if tuple(scale.shape) != (batch, FEATURE_DIMENSION):
            raise DinoSidecarError("scene_patch_scale must have shape [B,1024]")
        device = feature_queries_ndc.device
        decoded = quantized.to(device=device, dtype=torch.float32) * scale.to(
            device=device, dtype=torch.float32
        )[:, None, None, :]
        projected = sample_scene_map_torch(
            decoded,
            feature_queries_ndc.to(device=device, dtype=torch.float32),
            in_camera_mask.to(device=device, dtype=torch.bool),
        )
        return global_tokens.to(device=device, dtype=torch.float32), projected


class DinoRoomSidecar:
    """Fail-closed selective reader for one published room sidecar."""

    def __init__(
        self,
        room_root: str | Path,
        *,
        expected_run_identity_sha256: str,
        verify_tensor_sha256: bool = True,
    ) -> None:
        self.room_root = Path(room_root).expanduser().resolve()
        self.manifest_path = self.room_root / "manifest.json"
        self.tensor_path = self.room_root / "features.safetensors"
        self.manifest = _read_json(self.manifest_path)
        if self.manifest.get("schema_version") != DINO_SIDECAR_ROOM_SCHEMA:
            raise DinoSidecarError("room sidecar schema mismatch")
        if self.manifest.get("complete") is not True:
            raise DinoSidecarError("room sidecar is incomplete")
        expected = _validate_sha256(
            expected_run_identity_sha256, label="expected run identity"
        )
        if self.manifest.get("run_identity_sha256") != expected:
            raise DinoSidecarError("room sidecar run identity mismatch")
        tensor_sha = _validate_sha256(
            self.manifest.get("features_sha256"), label="features"
        )
        if not self.tensor_path.is_file():
            raise DinoSidecarError("room sidecar tensor file is missing")
        if verify_tensor_sha256 and sha256_file(self.tensor_path) != tensor_sha:
            raise DinoSidecarError("room sidecar tensor SHA mismatch")
        tensor_schema = self.manifest.get("tensor_schema")
        if not isinstance(tensor_schema, Mapping) or not tensor_schema:
            raise DinoSidecarError("room sidecar tensor schema is invalid")
        from safetensors import safe_open

        try:
            with safe_open(
                self.tensor_path, framework="pt", device="cpu"
            ) as handle:
                if set(handle.keys()) != set(tensor_schema):
                    raise DinoSidecarError(
                        "room sidecar tensor key set differs from its schema"
                    )
                for key, expected in tensor_schema.items():
                    if not isinstance(key, str) or not isinstance(expected, Mapping):
                        raise DinoSidecarError(
                            "room sidecar tensor schema entry is invalid"
                        )
                    expected_shape = expected.get("shape")
                    expected_dtype = expected.get("dtype")
                    if (
                        not isinstance(expected_shape, list)
                        or any(
                            isinstance(value, bool) or not isinstance(value, int)
                            for value in expected_shape
                        )
                        or expected_dtype
                        not in set(_SAFETENSORS_MANIFEST_DTYPES.values())
                    ):
                        raise DinoSidecarError(
                            "room sidecar tensor schema shape/dtype is invalid"
                        )
                    tensor_slice = handle.get_slice(key)
                    actual_dtype = _SAFETENSORS_MANIFEST_DTYPES.get(
                        tensor_slice.get_dtype()
                    )
                    if (
                        tensor_slice.get_shape() != expected_shape
                        or actual_dtype != expected_dtype
                    ):
                        raise DinoSidecarError(
                            f"room sidecar tensor header mismatch: {key}"
                        )
        except DinoSidecarError:
            raise
        except Exception as exc:
            raise DinoSidecarError(
                "cannot inspect room sidecar tensor header"
            ) from exc
        pair_rows = self.manifest.get("pairs")
        if not isinstance(pair_rows, list):
            raise DinoSidecarError("room sidecar pair rows are invalid")
        self._pair_rows: dict[str, Mapping[str, Any]] = {}
        for expected_row, record in enumerate(pair_rows):
            if not isinstance(record, Mapping):
                raise DinoSidecarError("room sidecar pair row is not a mapping")
            key = record.get("pair_key")
            if not isinstance(key, str) or key in self._pair_rows:
                raise DinoSidecarError("room sidecar pair key is invalid or duplicate")
            if record.get("row_index") != expected_row:
                raise DinoSidecarError("room sidecar row order mismatch")
            self._pair_rows[key] = record

    def load_pair(
        self,
        pair: GeometryPairSpec,
        *,
        split: str,
        verify_geometry_bytes: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read only the requested crop row and scene-view tensors."""
        if split not in ("train", "evaluation") or pair.split != split:
            raise DinoSidecarError("requested split does not match the geometry pair")
        record = self._pair_rows.get(pair.pair_key)
        if record is None:
            raise DinoSidecarError("pair is missing from the room sidecar")
        for name, expected in (
            ("scene_id", pair.scene_id),
            ("object_id", pair.object_id),
            ("view_index", pair.view_index),
            ("split", pair.split),
            ("geometry_crop_sha256", pair.crop_sha256),
            ("geometry_condition_sha256", pair.condition_sha256),
        ):
            if record.get(name) != expected:
                raise DinoSidecarError(f"pair sidecar join mismatch: {name}")
        if verify_geometry_bytes:
            if sha256_file(pair.crop_path) != pair.crop_sha256:
                raise DinoSidecarError("pair crop bytes drifted after sidecar creation")
            if sha256_file(pair.condition_path) != pair.condition_sha256:
                raise DinoSidecarError(
                    "pair condition bytes drifted after sidecar creation"
                )
        row_index = record.get("row_index")
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise DinoSidecarError("pair row index is invalid")
        from safetensors import safe_open

        q_key = f"scene_patch_q_{pair.view_index:04d}"
        scale_key = f"scene_patch_scale_{pair.view_index:04d}"
        with safe_open(self.tensor_path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if not {"crop_global", q_key, scale_key}.issubset(keys):
                raise DinoSidecarError("room sidecar lacks requested tensor keys")
            crop_slice = handle.get_slice("crop_global")
            if list(crop_slice.get_shape()) != [
                len(self._pair_rows),
                GLOBAL_TOKEN_COUNT,
                FEATURE_DIMENSION,
            ]:
                raise DinoSidecarError("crop_global tensor shape mismatch")
            crop = crop_slice[row_index:row_index + 1]
            quantized = handle.get_tensor(q_key)
            scale = handle.get_tensor(scale_key)
        return crop.squeeze(0), quantized, scale


def build_run_identity(
    inventory: GeometryInventory,
    *,
    model_runtime_identity: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
    run_mode: str,
    model_compute_dtype: str,
) -> tuple[dict[str, Any], str]:
    """Seal the exact expected set, model, code runtime, and numeric contract."""
    if dict(model_runtime_identity) != dict(DEFAULT_SCENE_ROI_DINO_IDENTITY):
        raise DinoSidecarError("DINO runtime identity differs from the pinned identity")
    if run_mode not in ("pilot", "full"):
        raise DinoSidecarError("run_mode must be pilot or full")
    identity = {
        "schema_version": DINO_SIDECAR_RUN_SCHEMA,
        "run_mode": run_mode,
        "geometry_root": str(inventory.geometry_root),
        "dataset_root": str(inventory.dataset_root),
        "geometry_manifest_sha256": inventory.geometry_manifest_sha256,
        "geometry_run_config_sha256": inventory.geometry_run_config_sha256,
        "room_set_sha256": inventory.room_set_sha256,
        "pair_set_sha256": inventory.pair_set_sha256,
        "room_digest_aggregate_sha256": inventory.room_digest_aggregate_sha256,
        "room_count": len(inventory.rooms),
        "pair_count": inventory.pair_count,
        "active_view_count": inventory.active_view_count,
        "train_room_count": inventory.train_room_count,
        "evaluation_room_count": inventory.evaluation_room_count,
        "pair_key_schema": DINO_SIDECAR_PAIR_KEY_SCHEMA,
        "model_runtime_identity": dict(model_runtime_identity),
        "model_compute_dtype": model_compute_dtype,
        "codec_contract": dict(CODEC_CONTRACT),
        "metric_contract": dict(METRIC_CONTRACT),
        "consumer_schema": DINO_SIDECAR_CONSUMER_SCHEMA,
        "runtime_identity": dict(runtime_identity),
    }
    payload = canonical_json_bytes(identity)
    return identity, sha256_bytes(payload)


__all__ = [
    "CODEC_CONTRACT",
    "CROP_GLOBAL_PAYLOAD_BYTES",
    "CROP_IMAGE_SIZE",
    "DINO_SIDECAR_CODEC_SCHEMA",
    "DINO_SIDECAR_CONSUMER_SCHEMA",
    "DINO_SIDECAR_METRIC_SCHEMA",
    "DINO_SIDECAR_ROOM_SCHEMA",
    "DINO_SIDECAR_RUN_SCHEMA",
    "DinoRoomSidecar",
    "DinoSidecarConditionBuilder",
    "DinoSidecarError",
    "FEATURE_DIMENSION",
    "GLOBAL_TOKEN_COUNT",
    "GeometryInventory",
    "GeometryPairSpec",
    "GeometryRoomSpec",
    "METRIC_CONTRACT",
    "MIN_FREE_SPACE_GIB",
    "PATCH_GRID_SIZE",
    "R16_TOKEN_COUNT",
    "SCENE_IMAGE_SIZE",
    "SCENE_MAP_PAYLOAD_BYTES",
    "SCENE_SCALE_PAYLOAD_BYTES",
    "build_geometry_inventory",
    "build_run_identity",
    "canonical_array_sha256",
    "dequantize_scene_map",
    "feature_error_metrics",
    "feature_error_metrics_torch",
    "inventory_summary",
    "load_geometry_room_spec",
    "make_pair_key",
    "quantize_scene_map",
    "sample_scene_map_torch",
    "scene_quantization_diagnostics",
    "sha256_bytes",
    "sha256_file",
    "validate_crop_global_metrics",
    "validate_pair_query_metrics",
    "validate_scene_map_metrics",
]
