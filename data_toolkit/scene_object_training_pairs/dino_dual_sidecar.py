"""Scene-view and per-object crop DINO sidecars for synchronized R16 queries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.scene_roi_provenance import DEFAULT_SCENE_ROI_DINO_IDENTITY
from pixal3d.modules.spatial_control.feature_codec import (
    SpatialFeatureCodecError,
    dequantize_patch_map as _shared_dequantize_patch_map,
    quantize_patch_map as _shared_quantize_patch_map,
    sample_patch_map_torch as _shared_sample_patch_map_torch,
    scene_ndc_to_crop_ndc as _shared_scene_ndc_to_crop_ndc,
)

from .dino_sidecar import (
    CODEC_CONTRACT,
    CROP_IMAGE_SIZE,
    FEATURE_DIMENSION,
    GLOBAL_TOKEN_COUNT,
    METRIC_CONTRACT,
    MIN_FREE_SPACE_GIB,
    R16_TOKEN_COUNT,
    SCENE_IMAGE_SIZE,
    DinoSidecarError,
    GeometryInventory,
    GeometryPairSpec,
    canonical_array_sha256,
    sha256_bytes,
    sha256_file,
)


DUAL_DINO_RUN_SCHEMA = "3dfront-dino-scene-crop-run-v1"
DUAL_DINO_ROOM_SCHEMA = "3dfront-dino-scene-crop-room-v1"
DUAL_DINO_CONSUMER_SCHEMA = "dino-scene-crop-condition-builder-v1"
DUAL_DINO_LAYOUT_SCHEMA = "scene-file-and-per-object-file-v1"
DUAL_DINO_CODEC_SCHEMA = "dino-dual-symmetric-int8-per-map-channel-v1"

SOURCE_SCENE_SIZE = 768
SCENE_PATCH_GRID_SIZE = SCENE_IMAGE_SIZE // 16
CROP_PATCH_GRID_SIZE = CROP_IMAGE_SIZE // 16

SCENE_PATCH_Q_BYTES = SCENE_PATCH_GRID_SIZE ** 2 * FEATURE_DIMENSION
SCENE_PATCH_SCALE_BYTES = FEATURE_DIMENSION * np.dtype(np.float32).itemsize
CROP_PATCH_Q_BYTES = CROP_PATCH_GRID_SIZE ** 2 * FEATURE_DIMENSION
CROP_PATCH_SCALE_BYTES = FEATURE_DIMENSION * np.dtype(np.float32).itemsize
CROP_GLOBAL_BYTES = (
    GLOBAL_TOKEN_COUNT * FEATURE_DIMENSION * np.dtype(np.float16).itemsize
)

DUAL_CODEC_CONTRACT: dict[str, Any] = {
    **CODEC_CONTRACT,
    "schema_version": DUAL_DINO_CODEC_SCHEMA,
    "supported_spatial_shapes": [
        [SCENE_PATCH_GRID_SIZE, SCENE_PATCH_GRID_SIZE],
        [CROP_PATCH_GRID_SIZE, CROP_PATCH_GRID_SIZE],
    ],
}

PROJECTION_CONTRACT: dict[str, Any] = {
    "schema_version": "scene-ndc-to-crop-ndc-v1",
    "source_scene_size": SOURCE_SCENE_SIZE,
    "crop_size": CROP_IMAGE_SIZE,
    "recover_source_pixel": "pixel=((ndc+1)*size/2)-0.5",
    "crop_affine": "crop_pixel=full_to_crop@source_pixel_h",
    "crop_feature_ndc": "2*(crop_pixel+0.5)/crop_size-1",
    "crop_valid": "source_in_camera-and-0<=crop_pixel<crop_size",
    "sampler": "torch.grid_sample-bilinear-zeros-align_corners_false",
}

_SAFETENSOR_DTYPES = {"F16": "float16", "F32": "float32", "I8": "int8"}


@dataclass(frozen=True)
class DualDinoPairTensors:
    """Selective tensors needed to build both R16 rayfill branches."""

    crop_global: torch.Tensor
    scene_patch_q: torch.Tensor
    scene_patch_scale: torch.Tensor
    crop_patch_q: torch.Tensor
    crop_patch_scale: torch.Tensor


@dataclass(frozen=True)
class DualDinoSceneTrainingTensors:
    """Selective scene-rayfill tensors used by the first training ablations."""

    crop_global: torch.Tensor
    scene_patch_q: torch.Tensor
    scene_patch_scale: torch.Tensor


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DinoSidecarError(f"cannot read JSON: {path}") from exc
    if not isinstance(value, dict):
        raise DinoSidecarError(f"JSON root must be an object: {path}")
    return value


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DinoSidecarError(f"{label} must be a lowercase SHA-256")
    return value


def _validate_patch_grid_size(grid_size: int) -> int:
    if isinstance(grid_size, bool) or grid_size not in (
        SCENE_PATCH_GRID_SIZE,
        CROP_PATCH_GRID_SIZE,
    ):
        raise DinoSidecarError("patch grid size must be 64 (scene) or 32 (crop)")
    return grid_size


def _historical_quantize_patch_map(
    value: np.ndarray,
    *,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-channel int8 codec shared by scene and crop maps."""
    size = _validate_patch_grid_size(grid_size)
    array = np.asarray(value)
    expected = (size, size, FEATURE_DIMENSION)
    if array.shape != expected or array.dtype != np.float32:
        raise DinoSidecarError(
            f"patch map must be float32 {expected}, got {array.shape} {array.dtype}"
        )
    if not array.flags.c_contiguous or not np.isfinite(array).all():
        raise DinoSidecarError("patch map must be finite and C-contiguous")
    canonical = np.asarray(array, dtype="<f4", order="C")
    max_abs = np.max(np.abs(canonical), axis=(0, 1)).astype("<f4", copy=False)
    scale = np.ascontiguousarray(max_abs / np.float32(127.0), dtype="<f4")
    scale[max_abs == np.float32(0.0)] = np.float32(1.0)
    quantized = np.ascontiguousarray(
        np.clip(np.rint(canonical / scale[None, None, :]), -127.0, 127.0).astype(
            np.int8
        )
    )
    if bool((quantized == np.int8(-128)).any()):
        raise DinoSidecarError("codec produced forbidden -128")
    if not np.isfinite(scale).all() or not bool((scale > 0).all()):
        raise DinoSidecarError("codec produced an invalid scale")
    return quantized, scale


def _historical_dequantize_patch_map(
    quantized: np.ndarray,
    scale: np.ndarray,
    *,
    grid_size: int,
) -> np.ndarray:
    size = _validate_patch_grid_size(grid_size)
    q = np.asarray(quantized)
    s = np.asarray(scale)
    if q.shape != (size, size, FEATURE_DIMENSION) or q.dtype != np.int8:
        raise DinoSidecarError("quantized patch map shape/dtype mismatch")
    if s.shape != (FEATURE_DIMENSION,) or s.dtype != np.float32:
        raise DinoSidecarError("patch scale shape/dtype mismatch")
    if bool((q == np.int8(-128)).any()):
        raise DinoSidecarError("quantized patch map contains forbidden -128")
    if not np.isfinite(s).all() or not bool((s > 0).all()):
        raise DinoSidecarError("patch scale must be finite and positive")
    return np.ascontiguousarray(
        q.astype("<f4") * np.asarray(s, dtype="<f4")[None, None, :],
        dtype="<f4",
    )


def _historical_scene_ndc_to_crop_ndc(
    scene_queries_ndc: np.ndarray,
    full_to_crop: np.ndarray,
    source_in_camera_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map exact R16 scene queries through the sealed pixel-edge crop affine."""
    queries = np.asarray(scene_queries_ndc, dtype=np.float64)
    affine = np.asarray(full_to_crop, dtype=np.float64)
    source_mask = np.asarray(source_in_camera_mask)
    if queries.shape != (R16_TOKEN_COUNT, 2) or not np.isfinite(queries).all():
        raise DinoSidecarError("scene feature queries must be finite [4096,2]")
    if (
        affine.shape != (3, 3)
        or not np.isfinite(affine).all()
        or not np.allclose(affine[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12)
        or abs(float(np.linalg.det(affine))) < 1e-12
    ):
        raise DinoSidecarError("full_to_crop must be a finite invertible affine")
    if source_mask.shape != (R16_TOKEN_COUNT,) or source_mask.dtype not in (
        np.uint8,
        np.bool_,
    ):
        raise DinoSidecarError("source in-camera mask must be bool/uint8 [4096]")
    source_pixels = (
        (queries + 1.0) * (float(SOURCE_SCENE_SIZE) / 2.0) - 0.5
    )
    source_h = np.concatenate(
        [source_pixels, np.ones((R16_TOKEN_COUNT, 1), dtype=np.float64)],
        axis=1,
    )
    crop_h = source_h @ affine.T
    denominator = crop_h[:, 2]
    safe = np.where(np.abs(denominator) > 1e-12, denominator, 1.0)
    crop_pixels = crop_h[:, :2] / safe[:, None]
    finite = np.isfinite(crop_pixels).all(axis=1) & (np.abs(denominator) > 1e-12)
    inside = (
        finite
        & (crop_pixels[:, 0] >= 0.0)
        & (crop_pixels[:, 0] < float(CROP_IMAGE_SIZE))
        & (crop_pixels[:, 1] >= 0.0)
        & (crop_pixels[:, 1] < float(CROP_IMAGE_SIZE))
    )
    crop_queries = 2.0 * (crop_pixels + 0.5) / float(CROP_IMAGE_SIZE) - 1.0
    crop_queries[~finite] = 0.0
    return (
        np.ascontiguousarray(crop_queries.astype("<f4")),
        np.ascontiguousarray(inside & source_mask.astype(np.bool_)),
    )


def _historical_sample_patch_map_torch(
    patch_map: torch.Tensor,
    feature_queries_ndc: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    grid_size: int,
) -> torch.Tensor:
    """Project either spatial map onto every valid R16 voxel."""
    size = _validate_patch_grid_size(grid_size)
    value = patch_map.unsqueeze(0) if patch_map.ndim == 3 else patch_map
    queries = (
        feature_queries_ndc.unsqueeze(0)
        if feature_queries_ndc.ndim == 2
        else feature_queries_ndc
    )
    mask = valid_mask.unsqueeze(0) if valid_mask.ndim == 1 else valid_mask
    if value.ndim != 4 or tuple(value.shape[1:]) != (
        size,
        size,
        FEATURE_DIMENSION,
    ):
        raise DinoSidecarError("patch map shape does not match its grid size")
    batch = value.shape[0]
    if tuple(queries.shape) != (batch, R16_TOKEN_COUNT, 2):
        raise DinoSidecarError("feature queries must have shape [B,4096,2]")
    if tuple(mask.shape) != (batch, R16_TOKEN_COUNT) or mask.dtype != torch.bool:
        raise DinoSidecarError("valid mask must be bool [B,4096]")
    if not torch.is_floating_point(value) or not torch.is_floating_point(queries):
        raise DinoSidecarError("patch map and queries must be floating point")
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


def _translate_codec_error(operation):
    try:
        return operation()
    except SpatialFeatureCodecError as exc:
        raise DinoSidecarError(str(exc)) from exc


def quantize_patch_map(
    value: np.ndarray,
    *,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _translate_codec_error(
        lambda: _shared_quantize_patch_map(value, grid_size=grid_size)
    )


def dequantize_patch_map(
    quantized: np.ndarray,
    scale: np.ndarray,
    *,
    grid_size: int,
) -> np.ndarray:
    return _translate_codec_error(
        lambda: _shared_dequantize_patch_map(
            quantized, scale, grid_size=grid_size
        )
    )


def scene_ndc_to_crop_ndc(
    scene_queries_ndc: np.ndarray,
    full_to_crop: np.ndarray,
    source_in_camera_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    return _translate_codec_error(
        lambda: _shared_scene_ndc_to_crop_ndc(
            scene_queries_ndc,
            full_to_crop,
            source_in_camera_mask,
            source_scene_size=SOURCE_SCENE_SIZE,
            crop_image_size=CROP_IMAGE_SIZE,
        )
    )


def sample_patch_map_torch(
    patch_map: torch.Tensor,
    feature_queries_ndc: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    grid_size: int,
) -> torch.Tensor:
    return _translate_codec_error(
        lambda: _shared_sample_patch_map_torch(
            patch_map,
            feature_queries_ndc,
            valid_mask,
            grid_size=grid_size,
        )
    )


class DualDinoConditionBuilder(torch.nn.Module):
    """Decode and project scene and amodal-crop maps without online DINO."""

    schema_version = DUAL_DINO_CONSUMER_SCHEMA
    sidecar_conditioning = True

    def forward(
        self,
        tensors: DualDinoPairTensors,
        *,
        scene_queries_ndc: torch.Tensor,
        scene_valid_mask: torch.Tensor,
        crop_queries_ndc: torch.Tensor,
        crop_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = scene_queries_ndc.device

        def decode(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            value = q.unsqueeze(0) if q.ndim == 3 else q
            factor = scale.unsqueeze(0) if scale.ndim == 1 else scale
            return value.to(device=device, dtype=torch.float32) * factor.to(
                device=device, dtype=torch.float32
            )[:, None, None, :]

        scene = decode(tensors.scene_patch_q, tensors.scene_patch_scale)
        crop = decode(tensors.crop_patch_q, tensors.crop_patch_scale)
        scene_projected = sample_patch_map_torch(
            scene,
            scene_queries_ndc.to(device=device, dtype=torch.float32),
            scene_valid_mask.to(device=device, dtype=torch.bool),
            grid_size=SCENE_PATCH_GRID_SIZE,
        )
        crop_projected = sample_patch_map_torch(
            crop,
            crop_queries_ndc.to(device=device, dtype=torch.float32),
            crop_valid_mask.to(device=device, dtype=torch.bool),
            grid_size=CROP_PATCH_GRID_SIZE,
        )
        global_tokens = tensors.crop_global
        if global_tokens.ndim == 2:
            global_tokens = global_tokens.unsqueeze(0)
        if tuple(global_tokens.shape) != (scene.shape[0], GLOBAL_TOKEN_COUNT, FEATURE_DIMENSION):
            raise DinoSidecarError("crop global must be [B,5,1024]")
        return (
            global_tokens.to(device=device, dtype=torch.float32),
            scene_projected,
            crop_projected,
        )


def dual_inventory_summary(inventory: GeometryInventory) -> dict[str, Any]:
    """Exact raw tensor payload and a fail-closed publication upper bound."""
    scene_payload = inventory.active_view_count * (
        SCENE_PATCH_Q_BYTES + SCENE_PATCH_SCALE_BYTES
    )
    crop_payload = inventory.pair_count * (
        CROP_PATCH_Q_BYTES + CROP_PATCH_SCALE_BYTES + CROP_GLOBAL_BYTES
    )
    payload = scene_payload + crop_payload
    return {
        "schema_version": DUAL_DINO_RUN_SCHEMA,
        "geometry_root": str(inventory.geometry_root),
        "dataset_root": str(inventory.dataset_root),
        "room_count": len(inventory.rooms),
        "pair_count": inventory.pair_count,
        "active_view_count": inventory.active_view_count,
        "scene_tensor_payload_bytes": scene_payload,
        "crop_tensor_payload_bytes": crop_payload,
        "tensor_payload_bytes": payload,
        "tensor_payload_gib": payload / 1024 ** 3,
        "conservative_output_upper_bound_bytes": int(payload * 1.10) + 5 * 1024 ** 3,
        "room_set_sha256": inventory.room_set_sha256,
        "pair_set_sha256": inventory.pair_set_sha256,
    }


def build_dual_run_identity(
    inventory: GeometryInventory,
    *,
    model_runtime_identity: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
    run_mode: str,
    model_compute_dtype: str,
) -> tuple[dict[str, Any], str]:
    """Seal the dual layout, codec, projections, model, and exact pair set."""
    if dict(model_runtime_identity) != dict(DEFAULT_SCENE_ROI_DINO_IDENTITY):
        raise DinoSidecarError("DINO runtime identity differs from the pinned identity")
    if run_mode not in ("pilot", "full"):
        raise DinoSidecarError("run_mode must be pilot or full")
    identity = {
        "schema_version": DUAL_DINO_RUN_SCHEMA,
        "layout_schema": DUAL_DINO_LAYOUT_SCHEMA,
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
        "model_runtime_identity": dict(model_runtime_identity),
        "model_compute_dtype": model_compute_dtype,
        "codec_contract": dict(DUAL_CODEC_CONTRACT),
        "metric_contract": dict(METRIC_CONTRACT),
        "projection_contract": dict(PROJECTION_CONTRACT),
        "consumer_schema": DUAL_DINO_CONSUMER_SCHEMA,
        "runtime_identity": dict(runtime_identity),
    }
    return identity, sha256_bytes(canonical_json_bytes(identity))


def _validate_tensor_file(
    path: Path,
    expected_sha256: str,
    schema: Mapping[str, Any],
    *,
    verify_sha256: bool,
) -> None:
    if not path.is_file():
        raise DinoSidecarError(f"sidecar tensor file is missing: {path}")
    if verify_sha256 and sha256_file(path) != _require_sha256(
        expected_sha256, label="tensor file"
    ):
        raise DinoSidecarError(f"sidecar tensor SHA mismatch: {path}")
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(schema):
                raise DinoSidecarError(f"tensor key set mismatch: {path}")
            for key, expected in schema.items():
                if not isinstance(expected, Mapping):
                    raise DinoSidecarError("tensor schema entry must be a mapping")
                tensor_slice = handle.get_slice(key)
                dtype = _SAFETENSOR_DTYPES.get(tensor_slice.get_dtype())
                if (
                    tensor_slice.get_shape() != expected.get("shape")
                    or dtype != expected.get("dtype")
                ):
                    raise DinoSidecarError(f"tensor header mismatch: {path}: {key}")
    except DinoSidecarError:
        raise
    except Exception as exc:
        raise DinoSidecarError(f"cannot inspect tensor file: {path}") from exc


class DualDinoRoomSidecar:
    """Fail-closed reader for `scene/` and per-object DINO feature files."""

    def __init__(
        self,
        room_root: str | Path,
        *,
        expected_run_identity_sha256: str,
        verify_tensor_sha256: bool = True,
    ) -> None:
        self.room_root = Path(room_root).expanduser().resolve()
        self.manifest = _read_json(self.room_root / "manifest.json")
        if self.manifest.get("schema_version") != DUAL_DINO_ROOM_SCHEMA:
            raise DinoSidecarError("dual DINO room schema mismatch")
        if self.manifest.get("complete") is not True:
            raise DinoSidecarError("dual DINO room is incomplete")
        if self.manifest.get("run_identity_sha256") != _require_sha256(
            expected_run_identity_sha256, label="run identity"
        ):
            raise DinoSidecarError("dual DINO run identity mismatch")

        scene_record = self.manifest.get("scene_features")
        if not isinstance(scene_record, Mapping):
            raise DinoSidecarError("scene feature record is missing")
        self.scene_path = self.room_root / "scene" / "features.safetensors"
        _validate_tensor_file(
            self.scene_path,
            str(scene_record.get("sha256")),
            scene_record.get("tensor_schema", {}),
            verify_sha256=verify_tensor_sha256,
        )

        object_records = self.manifest.get("object_features")
        if not isinstance(object_records, Mapping):
            raise DinoSidecarError("object feature table is missing")
        self._objects: dict[str, Mapping[str, Any]] = {}
        for object_id, record in object_records.items():
            if (
                not isinstance(object_id, str)
                or object_id in ("", ".", "..")
                or "/" in object_id
                or not isinstance(record, Mapping)
            ):
                raise DinoSidecarError("unsafe object feature record")
            path = self.room_root / "objects" / object_id / "features.safetensors"
            _validate_tensor_file(
                path,
                str(record.get("sha256")),
                record.get("tensor_schema", {}),
                verify_sha256=verify_tensor_sha256,
            )
            self._objects[object_id] = record

        rows = self.manifest.get("pairs")
        if not isinstance(rows, list):
            raise DinoSidecarError("dual DINO pair table is invalid")
        pair_count = self.manifest.get("pair_count")
        if (
            isinstance(pair_count, bool)
            or not isinstance(pair_count, int)
            or pair_count != len(rows)
        ):
            raise DinoSidecarError("dual DINO pair count is invalid")
        self._pairs: dict[str, Mapping[str, Any]] = {}
        rows_by_object: dict[str, list[tuple[int, str]]] = {
            object_id: [] for object_id in self._objects
        }
        for row in rows:
            if not isinstance(row, Mapping):
                raise DinoSidecarError("dual DINO pair row is invalid")
            key = row.get("pair_key")
            if not isinstance(key, str) or key in self._pairs:
                raise DinoSidecarError("dual DINO pair key is invalid or duplicate")
            object_id = row.get("object_id")
            object_row = row.get("object_row_index")
            if object_id not in self._objects:
                raise DinoSidecarError("dual DINO pair references an unknown object")
            if (
                isinstance(object_row, bool)
                or not isinstance(object_row, int)
                or object_row < 0
            ):
                raise DinoSidecarError("dual DINO object row index is invalid")
            rows_by_object[object_id].append((object_row, key))
            self._pairs[key] = row

        for object_id, record in self._objects.items():
            pair_keys = record.get("pair_keys")
            if not isinstance(pair_keys, list) or any(
                not isinstance(value, str) for value in pair_keys
            ):
                raise DinoSidecarError("object pair-key table is invalid")
            indexed = sorted(rows_by_object[object_id])
            if [index for index, _ in indexed] != list(range(len(pair_keys))):
                raise DinoSidecarError("object row indices are not contiguous and unique")
            if [key for _, key in indexed] != pair_keys:
                raise DinoSidecarError("object row order differs from pair-key table")
            schema = record.get("tensor_schema")
            if not isinstance(schema, Mapping):
                raise DinoSidecarError("object tensor schema is invalid")
            for tensor_name in ("crop_global", "crop_patch_q", "crop_patch_scale"):
                tensor_spec = schema.get(tensor_name)
                if (
                    not isinstance(tensor_spec, Mapping)
                    or not isinstance(tensor_spec.get("shape"), list)
                    or not tensor_spec["shape"]
                    or tensor_spec["shape"][0] != len(pair_keys)
                ):
                    raise DinoSidecarError("object tensor row count differs from pair table")

        active_views = self.manifest.get("active_views")
        if (
            not isinstance(active_views, list)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in active_views)
            or len(set(active_views)) != len(active_views)
        ):
            raise DinoSidecarError("dual DINO active-view table is invalid")
        scene_schema = scene_record.get("tensor_schema")
        if not isinstance(scene_schema, Mapping):
            raise DinoSidecarError("scene tensor schema is invalid")
        expected_scene_keys = {
            key
            for view_index in active_views
            for key in (
                f"scene_patch_q_{view_index:04d}",
                f"scene_patch_scale_{view_index:04d}",
            )
        }
        if set(scene_schema) != expected_scene_keys:
            raise DinoSidecarError("scene tensor keys differ from active-view table")

    def load_pair(
        self,
        pair: GeometryPairSpec,
        *,
        split: str,
        verify_geometry_bytes: bool = True,
    ) -> DualDinoPairTensors:
        """Select one object row and its shared scene-view map."""
        if split not in ("train", "evaluation") or split != pair.split:
            raise DinoSidecarError("requested split differs from geometry pair")
        row = self._pairs.get(pair.pair_key)
        if row is None:
            raise DinoSidecarError("pair is missing from dual DINO room")
        for name, expected in (
            ("scene_id", pair.scene_id),
            ("object_id", pair.object_id),
            ("view_index", pair.view_index),
            ("split", pair.split),
            ("geometry_crop_sha256", pair.crop_sha256),
            ("geometry_condition_sha256", pair.condition_sha256),
        ):
            if row.get(name) != expected:
                raise DinoSidecarError(f"dual DINO pair join mismatch: {name}")
        if verify_geometry_bytes:
            if sha256_file(pair.crop_path) != pair.crop_sha256:
                raise DinoSidecarError("geometry crop bytes drifted")
            if sha256_file(pair.condition_path) != pair.condition_sha256:
                raise DinoSidecarError("geometry condition bytes drifted")
        object_record = self._objects.get(pair.object_id)
        if object_record is None:
            raise DinoSidecarError("pair object feature file is missing")
        object_row = row.get("object_row_index")
        if isinstance(object_row, bool) or not isinstance(object_row, int):
            raise DinoSidecarError("object row index is invalid")
        object_path = self.room_root / "objects" / pair.object_id / "features.safetensors"
        with safe_open(object_path, framework="pt", device="cpu") as handle:
            crop_global = handle.get_slice("crop_global")[object_row:object_row + 1].squeeze(0)
            crop_q = handle.get_slice("crop_patch_q")[object_row:object_row + 1].squeeze(0)
            crop_scale = handle.get_slice("crop_patch_scale")[object_row:object_row + 1].squeeze(0)
        q_key = f"scene_patch_q_{pair.view_index:04d}"
        scale_key = f"scene_patch_scale_{pair.view_index:04d}"
        with safe_open(self.scene_path, framework="pt", device="cpu") as handle:
            scene_q = handle.get_tensor(q_key)
            scene_scale = handle.get_tensor(scale_key)
        return DualDinoPairTensors(
            crop_global=crop_global,
            scene_patch_q=scene_q,
            scene_patch_scale=scene_scale,
            crop_patch_q=crop_q,
            crop_patch_scale=crop_scale,
        )

    def load_scene_training_pair(
        self,
        pair: GeometryPairSpec,
        *,
        split: str,
        verify_geometry_bytes: bool = False,
    ) -> DualDinoSceneTrainingTensors:
        """Read only crop-global and scene-map tensors for scene rayfill."""
        if split not in ("train", "evaluation") or split != pair.split:
            raise DinoSidecarError("requested split differs from geometry pair")
        row = self._pairs.get(pair.pair_key)
        if row is None:
            raise DinoSidecarError("pair is missing from dual DINO room")
        for name, expected in (
            ("scene_id", pair.scene_id),
            ("object_id", pair.object_id),
            ("view_index", pair.view_index),
            ("split", pair.split),
            ("geometry_crop_sha256", pair.crop_sha256),
            ("geometry_condition_sha256", pair.condition_sha256),
        ):
            if row.get(name) != expected:
                raise DinoSidecarError(f"dual DINO pair join mismatch: {name}")
        if verify_geometry_bytes:
            if sha256_file(pair.crop_path) != pair.crop_sha256:
                raise DinoSidecarError("geometry crop bytes drifted")
            if sha256_file(pair.condition_path) != pair.condition_sha256:
                raise DinoSidecarError("geometry condition bytes drifted")

        object_row = row.get("object_row_index")
        if isinstance(object_row, bool) or not isinstance(object_row, int):
            raise DinoSidecarError("object row index is invalid")
        object_path = self.room_root / "objects" / pair.object_id / "features.safetensors"
        with safe_open(object_path, framework="pt", device="cpu") as handle:
            crop_global = handle.get_slice("crop_global")[
                object_row:object_row + 1
            ].squeeze(0)
        with safe_open(self.scene_path, framework="pt", device="cpu") as handle:
            scene_q = handle.get_tensor(f"scene_patch_q_{pair.view_index:04d}")
            scene_scale = handle.get_tensor(
                f"scene_patch_scale_{pair.view_index:04d}"
            )
        return DualDinoSceneTrainingTensors(
            crop_global=crop_global,
            scene_patch_q=scene_q,
            scene_patch_scale=scene_scale,
        )


__all__ = [
    "CROP_PATCH_GRID_SIZE",
    "DUAL_CODEC_CONTRACT",
    "DUAL_DINO_CONSUMER_SCHEMA",
    "DUAL_DINO_LAYOUT_SCHEMA",
    "DUAL_DINO_ROOM_SCHEMA",
    "DUAL_DINO_RUN_SCHEMA",
    "DualDinoConditionBuilder",
    "DualDinoPairTensors",
    "DualDinoSceneTrainingTensors",
    "DualDinoRoomSidecar",
    "PROJECTION_CONTRACT",
    "SCENE_PATCH_GRID_SIZE",
    "SOURCE_SCENE_SIZE",
    "build_dual_run_identity",
    "dequantize_patch_map",
    "dual_inventory_summary",
    "quantize_patch_map",
    "sample_patch_map_torch",
    "scene_ndc_to_crop_ndc",
]
