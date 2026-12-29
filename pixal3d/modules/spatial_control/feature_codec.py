"""Shared scene-DINO codec and R16 projection primitives.

These functions are intentionally trainer- and dataset-independent.  Online
inference and cached training must execute the same numerical operations; a
consumer-specific copy would make a silent train/inference drift too easy.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


FEATURE_DIMENSION = 1024
GLOBAL_TOKEN_COUNT = 5
R16_TOKEN_COUNT = 16 ** 3
SOURCE_SCENE_SIZE = 768
SCENE_PATCH_GRID_SIZE = 64
CROP_PATCH_GRID_SIZE = 32


class SpatialFeatureCodecError(ValueError):
    """Raised when a DINO feature tensor violates the sealed codec schema."""


def _validate_patch_grid_size(grid_size: int) -> int:
    if isinstance(grid_size, bool) or grid_size not in {
        SCENE_PATCH_GRID_SIZE,
        CROP_PATCH_GRID_SIZE,
    }:
        raise SpatialFeatureCodecError(
            "patch grid size must be 64 (scene) or 32 (crop)"
        )
    return grid_size


def quantize_patch_map(
    value: np.ndarray,
    *,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one FP32 map with symmetric per-channel int8 quantization."""
    size = _validate_patch_grid_size(grid_size)
    array = np.asarray(value)
    expected = (size, size, FEATURE_DIMENSION)
    if array.shape != expected or array.dtype != np.float32:
        raise SpatialFeatureCodecError(
            f"patch map must be float32 {expected}, got {array.shape} {array.dtype}"
        )
    if not array.flags.c_contiguous or not np.isfinite(array).all():
        raise SpatialFeatureCodecError("patch map must be finite and C-contiguous")

    canonical = np.asarray(array, dtype="<f4", order="C")
    max_abs = np.max(np.abs(canonical), axis=(0, 1)).astype("<f4", copy=False)
    scale = np.ascontiguousarray(max_abs / np.float32(127.0), dtype="<f4")
    scale[max_abs == np.float32(0.0)] = np.float32(1.0)
    quantized = np.ascontiguousarray(
        np.clip(
            np.rint(canonical / scale[None, None, :]),
            -127.0,
            127.0,
        ).astype(np.int8)
    )
    if bool((quantized == np.int8(-128)).any()):
        raise SpatialFeatureCodecError("codec produced forbidden -128")
    if not np.isfinite(scale).all() or not bool((scale > 0).all()):
        raise SpatialFeatureCodecError("codec produced an invalid scale")
    return quantized, scale


def dequantize_patch_map(
    quantized: np.ndarray,
    scale: np.ndarray,
    *,
    grid_size: int,
) -> np.ndarray:
    """Decode one int8 map to canonical contiguous little-endian FP32."""
    size = _validate_patch_grid_size(grid_size)
    q = np.asarray(quantized)
    s = np.asarray(scale)
    if q.shape != (size, size, FEATURE_DIMENSION) or q.dtype != np.int8:
        raise SpatialFeatureCodecError("quantized patch map shape/dtype mismatch")
    if s.shape != (FEATURE_DIMENSION,) or s.dtype != np.float32:
        raise SpatialFeatureCodecError("patch scale shape/dtype mismatch")
    if bool((q == np.int8(-128)).any()):
        raise SpatialFeatureCodecError("quantized patch map contains forbidden -128")
    if not np.isfinite(s).all() or not bool((s > 0).all()):
        raise SpatialFeatureCodecError(
            "patch scale must be finite and positive"
        )
    return np.ascontiguousarray(
        q.astype("<f4") * np.asarray(s, dtype="<f4")[None, None, :],
        dtype="<f4",
    )


def scene_ndc_to_crop_ndc(
    scene_queries_ndc: np.ndarray,
    full_to_crop: np.ndarray,
    source_in_camera_mask: np.ndarray,
    *,
    source_scene_size: int = SOURCE_SCENE_SIZE,
    crop_image_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Map original-camera R16 queries through a pixel-edge crop affine."""
    queries = np.asarray(scene_queries_ndc, dtype=np.float64)
    affine = np.asarray(full_to_crop, dtype=np.float64)
    source_mask = np.asarray(source_in_camera_mask)
    if queries.shape != (R16_TOKEN_COUNT, 2) or not np.isfinite(queries).all():
        raise SpatialFeatureCodecError(
            "scene feature queries must be finite [4096,2]"
        )
    if (
        affine.shape != (3, 3)
        or not np.isfinite(affine).all()
        or not np.allclose(
            affine[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12
        )
        or abs(float(np.linalg.det(affine))) < 1e-12
    ):
        raise SpatialFeatureCodecError(
            "full_to_crop must be a finite invertible affine"
        )
    if source_mask.shape != (R16_TOKEN_COUNT,) or source_mask.dtype not in (
        np.uint8,
        np.bool_,
    ):
        raise SpatialFeatureCodecError(
            "source in-camera mask must be bool/uint8 [4096]"
        )
    if (
        isinstance(source_scene_size, bool)
        or not isinstance(source_scene_size, int)
        or source_scene_size <= 0
        or isinstance(crop_image_size, bool)
        or not isinstance(crop_image_size, int)
        or crop_image_size <= 0
    ):
        raise SpatialFeatureCodecError("image sizes must be positive integers")

    source_pixels = (
        (queries + 1.0) * (float(source_scene_size) / 2.0) - 0.5
    )
    source_h = np.concatenate(
        [source_pixels, np.ones((R16_TOKEN_COUNT, 1), dtype=np.float64)],
        axis=1,
    )
    crop_h = source_h @ affine.T
    denominator = crop_h[:, 2]
    safe = np.where(np.abs(denominator) > 1e-12, denominator, 1.0)
    crop_pixels = crop_h[:, :2] / safe[:, None]
    finite = np.isfinite(crop_pixels).all(axis=1) & (
        np.abs(denominator) > 1e-12
    )
    inside = (
        finite
        & (crop_pixels[:, 0] >= 0.0)
        & (crop_pixels[:, 0] < float(crop_image_size))
        & (crop_pixels[:, 1] >= 0.0)
        & (crop_pixels[:, 1] < float(crop_image_size))
    )
    crop_queries = (
        2.0 * (crop_pixels + 0.5) / float(crop_image_size) - 1.0
    )
    crop_queries[~finite] = 0.0
    return (
        np.ascontiguousarray(crop_queries.astype("<f4")),
        np.ascontiguousarray(inside & source_mask.astype(np.bool_)),
    )


def sample_patch_map_torch(
    patch_map: torch.Tensor,
    feature_queries_ndc: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    grid_size: int,
) -> torch.Tensor:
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
        raise SpatialFeatureCodecError(
            "patch map shape does not match its grid size"
        )
    batch = value.shape[0]
    if tuple(queries.shape) != (batch, R16_TOKEN_COUNT, 2):
        raise SpatialFeatureCodecError(
            "feature queries must have shape [B,4096,2]"
        )
    if tuple(mask.shape) != (batch, R16_TOKEN_COUNT) or mask.dtype != torch.bool:
        raise SpatialFeatureCodecError("valid mask must be bool [B,4096]")
    if not torch.is_floating_point(value) or not torch.is_floating_point(queries):
        raise SpatialFeatureCodecError(
            "patch map and queries must be floating point"
        )
    if value.device != queries.device or value.device != mask.device:
        raise SpatialFeatureCodecError("sampling inputs must share a device")
    if not bool(torch.isfinite(value).all()) or not bool(
        torch.isfinite(queries).all()
    ):
        raise SpatialFeatureCodecError("sampling inputs must be finite")
    sampled = F.grid_sample(
        value.permute(0, 3, 1, 2),
        queries.to(dtype=value.dtype).reshape(batch, R16_TOKEN_COUNT, 1, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(-1).permute(0, 2, 1)
    return sampled * mask[..., None].to(sampled.dtype)


__all__ = [
    "CROP_PATCH_GRID_SIZE",
    "FEATURE_DIMENSION",
    "GLOBAL_TOKEN_COUNT",
    "R16_TOKEN_COUNT",
    "SCENE_PATCH_GRID_SIZE",
    "SOURCE_SCENE_SIZE",
    "SpatialFeatureCodecError",
    "dequantize_patch_map",
    "quantize_patch_map",
    "sample_patch_map_torch",
    "scene_ndc_to_crop_ndc",
]
