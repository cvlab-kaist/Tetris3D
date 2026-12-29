"""Exact CPU preparation for live original-camera scene conditioning."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from PIL import Image, features as pil_features

from ..modules.spatial_control import (
    AdaptiveSceneGeometry,
    DepthAwareField,
    compute_adaptive_scene_geometry,
    compute_depth_aware_field,
)
from ..utils.adaptive_scene_preprocessing import (
    compute_scene_canvas_affine,
    square_crop_from_mask,
)
from ..utils.scene_roi_image_preprocessing import warp_scene_roi_rgb8
from .contracts import (
    SceneSpatialControlContractError,
    SceneSpatialControlRequest,
    SpatialInferenceSpec,
    canonical_array_sha256,
)


@dataclass(frozen=True)
class PreparedSceneSpatialControl:

    request: SceneSpatialControlRequest
    spec: SpatialInferenceSpec
    scene_rgb_1024: np.ndarray
    crop_rgb_512: np.ndarray
    crop_webp_bytes: bytes
    target_mask: np.ndarray
    canonical_depth: np.ndarray
    crop_box_pixel_edges: np.ndarray
    full_to_crop: np.ndarray
    scene_affine: np.ndarray
    geometry: AdaptiveSceneGeometry
    depth_field: DepthAwareField
    visible_points_world: np.ndarray
    stable_point_ids: np.ndarray
    audit: Mapping[str, object]


def _validate_camera(K: np.ndarray, cam2world: np.ndarray) -> None:
    if not np.isfinite(K).all():
        raise SceneSpatialControlContractError("K must be finite")
    if not np.array_equal(K[2], np.asarray([0.0, 0.0, 1.0])):
        raise SceneSpatialControlContractError("K bottom row must be [0,0,1]")
    if K[0, 1] != 0.0 or K[1, 0] != 0.0:
        raise SceneSpatialControlContractError("K must have zero skew")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise SceneSpatialControlContractError("K focal lengths must be positive")
    if not np.isfinite(cam2world).all() or not np.array_equal(
        cam2world[3], np.asarray([0.0, 0.0, 0.0, 1.0])
    ):
        raise SceneSpatialControlContractError(
            "cam2world must be a finite affine transform"
        )
    rotation = cam2world[:3, :3]
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-8
    ):
        raise SceneSpatialControlContractError(
            "cam2world rotation must be orthonormal"
        )
    if not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-8):
        raise SceneSpatialControlContractError(
            "cam2world rotation must be right-handed (determinant +1)"
        )


def _canonicalize_depth(
    depth: np.ndarray,
    target_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    source_sha = canonical_array_sha256(
        depth, dtype=np.float32, shape=(768, 768)
    )
    finite = np.isfinite(depth)
    negative = finite & (depth < 0)
    infinite = np.isinf(depth)
    positive_subnormal = finite & (depth > 0) & (
        depth < np.finfo(np.float32).tiny
    )
    if bool(negative.any()):
        raise SceneSpatialControlContractError("depth contains negative values")
    if bool(infinite.any()):
        raise SceneSpatialControlContractError("depth contains infinity")
    if bool(positive_subnormal.any()):
        raise SceneSpatialControlContractError(
            "depth contains positive subnormal values"
        )
    valid = finite & (depth >= np.finfo(np.float32).tiny)
    if bool((valid & ~target_mask).any()):
        raise SceneSpatialControlContractError(
            "positive depth exists outside target amodal support"
        )
    if int(valid.sum()) < 64:
        raise SceneSpatialControlContractError(
            "target-visible depth requires at least 64 valid pixels"
        )
    canonical = np.where(valid, depth, np.float32(0.0)).astype("<f4")
    canonical = np.ascontiguousarray(canonical)
    post_sha = hashlib.sha256(canonical.tobytes(order="C")).hexdigest()
    return canonical, {
        "source_canonical_sha256": source_sha,
        "post_invalid_to_positive_zero_sha256": post_sha,
        "valid_pixel_count": int(valid.sum()),
        "nan_pixel_count": int(np.isnan(depth).sum()),
        "zero_pixel_count_after": int((canonical == 0).sum()),
    }


def _encode_decode_crop(crop_rgb: np.ndarray) -> tuple[bytes, np.ndarray]:
    output = io.BytesIO()
    Image.fromarray(crop_rgb, mode="RGB").save(
        output,
        format="WEBP",
        quality=95,
        method=6,
        exact=True,
    )
    payload = output.getvalue()
    with Image.open(io.BytesIO(payload)) as image:
        if image.format != "WEBP" or image.size != (512, 512):
            raise RuntimeError("in-memory WebP crop round trip changed format/size")
        decoded = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return payload, np.ascontiguousarray(decoded)


def _backproject_visible_depth(
    depth: np.ndarray,
    K: np.ndarray,
    cam2world: np.ndarray,
    unit_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, columns = np.nonzero(depth > 0)
    z = depth[rows, columns].astype(np.float64) * np.float64(unit_scale)
    x = (columns.astype(np.float64) + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (rows.astype(np.float64) + 0.5 - K[1, 2]) / K[1, 1] * z
    camera_points = np.stack([x, -y, -z], axis=1)
    world_points = camera_points @ cam2world[:3, :3].T + cam2world[:3, 3]
    pixels = np.stack([columns + 0.5, rows + 0.5], axis=1).astype(np.float64)
    stable_ids = rows.astype(np.int64) * 768 + columns.astype(np.int64)
    return (
        np.ascontiguousarray(world_points),
        np.ascontiguousarray(pixels),
        np.ascontiguousarray(stable_ids),
    )


def prepare_scene_spatial_control_geometry(
    request: SceneSpatialControlRequest,
    spec: SpatialInferenceSpec,
) -> PreparedSceneSpatialControl:
    """Validate raw payloads and build the camera-aligned adaptive R16 cube."""
    if not isinstance(request, SceneSpatialControlRequest):
        raise TypeError("request must be SceneSpatialControlRequest")
    if not isinstance(spec, SpatialInferenceSpec):
        raise TypeError("spec must be SpatialInferenceSpec")
    arrays, producer_manifest = request.validated_arrays_and_manifest()
    scene_rgb = arrays["scene_rgb"]
    rgba = arrays["target_amodal_rgba"]
    K = arrays["K"]
    cam2world = arrays["cam2world"]
    _validate_camera(K, cam2world)

    target_mask = np.ascontiguousarray(rgba[..., 3] > 127)
    if int(target_mask.sum()) < 64:
        raise SceneSpatialControlContractError(
            "target amodal alpha requires at least 64 pixels"
        )
    canonical_depth, depth_audit = _canonicalize_depth(
        arrays["target_visible_depth"], target_mask
    )
    depth_world = np.ascontiguousarray(
        canonical_depth * np.float32(request.semantics.depth_unit_to_world),
        dtype="<f4",
    )
    world_points, pixels, stable_ids = _backproject_visible_depth(
        canonical_depth,
        K,
        cam2world,
        request.semantics.depth_unit_to_world,
    )

    target_rgb = np.ascontiguousarray(rgba[..., :3].copy())
    target_rgb[~target_mask] = 0
    crop_box, full_to_crop = square_crop_from_mask(
        target_mask,
        margin_fraction_per_side=0.10,
        output_size=512,
    )
    crop_lossless_input = warp_scene_roi_rgb8(target_rgb, full_to_crop, 512)
    crop_webp, crop_decoded = _encode_decode_crop(crop_lossless_input)
    decoder_runtime = producer_manifest["decoder_runtime"]
    crop_runtime = {
        "pillow": Image.__version__,
        "libwebp": str(pil_features.version("webp")),
    }
    if crop_runtime != {
        "pillow": decoder_runtime["pillow"],
        "libwebp": decoder_runtime["libwebp"],
    }:
        raise SceneSpatialControlContractError(
            "crop encoder runtime differs from the validated producer runtime"
        )

    scene_affine = compute_scene_canvas_affine(768, 768, 1024, 1024)
    scene_1024 = warp_scene_roi_rgb8(scene_rgb, scene_affine, 1024)

    try:
        geometry = compute_adaptive_scene_geometry(
            intrinsics=K,
            cam2world=cam2world,
            scene_grid_to_world=cam2world,
            crop_box_full=crop_box,
            image_resolution=(768, 768),
            visible_points_world=world_points,
            source_pixel_uv=pixels,
            stable_point_id=stable_ids,
            target_winners=np.ones(len(world_points), dtype=np.bool_),
            roi_valid_support=np.ones(len(world_points), dtype=np.bool_),
            roi_side_multiplier=1.25,
            min_roi_side_world=0.05,
            max_roi_side_world=10.0,
            outlier_filter_mode="none-v1",
            outlier_mad_threshold=3.5,
            z_start_quantile=0.05,
            quantile_method="linear",
            minimum_roi_valid_support=64,
            minimum_post_filter_support=64,
            minimum_containment_inliers=32,
            visible_point_containment_tolerance=1e-5,
            frustum_audit_epsilon_world=1e-9,
            frustum_audit_epsilon_pixels=1e-9,
            visible_support_padding_cells=1.0,
            side_tolerance_world=1e-9,
            front_tolerance_world=1e-5,
        )
    except (ValueError, RuntimeError) as exc:
        raise SceneSpatialControlContractError(
            f"adaptive R16 geometry failed: {exc}"
        ) from exc
    field = (
        compute_depth_aware_field(
            torch.from_numpy(depth_world)[None, None],
            geometry.projection,
            depth_band_radius=1,
        )
        if spec.use_depth
        else DepthAwareField(
            depth_valid_mask=torch.zeros(
                1, 16 ** 3, 1, dtype=torch.bool
            ),
            sampled_depth=torch.zeros(1, 16 ** 3, dtype=torch.float32),
            delta_cells=torch.zeros(1, 16 ** 3, dtype=torch.float32),
        )
    )

    audit = {
        "schema_version": "live-spatial-preprocessing-audit-v1",
        "producer_manifest_sha256": request.producer.run_manifest_sha256,
        "source_array_sha256": {
            name: identity.canonical_sha256
            for name, identity in request.array_identities.items()
        },
        "depth": depth_audit,
        "crop_webp_sha256": hashlib.sha256(crop_webp).hexdigest(),
        "crop_decoded_rgb_sha256": hashlib.sha256(
            crop_decoded.tobytes(order="C")
        ).hexdigest(),
        "scene_rgb_1024_sha256": hashlib.sha256(
            scene_1024.tobytes(order="C")
        ).hexdigest(),
        "decoder_runtime": dict(decoder_runtime),
        "crop_runtime": crop_runtime,
        "crop_runtime_exact_join": True,
        "visible_point_count": len(world_points),
        "roi_side_world": float(geometry.roi_side_world),
        "z_start_camera": float(geometry.z_start_camera),
        "in_camera_voxel_count": int(geometry.projection.in_camera.sum()),
        "depth_valid_voxel_count": int(field.depth_valid_mask.sum()),
        "frustum_containment_policy": "audit_only_v1",
        "visible_point_containment_policy": "hard_v1",
        "flatten_order": "xyz-z-fastest-v1",
    }
    return PreparedSceneSpatialControl(
        request=request,
        spec=spec,
        scene_rgb_1024=scene_1024,
        crop_rgb_512=crop_decoded,
        crop_webp_bytes=crop_webp,
        target_mask=target_mask,
        canonical_depth=depth_world,
        crop_box_pixel_edges=np.ascontiguousarray(crop_box),
        full_to_crop=np.ascontiguousarray(full_to_crop),
        scene_affine=np.ascontiguousarray(scene_affine),
        geometry=geometry,
        depth_field=field,
        visible_points_world=world_points,
        stable_point_ids=stable_ids,
        audit=audit,
    )


__all__ = [
    "PreparedSceneSpatialControl",
    "prepare_scene_spatial_control_geometry",
]
