"""Trainer-independent construction of the six/seven-key spatial condition."""

from __future__ import annotations

from typing import Mapping, Optional

import torch

from ..conditionwise_cfg import CFG_ALL_CONDITIONS
from .config import SPATIAL_CONDITION_KEYS, SpatialControlSpec
from .depth_aware_field import (
    DepthAwareField,
    compute_depth_aware_field,
    empty_depth_aware_field,
    materialize_cached_depth_aware_field,
)
from .projection_geometry import ProjectionGeometry


def resolve_spatial_spec(config) -> SpatialControlSpec:
    """Normalize either a spec, full config, or spatial-control mapping."""
    if isinstance(config, SpatialControlSpec):
        return config
    if isinstance(config, Mapping) and "spatial_control" in config:
        return SpatialControlSpec.from_mapping(config["spatial_control"])
    return SpatialControlSpec.from_mapping(config)


def build_spatial_control_condition_with_field(
    global_features: torch.Tensor,
    projected_features: torch.Tensor,
    projection_geometry: ProjectionGeometry,
    *,
    depth: Optional[torch.Tensor],
    cached_sampled_depth: Optional[torch.Tensor] = None,
    cached_depth_delta_cells: Optional[torch.Tensor] = None,
    cached_depth_support_mask: Optional[torch.Tensor] = None,
    runtime_visible_depth_support_mask: Optional[torch.Tensor] = None,
    preoccupied_mask: Optional[torch.Tensor],
    preoccupied_surface_normal: Optional[torch.Tensor] = None,
    global_image_valid_weight: Optional[torch.Tensor] = None,
    image_valid_weight: Optional[torch.Tensor] = None,
    config=None,
):
    """Build positive/negative CFG tensors plus auditable depth evidence."""
    spec = resolve_spatial_spec(config)
    if not isinstance(global_features, torch.Tensor) or global_features.ndim != 3:
        raise ValueError("global_features must have shape [B, M, C_global]")
    if (
        not isinstance(projected_features, torch.Tensor)
        or projected_features.ndim != 3
    ):
        raise ValueError("projected_features must have shape [B, R^3, C_proj]")
    batch_size = global_features.shape[0]
    token_count = projection_geometry.grid_resolution ** 3
    if projected_features.shape[:2] != (batch_size, token_count):
        raise ValueError(
            "projected_features batch/grid shape does not match geometry"
        )
    if projection_geometry.batch_size != batch_size:
        raise ValueError("global_features batch size does not match geometry")
    if global_features.device != projected_features.device:
        raise ValueError("global_features and projected_features must share a device")
    if projected_features.device != projection_geometry.grid_depth.device:
        raise ValueError(
            "projected_features and projection geometry must share a device"
        )

    cached_depth_values = (
        cached_sampled_depth,
        cached_depth_delta_cells,
        cached_depth_support_mask,
    )
    has_cached_depth = any(value is not None for value in cached_depth_values)
    if has_cached_depth and not all(value is not None for value in cached_depth_values):
        raise ValueError("cached depth evidence must be supplied as one complete tuple")
    if runtime_visible_depth_support_mask is not None:
        expected_gate_shape = (batch_size, token_count)
        if not has_cached_depth or not spec.use_depth:
            raise ValueError(
                "runtime visible-depth support requires enabled cached depth"
            )
        if not isinstance(runtime_visible_depth_support_mask, torch.Tensor):
            raise TypeError(
                "runtime_visible_depth_support_mask must be a torch.Tensor"
            )
        if tuple(runtime_visible_depth_support_mask.shape) != expected_gate_shape:
            raise ValueError(
                "runtime_visible_depth_support_mask must have shape "
                f"{expected_gate_shape}"
            )
        if runtime_visible_depth_support_mask.dtype != torch.bool:
            raise TypeError("runtime_visible_depth_support_mask must be bool")
        if runtime_visible_depth_support_mask.device != projected_features.device:
            raise ValueError(
                "runtime visible-depth support and projected features must "
                "share a device"
            )
        assert cached_depth_support_mask is not None
        if bool(
            (
                runtime_visible_depth_support_mask
                & ~cached_depth_support_mask.bool()
            ).any()
        ):
            raise ValueError(
                "runtime visible-depth support must be a cached-support subset"
            )
    if spec.use_depth and has_cached_depth:
        field = materialize_cached_depth_aware_field(
            cached_sampled_depth,
            cached_depth_delta_cells,
            cached_depth_support_mask,
            projection_geometry,
            depth_band_radius=spec.depth_band_radius,
        )
    elif spec.use_depth:
        if depth is None:
            raise ValueError("depth is required without cached depth evidence")
        field = compute_depth_aware_field(
            depth,
            projection_geometry,
            depth_band_radius=spec.depth_band_radius,
        )
    else:
        field = empty_depth_aware_field(projection_geometry)

    if runtime_visible_depth_support_mask is not None:
        field = DepthAwareField(
            depth_valid_mask=(
                field.depth_valid_mask
                & runtime_visible_depth_support_mask[..., None]
            ),
            sampled_depth=field.sampled_depth,
            delta_cells=field.delta_cells,
        )

    resolution = projection_geometry.grid_resolution
    expected_occupancy_shape = (batch_size, resolution, resolution, resolution)
    expected_normal_shape = (*expected_occupancy_shape, 3)
    if preoccupied_mask is not None:
        if not isinstance(preoccupied_mask, torch.Tensor):
            raise TypeError("preoccupied_mask must be a torch.Tensor")
        if preoccupied_mask.shape != expected_occupancy_shape:
            raise ValueError(
                "preoccupied_mask must have shape "
                f"{expected_occupancy_shape} in x/y/z order"
            )
        if preoccupied_mask.dtype != torch.bool:
            raise TypeError("preoccupied_mask must be bool")
        if preoccupied_mask.device != projected_features.device:
            raise ValueError(
                "preoccupied_mask and projected_features must share a device"
            )
    if preoccupied_surface_normal is not None:
        if not isinstance(preoccupied_surface_normal, torch.Tensor):
            raise TypeError("preoccupied_surface_normal must be a torch.Tensor")
        if preoccupied_surface_normal.shape != expected_normal_shape:
            raise ValueError(
                "preoccupied_surface_normal must have shape "
                f"{expected_normal_shape} in x/y/z/vector order"
            )
        if not torch.is_floating_point(preoccupied_surface_normal):
            raise TypeError("preoccupied_surface_normal must be floating point")
        if preoccupied_surface_normal.device != projected_features.device:
            raise ValueError(
                "preoccupied_surface_normal and projected_features must share a device"
            )

    if spec.use_occupancy:
        if preoccupied_mask is None:
            raise ValueError("preoccupied_mask is required when use_occupancy=True")
        if preoccupied_surface_normal is None:
            raise ValueError(
                "preoccupied_surface_normal is required when use_occupancy=True"
            )
        if not bool(torch.isfinite(preoccupied_surface_normal).all()):
            raise ValueError("preoccupied_surface_normal must be finite")
        if bool(
            (
                torch.linalg.vector_norm(
                    preoccupied_surface_normal.float(), dim=-1
                )
                > 1.0001
            ).any()
        ):
            raise ValueError(
                "preoccupied_surface_normal magnitude cannot exceed one"
            )
        if bool(
            (preoccupied_surface_normal[~preoccupied_mask].float().abs() > 0).any()
        ):
            raise ValueError(
                "preoccupied_surface_normal must be zero outside preoccupied_mask"
            )
        occupied_flat = preoccupied_mask.reshape(batch_size, token_count, 1)
        occupied_normal_flat = preoccupied_surface_normal.reshape(
            batch_size, token_count, 3
        )
    else:
        occupied_flat = torch.zeros(
            batch_size,
            token_count,
            1,
            dtype=torch.bool,
            device=projected_features.device,
        )
        occupied_normal_flat = torch.zeros(
            batch_size,
            token_count,
            3,
            dtype=projected_features.dtype,
            device=projected_features.device,
        )

    if spec.use_rayfill:
        ray_flat = projection_geometry.in_camera.reshape(
            batch_size, token_count, 1
        ).bool()
    else:
        ray_flat = torch.zeros(
            batch_size,
            token_count,
            1,
            dtype=torch.bool,
            device=projected_features.device,
        )

    expected_global_weight_shape = (*global_features.shape[:2], 1)
    if global_image_valid_weight is not None:
        if (
            not isinstance(global_image_valid_weight, torch.Tensor)
            or tuple(global_image_valid_weight.shape)
            != expected_global_weight_shape
            or not torch.is_floating_point(global_image_valid_weight)
            or global_image_valid_weight.device != global_features.device
        ):
            raise ValueError(
                "global_image_valid_weight must be floating [B,M,1] on the "
                "global-feature device"
            )
        global_valid_flat = global_image_valid_weight.float()
        if (
            not bool(torch.isfinite(global_valid_flat).all())
            or bool(((global_valid_flat < 0) | (global_valid_flat > 1)).any())
        ):
            raise ValueError(
                "global_image_valid_weight must be finite in [0,1]"
            )
    else:
        global_valid_flat = None

    expected_weight_shape = (batch_size, token_count, 1)
    if image_valid_weight is not None:
        if not isinstance(image_valid_weight, torch.Tensor):
            raise TypeError("image_valid_weight must be a torch.Tensor")
        if image_valid_weight.shape != expected_weight_shape:
            raise ValueError(
                "image_valid_weight must have shape "
                f"{expected_weight_shape}"
            )
        if not torch.is_floating_point(image_valid_weight):
            raise TypeError("image_valid_weight must be floating point")
        if image_valid_weight.device != projected_features.device:
            raise ValueError(
                "image_valid_weight and projected_features must share a device"
            )
    if spec.occlusion_null_capability == "none":
        if image_valid_weight is not None or global_valid_flat is not None:
            raise ValueError(
                "legacy occlusion-null capability cannot accept "
                "image validity weights"
            )
        valid_flat = None
    else:
        if image_valid_weight is None:
            raise ValueError(
                "image_valid_weight is required by the null-mixing ABI"
            )
        valid_flat = image_valid_weight.float()
        if (
            not bool(torch.isfinite(valid_flat).all())
            or bool(((valid_flat < 0) | (valid_flat > 1)).any())
        ):
            raise ValueError("image_valid_weight must be finite in [0,1]")
        if bool((valid_flat > ray_flat.to(valid_flat.dtype)).any()):
            raise ValueError(
                "image_valid_weight must be zero outside ray_valid_mask"
            )
        if spec.occlusion_feature_mode == "masked_null_mix":
            pass
        else:
            expected_off = ray_flat.to(valid_flat.dtype)
            if not bool(torch.equal(valid_flat, expected_off)):
                raise ValueError(
                    "runtime-off image_valid_weight must equal ray_valid_mask"
                )
    if spec.occlusion_null_capability == "masked_null_mix_v2":
        if global_valid_flat is not None:
            raise ValueError(
                "v2 null-mixing ABI cannot accept global_image_valid_weight"
            )
    elif spec.occlusion_null_capability == "masked_null_mix_v3":
        if global_valid_flat is None:
            raise ValueError(
                "global_image_valid_weight is required by the v3 null-mixing ABI"
            )
        if spec.occlusion_feature_mode != "masked_null_mix" and not bool(
            torch.equal(
                global_valid_flat,
                torch.ones_like(global_valid_flat),
            )
        ):
            raise ValueError(
                "runtime-off global_image_valid_weight must be all ones"
            )

    values = {"global": global_features}
    negative_values = {"global": torch.zeros_like(global_features)}
    if global_valid_flat is not None:
        values["global_image_valid_weight"] = global_valid_flat.to(
            global_features.dtype
        )
        negative_values["global_image_valid_weight"] = torch.ones_like(
            global_valid_flat, dtype=global_features.dtype
        )
    values.update({
        "proj": projected_features,
        "depth_valid_mask": field.depth_valid_mask,
        "ray_valid_mask": ray_flat,
        "preoccupied_mask": occupied_flat,
    })
    if spec.cfg_conditioning_mode == CFG_ALL_CONDITIONS:
        values["occupied_embedding_valid_mask"] = occupied_flat.clone()
    values["preoccupied_surface_normal"] = occupied_normal_flat
    if spec.cfg_conditioning_mode == CFG_ALL_CONDITIONS:
        values["occupied_normal_valid_mask"] = occupied_flat.clone()

        negative_values.update({
            "proj": torch.zeros_like(projected_features),
            "depth_valid_mask": torch.zeros_like(field.depth_valid_mask),
            "ray_valid_mask": torch.zeros_like(ray_flat),
            "preoccupied_mask": torch.zeros_like(occupied_flat),
            "occupied_embedding_valid_mask": torch.zeros_like(occupied_flat),
            "preoccupied_surface_normal": torch.zeros_like(occupied_normal_flat),
            "occupied_normal_valid_mask": torch.zeros_like(occupied_flat),
        })
    else:
        negative_values.update({
            "proj": torch.zeros_like(projected_features),
            "depth_valid_mask": field.depth_valid_mask,
            "ray_valid_mask": ray_flat,
            "preoccupied_mask": occupied_flat,
            "preoccupied_surface_normal": occupied_normal_flat,
        })
    if valid_flat is not None:
        values["image_valid_weight"] = valid_flat.to(projected_features.dtype)
        negative_values["image_valid_weight"] = ray_flat.to(
            device=projected_features.device,
            dtype=projected_features.dtype,
        )
    if tuple(values) != spec.condition_keys or tuple(negative_values) != (
        spec.condition_keys
    ):
        raise RuntimeError("spatial condition key order drifted from canonical ABI")
    return values, negative_values, field


def build_spatial_control_condition(
    global_features: torch.Tensor,
    projected_features: torch.Tensor,
    projection_geometry: ProjectionGeometry,
    *,
    depth: Optional[torch.Tensor],
    preoccupied_mask: Optional[torch.Tensor] = None,
    preoccupied_surface_normal: Optional[torch.Tensor] = None,
    global_image_valid_weight: Optional[torch.Tensor] = None,
    image_valid_weight: Optional[torch.Tensor] = None,
    config=None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build the ordered positive/negative condition dictionaries."""
    cond, neg_cond, _ = build_spatial_control_condition_with_field(
        global_features,
        projected_features,
        projection_geometry,
        depth=depth,
        preoccupied_mask=preoccupied_mask,
        preoccupied_surface_normal=preoccupied_surface_normal,
        global_image_valid_weight=global_image_valid_weight,
        image_valid_weight=image_valid_weight,
        config={} if config is None else config,
    )
    return cond, neg_cond


__all__ = [
    "build_spatial_control_condition",
    "build_spatial_control_condition_with_field",
    "resolve_spatial_spec",
]
