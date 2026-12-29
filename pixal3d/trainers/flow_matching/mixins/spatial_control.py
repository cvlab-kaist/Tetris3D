"""Tensor-only builders and validation for spatial depth/ray control."""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Optional

import torch

from ....modules.spatial_control import (
    ProjectionFinetunePolicy,
    ProjectionGeometry,
    SPATIAL_CONTROL_MODE,
    SpatialControlSpec,
    compute_depth_aware_field,
    empty_depth_aware_field,
    materialize_cached_depth_aware_field,
)
from ....modules.spatial_control.condition_builder import (
    build_spatial_control_condition_with_field as _shared_build_spatial_control_condition_with_field,
    resolve_spatial_spec as _shared_resolve_spatial_spec,
)
from ....modules.spatial_control.state_validation import (
    state_schema_sha256,
    validate_strict_state_dict as _shared_validate_strict_state_dict,
)


def _legacy_resolve_spatial_spec(config) -> SpatialControlSpec:
    if isinstance(config, SpatialControlSpec):
        return config
    if isinstance(config, Mapping) and "spatial_control" in config:
        return SpatialControlSpec.from_mapping(config["spatial_control"])
    return SpatialControlSpec.from_mapping(config)


def _legacy_build_spatial_control_condition_with_field(
    global_features: torch.Tensor,
    projected_features: torch.Tensor,
    projection_geometry: ProjectionGeometry,
    *,
    depth: Optional[torch.Tensor],
    cached_sampled_depth: Optional[torch.Tensor] = None,
    cached_depth_delta_cells: Optional[torch.Tensor] = None,
    cached_depth_support_mask: Optional[torch.Tensor] = None,
    preoccupied_mask: Optional[torch.Tensor],
    preoccupied_surface_normal: Optional[torch.Tensor] = None,
    config=None,
):
    spec = _legacy_resolve_spatial_spec(config)
    if not isinstance(global_features, torch.Tensor) or global_features.ndim != 3:
        raise ValueError("global_features must have shape [B, M, C_global]")
    if not isinstance(projected_features, torch.Tensor) or projected_features.ndim != 3:
        raise ValueError("projected_features must have shape [B, R^3, C_proj]")
    batch_size = global_features.shape[0]
    token_count = projection_geometry.grid_resolution ** 3
    if projected_features.shape[:2] != (batch_size, token_count):
        raise ValueError("projected_features batch/grid shape does not match geometry")
    if projection_geometry.batch_size != batch_size:
        raise ValueError("global_features batch size does not match geometry")
    if global_features.device != projected_features.device:
        raise ValueError("global_features and projected_features must share a device")
    if projected_features.device != projection_geometry.grid_depth.device:
        raise ValueError("projected_features and projection geometry must share a device")

    cached_depth_values = (
        cached_sampled_depth,
        cached_depth_delta_cells,
        cached_depth_support_mask,
    )
    has_cached_depth = any(value is not None for value in cached_depth_values)
    if has_cached_depth and not all(value is not None for value in cached_depth_values):
        raise ValueError("cached depth evidence must be supplied as one complete tuple")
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
            raise ValueError("preoccupied_mask and projected_features must share a device")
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
            (
                preoccupied_surface_normal[
                    ~preoccupied_mask
                ].float().abs()
                > 0
            ).any()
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

    cond = {
        "global": global_features,
        "proj": projected_features,
        "depth_valid_mask": field.depth_valid_mask,
        "ray_valid_mask": ray_flat,
        "preoccupied_mask": occupied_flat,
        "preoccupied_surface_normal": occupied_normal_flat,
    }
    neg_cond = {
        "global": torch.zeros_like(global_features),
        "proj": torch.zeros_like(projected_features),
        "depth_valid_mask": field.depth_valid_mask,
        "ray_valid_mask": ray_flat,
        "preoccupied_mask": occupied_flat,
        "preoccupied_surface_normal": occupied_normal_flat,
    }
    return cond, neg_cond, field


def build_spatial_control_condition(
    global_features: torch.Tensor,
    projected_features: torch.Tensor,
    projection_geometry: ProjectionGeometry,
    *,
    depth: torch.Tensor,
    preoccupied_mask: Optional[torch.Tensor] = None,
    preoccupied_surface_normal: Optional[torch.Tensor] = None,
    config=None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build the ordered positive/negative spatial condition dictionaries."""
    cond, neg_cond, _ = _shared_build_spatial_control_condition_with_field(
        global_features,
        projected_features,
        projection_geometry,
        depth=depth,
        preoccupied_mask=preoccupied_mask,
        preoccupied_surface_normal=preoccupied_surface_normal,
        config={} if config is None else config,
    )
    return cond, neg_cond


def validate_spatial_control_setup(
    denoiser,
    conditioner,
    *,
    effective_mode: str,
    spatial_spec: SpatialControlSpec,
) -> dict[str, int]:
    """Fail before DDP/optimizer when model and conditioner contracts drift."""
    if effective_mode != SPATIAL_CONTROL_MODE:
        raise ValueError("Spatial validator requires effective mode 'spatial_control'")
    if getattr(denoiser, "image_attn_mode", None) != effective_mode:
        raise ValueError("Conditioner and denoiser image_attn_mode do not match")
    if getattr(denoiser, "spatial_control_spec", None) != spatial_spec:
        raise ValueError("Conditioner and denoiser spatial-control specs do not match")

    grid_resolution = getattr(conditioner, "grid_resolution", None)
    if grid_resolution is None:
        raise ValueError("Spatial conditioner must expose grid_resolution")
    if int(getattr(denoiser, "resolution", -1)) != int(grid_resolution):
        raise ValueError("Denoiser resolution and conditioner grid_resolution do not match")
    proj_channels = getattr(conditioner, "proj_channels", None)
    if proj_channels is None:
        raise ValueError("Spatial conditioner must expose proj_channels")

    blocks = getattr(denoiser, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise ValueError("Spatial denoiser must contain attention blocks")
    for index, block in enumerate(blocks):
        attention = getattr(block, "cross_attn", None)
        if attention is None or attention.__class__.__name__ != "SpatialControlProjectAttention":
            raise ValueError(f"Denoiser block {index} is not spatial-control attention")
        if attention.proj_linear.in_features != int(proj_channels):
            raise ValueError(f"Block {index} proj_linear input width does not match conditioner")
        if attention.adapter.in_proj.in_features != int(proj_channels):
            raise ValueError(f"Block {index} adapter input width does not match conditioner")
        has_occupied_embedding = attention.occupied_embedding is not None
        has_occupied_gate = attention.occupied_gate is not None
        has_occupied_normal_proj = attention.occupied_normal_proj is not None
        has_occupied_normal_gate = attention.occupied_normal_gate is not None
        if (
            has_occupied_embedding != spatial_spec.use_occupancy
            or has_occupied_gate != spatial_spec.use_occupancy
            or has_occupied_normal_proj != spatial_spec.use_occupancy
            or has_occupied_normal_gate != spatial_spec.use_occupancy
        ):
            raise ValueError(f"Block {index} occupancy parameters do not match config")
        if attention.depth_feature_mode != spatial_spec.depth_feature_mode:
            raise ValueError(f"Block {index} depth feature mode does not match config")
        if attention.use_rayfill != spatial_spec.use_rayfill:
            raise ValueError(f"Block {index} rayfill flag does not match config")
        if attention.use_depth != spatial_spec.use_depth:
            raise ValueError(f"Block {index} depth flag does not match config")
        if (
            attention.occlusion_null_capability
            != spatial_spec.occlusion_null_capability
            or attention.occlusion_feature_mode
            != spatial_spec.occlusion_feature_mode
            or tuple(attention.condition_keys) != spatial_spec.condition_keys
        ):
            raise ValueError(
                f"Block {index} occlusion-null topology does not match config"
            )
        has_occlusion_null = attention.occlusion_null_embedding is not None
        expected_occlusion_null = (
            spatial_spec.occlusion_null_capability
            in {"masked_null_mix_v2", "masked_null_mix_v3"}
        )
        if has_occlusion_null != expected_occlusion_null:
            raise ValueError(
                f"Block {index} occlusion-null parameter does not match config"
            )
        if has_occlusion_null:
            if attention.occlusion_null_embedding.dtype != torch.float32:
                raise ValueError(
                    f"Block {index} occlusion-null parameter must remain FP32"
                )
            if attention.occlusion_null_embedding.ndim != 1 or (
                attention.occlusion_null_embedding.shape[0] != int(proj_channels)
            ):
                raise ValueError(
                    f"Block {index} occlusion-null width does not match conditioner"
                )
        has_depth_embedding = attention.depth_embedding is not None
        has_depth_gate = attention.depth_gate is not None
        expected_depth_parameters = (
            spatial_spec.use_depth
            and spatial_spec.depth_feature_mode == "embedding"
        )
        if (
            has_depth_embedding != expected_depth_parameters
            or has_depth_gate != expected_depth_parameters
        ):
            raise ValueError(f"Block {index} depth parameters do not match config")
    return {
        "grid_resolution": int(grid_resolution),
        "proj_channels": int(proj_channels),
        "num_blocks": len(blocks),
    }


_SPATIAL_ONLY_KEY_PARTS = (
    ".cross_attn.adapter.in_proj.",
    ".cross_attn.adapter.out_proj.",
    ".cross_attn.adapter_gate",
    ".cross_attn.depth_embedding",
    ".cross_attn.depth_gate",
    ".cross_attn.occupied_embedding",
    ".cross_attn.occupied_gate",
    ".cross_attn.occupied_normal_proj.",
    ".cross_attn.occupied_normal_gate",
    ".cross_attn.occlusion_null_embedding",
)


def _is_spatial_only_key(key: str) -> bool:
    return any(part in key for part in _SPATIAL_ONLY_KEY_PARTS)


def _is_projection_weight(key: str) -> bool:
    return key.endswith(".cross_attn.proj_linear.weight")


def _is_projection_bias(key: str) -> bool:
    return key.endswith(".cross_attn.proj_linear.bias")


def _require_exact_projection_weight(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    key: str,
) -> torch.Tensor:
    """Accept a legacy projection weight only when its shape is unchanged."""
    if source.shape == target.shape:
        return source
    raise RuntimeError(
        f"Spatial-control projection migration requires an exact shape for {key}: "
        f"{tuple(source.shape)} vs {tuple(target.shape)}"
    )


_OCCUPANCY_PARAMETER_SUFFIXES = (
    ".cross_attn.occupied_embedding",
    ".cross_attn.occupied_gate",
    ".cross_attn.occupied_normal_proj.weight",
    ".cross_attn.occupied_normal_gate",
)
_OCCUPANCY_GATE_SUFFIXES = (
    ".cross_attn.occupied_gate",
    ".cross_attn.occupied_normal_gate",
)


def _occupancy_parameter_prefix(key: str) -> Optional[str]:
    """Return the transformer-block prefix for one exact occupancy parameter."""
    for suffix in _OCCUPANCY_PARAMETER_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


def _prepare_spatial_add_occupancy_v1(
    checkpoint: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    migration_report: Optional[MutableMapping[str, Any]],
) -> dict[str, torch.Tensor]:
    """Add only the zero-gated occupancy topology to a trained spatial state."""
    source_keys = set(checkpoint)
    target_keys = set(target_state)
    unexpected = source_keys - target_keys
    if unexpected:
        raise RuntimeError(
            "spatial_add_occupancy_v1 rejected unexpected checkpoint keys: "
            f"{sorted(unexpected)}"
        )

    occupancy_keys = {
        key for key in target_keys if _occupancy_parameter_prefix(key) is not None
    }
    block_prefixes = sorted(
        {_occupancy_parameter_prefix(key) for key in occupancy_keys}
    )
    if not block_prefixes:
        raise RuntimeError(
            "spatial_add_occupancy_v1 target has no occupancy parameters"
        )
    expected_occupancy_keys = {
        prefix + suffix
        for prefix in block_prefixes
        for suffix in _OCCUPANCY_PARAMETER_SUFFIXES
    }
    if occupancy_keys != expected_occupancy_keys:
        raise RuntimeError(
            "spatial_add_occupancy_v1 target occupancy topology is incomplete: "
            f"missing={sorted(expected_occupancy_keys - occupancy_keys)}, "
            f"unexpected={sorted(occupancy_keys - expected_occupancy_keys)}"
        )

    source_occupancy = source_keys & occupancy_keys
    if source_occupancy:
        raise RuntimeError(
            "spatial_add_occupancy_v1 requires an occupancy-disabled source; "
            f"found occupancy keys: {sorted(source_occupancy)}"
        )
    missing = target_keys - source_keys
    if missing != occupancy_keys:
        raise RuntimeError(
            "spatial_add_occupancy_v1 permits only the complete occupancy key set; "
            f"non_occupancy_missing={sorted(missing - occupancy_keys)}, "
            f"occupancy_not_missing={sorted(occupancy_keys - missing)}"
        )

    mismatched_shapes = {}
    mismatched_dtypes = {}
    non_tensors = []
    for key in sorted(source_keys):
        source = checkpoint[key]
        target = target_state[key]
        if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor):
            non_tensors.append(key)
            continue
        if source.shape != target.shape:
            mismatched_shapes[key] = (tuple(source.shape), tuple(target.shape))
        if source.dtype != target.dtype:
            mismatched_dtypes[key] = (str(source.dtype), str(target.dtype))
    if non_tensors:
        raise RuntimeError(
            "spatial_add_occupancy_v1 contains non-tensor shared state: "
            f"{non_tensors}"
        )
    if mismatched_shapes:
        raise RuntimeError(
            "spatial_add_occupancy_v1 shared shape mismatch: "
            f"{mismatched_shapes}"
        )
    if mismatched_dtypes:
        raise RuntimeError(
            "spatial_add_occupancy_v1 shared dtype mismatch: "
            f"{mismatched_dtypes}"
        )

    gate_keys = sorted(
        key
        for key in occupancy_keys
        if key.endswith(_OCCUPANCY_GATE_SUFFIXES)
    )
    basis_keys = sorted(occupancy_keys - set(gate_keys))
    invalid_gates = [
        key
        for key in gate_keys
        if target_state[key].shape != torch.Size([])
        or int(torch.count_nonzero(target_state[key]).item()) != 0
    ]
    if invalid_gates:
        raise RuntimeError(
            "spatial_add_occupancy_v1 requires exact-zero scalar gates: "
            f"{invalid_gates}"
        )
    invalid_bases = [
        key
        for key in basis_keys
        if not bool(torch.isfinite(target_state[key]).all().item())
        or int(torch.count_nonzero(target_state[key]).item()) == 0
    ]
    if invalid_bases:
        raise RuntimeError(
            "spatial_add_occupancy_v1 requires finite nonzero random bases: "
            f"{invalid_bases}"
        )

    result = dict(checkpoint)
    for key in sorted(occupancy_keys):
        result[key] = target_state[key]

    if migration_report is not None:
        migration_report.clear()
        migration_report.update(
            {
                "schema_version": "spatial-checkpoint-migration-report-v1",
                "mode": "spatial_add_occupancy_v1",
                "source_key_count": len(source_keys),
                "target_key_count": len(target_keys),
                "shared_key_count": len(source_keys),
                "initialized_key_count": len(occupancy_keys),
                "transformer_block_count": len(block_prefixes),
                "initialized_keys": sorted(occupancy_keys),
                "zero_gate_keys": gate_keys,
                "random_basis_keys": basis_keys,
                "source_state_schema_sha256": state_schema_sha256(checkpoint),
                "target_state_schema_sha256": state_schema_sha256(target_state),
            }
        )
    return result


_OCCLUSION_NULL_SUFFIX = ".cross_attn.occlusion_null_embedding"


def _is_occlusion_null_key(key: str) -> bool:
    """Recognize full-model and isolated-module null parameter names."""
    return key == "occlusion_null_embedding" or key.endswith(
        _OCCLUSION_NULL_SUFFIX
    )


def _prepare_spatial_add_occlusion_null_mix_v2(
    checkpoint: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    migration_report: Optional[MutableMapping[str, Any]],
) -> dict[str, torch.Tensor]:
    """Add exactly one zero FP32 DINO-space null vector per SS block."""
    source_keys = set(checkpoint)
    target_keys = set(target_state)
    unexpected = source_keys - target_keys
    if unexpected:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 rejected unexpected checkpoint keys: "
            f"{sorted(unexpected)}"
        )
    null_keys = {key for key in target_keys if _is_occlusion_null_key(key)}
    if not null_keys:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 target has no null parameters"
        )
    if source_keys & null_keys:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 requires a null-free source; found "
            f"{sorted(source_keys & null_keys)}"
        )
    missing = target_keys - source_keys
    if missing != null_keys:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 permits only null parameters; "
            f"other_missing={sorted(missing - null_keys)}"
        )

    shape_drift = {}
    dtype_drift = {}
    for key in sorted(source_keys):
        source = checkpoint[key]
        target = target_state[key]
        if not isinstance(source, torch.Tensor) or not isinstance(
            target, torch.Tensor
        ):
            raise RuntimeError(
                "spatial_add_occlusion_null_mix_v2 requires tensor-only state: "
                f"{key}"
            )
        if source.shape != target.shape:
            shape_drift[key] = (tuple(source.shape), tuple(target.shape))
        if source.dtype != target.dtype:
            dtype_drift[key] = (str(source.dtype), str(target.dtype))
    if shape_drift:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 shared shape mismatch: "
            f"{shape_drift}"
        )
    if dtype_drift:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 shared dtype mismatch: "
            f"{dtype_drift}"
        )
    invalid_nulls = [
        key
        for key in sorted(null_keys)
        if target_state[key].dtype != torch.float32
        or target_state[key].ndim != 1
        or int(torch.count_nonzero(target_state[key]).item()) != 0
    ]
    if invalid_nulls:
        raise RuntimeError(
            "spatial_add_occlusion_null_mix_v2 requires exact-zero FP32 vectors: "
            f"{invalid_nulls}"
        )

    result = dict(checkpoint)
    for key in sorted(null_keys):
        result[key] = target_state[key]
    if migration_report is not None:
        migration_report.clear()
        migration_report.update(
            {
                "schema_version": "spatial-checkpoint-migration-report-v1",
                "mode": "spatial_add_occlusion_null_mix_v2",
                "source_key_count": len(source_keys),
                "target_key_count": len(target_keys),
                "shared_key_count": len(source_keys),
                "initialized_key_count": len(null_keys),
                "transformer_block_count": len(null_keys),
                "initialized_keys": sorted(null_keys),
                "exact_zero_keys": sorted(null_keys),
                "source_state_schema_sha256": state_schema_sha256(checkpoint),
                "target_state_schema_sha256": state_schema_sha256(target_state),
            }
        )
    return result


def prepare_spatial_finetune_state_dict(
    checkpoint: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    projection_policy: ProjectionFinetunePolicy,
    target_image_attn_mode: str,
    legacy_projection_source: Optional[Mapping[str, torch.Tensor]] = None,
    migration_report: Optional[MutableMapping[str, Any]] = None,
) -> dict[str, torch.Tensor]:
    """Validate/copy a spatial finetune state without mutating its input."""
    if target_image_attn_mode != SPATIAL_CONTROL_MODE:
        raise ValueError("Spatial finetune preparation requires a spatial target")
    topology_mode = projection_policy.topology_migration_mode
    if topology_mode != "none":
        if projection_policy.mode != "strict" or (
            projection_policy.source_image_attn_mode is not None
        ):
            raise ValueError(
                "Topology migration requires a strict spatial projection source"
            )
        if topology_mode == "spatial_add_occupancy_v1":
            return _prepare_spatial_add_occupancy_v1(
                checkpoint,
                target_state,
                migration_report=migration_report,
            )
        if topology_mode == "spatial_add_occlusion_null_mix_v2":
            return _prepare_spatial_add_occlusion_null_mix_v2(
                checkpoint,
                target_state,
                migration_report=migration_report,
            )
        raise ValueError(f"Unknown topology migration: {topology_mode}")

    result = dict(checkpoint)
    unexpected = set(result) - set(target_state)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {sorted(unexpected)}")

    if projection_policy.mode == "strict":
        _shared_validate_strict_state_dict(
            result,
            target_state,
            label="Strict spatial checkpoint",
        )
        return result

    if projection_policy.mode != "legacy_proj_to_spatial":
        raise ValueError(f"Unknown projection policy: {projection_policy.mode}")
    if projection_policy.source_image_attn_mode != "proj":
        raise ValueError("Legacy migration source must be explicitly declared as proj")
    polluted = sorted(key for key in result if _is_spatial_only_key(key))
    if polluted:
        raise RuntimeError(
            "Declared legacy proj checkpoint contains spatial-only keys: "
            f"{polluted}"
        )

    for key, value in tuple(result.items()):
        target = target_state[key]
        if value.shape == target.shape:
            continue
        if _is_projection_weight(key):
            result[key] = _require_exact_projection_weight(value, target, key=key)
        else:
            raise RuntimeError(
                f"Checkpoint shape mismatch for {key}: "
                f"{tuple(value.shape)} vs {tuple(target.shape)}"
            )

    missing = set(target_state) - set(result)
    missing_projection = sorted(
        key for key in missing if _is_projection_weight(key) or _is_projection_bias(key)
    )
    if missing_projection:
        if legacy_projection_source is None:
            raise RuntimeError(
                "Legacy checkpoint is missing per-block projection parameters and "
                "no authoritative image_cond projection source was supplied"
            )
        source_weight = legacy_projection_source.get("proj_linear.weight")
        source_bias = legacy_projection_source.get("proj_linear.bias")
        if source_weight is None or source_bias is None:
            raise RuntimeError(
                "Authoritative image_cond source must contain proj_linear.weight and bias"
            )
        for key in missing_projection:
            target = target_state[key]
            if _is_projection_weight(key):
                result[key] = _require_exact_projection_weight(
                    source_weight, target, key=key
                )
            else:
                if source_bias.shape != target.shape:
                    raise RuntimeError(
                        f"Authoritative projection bias shape mismatch for {key}: "
                        f"{tuple(source_bias.shape)} vs {tuple(target.shape)}"
                    )
                result[key] = source_bias

    missing = set(target_state) - set(result)
    allowed_init = {
        key for key in missing if _is_spatial_only_key(key)
    }
    allowed_init |= {key for key in missing if key == "rope_phases"}
    unexpected_missing = missing - allowed_init
    if unexpected_missing:
        raise RuntimeError(
            "Legacy projection checkpoint is missing non-migratable keys: "
            f"{sorted(unexpected_missing)}"
        )
    for key in allowed_init:
        result[key] = target_state[key]
    return result


def validate_strict_state_dict(
    checkpoint: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    """Compatibility wrapper around the trainer-independent strict validator."""
    _shared_validate_strict_state_dict(checkpoint, target_state, label=label)


_build_spatial_control_condition_with_field = (
    _shared_build_spatial_control_condition_with_field
)
_resolve_spatial_spec = _shared_resolve_spatial_spec
