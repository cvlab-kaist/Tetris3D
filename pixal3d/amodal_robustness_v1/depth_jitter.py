"""SS depth-embedding cell jitter that leaves physical visibility untouched."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import DepthPerturbationSpec
from .rng import normal01, uniform01


@dataclass(frozen=True)
class DepthJitterResult:
    """Perturbed injection mask plus immutable audit tensors."""

    depth_embedding_valid_mask: torch.Tensor
    physical_depth_valid_mask: torch.Tensor
    perturbed_delta_cells: torch.Tensor
    source_pixel_offset_cells: torch.Tensor
    applied: torch.Tensor


def depth_queries_from_feature_queries_ndc(
    feature_queries_ndc: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    """Convert the legacy DINO ``+0.5`` NDC to planar-depth edge NDC.

    The fixed-grid cache stores feature queries as
    ``2 * (pixel + 0.5) / size - 1`` while nearest depth sampling uses
    ``2 * pixel / size - 1``.  Keeping this conversion explicit prevents the
    jitter RNG from grouping voxels by the neighboring DINO pixel instead of
    the actual cached depth winner.
    """
    if (
        not isinstance(feature_queries_ndc, torch.Tensor)
        or feature_queries_ndc.ndim != 3
        or feature_queries_ndc.shape[-1] != 2
        or not torch.is_floating_point(feature_queries_ndc)
    ):
        raise ValueError("feature_queries_ndc must be floating [B,T,2]")
    if image_height <= 0 or image_width <= 0:
        raise ValueError("source image dimensions must be positive")
    shift = feature_queries_ndc.new_tensor(
        [1.0 / float(image_width), 1.0 / float(image_height)]
    )
    return (feature_queries_ndc - shift).contiguous()


def source_pixel_ids_from_ndc(
    depth_queries_ndc: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    """Replay nearest `grid_sample(..., align_corners=False)` source pixels."""
    if (
        not isinstance(depth_queries_ndc, torch.Tensor)
        or depth_queries_ndc.ndim != 3
        or depth_queries_ndc.shape[-1] != 2
        or not torch.is_floating_point(depth_queries_ndc)
    ):
        raise ValueError("depth_queries_ndc must be floating [B,T,2]")
    if image_height <= 0 or image_width <= 0:
        raise ValueError("source image dimensions must be positive")
    x_coordinate = (
        (depth_queries_ndc[..., 0].float() + 1.0) * image_width - 1.0
    ) / 2.0
    y_coordinate = (
        (depth_queries_ndc[..., 1].float() + 1.0) * image_height - 1.0
    ) / 2.0
    x = torch.round(x_coordinate)
    y = torch.round(y_coordinate)
    x = x.clamp_(0, image_width - 1).to(torch.int64)
    y = y.clamp_(0, image_height - 1).to(torch.int64)
    return (y * int(image_width) + x).contiguous()


def apply_depth_embedding_jitter(
    *,
    cached_depth_delta_cells: torch.Tensor,
    cached_depth_support_mask: torch.Tensor,
    runtime_visible_depth_support_mask: torch.Tensor,
    in_camera_mask: torch.Tensor,
    source_pixel_ids: torch.Tensor,
    physical_depth_valid_mask: torch.Tensor,
    sample_keys: list[str] | tuple[str, ...],
    occurrences: torch.Tensor | None,
    radius: int,
    spec: DepthPerturbationSpec,
    boundary_tolerance: float = 1e-6,
) -> DepthJitterResult:
    """Move only the learnable depth-embedding band along each source ray.

    One Gaussian value is keyed by `(sample, occurrence, source_pixel_id)` and
    shared by every R16 voxel that queried that source pixel.
    """
    delta = cached_depth_delta_cells
    expected = tuple(delta.shape)
    if len(expected) != 2:
        raise ValueError("cached_depth_delta_cells must be [B,T]")
    batch_size, token_count = expected
    tensors = {
        "cached_depth_support_mask": cached_depth_support_mask,
        "runtime_visible_depth_support_mask": runtime_visible_depth_support_mask,
        "in_camera_mask": in_camera_mask,
        "source_pixel_ids": source_pixel_ids,
    }
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")
    if not torch.is_floating_point(delta) or not bool(torch.isfinite(delta).all()):
        raise ValueError("cached depth delta must be finite floating point")
    for name in (
        "cached_depth_support_mask",
        "runtime_visible_depth_support_mask",
        "in_camera_mask",
    ):
        if tensors[name].dtype != torch.bool:
            raise TypeError(f"{name} must be bool")
    if source_pixel_ids.dtype != torch.int64:
        raise TypeError("source_pixel_ids must be int64")
    if (
        not isinstance(physical_depth_valid_mask, torch.Tensor)
        or tuple(physical_depth_valid_mask.shape) != (batch_size, token_count, 1)
        or physical_depth_valid_mask.dtype != torch.bool
    ):
        raise ValueError("physical_depth_valid_mask must be bool [B,T,1]")
    if len(sample_keys) != batch_size or any(not isinstance(key, str) for key in sample_keys):
        raise ValueError("sample_keys must provide one string per batch item")
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError("radius must be a non-negative integer")
    if occurrences is None:
        occurrence_values = [0] * batch_size
    else:
        values = torch.as_tensor(occurrences).detach().cpu().reshape(-1)
        if values.numel() != batch_size:
            raise ValueError("occurrences must have one value per batch item")
        occurrence_values = [int(value) for value in values.tolist()]

    if not spec.active:
        zeros = torch.zeros_like(delta, dtype=torch.float32)
        return DepthJitterResult(
            depth_embedding_valid_mask=physical_depth_valid_mask,
            physical_depth_valid_mask=physical_depth_valid_mask,
            perturbed_delta_cells=delta,
            source_pixel_offset_cells=zeros,
            applied=torch.zeros(batch_size, dtype=torch.bool, device=delta.device),
        )

    offsets = torch.zeros_like(delta, dtype=torch.float32)
    applied = torch.zeros(batch_size, dtype=torch.bool, device=delta.device)
    ids_cpu = source_pixel_ids.detach().cpu()
    support_cpu = (
        cached_depth_support_mask
        & runtime_visible_depth_support_mask
        & in_camera_mask
    ).detach().cpu()
    for batch_index, key in enumerate(sample_keys):
        occurrence = occurrence_values[batch_index]
        draw = uniform01(spec.seed, "depth/apply", key, occurrence)
        if draw >= spec.apply_probability:
            continue
        applied[batch_index] = True
        unique_ids = torch.unique(ids_cpu[batch_index][support_cpu[batch_index]])
        for source_id in unique_ids.tolist():
            value = spec.stddev_cells * normal01(
                spec.seed,
                "depth/source-pixel-offset",
                key,
                occurrence,
                int(source_id),
            )
            selector = source_pixel_ids[batch_index] == int(source_id)
            offsets[batch_index, selector] = float(value)

    perturbed = delta.float() - offsets
    half_width = float(radius) + 0.5 + float(boundary_tolerance)
    valid = (
        in_camera_mask
        & cached_depth_support_mask
        & runtime_visible_depth_support_mask
        & (perturbed.abs() <= half_width)
    )[..., None]
    valid = torch.where(
        applied[:, None, None],
        valid,
        physical_depth_valid_mask,
    )
    return DepthJitterResult(
        depth_embedding_valid_mask=valid.bool(),
        physical_depth_valid_mask=physical_depth_valid_mask,
        perturbed_delta_cells=perturbed,
        source_pixel_offset_cells=offsets,
        applied=applied,
    )


__all__ = [
    "DepthJitterResult",
    "apply_depth_embedding_jitter",
    "depth_queries_from_feature_queries_ndc",
    "source_pixel_ids_from_ndc",
]
