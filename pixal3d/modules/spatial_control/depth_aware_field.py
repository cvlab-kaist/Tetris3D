"""Depth-band construction for view-aligned spatial control."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .projection_geometry import ProjectionGeometry


@dataclass(frozen=True)
class DepthAwareField:
    """Model mask plus finite intermediates used by debug visualization."""

    depth_valid_mask: torch.Tensor
    sampled_depth: torch.Tensor
    delta_cells: torch.Tensor


def _disabled_autocast(device: torch.device):
    if device.type in {"cpu", "cuda"}:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _validate_geometry(geometry: ProjectionGeometry) -> tuple[int, int]:
    if not isinstance(geometry, ProjectionGeometry):
        raise TypeError("geometry must be ProjectionGeometry")
    batch_size, token_count = geometry.grid_depth.shape
    expected = geometry.grid_resolution ** 3
    if token_count != expected:
        raise ValueError("geometry token count does not match grid_resolution")
    if geometry.depth_queries_ndc.shape != (batch_size, token_count, 2):
        raise ValueError("geometry.depth_queries_ndc has an invalid shape")
    if geometry.in_camera.shape != (batch_size, token_count):
        raise ValueError("geometry.in_camera has an invalid shape")
    if geometry.in_camera.dtype != torch.bool:
        raise TypeError("geometry.in_camera must be bool")
    if geometry.cell_size.shape != (batch_size, 1):
        raise ValueError("geometry.cell_size must have shape [B, 1]")
    if geometry.depth_distance_mode not in {
        "planar_camera_z_v1",
        "signed_camera_ray_v1",
    }:
        raise ValueError("geometry.depth_distance_mode is unsupported")
    if geometry.depth_distance_mode == "planar_camera_z_v1":
        if geometry.ray_forward_cosine is not None:
            raise ValueError("planar geometry must not carry ray_forward_cosine")
    else:
        cosine = geometry.ray_forward_cosine
        if not isinstance(cosine, torch.Tensor):
            raise ValueError("signed-ray geometry requires ray_forward_cosine")
        if cosine.shape != (batch_size, token_count):
            raise ValueError("geometry.ray_forward_cosine has an invalid shape")
        if cosine.device != geometry.grid_depth.device:
            raise ValueError("geometry cosine and grid depth must share a device")
        if not torch.is_floating_point(cosine):
            raise TypeError("geometry.ray_forward_cosine must be floating point")
    return batch_size, token_count


def empty_depth_aware_field(geometry: ProjectionGeometry) -> DepthAwareField:
    """Return the exact-zero debug/sentinel field without sampling a depth map."""
    batch_size, token_count = _validate_geometry(geometry)
    zeros = torch.zeros(
        batch_size,
        token_count,
        device=geometry.grid_depth.device,
        dtype=torch.float32,
    )
    return DepthAwareField(
        depth_valid_mask=zeros[..., None].bool(),
        sampled_depth=zeros,
        delta_cells=zeros.clone(),
    )


def materialize_cached_depth_aware_field(
    sampled_depth: torch.Tensor,
    delta_cells: torch.Tensor,
    support_mask: torch.Tensor,
    geometry: ProjectionGeometry,
    *,
    depth_band_radius: int = 1,
    boundary_tolerance: float = 1e-6,
) -> DepthAwareField:
    """Materialize a depth band from sealed per-voxel depth evidence."""
    if (
        isinstance(depth_band_radius, bool)
        or not isinstance(depth_band_radius, int)
        or depth_band_radius < 0
    ):
        raise ValueError("depth_band_radius must be a non-negative integer")
    if not isinstance(boundary_tolerance, (float, int)) or boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be non-negative")

    batch_size, token_count = _validate_geometry(geometry)
    expected = (batch_size, token_count)
    for name, value in (
        ("sampled_depth", sampled_depth),
        ("delta_cells", delta_cells),
        ("support_mask", support_mask),
    ):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")
        if value.device != geometry.grid_depth.device:
            raise ValueError(f"{name} and geometry must share a device")
    if not torch.is_floating_point(sampled_depth):
        raise TypeError("sampled_depth must be floating point")
    if not torch.is_floating_point(delta_cells):
        raise TypeError("delta_cells must be floating point")
    if support_mask.dtype != torch.bool:
        raise TypeError("support_mask must be bool")

    with _disabled_autocast(geometry.grid_depth.device):
        sampled = sampled_depth.float()
        delta = delta_cells.float()
        finite_positive = torch.isfinite(sampled) & (sampled > 0)
        if not torch.equal(support_mask, finite_positive):
            raise ValueError(
                "cached depth support mask differs from finite-positive sampled depth"
            )
        if not torch.isfinite(delta).all():
            raise ValueError("cached depth delta must be finite")
        half_width = depth_band_radius + 0.5 + float(boundary_tolerance)
        valid = geometry.in_camera & support_mask & (delta.abs() <= half_width)

    return DepthAwareField(
        depth_valid_mask=valid[..., None].bool(),
        sampled_depth=sampled,
        delta_cells=delta,
    )


def compute_depth_aware_field(
    depth: torch.Tensor,
    geometry: ProjectionGeometry,
    *,
    depth_band_radius: int = 1,
    boundary_tolerance: float = 1e-6,
    cosine_epsilon: float = 1e-6,
) -> DepthAwareField:
    """Select nodes near visible depth in planar or signed-camera-ray cells."""
    if (
        isinstance(depth_band_radius, bool)
        or not isinstance(depth_band_radius, int)
        or depth_band_radius < 0
    ):
        raise ValueError("depth_band_radius must be a non-negative integer")
    if not isinstance(boundary_tolerance, (float, int)) or boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be non-negative")
    if not isinstance(cosine_epsilon, (float, int)) or cosine_epsilon <= 0:
        raise ValueError("cosine_epsilon must be positive")
    if not isinstance(depth, torch.Tensor):
        raise TypeError("depth must be a torch.Tensor")
    if depth.ndim != 4 or depth.shape[1] != 1:
        raise ValueError("depth must have shape [B, 1, H, W]")
    if not torch.is_floating_point(depth):
        raise TypeError("depth must have a floating-point dtype")

    batch_size, token_count = _validate_geometry(geometry)
    if depth.shape[0] != batch_size:
        raise ValueError("depth and geometry batch sizes do not match")
    if depth.device != geometry.depth_queries_ndc.device:
        raise ValueError("depth and geometry must be on the same device")

    device = depth.device
    with _disabled_autocast(device):
        depth_fp32 = depth.float()
        queries = geometry.depth_queries_ndc.float().reshape(
            batch_size, token_count, 1, 2
        )
        sampled_raw = F.grid_sample(
            depth_fp32,
            queries,
            mode="nearest",
            align_corners=False,
            padding_mode="border",
        ).reshape(batch_size, token_count)

        finite_positive = torch.isfinite(sampled_raw) & (sampled_raw > 0)
        safe_sampled = torch.where(
            finite_positive, sampled_raw, torch.zeros_like(sampled_raw)
        )
        cell_size = geometry.cell_size.float()
        if not torch.isfinite(cell_size).all() or not (cell_size > 0).all():
            raise ValueError("geometry.cell_size must be finite and positive")
        planar_delta = geometry.grid_depth.float() - safe_sampled
        if geometry.depth_distance_mode == "signed_camera_ray_v1":
            cosine = geometry.ray_forward_cosine.float()
            cosine_valid = (
                geometry.in_camera
                & torch.isfinite(cosine)
                & (cosine > float(cosine_epsilon))
            )
            safe_cosine = torch.where(
                cosine_valid, cosine, torch.ones_like(cosine)
            )
            delta_raw = planar_delta / safe_cosine / cell_size
        else:
            cosine_valid = geometry.in_camera
            delta_raw = planar_delta / cell_size
        finite_delta = torch.isfinite(delta_raw)
        delta_cells = torch.where(finite_delta, delta_raw, torch.zeros_like(delta_raw))
        half_width = depth_band_radius + 0.5 + float(boundary_tolerance)
        valid = (
            geometry.in_camera
            & cosine_valid
            & finite_positive
            & finite_delta
            & (delta_cells.abs() <= half_width)
        )

    return DepthAwareField(
        depth_valid_mask=valid.reshape(batch_size, token_count, 1).bool(),
        sampled_depth=safe_sampled.float(),
        delta_cells=delta_cells.float(),
    )
