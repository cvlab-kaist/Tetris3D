"""Build one causal, visible-derived camera-aligned R16 condition artifact."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

from ..modules.spatial_control import (
    AdaptiveSceneGeometryError,
    compute_adaptive_scene_geometry,
    compute_depth_aware_field,
)
from ..modules.spatial_control.visible_clamped_scene_cube import (
    VisibleClampedSceneCubeError,
)
from .occluded_amodal_conditioning import (
    MIN_TARGET_VISIBLE_SUPPORT,
    R16BoundaryAudit,
    audit_r16_open_interior,
    derive_pixel_roles,
    visible_square_crop_affine,
)
from .preoccupied_surface import (
    SurfaceMesh,
    compute_fused_context_surface,
)


ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES = frozenset(
    {
        "cam2world_nonfinite",
        "cam2world_shape_invalid",
        "empty_or_invalid_visible_support",
        "empty_r16_depth_support",
        "insufficient_containment_inliers",
        "insufficient_post_filter_support",
        "insufficient_roi_valid_support",
        "insufficient_target_depth_support",
        "intrinsics_nonfinite",
        "intrinsics_shape_invalid",
        "invalid_backprojection_ray",
        "invalid_crop_cross_section",
        "required_roi_side_exceeds_maximum",
        "scene_lattice_mismatch",
        "scene_rgb_contract_mismatch",
        "source_pixel_projection_mismatch",
        "target_mesh_empty_or_invalid",
        "target_mesh_nonfinite",
        "visible_clamped_front_policy_failed",
        "visible_cube_target_boundary_contact",
        "visible_cube_target_outside",
        "visible_point_outside_adaptive_roi",
        "visible_support_center_interval_empty",
        "visible_support_outside_clamped_cube",
    }
)


class OccludedAmodalPairGeometryError(RuntimeError):
    """Stable rejection for one visible-derived pair."""

    def __init__(self, code: str) -> None:
        if code not in ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES:
            raise ValueError(
                f"unreviewed pair-geometry rejection code: {code!r}"
            )
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class OccludedAmodalPairGeometry:
    """Condition arrays plus target-only QA for one accepted pair."""

    arrays: dict[str, np.ndarray]
    target_containment: R16BoundaryAudit | None
    visible_points_world: np.ndarray
    depth_support_audit: dict[str, object] | None = None


def _matrix(value: object, *, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    expected_shape = (3, 3) if name == "intrinsics" else (4, 4)
    if matrix.shape != expected_shape:
        raise OccludedAmodalPairGeometryError(f"{name}_shape_invalid")
    if not np.isfinite(matrix).all():
        raise OccludedAmodalPairGeometryError(f"{name}_nonfinite")
    return np.ascontiguousarray(matrix)


def _target_vertices_local(
    target_vertices_world: object, world_to_local: np.ndarray
) -> np.ndarray:
    vertices = np.asarray(target_vertices_world, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise OccludedAmodalPairGeometryError(
            "target_mesh_empty_or_invalid"
        )
    if not np.isfinite(vertices).all():
        raise OccludedAmodalPairGeometryError("target_mesh_nonfinite")
    homogeneous = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
    )
    return np.ascontiguousarray((homogeneous @ world_to_local.T)[:, :3])


def build_visible_derived_pair_geometry(
    *,
    scene_rgb8: np.ndarray,
    segmentation: np.ndarray,
    metric_depth: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    target_instance_id: int,
    instance_inventory: Iterable[int],
    target_vertices_world: np.ndarray | None,
    context_meshes: Sequence[SurfaceMesh] = (),
    void_ids: Iterable[int] = (),
    live_unknown_as_ignore: bool = False,
    crop_first_side_scale: float | None = None,
    crop_support_mask: np.ndarray | None = None,
    depth_support_policy: str = "legacy_projected_v1",
) -> OccludedAmodalPairGeometry:
    """Construct R16 geometry from target-visible depth and a pixel crop."""
    if depth_support_policy not in {
        "legacy_projected_v1", "exact_surface_if_legacy_empty_v1",
    }:
        raise ValueError(f"unsupported depth_support_policy: {depth_support_policy!r}")
    rgb = np.asarray(scene_rgb8)
    labels = np.asarray(segmentation)
    depth = np.asarray(metric_depth, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise OccludedAmodalPairGeometryError("scene_rgb_contract_mismatch")
    if labels.shape != rgb.shape[:2] or depth.shape != rgb.shape[:2]:
        raise OccludedAmodalPairGeometryError("scene_lattice_mismatch")
    roles = derive_pixel_roles(
        labels,
        target_instance_id=target_instance_id,
        instance_inventory=instance_inventory,
        void_ids=void_ids,
        live_unknown_as_ignore=live_unknown_as_ignore,
        minimum_visible_support=MIN_TARGET_VISIBLE_SUPPORT,
    )
    crop_support = roles.target_visible
    if crop_support_mask is not None:
        if crop_first_side_scale is None:
            raise ValueError("crop_support_mask requires explicit crop_first_side_scale")
        crop_support = np.asarray(crop_support_mask)
        if crop_support.dtype != np.bool_ or crop_support.shape != labels.shape:
            raise ValueError("crop_support_mask must be bool on the scene image lattice")
        if np.any(roles.target_visible & ~crop_support):
            raise ValueError("crop_support_mask must include every target-visible pixel")
    if crop_first_side_scale is None:
        crop_box, full_to_crop = visible_square_crop_affine(roles.target_visible)
        roi_side_multiplier = 2.5
    else:
        if (
            isinstance(crop_first_side_scale, bool)
            or not isinstance(crop_first_side_scale, (int, float))
            or not np.isfinite(crop_first_side_scale)
            or crop_first_side_scale < 1.0
        ):
            raise ValueError("crop_first_side_scale must be finite and >= 1")
        crop_box, full_to_crop = visible_square_crop_affine(
            crop_support,
            margin_fraction_per_side=(float(crop_first_side_scale) - 1.0) / 2.0,
        )
        roi_side_multiplier = 1.0
    depth_valid = np.isfinite(depth) & (depth > 0.0)
    target_depth = roles.target_visible & depth_valid
    source_depth_count = int(target_depth.sum())
    if source_depth_count < MIN_TARGET_VISIBLE_SUPPORT:
        raise OccludedAmodalPairGeometryError(
            "insufficient_target_depth_support"
        )

    k = _matrix(intrinsics, name="intrinsics")
    camera = _matrix(cam2world, name="cam2world")
    rows, columns = np.nonzero(target_depth)
    planar_depth = depth[rows, columns].astype(np.float64)
    x = (columns.astype(np.float64) + 0.5 - k[0, 2]) / k[0, 0] * planar_depth
    y = (rows.astype(np.float64) + 0.5 - k[1, 2]) / k[1, 1] * planar_depth
    points_camera = np.stack([x, -y, -planar_depth], axis=1)
    points_world = (
        points_camera @ camera[:3, :3].T + camera[:3, 3]
    )
    source_pixels = np.stack(
        [columns.astype(np.float64) + 0.5, rows.astype(np.float64) + 0.5],
        axis=1,
    )
    stable_ids = (
        rows.astype(np.int64) * int(rgb.shape[1]) + columns.astype(np.int64)
    )
    try:
        geometry = compute_adaptive_scene_geometry(
            intrinsics=k,
            cam2world=camera,
            scene_grid_to_world=camera,
            crop_box_full=crop_box,
            image_resolution=rgb.shape[:2],
            visible_points_world=points_world,
            source_pixel_uv=source_pixels,
            stable_point_id=stable_ids,
            target_winners=np.ones(len(points_world), dtype=np.bool_),
            roi_valid_support=np.ones(len(points_world), dtype=np.bool_),
            roi_side_multiplier=roi_side_multiplier,
            min_roi_side_world=0.05,
            max_roi_side_world=10.0,
            outlier_filter_mode="none-v1",
            z_start_quantile=0.05,
            quantile_method="linear",
            minimum_roi_valid_support=MIN_TARGET_VISIBLE_SUPPORT,
            minimum_post_filter_support=MIN_TARGET_VISIBLE_SUPPORT,
            minimum_containment_inliers=MIN_TARGET_VISIBLE_SUPPORT,
            local_grid_resolution=16,
            reject_hard_outside=True,
            visible_support_padding_cells=0.5,
            side_tolerance_world=0.0,
            front_tolerance_world=0.0,
        )
    except (AdaptiveSceneGeometryError, VisibleClampedSceneCubeError) as exc:
        code = getattr(exc, "code", "visible_cube_failed")
        raise OccludedAmodalPairGeometryError(str(code)) from exc

    depth_image = np.zeros_like(depth, dtype=np.float32)
    depth_image[target_depth] = depth[target_depth]
    field = compute_depth_aware_field(
        torch.from_numpy(depth_image)[None, None],
        geometry.projection,
        depth_band_radius=1,
    )
    local_to_world = np.ascontiguousarray(
        geometry.local_to_world.numpy(), dtype=np.float64
    )
    world_to_local = np.ascontiguousarray(
        geometry.world_to_local.numpy(), dtype=np.float64
    )

    containment = None
    if target_vertices_world is not None:
        target_local = _target_vertices_local(
            target_vertices_world, world_to_local
        )
        containment = audit_r16_open_interior(target_local)
        if not containment.accepted:
            raise OccludedAmodalPairGeometryError(
                containment.stable_reason or "target_containment_failed"
            )

    context = compute_fused_context_surface(
        context_meshes,
        target_instance_id=int(target_instance_id),
        world_to_local=world_to_local,
        local_to_world=local_to_world,
    )
    sampled_depth = field.sampled_depth[0].numpy().astype("<f4", copy=False)
    depth_support_audit = None
    if not bool((sampled_depth > 0).any()):
        if depth_support_policy == "legacy_projected_v1":
            raise OccludedAmodalPairGeometryError("empty_r16_depth_support")
        from ..exact_depth_floor_v1.geometry import build_exact_surface_field

        exact = build_exact_surface_field(
            scene_depth=depth,
            visible_mask=roles.target_visible,
            intrinsics=k,
            cam2world=camera,
            local_to_world=local_to_world,
        )
        exact_valid = int(np.count_nonzero(exact.depth_valid_mask))
        if not exact_valid:
            raise OccludedAmodalPairGeometryError("empty_r16_depth_support")
        depth_support_audit = {
            "policy": depth_support_policy,
            "legacy_positive_samples": 0,
            "exact_valid_r16_cells": exact_valid,
            "source_visible_depth_pixels": int(exact.source_visible_pixel_count),
            "crop_cube_pixels_and_legacy_arrays_changed": False,
        }
    arrays = {
        "depth_delta_cells": np.ascontiguousarray(
            field.delta_cells[0].numpy(), dtype="<f4"
        ),
        "depth_surface_valid_mask": np.ascontiguousarray(
            sampled_depth > 0, dtype=np.uint8
        ),
        "feature_queries_ndc": np.ascontiguousarray(
            geometry.projection.feature_queries_ndc[0].numpy(), dtype="<f4"
        ),
        "full_to_crop": np.ascontiguousarray(full_to_crop, dtype="<f8"),
        "in_camera_mask": np.ascontiguousarray(
            geometry.projection.in_camera[0].numpy(), dtype=np.uint8
        ),
        "local_to_world": local_to_world,
        "preoccupied_mask": np.ascontiguousarray(
            context["preoccupied_mask"], dtype=np.uint8
        ),
        "preoccupied_normal_local": np.ascontiguousarray(
            context["preoccupied_normal_local"], dtype="<f4"
        ),
        "sampled_surface_depth": np.ascontiguousarray(
            sampled_depth, dtype="<f4"
        ),
        "source_target_depth_pixel_count": np.asarray(
            source_depth_count, dtype="<i8"
        ),
        "source_target_visible_pixel_count": np.asarray(
            int(roles.target_visible.sum()), dtype="<i8"
        ),
        "visible_crop_box_pixel_edges": np.ascontiguousarray(
            crop_box, dtype="<f8"
        ),
    }
    return OccludedAmodalPairGeometry(
        arrays=arrays,
        target_containment=containment,
        visible_points_world=np.ascontiguousarray(points_world, dtype="<f8"),
        depth_support_audit=depth_support_audit,
    )


__all__ = [
    "ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES",
    "OccludedAmodalPairGeometry",
    "OccludedAmodalPairGeometryError",
    "build_visible_derived_pair_geometry",
]
