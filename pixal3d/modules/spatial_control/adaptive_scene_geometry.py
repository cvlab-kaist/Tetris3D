"""Adaptive scene-canonical R16 geometry for original-camera conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

from .projection_geometry import ProjectionGeometry
from .visible_clamped_scene_cube import (
    VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION,
    VisibleClampedSceneCubeSolution,
    compute_visible_clamped_side_requirements,
    solve_visible_clamped_scene_cube,
)


ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION = "crop-frustum-front-anchored-r16-v2"
ROI_SUPPORT_SET_PIPELINE_VERSION = "roi-support-set-pipeline-v1"
FRUSTUM_OVERLAP_AUDIT_VERSION = "frustum-overlap-audit-v2"
FRUSTUM_HALFSPACE_NAMES = ("left", "right", "top", "bottom", "front")
LOCAL_GRID_RESOLUTION = 16
LOCAL_TOKEN_COUNT = LOCAL_GRID_RESOLUTION ** 3

ROI_SUPPORT_CATEGORY_COUNTS_SCHEMA = "adaptive-scene-roi-support-counts-v1"
ROI_SUPPORT_CATEGORY_NAMES = (
    "target_winners",
    "roi_valid_support",
    "roi_filter_excluded",
    "roi_post_filter_support",
    "front_quantile_excluded",
    "containment_inliers",
    "hard_outside",
)


class AdaptiveSceneGeometryError(ValueError):
    """Fail-closed geometry rejection with a stable machine-readable code."""

    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = dict(details)


@dataclass(frozen=True)
class RoiSupportPartition:
    """Ordered point categories used by ROI scaffold and containment."""

    target_winners: np.ndarray
    roi_valid_support: np.ndarray
    roi_filter_excluded: np.ndarray
    roi_post_filter_support: np.ndarray
    front_quantile_excluded: np.ndarray
    containment_inliers: np.ndarray
    z_start_camera: float
    quantile_identity: Mapping[str, object]

    def counts(self, hard_outside: np.ndarray | None = None) -> np.ndarray:
        outside_count = 0 if hard_outside is None else int(hard_outside.sum())
        return np.asarray(
            [
                int(self.target_winners.sum()),
                int(self.roi_valid_support.sum()),
                int(self.roi_filter_excluded.sum()),
                int(self.roi_post_filter_support.sum()),
                int(self.front_quantile_excluded.sum()),
                int(self.containment_inliers.sum()),
                outside_count,
            ],
            dtype=np.int64,
        )


@dataclass(frozen=True)
class FrustumOverlapAudit:

    schema_version: str
    halfspace_names: tuple[str, ...]
    corner_inside_count: int
    corner_total_count: int
    node_inside_count: int
    node_total_count: int
    corner_inside_ratio: float
    node_inside_ratio: float
    max_signed_lateral_violation_pixels: np.ndarray
    max_signed_violation_world: np.ndarray
    max_lateral_overhang_pixels: float
    max_lateral_overhang_world: float


@dataclass(frozen=True)
class AdaptiveSceneGeometry:
    """All geometry needed by cache, dataset, conditioner, and inspector."""

    projection: ProjectionGeometry
    grid_indices_xyz: torch.Tensor
    local_points_xyz: torch.Tensor
    world_points: torch.Tensor
    camera_points: torch.Tensor
    original_pixels_uv: torch.Tensor
    local_to_world: torch.Tensor
    world_to_local: torch.Tensor
    local_to_scene: torch.Tensor
    roi_center_world: torch.Tensor
    roi_center_scene: torch.Tensor
    roi_side_world: torch.Tensor
    roi_side_scene: torch.Tensor
    cross_section_side_world: torch.Tensor
    z_start_camera: torch.Tensor
    nearest_cube_support_depth: torch.Tensor
    crop_frustum_corners_world: torch.Tensor
    support_partition: RoiSupportPartition
    support_category_counts: torch.Tensor
    hard_outside_mask: np.ndarray
    frustum_overlap_audit: FrustumOverlapAudit
    roi_algorithm: str = ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION
    front_slack_world: torch.Tensor | None = None
    visible_clamped_cube_solution: VisibleClampedSceneCubeSolution | None = None
    base_roi_side_world: torch.Tensor | None = None
    centered_post_scale: torch.Tensor | None = None


def _as_float64(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array


def _validate_intrinsics(value: object) -> np.ndarray:
    intrinsics = _as_float64(value, (3, 3), "intrinsics")
    if not np.allclose(intrinsics[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-10):
        raise ValueError("intrinsics must use a calibrated pinhole bottom row")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("intrinsics focal lengths must be positive")
    if abs(float(intrinsics[0, 1])) > 1e-10:
        raise ValueError("intrinsics skew is unsupported")
    return intrinsics


def _validate_rigid_transform(value: object, name: str) -> np.ndarray:
    transform = _as_float64(value, (4, 4), name)
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError(f"{name} must be affine")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6):
        raise ValueError(f"{name} rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"{name} must be right-handed")
    return transform


def _validate_scene_transform(value: object) -> tuple[np.ndarray, np.ndarray, float]:
    transform = _as_float64(value, (4, 4), "scene_grid_to_world")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError("scene_grid_to_world must be affine")
    linear = transform[:3, :3]
    scales = np.linalg.norm(linear, axis=0)
    if (scales <= 0).any() or not np.allclose(scales, scales[0], atol=1e-6):
        raise ValueError("scene_grid_to_world must use one positive uniform scale")
    basis = linear / scales[None, :]
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6):
        raise ValueError("scene_grid_to_world axes must be orthonormal")
    if not np.isclose(np.linalg.det(basis), 1.0, atol=1e-6):
        raise ValueError("scene_grid_to_world must be right-handed")
    return transform, basis, float(scales[0])


def _validate_image_resolution(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("image_resolution must be a positive int or (H,W)")
    if isinstance(value, int):
        height = width = value
    elif isinstance(value, Sequence) and len(value) == 2:
        height, width = value
    else:
        raise ValueError("image_resolution must be a positive int or (H,W)")
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
    ):
        raise ValueError("image_resolution must contain positive integers")
    return height, width


def _points_world(value: object) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("visible_points_world must have shape [P,3]")
    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("visible_points_world must be non-empty and finite")
    return points


def _bool_mask(value: object, size: int, name: str) -> np.ndarray:
    mask = np.asarray(value)
    if mask.shape != (size,) or mask.dtype != np.bool_:
        raise TypeError(f"{name} must be bool with shape [{size}]")
    return np.ascontiguousarray(mask)


def _camera_points(points_world: np.ndarray, cam2world: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points_world, np.ones((len(points_world), 1), dtype=np.float64)], axis=1
    )
    return (homogeneous @ np.linalg.inv(cam2world).T)[:, :3]


def _project_camera_points(
    camera_points: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    depth = -camera_points[:, 2]
    safe = np.where(depth > 0, depth, 1.0)
    pixels = np.empty((len(camera_points), 2), dtype=np.float64)
    pixels[:, 0] = intrinsics[0, 0] * camera_points[:, 0] / safe + intrinsics[0, 2]
    pixels[:, 1] = -intrinsics[1, 1] * camera_points[:, 1] / safe + intrinsics[1, 2]
    return pixels, depth


def _backproject_pixels_at_planar_depth(
    pixels_uv: np.ndarray,
    planar_depth: float,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
) -> np.ndarray:
    inverse_k = np.linalg.inv(intrinsics)
    pixel_h = np.concatenate(
        [pixels_uv, np.ones((len(pixels_uv), 1), dtype=np.float64)], axis=1
    )
    direction_cv = pixel_h @ inverse_k.T
    if (np.abs(direction_cv[:, 2]) <= 1e-12).any():
        raise AdaptiveSceneGeometryError(
            "invalid_backprojection_ray", "crop pixel produced a zero-z ray"
        )
    direction_cv /= direction_cv[:, 2:3]
    camera_points = np.stack(
        [
            direction_cv[:, 0] * planar_depth,
            -direction_cv[:, 1] * planar_depth,
            np.full(len(pixels_uv), -planar_depth, dtype=np.float64),
        ],
        axis=1,
    )
    homogeneous = np.concatenate(
        [camera_points, np.ones((len(camera_points), 1), dtype=np.float64)], axis=1
    )
    return (homogeneous @ cam2world.T)[:, :3]


def _minimum(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def partition_roi_support(
    *,
    planar_depth: np.ndarray,
    source_pixel_uv: np.ndarray,
    stable_point_id: np.ndarray,
    target_winners: np.ndarray,
    roi_valid_support: np.ndarray,
    outlier_filter_mode: str,
    outlier_mad_threshold: float,
    z_start_quantile: float,
    quantile_method: str,
    visible_point_containment_tolerance: float,
    minimum_roi_valid_support: int,
    minimum_post_filter_support: int,
    minimum_containment_inliers: int,
) -> RoiSupportPartition:
    depth = np.asarray(planar_depth, dtype=np.float64)
    if depth.ndim != 1 or not np.isfinite(depth).all():
        raise ValueError("planar_depth must be a finite vector")
    point_count = len(depth)
    pixels = np.asarray(source_pixel_uv, dtype=np.float64)
    ids = np.asarray(stable_point_id)
    if pixels.shape != (point_count, 2) or not np.isfinite(pixels).all():
        raise ValueError("source_pixel_uv must be finite [P,2]")
    if ids.shape != (point_count,) or not np.issubdtype(ids.dtype, np.integer):
        raise TypeError("stable_point_id must be an integer vector")
    winners = _bool_mask(target_winners, point_count, "target_winners")
    valid = _bool_mask(roi_valid_support, point_count, "roi_valid_support")
    if (valid & ~winners).any():
        raise ValueError("roi_valid_support must be a subset of target_winners")
    if (valid & ((depth <= 0) | ~np.isfinite(depth))).any():
        raise ValueError("ROI-valid support must have finite positive depth")
    min_valid = _minimum(minimum_roi_valid_support, "minimum_roi_valid_support")
    min_post = _minimum(minimum_post_filter_support, "minimum_post_filter_support")
    min_inliers = _minimum(
        minimum_containment_inliers, "minimum_containment_inliers"
    )
    if int(valid.sum()) < min_valid:
        raise AdaptiveSceneGeometryError(
            "insufficient_roi_valid_support",
            f"found {int(valid.sum())}; require {min_valid}",
        )
    if not isinstance(outlier_mad_threshold, (float, int)) or outlier_mad_threshold <= 0:
        raise ValueError("outlier_mad_threshold must be positive")
    post = valid.copy()
    if outlier_filter_mode == "none-v1":
        pass
    elif outlier_filter_mode == "mad-symmetric-v1":
        values = depth[valid]
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad > 0:
            robust_sigma = 1.4826 * mad
            post[valid] = (
                np.abs(values - median)
                <= float(outlier_mad_threshold) * robust_sigma
            )
    else:
        raise ValueError("unsupported outlier_filter_mode")
    filtered = valid & ~post
    if int(post.sum()) < min_post:
        raise AdaptiveSceneGeometryError(
            "insufficient_post_filter_support",
            f"found {int(post.sum())}; require {min_post}",
        )
    if (
        not isinstance(z_start_quantile, (float, int))
        or not 0.0 <= float(z_start_quantile) <= 1.0
    ):
        raise ValueError("z_start_quantile must be in [0,1]")
    if not isinstance(quantile_method, str) or not quantile_method:
        raise ValueError("quantile_method must be a non-empty string")
    if (
        not isinstance(visible_point_containment_tolerance, (float, int))
        or visible_point_containment_tolerance < 0
    ):
        raise ValueError("visible_point_containment_tolerance must be non-negative")

    post_indices = np.flatnonzero(post)
    order = np.lexsort(
        (
            ids[post_indices].astype(np.int64, copy=False),
            pixels[post_indices, 0],
            pixels[post_indices, 1],
            depth[post_indices],
        )
    )
    ordered_depth = depth[post_indices[order]]
    try:
        z_start = float(
            np.quantile(
                ordered_depth,
                float(z_start_quantile),
                method=quantile_method,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported quantile_method: {quantile_method}") from exc
    threshold = z_start - float(visible_point_containment_tolerance)
    front = post & (depth < threshold)
    containment = post & ~front
    if int(containment.sum()) < min_inliers:
        raise AdaptiveSceneGeometryError(
            "insufficient_containment_inliers",
            f"found {int(containment.sum())}; require {min_inliers}",
        )
    if not np.array_equal(valid, filtered | post) or bool((filtered & post).any()):
        raise RuntimeError("ROI valid partition invariant failed")
    if not np.array_equal(post, front | containment) or bool(
        (front & containment).any()
    ):
        raise RuntimeError("post-filter partition invariant failed")
    identity = {
        "pipeline": ROI_SUPPORT_SET_PIPELINE_VERSION,
        "q": float(z_start_quantile),
        "method": quantile_method,
        "interpolation": quantile_method,
        "finite_order": "depth,v,u,stable_point_id",
        "tie": "lexicographic-stable-point-id-v1",
        "boundary": "depth<z_start-tolerance-is-front;exact-boundary-is-inlier",
        "numpy_version": str(np.__version__),
    }
    return RoiSupportPartition(
        target_winners=winners,
        roi_valid_support=valid,
        roi_filter_excluded=filtered,
        roi_post_filter_support=post,
        front_quantile_excluded=front,
        containment_inliers=containment,
        z_start_camera=z_start,
        quantile_identity=identity,
    )


def _cube_points(resolution: int) -> tuple[np.ndarray, np.ndarray]:
    if resolution != LOCAL_GRID_RESOLUTION:
        raise ValueError("adaptive scene conditioning requires R16")
    indices = np.stack(
        np.meshgrid(
            np.arange(resolution, dtype=np.int16),
            np.arange(resolution, dtype=np.int16),
            np.arange(resolution, dtype=np.int16),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    local = -0.5 + indices.astype(np.float64) / float(resolution - 1)
    expected_flat = (
        indices[:, 0].astype(np.int64) * resolution + indices[:, 1]
    ) * resolution + indices[:, 2]
    if not np.array_equal(expected_flat, np.arange(resolution ** 3)):
        raise RuntimeError("adaptive R16 flatten order is not x/y/z")
    return indices, local


def _frustum_audit(
    *,
    crop_box_full: np.ndarray,
    intrinsics: np.ndarray,
    z_start_camera: float,
    node_camera_points: np.ndarray,
    corner_camera_points: np.ndarray,
    epsilon_world: float,
    epsilon_pixels: float,
) -> FrustumOverlapAudit:
    """Measure signed crop-frustum violations without affecting acceptance.

    Positive values are outside the corresponding half-space, zero is on its
    boundary, and negative values are inside.  Lateral camera-plane equations
    are normalized, so their values are metric world distances under the rigid
    camera transform.  Pixel violations are retained separately for visual QA.
    """
    x0, y0, x1, y1 = crop_box_full

    def signed(camera_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(camera_points, dtype=np.float64)
        pixels, depth = _project_camera_points(points, intrinsics)
        pixel_violation = np.stack(
            [
                x0 - pixels[:, 0],
                pixels[:, 0] - x1,
                y0 - pixels[:, 1],
                pixels[:, 1] - y1,
            ],
            axis=1,
        )

        fx = float(intrinsics[0, 0])
        fy = float(intrinsics[1, 1])
        cx = float(intrinsics[0, 2])
        cy = float(intrinsics[1, 2])
        inside_normals = np.asarray(
            [
                [fx, 0.0, -(cx - x0)],
                [-fx, 0.0, -(x1 - cx)],
                [0.0, -fy, -(cy - y0)],
                [0.0, fy, -(y1 - cy)],
            ],
            dtype=np.float64,
        )
        lateral_world = -(points @ inside_normals.T) / np.linalg.norm(
            inside_normals, axis=1
        )[None, :]
        front_world = (float(z_start_camera) - depth)[:, None]
        world_violation = np.concatenate([lateral_world, front_world], axis=1)
        invalid = ~np.isfinite(points).all(axis=1) | ~np.isfinite(depth)
        pixel_violation[invalid] = np.inf
        world_violation[invalid] = np.inf
        return pixel_violation, world_violation

    node_pixel_violation, node_world_violation = signed(node_camera_points)
    corner_pixel_violation, corner_world_violation = signed(corner_camera_points)
    node_inside = (
        (node_pixel_violation <= float(epsilon_pixels)).all(axis=1)
        & (node_world_violation[:, 4] <= float(epsilon_world))
    )
    corner_inside = (
        (corner_pixel_violation <= float(epsilon_pixels)).all(axis=1)
        & (corner_world_violation[:, 4] <= float(epsilon_world))
    )
    max_pixel = node_pixel_violation.max(axis=0)
    max_world = node_world_violation.max(axis=0)
    return FrustumOverlapAudit(
        schema_version=FRUSTUM_OVERLAP_AUDIT_VERSION,
        halfspace_names=FRUSTUM_HALFSPACE_NAMES,
        corner_inside_count=int(corner_inside.sum()),
        corner_total_count=int(len(corner_inside)),
        node_inside_count=int(node_inside.sum()),
        node_total_count=int(len(node_inside)),
        corner_inside_ratio=float(corner_inside.mean()),
        node_inside_ratio=float(node_inside.mean()),
        max_signed_lateral_violation_pixels=np.ascontiguousarray(max_pixel),
        max_signed_violation_world=np.ascontiguousarray(max_world),
        max_lateral_overhang_pixels=float(max(max_pixel.max(), 0.0)),
        max_lateral_overhang_world=float(max(max_world[:4].max(), 0.0)),
    )


def compute_adaptive_scene_geometry(
    *,
    intrinsics: object,
    cam2world: object,
    scene_grid_to_world: object,
    crop_box_full: object,
    image_resolution: int | Sequence[int],
    visible_points_world: object,
    source_pixel_uv: object,
    stable_point_id: object,
    target_winners: object,
    roi_valid_support: object,
    roi_side_multiplier: float,
    min_roi_side_world: float,
    max_roi_side_world: float,
    outlier_filter_mode: str = "none-v1",
    outlier_mad_threshold: float = 3.5,
    z_start_quantile: float = 0.05,
    quantile_method: str = "linear",
    minimum_roi_valid_support: int = 1,
    minimum_post_filter_support: int = 1,
    minimum_containment_inliers: int = 1,
    visible_point_containment_tolerance: float = 1e-6,
    frustum_audit_epsilon_world: float = 1e-9,
    frustum_audit_epsilon_pixels: float = 1e-9,
    local_grid_resolution: int = LOCAL_GRID_RESOLUTION,
    reject_hard_outside: bool = True,
    visible_support_padding_cells: float | None = None,
    side_tolerance_world: float = 0.0,
    front_tolerance_world: float = 0.0,
    centered_post_scale: float = 1.0,
) -> AdaptiveSceneGeometry:
    """Build an endpoint-aligned scene-axis R16 cube from crop and visible points."""
    k = _validate_intrinsics(intrinsics)
    camera = _validate_rigid_transform(cam2world, "cam2world")
    scene_to_world, scene_basis, scene_scale = _validate_scene_transform(
        scene_grid_to_world
    )
    height, width = _validate_image_resolution(image_resolution)
    crop = np.asarray(crop_box_full, dtype=np.float64)
    if crop.shape != (4,) or not np.isfinite(crop).all():
        raise ValueError("crop_box_full must be finite [x0,y0,x1,y1]")
    x0, y0, x1, y1 = crop
    if x1 <= x0 or y1 <= y0 or not np.isclose(x1 - x0, y1 - y0, atol=1e-8):
        raise ValueError("crop_box_full must be a positive square in pixel-edge space")
    points_world = _points_world(visible_points_world)
    pixels = np.asarray(source_pixel_uv, dtype=np.float64)
    if pixels.shape != (len(points_world), 2) or not np.isfinite(pixels).all():
        raise ValueError("source_pixel_uv must be finite [P,2]")
    stable_ids = np.asarray(stable_point_id)
    if stable_ids.shape != (len(points_world),) or not np.issubdtype(
        stable_ids.dtype, np.integer
    ):
        raise TypeError("stable_point_id must be integer [P]")
    camera_support = _camera_points(points_world, camera)
    projected_support, support_depth = _project_camera_points(camera_support, k)
    if not np.allclose(projected_support, pixels, rtol=0.0, atol=1e-4):
        raise AdaptiveSceneGeometryError(
            "source_pixel_projection_mismatch",
            "stored source pixels do not match K/cam2world projection",
            max_error=float(np.abs(projected_support - pixels).max()),
        )
    partition = partition_roi_support(
        planar_depth=support_depth,
        source_pixel_uv=pixels,
        stable_point_id=stable_ids,
        target_winners=_bool_mask(target_winners, len(points_world), "target_winners"),
        roi_valid_support=_bool_mask(
            roi_valid_support, len(points_world), "roi_valid_support"
        ),
        outlier_filter_mode=outlier_filter_mode,
        outlier_mad_threshold=outlier_mad_threshold,
        z_start_quantile=z_start_quantile,
        quantile_method=quantile_method,
        visible_point_containment_tolerance=visible_point_containment_tolerance,
        minimum_roi_valid_support=minimum_roi_valid_support,
        minimum_post_filter_support=minimum_post_filter_support,
        minimum_containment_inliers=minimum_containment_inliers,
    )

    if (
        not isinstance(roi_side_multiplier, (float, int))
        or roi_side_multiplier <= 0
        or not isinstance(min_roi_side_world, (float, int))
        or not isinstance(max_roi_side_world, (float, int))
        or min_roi_side_world <= 0
        or max_roi_side_world < min_roi_side_world
    ):
        raise ValueError("ROI side policy must be finite, positive, and ordered")
    for name, value in (
        ("frustum_audit_epsilon_world", frustum_audit_epsilon_world),
        ("frustum_audit_epsilon_pixels", frustum_audit_epsilon_pixels),
    ):
        if (
            not isinstance(value, (float, int))
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and non-negative")
    if (
        isinstance(centered_post_scale, bool)
        or not isinstance(centered_post_scale, (float, int))
        or not np.isfinite(centered_post_scale)
        or centered_post_scale < 1.0
    ):
        raise ValueError("centered_post_scale must be finite and >= 1")
    centered_post_scale = float(centered_post_scale)
    z_start = partition.z_start_camera
    crop_corners_uv = np.asarray(
        [[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64
    )
    crop_corners_world = _backproject_pixels_at_planar_depth(
        crop_corners_uv, z_start, k, camera
    )
    projected_scene_axes = crop_corners_world @ scene_basis
    extents = projected_scene_axes.max(axis=0) - projected_scene_axes.min(axis=0)
    cross_section_side = float(extents.max())
    if not np.isfinite(cross_section_side) or cross_section_side <= 0:
        raise AdaptiveSceneGeometryError(
            "invalid_crop_cross_section", "crop frustum cross section is degenerate"
        )
    camera_forward_world = camera[:3, :3] @ np.asarray([0.0, 0.0, -1.0])
    camera_forward_world /= np.linalg.norm(camera_forward_world)
    forward_scene_components = scene_basis.T @ camera_forward_world
    crop_center_uv = np.asarray([[(x0 + x1) / 2.0, (y0 + y1) / 2.0]])

    visible_clamped_solution: VisibleClampedSceneCubeSolution | None = None
    if visible_support_padding_cells is None:
        roi_side = float(
            np.clip(
                cross_section_side * float(roi_side_multiplier),
                float(min_roi_side_world),
                float(max_roi_side_world),
            )
        )
        half_side = roi_side / 2.0
        z_center = z_start + half_side * float(
            np.abs(forward_scene_components).sum()
        )
        center_world = _backproject_pixels_at_planar_depth(
            crop_center_uv, z_center, k, camera
        )[0]
        roi_algorithm = ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION
    else:
        hard_support = points_world[partition.roi_post_filter_support]
        requirements = compute_visible_clamped_side_requirements(
            visible_support_world=hard_support,
            scene_basis=scene_basis,
            crop_cross_section_side_world=cross_section_side,
            roi_side_multiplier=roi_side_multiplier,
            min_roi_side_world=min_roi_side_world,
            max_roi_side_world=max_roi_side_world,
            local_grid_resolution=local_grid_resolution,
            visible_support_padding_cells=visible_support_padding_cells,
            side_tolerance_world=side_tolerance_world,
        )
        roi_side = requirements.roi_side_world
        half_side = roi_side / 2.0
        z_center = z_start + half_side * float(
            np.abs(forward_scene_components).sum()
        )
        desired_center_world = _backproject_pixels_at_planar_depth(
            crop_center_uv, z_center, k, camera
        )[0]
        visible_clamped_solution = solve_visible_clamped_scene_cube(
            visible_support_world=hard_support,
            scene_basis=scene_basis,
            crop_cross_section_side_world=cross_section_side,
            desired_center_world=desired_center_world,
            roi_side_multiplier=roi_side_multiplier,
            min_roi_side_world=min_roi_side_world,
            max_roi_side_world=max_roi_side_world,
            local_grid_resolution=local_grid_resolution,
            visible_support_padding_cells=visible_support_padding_cells,
            side_tolerance_world=side_tolerance_world,
            containment_tolerance_world=visible_point_containment_tolerance,
        )
        center_world = visible_clamped_solution.center_world
        roi_algorithm = VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION

    base_roi_side = float(roi_side)
    roi_side = base_roi_side * centered_post_scale
    if roi_side > float(max_roi_side_world) + float(side_tolerance_world):
        raise AdaptiveSceneGeometryError(
            "centered_post_scale_exceeds_maximum",
            "center-preserving expansion exceeds the sealed maximum side",
            base_roi_side_world=base_roi_side,
            centered_post_scale=centered_post_scale,
            scaled_roi_side_world=roi_side,
            max_roi_side_world=float(max_roi_side_world),
        )

    local_to_world = np.eye(4, dtype=np.float64)
    local_to_world[:3, :3] = scene_basis * roi_side
    local_to_world[:3, 3] = center_world
    world_to_local = np.linalg.inv(local_to_world)
    local_to_scene = np.linalg.inv(scene_to_world) @ local_to_world
    center_scene_h = np.linalg.inv(scene_to_world) @ np.asarray(
        [*center_world, 1.0], dtype=np.float64
    )
    center_scene = center_scene_h[:3] / center_scene_h[3]
    roi_side_scene = roi_side / scene_scale

    indices, local_points = _cube_points(local_grid_resolution)
    local_h = np.concatenate(
        [local_points, np.ones((len(local_points), 1), dtype=np.float64)], axis=1
    )
    world_points = (local_h @ local_to_world.T)[:, :3]
    camera_points = _camera_points(world_points, camera)
    node_pixels, node_depth = _project_camera_points(camera_points, k)
    in_camera = (
        np.isfinite(node_pixels).all(axis=1)
        & (node_depth > 0)
        & (node_pixels[:, 0] >= 0)
        & (node_pixels[:, 0] < width)
        & (node_pixels[:, 1] >= 0)
        & (node_pixels[:, 1] < height)
    )
    size = np.asarray([width, height], dtype=np.float64)
    feature_queries = 2.0 * (node_pixels + 0.5) / size - 1.0
    depth_queries = 2.0 * node_pixels / size - 1.0
    ray_norm = np.linalg.norm(camera_points, axis=1)
    cosine = np.zeros_like(node_depth)
    valid_norm = np.isfinite(ray_norm) & (ray_norm > 0) & np.isfinite(node_depth)
    cosine[valid_norm] = node_depth[valid_norm] / ray_norm[valid_norm]
    cosine[~np.isfinite(cosine)] = 0.0
    local_step_world = roi_side / float(local_grid_resolution - 1)

    corner_local = np.stack(
        np.meshgrid(*[np.asarray([-0.5, 0.5])] * 3, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    corner_h = np.concatenate(
        [corner_local, np.ones((8, 1), dtype=np.float64)], axis=1
    )
    corner_world = (corner_h @ local_to_world.T)[:, :3]
    corner_camera = _camera_points(corner_world, camera)
    corner_pixels, corner_depth = _project_camera_points(corner_camera, k)
    nearest_support_depth = float(corner_depth.min())
    front_slack = float(z_start - nearest_support_depth)
    if visible_clamped_solution is None and centered_post_scale == 1.0:
        if not np.isclose(
            nearest_support_depth,
            z_start,
            rtol=0.0,
            atol=max(1e-8, float(visible_point_containment_tolerance)),
        ):
            raise RuntimeError("support-function front anchor invariant failed")
    elif nearest_support_depth > z_start + float(front_tolerance_world):
        raise AdaptiveSceneGeometryError(
            "visible_clamped_front_policy_failed",
            "nearest cube support lies behind the robust front plane",
            nearest_cube_support_depth=nearest_support_depth,
            z_start_camera=z_start,
            front_tolerance_world=float(front_tolerance_world),
        )

    support_h = np.concatenate(
        [points_world, np.ones((len(points_world), 1), dtype=np.float64)], axis=1
    )
    support_local = (support_h @ world_to_local.T)[:, :3]
    tolerance_local = float(visible_point_containment_tolerance) / roi_side
    if visible_clamped_solution is None:
        hard_support_mask = partition.containment_inliers
        hard_limit_local = 0.5 + tolerance_local
    else:
        hard_support_mask = partition.roi_post_filter_support
        hard_limit_local = (
            0.5
            - visible_clamped_solution.padding_fraction
            + tolerance_local
        )
    hard_outside = hard_support_mask & (
        (np.abs(support_local) > hard_limit_local).any(axis=1)
    )
    category_counts = partition.counts(hard_outside)
    if reject_hard_outside and hard_outside.any():
        raise AdaptiveSceneGeometryError(
            "visible_point_outside_adaptive_roi",
            "containment inlier lies outside the scene-axis cube",
            hard_outside_count=int(hard_outside.sum()),
            support_category_counts=category_counts.tolist(),
        )

    audit = _frustum_audit(
        crop_box_full=crop,
        intrinsics=k,
        z_start_camera=z_start,
        node_camera_points=camera_points,
        corner_camera_points=corner_camera,
        epsilon_world=frustum_audit_epsilon_world,
        epsilon_pixels=frustum_audit_epsilon_pixels,
    )
    projection = ProjectionGeometry(
        feature_queries_ndc=torch.from_numpy(feature_queries.astype(np.float32))[None],
        depth_queries_ndc=torch.from_numpy(depth_queries.astype(np.float32))[None],
        grid_depth=torch.from_numpy(node_depth.astype(np.float32))[None],
        in_camera=torch.from_numpy(in_camera)[None],
        cell_size=torch.tensor([[local_step_world]], dtype=torch.float32),
        grid_resolution=local_grid_resolution,
        depth_distance_mode="signed_camera_ray_v1",
        ray_forward_cosine=torch.from_numpy(cosine.astype(np.float32))[None],
    )
    return AdaptiveSceneGeometry(
        projection=projection,
        grid_indices_xyz=torch.from_numpy(indices.astype(np.int16)),
        local_points_xyz=torch.from_numpy(local_points.astype(np.float32)),
        world_points=torch.from_numpy(world_points),
        camera_points=torch.from_numpy(camera_points),
        original_pixels_uv=torch.from_numpy(node_pixels),
        local_to_world=torch.from_numpy(local_to_world),
        world_to_local=torch.from_numpy(world_to_local),
        local_to_scene=torch.from_numpy(local_to_scene),
        roi_center_world=torch.from_numpy(center_world),
        roi_center_scene=torch.from_numpy(center_scene),
        roi_side_world=torch.tensor(roi_side, dtype=torch.float64),
        roi_side_scene=torch.tensor(roi_side_scene, dtype=torch.float64),
        cross_section_side_world=torch.tensor(
            cross_section_side, dtype=torch.float32
        ),
        z_start_camera=torch.tensor(z_start, dtype=torch.float64),
        nearest_cube_support_depth=torch.tensor(
            nearest_support_depth, dtype=torch.float64
        ),
        crop_frustum_corners_world=torch.from_numpy(crop_corners_world),
        support_partition=partition,
        support_category_counts=torch.from_numpy(category_counts),
        hard_outside_mask=np.ascontiguousarray(hard_outside),
        frustum_overlap_audit=audit,
        roi_algorithm=roi_algorithm,
        front_slack_world=torch.tensor(front_slack, dtype=torch.float64),
        visible_clamped_cube_solution=visible_clamped_solution,
        base_roi_side_world=torch.tensor(base_roi_side, dtype=torch.float64),
        centered_post_scale=torch.tensor(
            centered_post_scale, dtype=torch.float64
        ),
    )


__all__ = [
    "ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION",
    "FRUSTUM_OVERLAP_AUDIT_VERSION",
    "FRUSTUM_HALFSPACE_NAMES",
    "LOCAL_GRID_RESOLUTION",
    "LOCAL_TOKEN_COUNT",
    "ROI_SUPPORT_CATEGORY_COUNTS_SCHEMA",
    "ROI_SUPPORT_CATEGORY_NAMES",
    "ROI_SUPPORT_SET_PIPELINE_VERSION",
    "AdaptiveSceneGeometry",
    "AdaptiveSceneGeometryError",
    "FrustumOverlapAudit",
    "RoiSupportPartition",
    "compute_adaptive_scene_geometry",
    "partition_roi_support",
]
