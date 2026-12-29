from __future__ import annotations

import numpy as np

from scripts.support_plane import fit_support_plane


def depth_plane_camera_frame(points: np.ndarray) -> tuple[np.ndarray, dict]:
    """Choose a Z-up world gauge from depth alone, without changing metric scale."""
    fit = fit_support_plane(points, max_tilt_degrees=None)
    normal = np.asarray(fit.pop("normal"))
    offset = float(fit.pop("offset"))
    inliers = points[np.abs(points @ normal + offset) <= fit["threshold"]]
    center = np.median(inliers, axis=0)
    center -= normal * (normal @ center + offset)
    if normal @ (-center) < 0:
        normal = -normal
        offset = -offset
    right = np.array([1.0, 0.0, 0.0])
    right -= normal * (right @ normal)
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("dominant depth plane is parallel to camera-right; ambiguous tabletop frame")
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(normal, right), normal))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = -rotation @ center
    return matrix, dict(
        **fit,
        normal_camera_gl=normal.tolist(),
        offset_camera_gl=offset,
        origin_camera_gl=center.tolist(),
        cam2world_opengl=matrix.tolist(),
        intrinsics_source="provided scene intrinsics",
        extrinsics_source="single-view gauge from predicted support plane, not measured pose",
        gt_geometry_used=False,
        gt_scale_fit=False,
        metric_scale_multiplier=1.0,
        matches=[],
    )
