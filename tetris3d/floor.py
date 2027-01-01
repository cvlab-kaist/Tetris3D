from __future__ import annotations

import cv2
import numpy as np


def frame_from_depth(depth, k, union):
    from scripts.depth_frame import depth_plane_camera_frame

    valid = np.isfinite(depth) & (depth > 0) & (depth < 10000)
    candidate = cv2.erode(
        (~union & valid).astype(np.uint8),
        np.ones((11, 11), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    ids = np.flatnonzero(candidate)
    chosen = ids[:: max(1, int(np.ceil(len(ids) / 200000)))]
    y, x = np.divmod(chosen, depth.shape[1])
    z = depth.ravel()[chosen].astype(np.float64)
    points = np.column_stack(
        ((x + 0.5 - k[0, 2]) * z / k[0, 0], -(y + 0.5 - k[1, 2]) * z / k[1, 1], -z)
    )
    camera, audit = depth_plane_camera_frame(points)
    assert np.allclose(camera[:3, :3] @ camera[:3, :3].T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(camera[:3, :3]), 1.0)
    world = points @ camera[:3, :3].T + camera[:3, 3]
    inliers = np.abs(world[:, 2]) <= audit["threshold"]
    lo, hi = np.quantile(world[inliers, :2], [0.005, 0.995], axis=0)
    pad = 0.05 * (hi - lo)
    lo -= pad
    hi += pad
    vertices = np.array(
        [[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]], dtype=np.float32
    )
    recovered = (world - camera[:3, 3]) @ camera[:3, :3]
    uv = np.column_stack(
        (
            -recovered[:, 0] / recovered[:, 2] * k[0, 0] + k[0, 2],
            recovered[:, 1] / recovered[:, 2] * k[1, 1] + k[1, 2],
        )
    )
    error = float(np.abs(uv - np.column_stack((x + 0.5, y + 0.5))).max())
    assert error < 1e-6
    return dict(
        **audit,
        vertices_world=vertices.tolist(),
        faces=[[0, 1, 2], [0, 2, 3]],
        full_background_candidates=len(ids),
        fitted_background_sample=len(chosen),
        background_sampling="deterministic row-major stride, at most 200000 points",
        reprojection_max_error_pixels=error,
        fitted_before_depth_dropout=True,
        shared_across_variants=True,
        use_gt_geometry=False,
    )


def supplied_frame(value: dict) -> dict:
    """Read a horizontal support quad in a Z-up world."""
    camera = np.asarray(value["cam2world_opengl"], dtype=np.float64)
    quad = np.asarray(value["vertices_world"], dtype=np.float64)
    if (
        camera.shape != (4, 4)
        or not np.isfinite(camera).all()
        or not np.allclose(camera[3], [0, 0, 0, 1], atol=1e-7)
        or not np.allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(camera[:3, :3]), 1, atol=1e-6)
    ):
        raise ValueError("floor.cam2world_opengl must be a right-handed rigid pose")
    if (
        quad.shape != (4, 3)
        or not np.isfinite(quad).all()
        or np.ptp(quad[:, 2]) > 1e-6
        or not cv2.isContourConvex(quad[:, :2].astype(np.float32))
        or cv2.contourArea(quad[:, :2].astype(np.float32), oriented=True) <= 1e-9
    ):
        raise ValueError("floor.vertices_world needs a nondegenerate horizontal CCW quad")
    return dict(
        cam2world_opengl=camera.tolist(),
        vertices_world=quad.tolist(),
        faces=[[0, 1, 2], [0, 2, 3]],
        method="provided",
    )


def support_preview(vertices, cubes):
    """Clip the infinite plane to the combined grid bounds for GLB display only."""
    low, high = vertices[:, :2].min(0), vertices[:, :2].max(0)
    for matrix in cubes:
        center = matrix[:2, 3]
        radius = 0.5 * np.abs(matrix[:2, :3]).sum(axis=1)
        low = np.minimum(low, center - radius)
        high = np.maximum(high, center + radius)
    z = vertices[0, 2]
    return np.array([[low[0], low[1], z], [high[0], low[1], z],
                     [high[0], high[1], z], [low[0], high[1], z]])
