from __future__ import annotations

import numpy as np


def depth_visible_mask(depth: np.ndarray, visible: np.ndarray, pixels: int = 0) -> np.ndarray:
    """Erode depth evidence only, on the original depth pixel lattice.

    A 7x7 square removes a 3-pixel band from exterior and occlusion-hole
    boundaries. RGB, segmentation, camera, crop, and canonical cube are not
    modified. Invalid depth pixels are also excluded before erosion.
    """
    import cv2

    if not isinstance(pixels, int) or pixels < 0:
        raise ValueError("depth border erosion must be a non-negative integer")
    if depth.shape != visible.shape or visible.dtype != np.bool_:
        raise ValueError("depth and boolean target mask must share one pixel lattice")
    valid = visible & np.isfinite(depth) & (depth > 0) & (depth < 1.0e4)
    if pixels:
        valid = cv2.erode(
            valid.astype(np.uint8),
            np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
    return np.ascontiguousarray(valid)


def fit_support_plane(
    points: np.ndarray, *, seed: int = 20260916, max_tilt_degrees: float | None = 25.0
) -> dict:
    """Robust, upward-facing plane; no GT geometry or generated objects used."""
    p = np.asarray(points, dtype=np.float64)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 256:
        raise ValueError("not enough background depth for support plane")
    rng = np.random.default_rng(seed)
    subset = p[rng.choice(len(p), min(len(p), 16000), replace=False)]
    extent = float(np.ptp(np.quantile(subset, [0.01, 0.99], axis=0), axis=0).max())
    threshold = extent * 0.0075
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("invalid support-plane extent")
    best = None
    for _ in range(256):
        a, b, c = subset[rng.choice(len(subset), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        if normal[2] < 0:
            normal = -normal
        if max_tilt_degrees is not None and normal[2] < np.cos(np.deg2rad(max_tilt_degrees)):
            continue
        offset = -float(normal @ a)
        residual = np.abs(subset @ normal + offset)
        inside = residual <= threshold
        score = (int(inside.sum()), -float(np.median(residual[inside])))
        if best is None or score > best[0]:
            best = (score, normal, offset)
    if best is None or best[0][0] < 0.25 * len(subset):
        raise ValueError("no dominant near-horizontal background support plane")
    _, normal, offset = best
    for _ in range(4):
        support = subset[np.abs(subset @ normal + offset) <= threshold]
        center = support.mean(0)
        _, _, vt = np.linalg.svd(support - center, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        offset = -float(normal @ center)
    if max_tilt_degrees is not None and normal[2] < np.cos(np.deg2rad(max_tilt_degrees)):
        raise ValueError("refined support plane is too steep")
    residual = np.abs(p @ normal + offset)
    inside = residual <= threshold
    return dict(
        normal=normal,
        offset=offset,
        threshold=threshold,
        input_points=len(p),
        inlier_fraction=float(inside.mean()),
        inlier_residual_q50_q95=np.quantile(residual[inside], [0.5, 0.95]).tolist(),
        all_residual_q50_q95=np.quantile(residual, [0.5, 0.95]).tolist(),
    )
