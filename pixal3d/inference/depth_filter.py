"""Opt-in rejection of uncertain depth discontinuities, without RGB changes."""
from __future__ import annotations

import numpy as np


def depth_discontinuity_keep_mask(
    depth: np.ndarray,
    visible: np.ndarray,
    *,
    relative_threshold: float = .02,
    absolute_threshold: float = .01,
    radius: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reject a band around same-object 8-neighbor depth jumps.

    A jump exceeds BOTH the absolute threshold (input depth units) and the
    relative threshold times the nearer depth. Both endpoints seed the band.
    Invalid/background/other-object neighbors are not compared. Call once per
    object with its already boundary-eroded mask. No values are interpolated.
    """
    import cv2

    depth = np.asarray(depth)
    visible = np.asarray(visible, dtype=bool)
    if depth.ndim != 2 or visible.shape != depth.shape:
        raise ValueError('depth and visibility must share a 2D pixel lattice')
    if (not np.isfinite(relative_threshold) or not np.isfinite(absolute_threshold)
            or relative_threshold <= 0 or absolute_threshold < 0):
        raise ValueError('depth jump thresholds must be finite and non-negative; relative >0')
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError('depth jump radius must be a non-negative integer')
    valid = visible & np.isfinite(depth) & (depth > 0)
    edge = np.zeros_like(valid)
    height, width = depth.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        left = (slice(0, height-dy), slice(max(0, -dx), min(width, width-dx)))
        right = (slice(dy, height), slice(max(0, dx), min(width, width+dx)))
        a, b = depth[left], depth[right]
        with np.errstate(invalid='ignore'):
            jump = (valid[left] & valid[right]
                    & (np.abs(a-b) > np.maximum(absolute_threshold,
                                                 relative_threshold*np.minimum(a, b))))
        edge[left] |= jump
        edge[right] |= jump
    band = cv2.dilate(edge.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    removed = band & valid
    keep = valid & ~removed
    report = dict(policy='same_object_8neighbor_depth_jump_band_v1',
        relative_threshold=float(relative_threshold), absolute_threshold=float(absolute_threshold),
        band_radius_pixels=radius, seed_pixels=int(edge.sum()), removed_pixels=int(removed.sum()),
        before_pixels=int(valid.sum()), retained_pixels=int(keep.sum()),
        rgb_visibility_modified=False, depth_values_interpolated=False)
    return keep, edge, report
