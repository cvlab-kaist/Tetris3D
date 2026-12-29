"""One additional CA-only full-frame image from the realized appearance."""

import numpy as np

from ..utils.occluded_amodal_conditioning import full_frame_affine
from ..utils.scene_roi_image_preprocessing import warp_scene_roi_rgb8


def full_scene_ca_image(appearance_rgb: np.ndarray) -> np.ndarray:
    """Keep observed context, using the existing pixel-edge/bilinear convention.

    Input MUST be the parent's realized appearance (including its exact
    synthetic mask), not an unoccluded target render or a re-drawn variant.
    No target roles, projection queries, camera or cube are returned/modified.
    """
    rgb = np.asarray(appearance_rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) <= 0:
        raise ValueError("scene CA appearance must be nonempty uint8 HWC RGB")
    affine = full_frame_affine(rgb.shape[:2], 512)
    return warp_scene_roi_rgb8(rgb, affine, (512, 512))
