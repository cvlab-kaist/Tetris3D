"""Target-only RGB; related objects select the bbox, never the RGB content."""
from __future__ import annotations

import numpy as np

from ..ss_crop_aug_v1.images import build_union_inputs
from .config import RGB_POLICY


def build_target_inputs(*, scene_rgb, appearance_rgb, segmentation,
                        target_instance_id, instance_inventory, variant,
                        amodal_mask, effective_target_visible, augmentation_mask,
                        full_to_crop, feature_queries, in_camera):
    """Preserve existing appearance, ignore roles and DINO resampling kernels."""
    images, weights, audit = build_union_inputs(
        scene_rgb=scene_rgb, appearance_rgb=appearance_rgb, segmentation=segmentation,
        target_instance_id=target_instance_id, instance_inventory=instance_inventory,
        context_instance_ids=(), variant=variant, amodal_mask=amodal_mask,
        effective_target_visible=effective_target_visible, augmentation_mask=augmentation_mask,
        full_to_crop=full_to_crop, feature_queries=feature_queries, in_camera=in_camera)
    target = np.asarray(effective_target_visible, dtype=bool)
    if audit["primitive_visible_mask"].any() or np.any(audit["supplied_rgb8"][~target]):
        raise RuntimeError("non-target pixels leaked into interaction-crop RGB")
    audit["rgb_policy"] = RGB_POLICY
    return images, weights, audit
