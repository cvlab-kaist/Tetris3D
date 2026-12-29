"""Observed context RGB and target visibility remain separate conditions."""
from __future__ import annotations

import numpy as np

from ..utils.occluded_amodal_conditioning import (
    PixelRoles, build_occluded_dino_inputs, derive_pixel_roles,
    patch_valid_fraction, sample_query_valid_weight,
)


def build_union_inputs(*, scene_rgb, appearance_rgb, segmentation,
                       target_instance_id, instance_inventory,
                       context_instance_ids, variant, amodal_mask,
                       effective_target_visible, augmentation_mask,
                       full_to_crop, feature_queries, in_camera):
    """Use legacy warping kernels with explicit context/target role rasters."""
    physical = derive_pixel_roles(segmentation, target_instance_id=target_instance_id,
                                  instance_inventory=instance_inventory,
                                  minimum_visible_support=1)
    context_ids = tuple(int(x) for x in context_instance_ids)
    if target_instance_id in context_ids or not set(context_ids).issubset(set(instance_inventory)):
        raise ValueError("context RGB IDs must be declared non-target instances")
    primitive = np.isin(segmentation, context_ids)
    target = np.ascontiguousarray(effective_target_visible, dtype=np.bool_)
    augment = np.ascontiguousarray(augmentation_mask, dtype=np.bool_)
    if variant == "natural":
        ignore = physical.ignore | augment
        context_ignore = ignore & ~primitive
        rgb = np.array(scene_rgb, copy=True)
    elif variant in {"complete", "synthetic"}:
        primitive &= ~np.asarray(amodal_mask, dtype=np.bool_)
        ignore = augment if variant == "synthetic" else np.zeros_like(target)
        context_ignore = ignore.copy()
        rgb = np.array(appearance_rgb, copy=True)
        rgb[primitive] = scene_rgb[primitive]
    else:
        raise ValueError(f"unsupported appearance variant: {variant}")
    primitive &= ~augment
    keep = (target | primitive) & ~augment
    rgb[~keep] = 0
    context_roles = PixelRoles(keep, ~(keep | context_ignore), context_ignore,
                               physical.unknown_labels, physical.unknown_pixel_count)
    target_roles = PixelRoles(target, ~(target | ignore), ignore,
                              physical.unknown_labels, physical.unknown_pixel_count)
    images = build_occluded_dino_inputs(rgb, segmentation, context_roles,
        target_instance_id=target_instance_id, full_to_crop=full_to_crop,
        masked=True, effective_role_audit=True)
    target_images = build_occluded_dino_inputs(appearance_rgb, segmentation, target_roles,
        target_instance_id=target_instance_id, full_to_crop=full_to_crop,
        masked=True, effective_role_audit=True)
    target_weights = sample_query_valid_weight(
        patch_valid_fraction(target_images.scene.ignore_resample_support),
        feature_queries, in_camera)
    return images, target_weights, {
        "supplied_rgb8": rgb, "rgb_keep_mask": keep,
        "primitive_visible_mask": primitive, "target_visible_mask": target,
        "target_ignore_mask": ignore, "context_ignore_mask": context_ignore,
        "target_patch_valid_ratio": patch_valid_fraction(target_images.scene.ignore_resample_support),
        "selected_context_instance_ids": list(context_ids), "variant": variant,
    }
