"""Use a smaller margin only when interacting masks expand the target bbox."""

import numpy as np


def bounding_box(mask):
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 2 or not mask.any():
        raise ValueError("Expected a nonempty bool mask on the original image lattice")
    rows, columns = np.nonzero(mask)
    return np.array([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1])


def select_crop_scale(target_visible, interaction_union):
    target_visible = np.asarray(target_visible)
    interaction_union = np.asarray(interaction_union)
    if target_visible.shape != interaction_union.shape:
        raise ValueError("Target and union must use the same image lattice")
    target_box = bounding_box(target_visible)
    union_box = bounding_box(interaction_union)
    if np.any(target_visible & ~interaction_union):
        raise ValueError("Union dropped target-visible pixels")
    changes = np.r_[union_box[:2] < target_box[:2], union_box[2:] > target_box[2:]]
    expanded = bool(changes.any())
    scale = 1.2 if expanded else 1.5
    center = (union_box[:2] + union_box[2:]) / 2.0
    side = float(np.max(union_box[2:] - union_box[:2])) * scale
    crop_box = np.r_[center - side / 2.0, center + side / 2.0]
    assert np.all(crop_box[:2] <= union_box[:2])
    assert np.all(crop_box[2:] >= union_box[2:])
    return scale, dict(
        policy="interaction_bbox_expanded1p2_otherwise1p5_v1",
        target_bbox_xyxy=target_box.tolist(),
        union_bbox_xyxy=union_box.tolist(),
        expanded=expanded,
        expanded_edges=[
            name for name, changed in zip(("left", "top", "right", "bottom"), changes) if changed
        ],
        selected_scale=scale,
        initial_crop_box_xyxy=crop_box.tolist(),
        crop_union_fully_inside=True,
        floor_affects_scale_selection=False,
        floor_containment_can_enlarge_final_cube_and_crop=True,
    )
