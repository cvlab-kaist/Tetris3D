"""Training crop proposals; unsupported proposals fall back to the same GT pair."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping

import numpy as np

from ..ss_crop_aug_v1.errors import CropAugGeometryRejected
from ..ss_crop_aug_v1.geometry import CORNERS, CropGeometry
from ..ss_nearest_surface_field_v1.geometry import _transform_points, _validate_affine
from .config import POLICY


CONTRACT_KEYS = (
    "roi_side_multiplier", "min_roi_side_world", "max_roi_side_world",
    "outlier_filter_mode", "outlier_mad_threshold", "z_start_quantile", "quantile_method",
    "minimum_roi_valid_support", "minimum_post_filter_support", "minimum_containment_inliers",
    "visible_point_containment_tolerance", "visible_support_padding_cells",
    "side_tolerance_world", "front_tolerance_world",
)


class InteractionCropRejected(CropAugGeometryRejected):

    def __init__(self, code: str, message: str, *, audit=None):
        prefix = f"{code}: "
        super().__init__(message if message.startswith(prefix) else prefix + message)
        self.code = code
        self.audit = dict(audit or {})


@dataclass(frozen=True)
class InteractionGeometry:
    geometry: CropGeometry
    audit: dict[str, Any]


def bool_mask(value, *, name: str, shape=None) -> np.ndarray:
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.ndim != 2 or (shape is not None and mask.shape != shape):
        raise ValueError(f"{name} must be a matching 2D bool mask")
    return mask


def mask_box(mask: np.ndarray) -> np.ndarray:
    mask = bool_mask(mask, name="visible mask")
    y, x = np.nonzero(mask)
    if not len(x):
        raise InteractionCropRejected("empty_appearance", "no appearance-visible target pixels")
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], dtype=np.float64)


def select_primitive_mask(*, segmentation, instance_labels: Mapping[str, int],
                          target_id: str, relation_mapping: Mapping[str, int],
                          variant: str, amodal_mask, augmentation_mask):
    """Select complete relation>0 object masks; analytic floor has no label."""
    seg = np.asarray(segmentation)
    if seg.ndim != 2 or not np.issubdtype(seg.dtype, np.integer):
        raise ValueError("segmentation must be a 2D integer label map")
    if target_id not in instance_labels:
        raise ValueError("target is absent from the instance inventory")
    labels = list(instance_labels.values())
    if (any(isinstance(x, bool) or not isinstance(x, Integral) or x <= 0 for x in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("object instance labels must be unique positive integers")
    context = set(instance_labels) - {target_id}
    if set(relation_mapping) != context:
        raise ValueError("relation mapping must explicitly cover every non-target object")
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0
           for x in relation_mapping.values()):
        raise ValueError("relation IDs must be nonnegative integers")
    augment = bool_mask(augmentation_mask, name="augmentation", shape=seg.shape)
    amodal = bool_mask(amodal_mask, name="amodal", shape=seg.shape)
    names = sorted(name for name in context if relation_mapping[name] > 0)
    ids = [int(instance_labels[name]) for name in names]
    primitive = np.isin(seg, ids)
    if variant in {"complete", "synthetic"}:
        primitive &= ~amodal
    elif variant != "natural":
        raise ValueError("variant must be complete, synthetic, or natural")
    primitive &= ~augment
    return primitive, names, ids


def outside_fraction(mask, box):
    y, x = np.nonzero(mask)
    if not len(x):
        return 0.0
    inside = (x + .5 >= box[0]) & (x + .5 < box[2]) & (y + .5 >= box[1]) & (y + .5 < box[3])
    return float((~inside).mean())


def target_box_contained(target_box, crop_box):
    """Require whole pixel footprints, including subpixel boundary clipping."""
    target_box, crop_box = np.asarray(target_box), np.asarray(crop_box)
    tolerance = 1e-8
    return bool(np.all(target_box[:2] >= crop_box[:2] - tolerance)
                and np.all(target_box[2:] <= crop_box[2:] + tolerance))


def pixel_roi(target_visible, primitive_visible, augmentation, *, visible_crop_multiplier=2.5):
    """Reject any target-clipping proposal; visible mode has no jitter."""
    target = bool_mask(target_visible, name="target appearance")
    primitive = bool_mask(primitive_visible, name="primitive appearance", shape=target.shape)
    expand = augmentation["crop_scale"]
    mode = augmentation["mode"]
    shift = np.asarray(augmentation["shift"], dtype=np.float64)
    if (isinstance(expand, bool) or not np.isscalar(expand) or not np.isfinite(expand)
            or expand <= 0 or shift.shape != (2,) or not np.isfinite(shift).all()
            or np.any(np.abs(shift) > 1)):
        raise ValueError("invalid finite expansion/shift draw")
    target_box = mask_box(target)
    target_side = float((target_box[2:] - target_box[:2]).max())
    center = (target_box[:2] + target_box[2:]) / 2
    if mode not in {"primitive", "visible25"}:
        raise ValueError("pixel ROI proposals require primitive or visible25 mode")
    if mode == "visible25" and (expand != 1 or np.any(shift != 0)):
        raise ValueError("visible25 mode does not allow jitter")
    multiplier = 2. if mode == "primitive" else visible_crop_multiplier
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("visible crop multiplier must be finite and positive")
    target2 = np.r_[center - target_side * multiplier / 2, center + target_side * multiplier / 2]
    primitive_box = mask_box(primitive) if mode == "primitive" and primitive.any() else None
    required = target2.copy()
    if primitive_box is not None:
        required[:2] = np.minimum(required[:2], primitive_box[:2])
        required[2:] = np.maximum(required[2:], primitive_box[2:])
    center = (required[:2] + required[2:]) / 2
    side = float((required[2:] - required[:2]).max())
    nominal = np.r_[center - side / 2, center + side / 2]
    shifted = center + shift * side
    actual_side = side * float(expand)
    box = np.r_[shifted - actual_side / 2, shifted + actual_side / 2]
    factor = 512 / actual_side
    affine = np.array([[factor, 0, -factor * box[0]],
                       [0, factor, -factor * box[1]], [0, 0, 1]], dtype=np.float64)
    audit = dict(policy=POLICY, target_box=target_box.tolist(), target2_box=target2.tolist(),
                 primitive_box=None if primitive_box is None else primitive_box.tolist(),
                 required_box=required.tolist(), nominal_box=nominal.tolist(), final_box=box.tolist(),
                 augmentation=dict(augmentation), crop_scale=actual_side / side,
                 final_side_over_target_visible_side=actual_side / target_side,
                 primitive_expansion_over_target2=side / (multiplier * target_side),
                 primitive_mask_contained=outside_fraction(primitive, box) == 0,
                 target_pixel_edges_contained=target_box_contained(target_box, box),
                 target_outside_crop_fraction=outside_fraction(target, box),
                 primitive_outside_crop_fraction=outside_fraction(primitive, box),
                 primitive_fallback=not bool(primitive.any()),
                 pixel_crop_is_projected_cube_bbox=False, gt_used_for_selection=False)
    if not audit["target_pixel_edges_contained"]:
        raise InteractionCropRejected("target_outside_crop",
            "crop scale/shift would clip appearance-visible target pixels", audit=audit)
    return box, affine, audit


def select_geometry(*, target_visible, primitive_visible, depth_visible, depth,
                    intrinsics, cam2world, augmentation, visible_crop_multiplier=2.5) -> InteractionGeometry:
    from data_toolkit.scene_object_training_pairs.bulk_preprocess import _contract
    from ..modules.spatial_control.adaptive_scene_geometry import (
        AdaptiveSceneGeometryError, compute_adaptive_scene_geometry, _project_camera_points,
        _validate_rigid_transform, _validate_intrinsics,
    )
    from ..modules.spatial_control.visible_clamped_scene_cube import VisibleClampedSceneCubeError

    box, affine, audit = pixel_roi(target_visible, primitive_visible, augmentation,
                                  visible_crop_multiplier=visible_crop_multiplier)
    depth = np.asarray(depth)
    if depth.ndim != 2 or depth.shape != np.asarray(target_visible).shape:
        raise ValueError("metric depth must match the source image masks")
    observed = bool_mask(depth_visible, name="target observed depth", shape=depth.shape)
    k = _validate_intrinsics(intrinsics)
    cam = _validate_rigid_transform(cam2world, "cam2world")
    valid = observed & np.isfinite(depth) & (depth > 0) & (depth < 1e4)
    y, x = np.nonzero(valid)
    if not len(x):
        raise InteractionCropRejected("empty_target_depth", "no finite positive target depth", audit=audit)
    z = depth[y, x].astype(np.float64)
    pixels = np.c_[x + .5, y + .5]
    camera = np.c_[(pixels[:, 0] - k[0, 2]) / k[0, 0] * z,
                   -(pixels[:, 1] - k[1, 2]) / k[1, 1] * z, -z]
    points = _transform_points(camera, cam)
    contract = _contract()
    settings = {key: getattr(contract, key) for key in CONTRACT_KEYS}
    audit["solver_settings"] = settings
    try:
        geometry = compute_adaptive_scene_geometry(
            intrinsics=k, cam2world=cam, scene_grid_to_world=cam,
            crop_box_full=box, image_resolution=depth.shape, visible_points_world=points,
            source_pixel_uv=pixels, stable_point_id=y.astype(np.int64) * depth.shape[1] + x,
            target_winners=np.ones(len(x), bool), roi_valid_support=np.ones(len(x), bool), **settings)
    except (AdaptiveSceneGeometryError, VisibleClampedSceneCubeError) as exc:
        details = dict(audit, solver_rejection_details=dict(getattr(exc, "details", {})))
        raise InteractionCropRejected(exc.code, str(exc), audit=details) from exc
    matrix = geometry.local_to_world.numpy().astype(np.float64)
    corners_camera = _transform_points(CORNERS, np.linalg.inv(cam) @ matrix)
    projected, corner_depth = _project_camera_points(corners_camera, k)
    if not np.isfinite(corner_depth).all() or np.any(corner_depth <= 1e-8):
        raise InteractionCropRejected("near_plane", "selected cube crosses camera near plane", audit=audit)
    projected_crop = (np.c_[projected, np.ones(8)] @ affine.T)[:, :2]
    via_crop_k, _ = _project_camera_points(corners_camera, affine @ k)
    error = float(np.abs(projected_crop - via_crop_k).max())
    if error >= 1e-8:
        raise RuntimeError("cube/crop camera projection invariant failed")
    audit.update(projection_roundtrip_error=error,
                 cube_corner_in_crop_ratio=geometry.frustum_overlap_audit.corner_inside_ratio,
                 cube_side_world=float(np.linalg.norm(matrix[:3, 0])),
                 cube_center_world=matrix[:3, 3].tolist(), observed_depth_pixels=len(x))
    return InteractionGeometry(CropGeometry(matrix, affine, box, projected,
                                           audit["crop_scale"]), audit)


def require_gt_contained(vertices_world, local_to_world, *, audit=None):
    """Test a proposal; its caller chooses the unchanged base on failure."""
    vertices = np.asarray(vertices_world, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("GT must have finite nonempty world vertices [N,3]")
    local = _transform_points(vertices, np.linalg.inv(local_to_world))
    outside = np.abs(local.astype(np.float32)).max(1) > .5
    details = dict(audit or {}, gt_outside_fraction=float(outside.mean()),
                   gt_max_abs=float(np.abs(local).max()))
    if outside.any():
        raise InteractionCropRejected("gt_outside_cube", "full GT target is outside selected cube", audit=details)
    return local, details


def prepare_training_geometry(*, base_cube, base_full_to_crop, vertices_world, faces,
                              target_visible, primitive_visible, depth_visible, depth,
                              intrinsics, cam2world, augmentation, visible_crop_multiplier=2.5):
    """Return geometry/support for this same pair; no geometric sample rejection.

    Mode 1 uses the original GT cube and original reader's amodal-crop affine.
    Failed mode 2/3 proposals fall back to that exact base, including support.
    Broken base GT or rasterization is fatal and never treated as a new pair.
    """
    from ..modules.spatial_control.adaptive_scene_geometry import _project_camera_points
    from ..ss_crop_aug_v1.support import support_from_world_mesh

    base = _validate_affine(base_cube, label="original GT cube").copy()
    affine = np.asarray(base_full_to_crop, dtype=np.float64)
    if affine.shape != (3, 3) or not np.isfinite(affine).all():
        raise ValueError("original GT crop affine must be finite [3,3]")
    try:
        _, containment = require_gt_contained(vertices_world, base)
    except CropAugGeometryRejected as exc:
        raise ValueError("original GT cube does not contain its source mesh") from exc
    crop = (np.array([[0., 0., 1.], [512., 512., 1.]]) @ np.linalg.inv(affine).T)[:, :2].reshape(-1)
    side = float(crop[2] - crop[0])
    if side <= 0 or not np.isclose(side, crop[3] - crop[1]):
        raise ValueError("original GT crop is not a positive square")
    target_box = mask_box(target_visible)
    if not target_box_contained(target_box, crop):
        raise ValueError("original GT crop clips appearance-visible target pixels")
    target_side = float((target_box[2:] - target_box[:2]).max())
    corners_camera = _transform_points(CORNERS, np.linalg.inv(cam2world) @ base)
    pixels, _ = _project_camera_points(corners_camera, intrinsics)
    requested = augmentation["mode"]
    if requested not in {"gt", "primitive", "visible25"}:
        raise ValueError("unknown training crop mode")
    base_audit = dict(policy=POLICY, requested_mode=requested, effective_mode="gt", fallback_reason=None,
                      augmentation=dict(augmentation), drawn_crop_scale=augmentation["crop_scale"], crop_scale=1.,
                      target_box=target_box.tolist(), target2_box=None, primitive_box=None,
                      required_box=None, nominal_box=crop.tolist(), final_box=crop.tolist(),
                      final_side_over_target_visible_side=side / target_side,
                      target_pixel_edges_contained=True,
                      target_outside_crop_fraction=outside_fraction(target_visible, crop),
                      primitive_outside_crop_fraction=outside_fraction(primitive_visible, crop),
                      cube_side_world=float(np.linalg.norm(base[:3, 0])), cube_center_world=base[:3, 3].tolist(),
                      gt_crop_source="original reader amodal affine and original base cube",
                      pixel_crop_is_projected_cube_bbox=False, **containment)
    selected = InteractionGeometry(CropGeometry(base, affine.copy(), crop, pixels, 1.), base_audit)
    if requested != "gt":
        try:
            proposed = select_geometry(target_visible=target_visible, primitive_visible=primitive_visible,
                depth_visible=depth_visible, depth=depth, intrinsics=intrinsics, cam2world=cam2world,
                augmentation=augmentation, visible_crop_multiplier=visible_crop_multiplier)
            _, audit = require_gt_contained(vertices_world, proposed.geometry.local_to_world, audit=proposed.audit)
            audit.update(requested_mode=requested, effective_mode=requested, fallback_reason=None,
                         drawn_crop_scale=augmentation["crop_scale"])
            selected = InteractionGeometry(proposed.geometry, audit)
        except InteractionCropRejected as exc:
            selected.audit.update(fallback_reason=exc.code, failed_proposal=exc.audit)
    try:
        coords = support_from_world_mesh(vertices_world, faces, selected.geometry.local_to_world)
    except CropAugGeometryRejected as exc:
        if selected.audit["effective_mode"] == "gt":
            raise ValueError("original GT support is invalid") from exc
        failed = selected.audit
        selected = InteractionGeometry(CropGeometry(base, affine.copy(), crop, pixels, 1.),
                                       dict(base_audit, fallback_reason="support_unavailable", failed_proposal=failed))
        try:
            coords = support_from_world_mesh(vertices_world, faces, base)
        except CropAugGeometryRejected as base_exc:
            raise ValueError("original GT support is invalid") from base_exc
    return selected, coords
