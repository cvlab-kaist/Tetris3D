"""Inference-only SS reframe; SLat training and checkpoint topology unchanged."""
from __future__ import annotations

from itertools import product
import numpy as np

from ..inference.slat_continuation import generated_crop_affine, prepare_slat_input, floor_source
from ..modules.spatial_control.adaptive_scene_geometry import compute_adaptive_scene_geometry
from ..ss_nearest_surface_field_v1.geometry import _validate_affine, _transform_points


def endpoint_cell_bounds(coords):
    coords = np.asarray(coords)
    if (coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0
            or not np.issubdtype(coords.dtype, np.integer)
            or coords.min() < 0 or coords.max() > 63):
        raise ValueError("SS support must be nonempty integer R64 xyz")
    return (np.maximum((coords-.5)/63-.5, -.5),
            np.minimum((coords+.5)/63-.5, .5))


def remap_endpoint_cells(coords, old_to_world, new_to_world):
    """Conservative positive-volume overlap, with no boundary-touch inflation."""
    old = _validate_affine(old_to_world, label="SS frame")
    new = _validate_affine(new_to_world, label="SLat frame")
    relative = np.linalg.inv(new) @ old
    diagonal = np.diag(relative[:3, :3])
    if not np.allclose(relative[:3,:3], np.diag(diagonal), rtol=0, atol=1e-8) or np.any(diagonal <= 0):
        raise ValueError("refit must preserve SS axes and orientation")
    lower, upper = endpoint_cell_bounds(coords)
    lower = lower * diagonal + relative[:3,3]
    upper = upper * diagonal + relative[:3,3]
    if lower.min() < -.5-1e-8 or upper.max() > .5+1e-8:
        raise ValueError("refit would discard generated SS cells")
    first = np.maximum(0, np.floor((lower+.5)*63-.5+1e-9).astype(int)+1)
    last = np.minimum(63, np.ceil((upper+.5)*63+.5-1e-9).astype(int)-1)
    occupancy = np.zeros((64,64,64), dtype=bool)
    for lo, hi in zip(first, last):
        if np.any(hi < lo):
            raise ValueError("positive cell volume disappeared during refit")
        occupancy[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1] = True
    return np.ascontiguousarray(np.argwhere(occupancy), dtype=np.int32)


def refit_generated_frame(coords, *, old_to_world, depth, target_mask, intrinsics, cam2world):
    """Training solver, with predicted-cell envelope in place of GT alpha."""
    from data_toolkit.scene_object_training_pairs.bulk_preprocess import _contract

    contract = _contract()
    lower, upper = endpoint_cell_bounds(coords)
    envelope = np.array(list(product(*zip(lower.min(0), upper.max(0)))))
    world = _transform_points(envelope, old_to_world)
    camera_points = _transform_points(world, np.linalg.inv(cam2world))
    if np.any(-camera_points[:,2] <= 1e-8):
        raise ValueError("SS support crosses the camera near plane")
    box, affine = generated_crop_affine(coords, local_to_world=old_to_world,
                                       intrinsics=intrinsics, cam2world=cam2world)
    depth = np.asarray(depth)
    valid = np.asarray(target_mask, dtype=bool) & np.isfinite(depth) & (depth>0) & (depth<1e4)
    rows, cols = np.nonzero(valid)
    z = depth[rows,cols].astype(np.float64)
    pixels = np.stack([cols+.5, rows+.5], axis=1)
    camera = np.stack([(pixels[:,0]-intrinsics[0,2])/intrinsics[0,0]*z,
                       -(pixels[:,1]-intrinsics[1,2])/intrinsics[1,1]*z, -z], axis=1)
    points = _transform_points(camera, cam2world)
    roi = ((pixels >= box[:2]) & (pixels < box[2:])).all(1)
    geometry = compute_adaptive_scene_geometry(intrinsics=intrinsics, cam2world=cam2world,
        scene_grid_to_world=cam2world, crop_box_full=box, image_resolution=depth.shape,
        visible_points_world=points, source_pixel_uv=pixels,
        stable_point_id=rows.astype(np.int64)*depth.shape[1]+cols,
        target_winners=np.ones(len(rows), dtype=bool), roi_valid_support=roi,
        roi_side_multiplier=contract.roi_side_multiplier,
        min_roi_side_world=contract.min_roi_side_world, max_roi_side_world=contract.max_roi_side_world,
        outlier_filter_mode=contract.outlier_filter_mode,
        outlier_mad_threshold=contract.outlier_mad_threshold,
        z_start_quantile=contract.z_start_quantile, quantile_method=contract.quantile_method,
        minimum_roi_valid_support=contract.minimum_roi_valid_support,
        minimum_post_filter_support=contract.minimum_post_filter_support,
        minimum_containment_inliers=contract.minimum_containment_inliers,
        visible_point_containment_tolerance=contract.visible_point_containment_tolerance,
        visible_support_padding_cells=contract.visible_support_padding_cells)
    matrix = geometry.local_to_world.numpy().astype(np.float64)
    local = _transform_points(world, np.linalg.inv(matrix))
    expansion = max(1., float(np.abs(local).max())*2*(1+1e-6))
    matrix[:3,:3] *= expansion
    if np.linalg.norm(matrix[:3,0]) > contract.max_roi_side_world:
        raise ValueError("containment refit exceeds training cube size bound")
    return matrix, affine, {"solver": "training-camera-aligned-visible-clamped",
        "containment_centered_expansion": expansion,
        "ss_support_crop_box": box.tolist(), "visible_depth_pixel_count": len(rows)}


def prepare_reframed_slat_input(*, frame_policy="preserve", depth=None,
                               floor_z_world=None, **kwargs):
    """Rebuild image/projection/field/export in one frame, never latent-rescale."""
    if frame_policy not in {"preserve", "refit_generated_v1"}:
        raise ValueError("unsupported SLat frame policy")
    old = np.asarray(kwargs["local_to_world"], dtype=np.float64)
    values = dict(kwargs)
    detail = {}
    if frame_policy == "refit_generated_v1":
        if depth is None:
            raise ValueError("refit needs original target-visible metric depth")
        matrix, affine, detail = refit_generated_frame(values["coords"], old_to_world=old,
            depth=depth, target_mask=values["segmentation"]==values["target_instance_id"],
            intrinsics=values["intrinsics"], cam2world=values["cam2world"])
        values["coords"] = remap_endpoint_cells(values["coords"], old, matrix)
        values.update(local_to_world=matrix, ss_full_to_crop=affine, crop_mode="ss-projected")
    else:
        matrix = old
    values["sources"] = list(values["sources"])
    values["relation_by_source"] = dict(values.get("relation_by_source") or {})
    if floor_z_world is not None:
        if any(source.source_id == "__virtual_floor__" for source in values["sources"]):
            raise ValueError("supply floor height separately so the patch follows the new cube")
        values["sources"].append(floor_source(matrix, floor_z_world, values["field_spec"].tau_cells))
        values["relation_by_source"]["__virtual_floor__"] = 1
    prepared = prepare_slat_input(**values)
    prepared.audit["frame_refit"] = {"policy": frame_policy,
        "old_local_to_world": old.tolist(), "new_local_to_world": matrix.tolist(),
        "old_local_to_new_local": (np.linalg.inv(matrix)@old).tolist(),
        "support_policy": "endpoint-cell-positive-volume-overlap-v1", **detail}
    return prepared
