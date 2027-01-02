"""Freeze the target cube across depth selection, fitting the floor for direct relations."""

from __future__ import annotations

import itertools

import numpy as np

from .crop_policy import select_crop_scale


def transform(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def floor_anchors(points, center, vertices):
    """Project target support and cube center vertically onto the existing plane."""
    vertices = np.asarray(vertices, dtype=np.float64)
    normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal
    assert normal[2] > 0.5, "World +Z must be the fitted floor normal direction"
    offset = -float(normal @ vertices[0])
    assert np.max(np.abs(vertices @ normal + offset)) < 1e-6
    anchors = np.vstack([points, center]).copy()
    anchors[:, 2] = -(anchors[:, :2] @ normal[:2] + offset) / normal[2]
    return anchors, dict(
        normal=normal.tolist(),
        offset=offset,
        floor_xy_extent_used=False,
        anchor_policy="vertical projection of every full-clean target point plus cube center",
    )


def enclosing_projected_crop(matrix, camera, intrinsics, base_box):
    corners = transform(np.array(list(itertools.product([-0.5, 0.5], repeat=3))), matrix)
    camera_points = transform(corners, np.linalg.inv(camera))
    depth = -camera_points[:, 2]
    if np.any(depth <= 1e-6):
        raise ValueError(
            "Floor expansion crosses the camera plane. Check the target's floor relation, "
            "camera pose and depth."
        )
    uv = np.column_stack(
        [
            intrinsics[0, 0] * camera_points[:, 0] / depth + intrinsics[0, 2],
            intrinsics[1, 2] - intrinsics[1, 1] * camera_points[:, 1] / depth,
        ]
    )
    low = np.minimum(uv.min(0), base_box[:2])
    high = np.maximum(uv.max(0), base_box[2:])
    center = (low + high) / 2
    side = float(np.max(high - low))
    box = np.r_[center - side / 2, center + side / 2]
    affine = np.array(
        [[512 / side, 0, -box[0] * 512 / side], [0, 512 / side, -box[1] * 512 / side], [0, 0, 1.0]]
    )
    assert np.all(uv >= box[:2] - 1e-6) and np.all(uv <= box[2:] + 1e-6)
    return box, affine


def crop_support_for_step(labels, step, mode):
    target = labels == step["instance_id"]
    contexts = []
    if mode == "interaction_visible1p5_floorvertical":
        allowed = {1, 2, 3, 4}
        contexts = [
            x
            for x in step["contexts"]
            if x["geometry"] != "support_plane" and x["relation_id"] in allowed
        ]
    elif mode != "target_visible1p3_floorvertical":
        raise ValueError(mode)
    ids = [step["instance_id"], *[x["instance_id"] for x in contexts]]
    support = np.isin(labels, ids)
    assert np.all(support[target])
    return support, [x["source_id"] for x in contexts]


def prepare_fixed_cube(
    full_request,
    condition_request,
    spec,
    *,
    fraction,
    crop_scale,
    crop_support_mask,
    support_vertices_world,
    floor_relation,
):
    from pixal3d.exact_depth_floor_v1.geometry import build_exact_surface_field
    from pixal3d.inference.comob_gso_eval import (
        crop_support_audit,
        query_alignment_audit,
    )
    from pixal3d.inference.occluded_amodal import (
        prepare_occluded_amodal_spatial_control,
    )
    from pixal3d.utils import occluded_amodal_geometry as geometry

    target = full_request.segmentation == full_request.target_instance_id
    crop_scale, selection = select_crop_scale(target, crop_support_mask)
    native_compute = geometry.compute_adaptive_scene_geometry
    native_crop = geometry.visible_square_crop_affine
    captured = {}

    def capture(**options):
        assert not captured, "Expected one native geometry computation"
        candidate = native_compute(**options)
        captured.update(options=options, candidate=candidate)
        return candidate

    kwargs = dict(
        crop_first_side_scale=crop_scale,
        crop_support_mask=crop_support_mask,
        depth_support_policy="exact_surface_if_legacy_empty_v1",
    )
    geometry.compute_adaptive_scene_geometry = capture
    try:
        base = prepare_occluded_amodal_spatial_control(full_request, spec, **kwargs)
    finally:
        geometry.compute_adaptive_scene_geometry = native_compute
    base_matrix = base.geometry.local_to_world.numpy()
    full_world = captured["options"]["visible_points_world"]
    anchors, plane = floor_anchors(full_world, base_matrix[:3, 3], support_vertices_world)
    # The plane is always context. Only a direct floor relation constrains the cube.
    fit_floor = floor_relation != "none"
    scale = 1.0
    if fit_floor:
        base_anchor_local = transform(anchors, np.linalg.inv(base_matrix))
        scale = max(1.0, float(np.max(np.abs(base_anchor_local))) / (0.5 - 1e-6))
    if scale > 1.0:
        candidate = native_compute(**captured["options"], centered_post_scale=scale)
        matrix = candidate.local_to_world.numpy()
        box, affine = enclosing_projected_crop(
            matrix, full_request.cam2world, full_request.intrinsics, base.crop_box_pixel_edges
        )
    else:
        candidate = captured["candidate"]
        matrix = base_matrix
        box, affine = base.crop_box_pixel_edges, base.full_to_crop
    expected = base_matrix.copy()
    expected[:3, :3] *= scale
    assert np.allclose(matrix, expected, atol=1e-11, rtol=1e-11)

    def fixed(**options):
        for key in ("intrinsics", "cam2world", "scene_grid_to_world", "image_resolution"):
            assert np.array_equal(options[key], captured["options"][key]), key
        assert np.array_equal(options["crop_box_full"], box)
        return candidate

    def fixed_crop(*args, **options):
        return box.copy(), affine.copy()

    geometry.compute_adaptive_scene_geometry = fixed
    geometry.visible_square_crop_affine = fixed_crop
    try:
        full = prepare_occluded_amodal_spatial_control(full_request, spec, **kwargs)
        prepared = prepare_occluded_amodal_spatial_control(condition_request, spec, **kwargs)
    finally:
        geometry.compute_adaptive_scene_geometry = native_compute
        geometry.visible_square_crop_affine = native_crop

    source = np.asarray(full_request.metric_depth)
    supplied = np.asarray(condition_request.metric_depth)
    selected = supplied > 0
    target = condition_request.segmentation == condition_request.target_instance_id
    assert np.array_equal(source[selected], supplied[selected])
    assert int(selected.sum()) == int(np.ceil(fraction * (source > 0).sum()))
    assert np.array_equal(prepared.canonical_depth, supplied)
    assert np.array_equal(prepared.target_mask, target)
    assert not np.any(supplied[~target])
    for name in (
        "crop_rgb_512",
        "scene_rgb_1024",
        "target_mask",
        "crop_box_pixel_edges",
        "full_to_crop",
        "crop_patch_valid_ratio",
        "scene_patch_valid_ratio",
    ):
        assert np.array_equal(getattr(full, name), getattr(prepared, name)), name
    for name in ("local_to_world", "world_to_local"):
        assert np.array_equal(
            getattr(full.geometry, name).numpy(), getattr(prepared.geometry, name).numpy()
        ), name
    inverse = np.linalg.inv(matrix)
    floor_local = transform(anchors, inverse)
    target_local = transform(full_world, inverse)
    floor_outside = int(np.count_nonzero(np.max(np.abs(floor_local), axis=1) > 0.5))
    target_outside = int(np.count_nonzero(np.max(np.abs(target_local), axis=1) > 0.5 + 1e-6))
    assert target_outside == 0
    assert not fit_floor or floor_outside == 0
    basis = matrix[:3, :3] / np.linalg.norm(matrix[:3, 0])
    assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(basis), 1.0)
    support_audit = crop_support_audit(crop_support_mask, prepared.full_to_crop)
    assert support_audit["visible_pixels_outside_crop"] == 0
    projection = query_alignment_audit(
        np.indices((16, 16, 16)).reshape(3, -1).T,
        16,
        matrix,
        condition_request,
        prepared.geometry.projection.feature_queries_ndc.numpy().reshape(-1, 2),
        np.array(condition_request.scene_rgb.shape[:2])[::-1],
    )
    assert projection["projection_max_error_pixels"] < 0.01
    exact = build_exact_surface_field(
        scene_depth=supplied,
        visible_mask=target,
        intrinsics=condition_request.intrinsics,
        cam2world=condition_request.cam2world,
        local_to_world=matrix,
    )
    assert exact.depth_valid_mask.any(), "Expanded cube lost all exact depth cells"
    audit = dict(
        passed=True,
        policy="local_vertical_floor_containment_v1" if fit_floor else "visible_target_cube_v1",
        floor_relation=floor_relation,
        fit_floor=fit_floor,
        fraction=fraction,
        base_crop_scale=crop_scale,
        centered_cube_expansion=scale,
        base_crop_box_pixel_edges=base.crop_box_pixel_edges.tolist(),
        final_crop_box_pixel_edges=box.tolist(),
        final_crop_side_over_base=float(
            (box[2] - box[0]) / (base.crop_box_pixel_edges[2] - base.crop_box_pixel_edges[0])
        ),
        base_cube_local_to_world=base_matrix.tolist(),
        full_depth_cube_local_to_world=matrix.tolist(),
        base_cube_side=float(np.linalg.norm(base_matrix[:3, 0])),
        final_cube_side=float(np.linalg.norm(matrix[:3, 0])),
        floor_plane=plane,
        floor_anchor_count=len(anchors),
        floor_anchors_outside_cube=floor_outside,
        full_target_depth_points_outside_cube=target_outside,
        floor_anchor_max_abs_local=float(np.max(np.abs(floor_local))),
        floor_anchors_world_sample=anchors[
            np.linspace(0, len(anchors) - 1, min(64, len(anchors)), dtype=int)
        ].tolist(),
        floor_added_to_image_bbox=False,
        full_floor_xy_extent_used=False,
        final_crop_policy="base visible bbox crop; when floor expansion is needed, enclosing square projection of the expanded cube plus base crop",
        projection=projection,
        crop_support=support_audit,
        full_depth_pixels=int((source > 0).sum()),
        condition_depth_pixels=int(selected.sum()),
        exact_depth_cells=int(exact.depth_valid_mask.sum()),
        target_rgb_mask_unchanged=True,
        depth_pixels_and_values_unchanged=True,
        cube_from_sparse_depth=False,
        anisotropic_scale_or_shear=False,
        gt_target_or_context_geometry_used=False,
        model_loaded=False,
    )
    audit["crop_selection"] = selection
    audit["crop_protocol"] = "expanded_bbox1p2"
    prepared.audit["crop_cube_policy"] = audit
    return prepared, audit
