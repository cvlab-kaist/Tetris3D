"""Whole-target frustum and interaction-context eligibility for every view tier."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .gpu_visibility import _mesh_arrays, rasterize_visibility
from .view_selection import visibility_percent_classification


def world_vertices(row, corpus_root):
    vertices, _ = _mesh_arrays(row['geometry'], corpus_root)
    matrix = np.asarray(row['source_local_to_render_world'], dtype=np.float64)
    return vertices @ matrix[:3, :3].T + matrix[:3, 3]


def frustum_report(vertices, view, camera_policy, margin_pixels):
    """All vertices inside the six planes implies every mesh triangle is inside."""
    matrix = np.asarray(view['cam2world'], dtype=np.float64)
    points = (np.asarray(vertices, dtype=np.float64) - matrix[:3, 3]) @ matrix[:3, :3]
    depth = -points[:, 2]
    near, far = float(camera_policy['near_clip']), float(camera_policy['far_clip'])
    resolution = int(camera_policy['resolution'])
    intrinsics = np.asarray(view['intrinsics_K'], dtype=np.float64)
    depth_ok = bool(np.isfinite(points).all() and np.all(depth > near) and np.all(depth < far))
    result = {'vertex_count': len(points), 'near_far_pass': depth_ok,
              'margin_pixels': float(margin_pixels), 'resolution': resolution}
    if not depth_ok:
        return {**result, 'complete_target_in_frustum': False, 'projected_bounds_pixels': None}
    u = intrinsics[0, 0] * points[:, 0] / depth + intrinsics[0, 2]
    v = intrinsics[1, 2] - intrinsics[1, 1] * points[:, 1] / depth
    bounds = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
    fits = bool(bounds[0] >= margin_pixels and bounds[1] >= margin_pixels
                and bounds[2] <= resolution-margin_pixels
                and bounds[3] <= resolution-margin_pixels)
    return {**result, 'complete_target_in_frustum': fits, 'projected_bounds_pixels': bounds,
            'depth_range': [float(depth.min()), float(depth.max())]}


def _preview_box(vertices):
    if len(vertices) < 4096:
        return None
    bounds = np.asarray((vertices.min(axis=0), vertices.max(axis=0)), dtype=np.float64)
    if not np.isfinite(bounds).all() or np.abs(bounds).max() > 1000:
        return None
    return np.asarray([(x, y, z) for x in bounds[:, 0]
                       for y in bounds[:, 1] for z in bounds[:, 2]])


def _preview_frustum_report(vertices, corners, view, camera_policy, margin_pixels):
    """Certify an enclosing box; otherwise run the unchanged vertex check.

    Positive-depth perspective extrema of a box occur at its corners. The
    fast certificate is restricted to bounded coordinates/intrinsics and
    depth above .01; a one-pixel and 1e-6 depth guard exceed float64 rounding
    error in this domain. These guards only select the fast path: ambiguous
    cases fall back to the original margin and all original vertices.
    """
    if corners is not None:
        matrix = np.asarray(view['cam2world'], dtype=np.float64)
        k = np.asarray(view['intrinsics_K'], dtype=np.float64)
        bounded = (np.isfinite(matrix).all() and np.isfinite(k).all()
                   and np.abs(matrix[:3, :3]).max() <= 2
                   and np.abs(matrix[:3, 3]).max() <= 1000
                   and np.abs(k).max() <= 10000 and min(k[0, 0], k[1, 1]) >= 1
                   and 1 <= int(camera_policy['resolution']) <= 10000)
        if bounded:
            report = frustum_report(corners, view, camera_policy, margin_pixels + 1)
            depth = report.get('depth_range')
            if (report['complete_target_in_frustum'] and depth
                    and depth[0] > max(.01, float(camera_policy['near_clip']) + 1e-6)
                    and depth[1] < float(camera_policy['far_clip']) - 1e-6):
                bounds = report['projected_bounds_pixels']
                return {**report, 'vertex_count': len(vertices),
                        'margin_pixels': float(margin_pixels),
                        'projected_bounds_pixels': [bounds[0]-1, bounds[1]-1, bounds[2]+1, bounds[3]+1],
                        'depth_range': [depth[0]-1e-6, depth[1]+1e-6],
                        'projection_bound_kind': 'conservative_world_aabb',
                        'projection_checked_points': 8}
    return frustum_report(vertices, view, camera_policy, margin_pixels)


def context_report(instance, amodal, label, policy):
    visible = int(np.count_nonzero(instance == label))
    area = int(np.count_nonzero(amodal))
    fraction = visible / area if area else 0.0
    minimum_pixels = math.ceil(instance.size * policy['minimum_context_frame_fraction'])
    passed = bool(area and visible > 0 and visible >= minimum_pixels
                  and policy['minimum_context_visible_fraction'] <= fraction <= 1.000001)
    preference = min(1.0, fraction / policy.get('preferred_context_visible_fraction', .2),
                     (visible / instance.size) / policy.get('preferred_context_frame_fraction', .002))
    return {'instance_label': int(label), 'visible_pixels': visible, 'frame_amodal_pixels': area,
            'visible_fraction_of_frame_amodal': fraction,
            'visible_frame_fraction': visible / instance.size,
            'minimum_visible_pixels': minimum_pixels, 'passes': passed,
            'preference_score': preference}


def audit_views(*, scene, corpus_root, target_id, views, config, gpu, gpu_lock,
                resolution, instances=None, target_amodals=None, preview_frustum=False):
    policy = config['view_safety']
    rows = {row['object_id']: row for row in scene['objects']}
    vertices = world_vertices(rows[target_id], corpus_root)
    boxes = {}

    def check(key, points, view):
        if preview_frustum:
            if key not in boxes:
                boxes[key] = _preview_box(points)
            return _preview_frustum_report(points, boxes[key], view, config['camera_policy'],
                                            policy['target_border_margin_pixels'])
        return frustum_report(points, view, config['camera_policy'],
                              policy['target_border_margin_pixels'])

    reports = [check(target_id, vertices, view) for view in views]
    if policy.get('frustum_scope') == 'complete_scene':
        all_world = {key: vertices if key == target_id else world_vertices(row, corpus_root)
                     for key, row in rows.items()}
        for view, report in zip(views, reports):
            objects = {key: dict(report) if key == target_id else check(key, points, view)
                for key, points in all_world.items()}
            report['scene_frustum_objects'] = objects
            report['all_scene_objects_in_frustum'] = all(r['complete_target_in_frustum'] for r in objects.values())
    if not views:
        return [], {}
    common = dict(contract=scene, corpus_root=corpus_root, candidates=views,
                  resolution=resolution, near_clip=config['camera_policy']['near_clip'],
                  far_clip=config['camera_policy']['far_clip'], gpu=gpu,
                  batch_size=config['rendering']['candidate_prepass_batch_size'], gpu_lock=gpu_lock)
    if instances is None or target_amodals is None:
        instances, target_amodals, _ = rasterize_visibility(target_id=target_id, **common)
    others = [key for key in rows if key != target_id]
    masks = {}
    for key in others:
        _, amodals, _ = rasterize_visibility(target_id=key, **common)
        masks[key] = amodals
    room = str(scene.get('interaction', '')).startswith('furniture_')
    required = min(1, len(others)) if room else len(others)
    for index, report in enumerate(reports):
        visibility = visibility_percent_classification(
            visible_pixels=int(np.count_nonzero(instances[index] == rows[target_id]['instance_label'])),
            amodal_pixels=int(np.count_nonzero(target_amodals[index])),
            visible_range=config['view_selection']['visible_fraction_range'],
            percent_bins=config['view_selection'].get('visibility_percent_bins', 100))
        context = {key: context_report(instances[index], masks[key][index],
                    int(rows[key]['instance_label']), policy) for key in others}
        passed = sum(value['passes'] for value in context.values())
        report.update({'policy': policy, 'context_resolution': resolution,
                       'context_scope': 'one_room_neighbor' if room else 'all_interaction_members',
                       'context_objects': context, 'required_context_objects': required,
                       'passing_context_objects': passed,
                       'context_preference_score': (max if room else min)(
                           (r['preference_score'] for r in context.values()), default=1.0),
                       'target_visibility': visibility,
                       'eligible': report['complete_target_in_frustum'] and report.get('all_scene_objects_in_frustum', True)
                                   and passed >= required and visibility['lower_pass']})
    return reports, masks


def select_safe_views(*, select_fn, candidates, instances, amodals, target_label,
                      config, scene, corpus_root, target_id, gpu, gpu_lock, target_dir):
    original = candidates['candidates']
    reports, _ = audit_views(scene=scene, corpus_root=corpus_root, target_id=target_id,
        views=original, config=config, gpu=gpu, gpu_lock=gpu_lock,
        resolution=config['camera_policy']['candidate_preview_resolution'], instances=instances,
        target_amodals=amodals, preview_frustum=True)
    allowed = [i for i, report in enumerate(reports) if report['eligible']]
    rejected_final = []
    while True:
        restricted = {**candidates, 'candidates': [dict(original[i],
            context_preference_score=reports[i]['context_preference_score']) for i in allowed]}
        selection = select_fn(candidates=restricted,
            instances=[instances[i] for i in allowed], amodals=[amodals[i] for i in allowed],
            target_label=target_label, config=config)
        if not selection['complete']:
            break
        final_reports, masks = audit_views(scene=scene, corpus_root=corpus_root,
            target_id=target_id, views=selection['selected'], config=config, gpu=gpu,
            gpu_lock=gpu_lock, resolution=config['resolution'])
        invalid = {view['candidate_index'] for view, report in zip(selection['selected'], final_reports)
                   if not report['eligible']}
        if not invalid:
            for view, report in zip(selection['selected'], final_reports):
                view['view_safety'] = report
            np.savez_compressed(Path(target_dir)/'context_amodals.npz',
                **{f'{i:04d}_{key}': mask for key, values in masks.items()
                   for i, mask in enumerate(values)})
            break
        rejected_final.extend(sorted(invalid))
        reduced = [i for i in allowed if original[i]['candidate_index'] not in invalid]
        if len(reduced) >= len(allowed):
            raise RuntimeError('View safety rejection did not remove a candidate')
        allowed = reduced
    selection['view_safety_audit'] = {
        'policy': config['view_safety'], 'original_candidate_count': len(original),
        'preview_frustum_rejections': sum(not r['complete_target_in_frustum'] for r in reports),
        'preview_scene_frustum_rejections': sum(not r.get('all_scene_objects_in_frustum', True) for r in reports),
        'preview_context_rejections': sum(r['passing_context_objects'] < r['required_context_objects'] for r in reports),
        'preview_target_visibility_rejections': sum(not r['target_visibility']['lower_pass'] for r in reports),
        'preview_eligible_count': sum(r['eligible'] for r in reports),
        'final_rejected_candidate_indices': rejected_final,
        'preview_candidates': [{'candidate_index': v['candidate_index'], **r} for v, r in zip(original, reports)]}
    return selection
