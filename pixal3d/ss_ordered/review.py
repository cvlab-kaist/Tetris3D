"""Export an in-memory training sample to self-contained, path-free review data."""
from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from ..datasets.comob_simulation_relations import PHYSICAL_RELATION_NAMES
from .dataset import annotate_sample


def image_url(array, *, lossless=False):
    buf = BytesIO()
    Image.fromarray(np.ascontiguousarray(array, dtype=np.uint8)).save(
        buf, format='WEBP', quality=90, lossless=lossless, method=4)
    return 'data:image/webp;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def points_url(values):
    """Coordinates are integer grid indices, serialized without quantization."""
    return base64.b64encode(np.ascontiguousarray(values, dtype=np.uint8).tobytes()).decode('ascii')


def load_case(dataset, case, rows, occurrence):
    """Select real stochastic draws for coverage. Do not rewrite generated masks."""
    if 'sample_index' in case:
        sample = dataset.debug_sample((case['sample_index'], case.get('epoch', 0)))
        if sample['corpus_name'] != case['source'] or 'order' not in sample['_interaction_crop_debug']['audit']:
            raise ValueError('selected key is not the requested ordered render')
        return sample
    source = case['source']
    if source in {'comob', 'front'}:
        row = rows[case['scene']]
        tid, v = case['target'], case['view']
        key = f"{source}/{row['scene']}/{tid}/{v:04d}"
        if case.get('mode'):
            for _ in range(1024):
                if dataset.crop_aug_spec.draw(key, occurrence, 0)['mode'] == case['mode']:
                    break
                occurrence += 1
            else:
                raise ValueError('requested crop mode unavailable in this recipe')
        sample = dataset.reader.load(source, row, tid, variant=case['variant'], epoch=0,
                                     occurrence=occurrence, view_index=v)
    else:
        child_index = next(i for i, spec in enumerate(dataset.corpus_specs) if spec.name == source)
        pos = (dataset.ends[child_index-1] if child_index else 0) + case['pos']
        sample = dataset._legacy(pos, case['variant'], 0, occurrence)
        child = dataset.children[child_index]
        record = child._record_at(case['pos'])
        audit = sample['_interaction_crop_debug']['audit']
        ids = [s.split(':', 2)[-1] for s in sample['_interaction_crop_debug']['field']['source_ids']]
        audit.update(labels=child._camera(record)['instance_labels'],
                     order=ids+[audit['target']], kind='legacy',
                     role={t: PHYSICAL_RELATION_NAMES[int(audit['relation_mapping'][t])] for t in ids})
    return annotate_sample(sample, True)


def export_case(sample, title):
    """Review scene and RGB, depth and spatial tensors before model-side dropout."""
    info = sample['_interaction_crop_debug']
    audit, field = info['audit'], info['field']
    tid, roles = audit['target'], audit['role']
    order = audit['order']
    if not set(roles) <= set(order[:order.index(tid)]):
        raise ValueError('future object in field')
    ids = [key.split(':', 2)[-1] for key in field['source_ids']]
    if set(ids) != set(roles):
        raise ValueError('geometry inventory and previous objects differ')
    if np.any(info['supplied_rgb8'][~info['target_visible_mask']]):
        raise ValueError('non-target RGB')
    seg = info['segmentation']
    overlay = np.zeros((*seg.shape, 4), dtype=np.uint8)
    marks = []
    for index, t in enumerate(order):
        region = seg == audit['labels'][t]
        if not region.any():
            continue
        ys, xs = np.nonzero(region)
        center = (xs - xs.mean())**2 + (ys - ys.mean())**2
        j = int(center.argmin())
        color = [57, 236, 215] if t == tid else ([255, 184, 67] if t in roles else [194, 188, 241])
        overlay[region] = color + [52 if t != tid else 68]
        overlay[region & ~binary_erosion(region, iterations=3)] = color + [255]
        marks.append([index, int(xs[j]), int(ys[j])])
    depth = info['depth_evidence']['condition_depth']
    selected = info['depth_evidence']['condition_visible']
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if selected.any():
        z = depth[selected]
        a, b = np.percentile(z, [1, 99])
        fraction = np.clip((z - a) / max(float(b-a), 1.e-8), 0, 1)
        for axis, stops in enumerate(([255, 32, 66], [230, 205, 74], [139, 193, 140])):
            rgb[..., axis][selected] = np.interp(fraction, [0, .5, 1], stops)
    xyz = np.argwhere(sample['crop_aug_occupancy'][0].numpy())
    origin = field['nearest_source_ordinal']
    plane = sample['ordered_plane'].tolist()
    local = (xyz.astype(float) + .5) / 64 - .5
    transform = np.linalg.inv(info['cam2world']) @ info['local_to_world']
    camera = local @ transform[:3, :3].T + transform[:3, 3]
    uvz = (camera * [1, -1, -1]) @ info['intrinsics'].T
    out = (uvz[:, 2] <= 0) | (uvz[:, :2] < 0).any(axis=1) | (
        uvz[:, :2] >= uvz[:, 2:] * [seg.shape[1], seg.shape[0]]).any(axis=1)
    if np.max(np.abs(info['gt_local'].astype(np.float32))) > .5 or audit['target_outside_crop_fraction']:
        raise ValueError('incomplete 3D or 2D coverage')
    return dict(
        title=title, source=sample['corpus_name'], key=sample['physical_pair_key'].replace('\x1f','/'),
        variant=sample['amodal_input_variant'], requested=audit['requested_input_variant'],
        occurrence=int(sample['variant_occurrence']), epoch=int(sample['crop_aug_epoch']), kind=audit['kind'], order=order, marks=marks,
        target=tid, roles=roles, plane=plane, mode=audit['effective_mode'], draw=audit['requested_mode'],
        fallback=audit['fallback_reason'], crop=np.asarray(info['crop_box']).reshape(-1).tolist(),
        side=float(audit['cube_side_world']), outside=int(out.sum()), total=len(xyz),
        cameraOutside=int((~sample['scene_in_camera_mask']).sum()),
        depthCount=int(sample['exact_depth_valid_mask'].sum()),
        depthBefore=info['depth_evidence']['audit']['exact_cells_before'],
        pixels=int(info['target_visible_mask'].sum()), maskUnknown=int((~sample['ordered_relation_known']).sum()),
        occlusion=round(float(audit['physical_occlusion_fraction'])*100, 1),
        synthetic=round(float(sample['synthetic_occluded_fraction'])*100, 1),
        floorCount=int((origin == -1).sum()),previousCount=int((origin >= 0).sum()),
        winner={t: int((origin == j).sum()) for j, t in enumerate(ids)},
        raw=image_url(info['raw_scene_rgb']), overlay=image_url(overlay, lossless=True),
        rgb=image_url(sample['cond'].numpy(), lossless=True),
        context=image_url(sample['scene_cond'].numpy(), lossless=True),
        depth=image_url(rgb, lossless=True),
        gt=points_url(xyz[~out]), beyond=points_url(xyz[out]),
        floor=points_url(np.argwhere(origin == -1)), previous=points_url(np.argwhere(origin >= 0)),
        evidence=points_url(np.argwhere(sample['exact_depth_valid_mask'].numpy())))
