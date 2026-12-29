"""Online SS inputs from target-specific COMOB renders and shared room cameras."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from data_toolkit.scene_object_training_pairs.bulk_preprocess import _decode_depth
from ..datasets.comob_simulation_relations import PHYSICAL_RELATION_IDS
from ..datasets.comob_stage2_ss import (
    PrimitiveCenterSidecar, composite_complete_rgb, generate_front_assumed_synthetic_mask,
)
from ..ss_interaction_crop_v2.datasets import _InteractionCropMixin
from ..ss_interaction_crop_v2.geometry import mask_box
from ..ss_nearest_surface_field_v1.geometry import (
    _PreparedTriangles, _local_floor_plane, build_nearest_surface_field,
)
from ..ss_nearest_surface_field_v1.relation import build_nearest_surface_relation_field
from ..tetris_crop_runtime.depth_dataset import apply_to_sample
from .bvh import query_bvh
from .index import mesh, read
from .order import observed_center, order_for_view, predecessors, seed_for, simulation_edges


def base_geometry(vertices, mask, cam):
    """Camera-aligned fallback with headroom around the complete 3D shape."""
    rotation = cam[:3, :3]
    points = (vertices - cam[:3, 3]) @ rotation
    side = float(np.ptp(points, axis=0).max()) * 1.1
    center = (points.max(axis=0) + points.min(axis=0)) * .5
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * side
    matrix[:3, 3] = rotation @ center + cam[:3, 3]
    box = mask_box(mask)
    center = (box[2:] + box[:2]) / 2
    scale = 512 / (1.2 * np.max(box[2:] - box[:2]))
    affine = np.diag([scale, scale, 1.])
    affine[:2, 2] = 256 - scale * center
    return matrix, affine


def prepare_neighbors(inventory, matrix, tau):
    """Cull only faces whose AABB lies strictly outside the expanded query cube."""
    inv = np.linalg.inv(matrix)
    triangles, ordinals, indices, ids = [], [], [], []
    total = 0
    for ordinal, (tid, obj) in enumerate(inventory.items()):
        vertices, faces = mesh(obj)
        total += len(faces)
        ids.append(f'{ordinal:06d}:previous:{tid}')
        xyz = (vertices @ inv[:3, :3].T + inv[:3, 3])[faces]
        bound = .5 + tau / 15 + 1.e-10
        keep = np.flatnonzero((xyz.max(axis=1) >= -bound).all(axis=1) &
                              (xyz.min(axis=1) <= bound).all(axis=1))
        tri = xyz[keep]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        valid = np.linalg.norm(normal, axis=1) > 1.e-15
        triangles.append(tri[valid])
        indices.append(keep[valid])
        ordinals.append(np.full(valid.sum(), ordinal, dtype=np.int32))
    tri = np.concatenate(triangles) if triangles else np.zeros((0, 3, 3))
    return _PreparedTriangles(
        triangles=tri, source_ordinals=np.concatenate(ordinals) if ordinals else np.zeros(0, np.int32),
        face_indices=np.concatenate(indices) if indices else np.zeros(0, np.int64),
        source_ids=tuple(ids), source_count=len(ids), available_source_count=len(ids),
        unavailable_source_count=0, input_face_count=total, dropped_face_count=total-len(tri))


def synthetic(child, visible, amodal, depth, k, cam, vertices, sha, key):
    """Use the legacy synthetic primitive generator with visible point centers."""
    rows, cols = np.nonzero(visible)
    z = depth[rows, cols].astype(np.float64)
    x = (cols + .5 - k[0, 2]) / k[0, 0] * z
    y = (rows + .5 - k[1, 2]) / k[1, 1] * z
    points = np.stack([x, -y, -z], axis=1) @ cam[:3, :3].T + cam[:3, 3]
    voxel = child.synthetic_visible_voxel_size_m
    _, first = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
    sidecar = PrimitiveCenterSidecar(
        candidate_centers_world=np.ascontiguousarray(points[np.sort(first)]),
        aabb_min_world=vertices.min(axis=0), aabb_max_world=vertices.max(axis=0),
        mesh_sha256=sha, source_mesh='materialized-target.npz', voxel_size_m=voxel)
    return generate_front_assumed_synthetic_mask(
        amodal_mask=amodal, intrinsics=k, cam2world=cam, sidecar=sidecar,
        sample_key=key, spec=child.synthetic_occlusion_spec)


class RenderedReader:
    """One worker-local adapter. Only the allowed inventory reaches the surface builder."""

    _finish_interaction_crop = _InteractionCropMixin._finish_interaction_crop
    _finalize_image_sample = _InteractionCropMixin._finalize_image_sample

    def __init__(self, child, seed, nearby):
        self.child = child
        self.crop_aug_spec = child.crop_aug_spec
        self.seed = seed
        self.nearby = nearby

    def _postprocess_exact_sample(self, *, record, sample, base_debug, include_debug):
        spec = self.child.ss_nearest_surface_field_spec
        matrix = sample['scene_local_to_world'].numpy()
        plane = _local_floor_plane(matrix, record['floor_z'])
        prepared = prepare_neighbors(record['inventory'], matrix, spec.tau_cells)
        field = build_nearest_surface_field(spec=spec, prepared=prepared, floor_plane_local=plane,
                                            triangle_query=query_bvh)
        rel = build_nearest_surface_relation_field(field=field, relation_by_object_id=record['mapping'])
        shape = (16, 16, 16)
        sample.update(
            context_surface_usdf=torch.from_numpy(field.surface_usdf.reshape(shape)),
            context_surface_normal=torch.from_numpy(field.surface_normal.reshape(*shape, 3)),
            context_surface_direction=torch.from_numpy(field.surface_direction.reshape(*shape, 3)),
            physical_attribute_ids=torch.from_numpy(rel.ids.reshape(shape)),
            physical_attribute_valid_mask=torch.from_numpy(rel.valid_mask.reshape(shape)),
            ss_nearest_surface_field_statistics=torch.from_numpy(field.statistics),
            ss_nearest_surface_relation_counts=torch.from_numpy(rel.counts))
        base_debug['ss_nearest_surface_field_v1'] = dict(
            field_floor_z_world=record['floor_z'], source_ids=list(prepared.source_ids),
            nearest_source_ordinal=field.nearest_source_ordinal.reshape(shape),
            nearest_points=field.nearest_points.reshape(*shape, 3))
        return sample

    def load(self, source, row, tid, *, variant, epoch, occurrence, view_index=None):
        started = time.perf_counter()
        self._crop_aug_epoch = epoch
        root = Path(row['path'])
        d = root / 'targets' / tid
        meta = read(root / 'mesh_instances.json')
        camera = read(d / 'cameras.json')
        if view_index is None:
            view_index = seed_for(self.seed, epoch, occurrence, row['scene'], tid) % len(camera['views'])
        view = camera['views'][view_index]
        k = np.array(view['intrinsics_K'], dtype=np.float64)
        cam = np.array(view['cam2world'], dtype=np.float64)
        labels = camera['instance_labels']
        name = f'{view_index:04d}'
        seg = np.asarray(Image.open(d / 'scene' / f'instance_{name}.png'))
        rgb = np.asarray(Image.open(d / 'scene' / f'rgb_{name}.webp').convert('RGB'))
        depth = np.asarray(_decode_depth(d / 'scene' / f'depth_{name}.exr'), dtype=np.float32)
        physical = seg == labels[tid]
        valid = physical & np.isfinite(depth) & (depth > 0) & (depth < 1.e4)
        if not valid.any():
            raise ValueError('target has no observed depth')
        static_ids = []
        if source == 'front':
            if variant != 'natural':
                raise ValueError('room views have no hidden RGB')
            with np.load(d / 'target_amodals.npz', allow_pickle=False) as archive:
                amodal = archive[f'{name}_{tid}']
            camera_id = str(view['room_view_index'])
            ids = row['views'][camera_id]
            edges = {(e['a'], e['b']): e['type'] for e in row['candidates'] if e['type'] != 'unknown'}
            room_label = max(labels.values()) + 1
            seg = np.where(seg == 0, room_label, seg.astype(np.int32))
            camera = dict(camera, instance_labels={**labels, '_room': room_label})
        else:
            rgba = np.asarray(Image.open(d / 'target' / f'rgb_{name}.webp').convert('RGBA'))
            amodal = np.ascontiguousarray(rgba[..., 3] > 0)
            camera_id = hashlib.sha256(k.tobytes() + cam.tobytes()).hexdigest()
            static_ids = [o['object_id'] for o in meta['objects'] if o.get('source_type') == 'primitive']
            if tid in static_ids:
                raise ValueError('A fixed primitive cannot be a training target')
            counts = np.bincount(seg.ravel())
            ids = [t for t in row['targets'] if t in labels and labels[t] < len(counts)
                   and counts[labels[t]] >= 200]
            if tid not in ids:
                raise ValueError('approved target with insufficient pixels')
            edges = {} if row['kind'] == 'furniture' else simulation_edges(
                row['kind'], read(meta['source_json'])['evidence'])
        if static_ids:
            ids = list(dict.fromkeys([*static_ids, *ids]))
        order, held = order_for_view(ids, edges, seed_for(self.seed, epoch, row['scene'], camera_id))
        if static_ids:
            order = static_ids + [t for t in order if t not in static_ids]
        centers = {}
        if source == 'front' and self.nearby:
            centers = {t: observed_center(seg == labels[t], depth, k) for t in order[:order.index(tid)+1]}
        roles = predecessors(order, tid, edges, held, centers=centers, limit=self.nearby)
        mapping = {t: PHYSICAL_RELATION_IDS.get(role, 0) for t, role in roles.items()}
        inventory = {obj['object_id']: obj for obj in meta['objects'] if obj['object_id'] in roles}
        if set(inventory) != set(roles):
            raise ValueError('missing previous mesh')
        target = next(obj for obj in meta['objects'] if obj['object_id'] == tid)
        vertices, faces = mesh(target)
        g = target['geometry']
        key = f"{source}/{row['scene']}/{tid}/{name}"
        appearance = rgb
        effective = physical
        aug = np.zeros_like(physical)
        actual = variant
        fraction = 0.
        if variant != 'natural':
            appearance = composite_complete_rgb(rgb, rgba[..., :3].copy(), rgba[..., 3].copy())
            if variant == 'synthetic':
                mask = synthetic(self.child, valid, amodal, depth, k, cam, vertices, g['sha256'],
                                 f'{key}|synthetic|{occurrence}')
                if mask.accepted:
                    aug = mask.mask
                    fraction = mask.occluded_fraction
                else:
                    actual = 'complete'
            effective = amodal & ~aug
        primitive = np.isin(seg, [labels[t] for t in inventory])
        if actual != 'natural':
            primitive &= ~amodal
        primitive &= ~aug
        base, affine = base_geometry(vertices, amodal | physical, cam)
        normalization = np.asarray(meta['normalization']['source_to_render_world'])
        if source == 'comob' and (root / 'virtual_floor.json').is_file():
            floor_z = float(read(root / 'virtual_floor.json')['floor_value_render'])
            if not np.isfinite(floor_z):
                raise ValueError('Invalid virtual floor height')
        else:
            floor_z = float(normalization[2, 2] * row.get('floor_m', 0.) + normalization[2, 3])
        record = dict(pair_key=key, target_id=tid, target_instance_label=labels[tid],
                      mapping=mapping, inventory=inventory, floor_z=floor_z)
        sample_key = f'{key}|{variant}|{occurrence}'
        sample = dict(occluded_amodal_input=torch.tensor(True), fixed_grid_occluded_amodal_input=torch.tensor(True),
                      pair_key=sample_key, physical_pair_key=key, amodal_input_variant=actual,
                      variant_occurrence=torch.tensor(occurrence, dtype=torch.int32),
                      synthetic_occlusion_requested=torch.tensor(variant == 'synthetic'),
                      synthetic_occlusion_applied=torch.tensor(actual == 'synthetic'),
                      synthetic_occluded_fraction=torch.tensor(fraction, dtype=torch.float32),
                      corpus_name=source, _dataset_name='ss-ordered/' + source,
                      _sha256=hashlib.sha256(sample_key.encode()).hexdigest())
        debug = dict(scene_rgb8=rgb, appearance_rgb8=appearance, input_variant=actual, amodal_mask=amodal,
                     augmentation_mask=aug, full_to_crop=affine, crop_rgb8=None)
        audit = dict(pair_key=key, target=tid, input_variant=actual, requested_input_variant=variant,
                     order=order, held=held, camera_id=camera_id, source=source, role=roles,
                     kind=row.get('kind', 'room'), related_objects=list(inventory), relation_mapping=mapping,
                     labels=labels, floor_z=floor_z, view_index=view_index,
                     physical_occlusion_fraction=1 - (physical & amodal).sum() / max(1, amodal.sum()))
        sample = self._finish_interaction_crop(
            started=started, sample=sample, record=record, debug=debug, camera=camera, k=k, cam=cam,
            base=base, vertices=vertices, faces=faces, mesh_path=g['path'], mesh_sha=g['sha256'],
            seg=seg, depth=depth, mapping=mapping, primitive=primitive, visible=valid & ~aug,
            appearance=effective, audit=audit, variant_occurrence=occurrence, include_debug=True)
        if self.child.depth_evidence_spec.enabled:
            sample = apply_to_sample(sample, self.child.depth_evidence_spec,
                                     pair_key=key, occurrence=occurrence, epoch=epoch)
        return sample
