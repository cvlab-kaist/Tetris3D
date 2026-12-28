#!/usr/bin/env python3
"""Exercise the real ordered training reader, without an encoder or training job."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import sys


def find(config, name):
    if isinstance(config, dict):
        if name in config:
            return config[name]
        for value in config.values():
            result = find(value, name)
            if result is not None:
                return result
    elif isinstance(config, list):
        for value in config:
            result = find(value, name)
            if result is not None:
                return result
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--view', type=Path, required=True)
    p.add_argument('--training-config', type=Path, required=True,
                   help='Resolved real training config with crop and field specs')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--maximum-targets', type=int, default=6)
    args = p.parse_args()
    if args.maximum_targets < 1 or args.output.exists():
        raise ValueError('Use a positive target limit and a new report path')
    sys.path.insert(0, str(args.release.resolve()))
    import numpy as np
    import torch
    from pixal3d.ss_ordered.rendered import RenderedReader
    from pixal3d.ss_interaction_crop_v2.config import InteractionCropSpec
    from pixal3d.ss_nearest_surface_field_v1.config import SSNearestSurfaceFieldSpec
    from pixal3d.amodal_robustness_v1.config import SyntheticOcclusionSpec
    from pixal3d.tetris_crop_runtime.depth_evidence import DepthEvidenceSpec

    config = json.loads(args.training_config.read_text())
    child = SimpleNamespace(
        crop_aug_spec=InteractionCropSpec.from_mapping(find(config, 'crop_augmentation')),
        ss_nearest_surface_field_spec=SSNearestSurfaceFieldSpec.from_mapping(find(config, 'ss_nearest_surface_field')),
        synthetic_occlusion_spec=SyntheticOcclusionSpec.from_mapping(find(config, 'synthetic_occlusion')),
        synthetic_visible_voxel_size_m=0.01,
        # Inspect clean raw evidence; augmentation remains a training runtime option.
        depth_evidence_spec=DepthEvidenceSpec(enabled=False))
    reader = RenderedReader(child, seed=20261224, nearby=0)
    torch.set_num_threads(2)
    checks = []
    targets = 0
    rows = [json.loads(line) for line in (args.view/'comob-scenes.jsonl').read_text().splitlines()]
    for item in rows:
        row = dict(path=item['scene_dir'], scene=item['scene_id'], kind=item['kind'],
                   targets=[t['target'] for t in item['accepted_targets']])
        root = Path(row['path'])
        meta = json.loads((root/'mesh_instances.json').read_text())
        floor = json.loads((root/'virtual_floor.json').read_text())['floor_value_render']
        static = {o['object_id'] for o in meta['objects'] if o['source_type']=='primitive'}
        for tid in row['targets']:
            for occurrence, variant in enumerate(['natural', 'complete', 'synthetic']):
                sample = reader.load('comob', row, tid, variant=variant, epoch=0,
                                     occurrence=occurrence, view_index=0)
                debug = sample['_interaction_crop_debug']; audit = debug['audit']
                if not static.issubset(audit['related_objects']):
                    raise ValueError('Static primitive context disappeared')
                if abs(audit['floor_z']-floor)>1.e-12:
                    raise ValueError('Virtual floor differs')
                for key in ['cond','scene_cond','crop_aug_occupancy','context_surface_usdf',
                            'context_surface_normal','surface_offset_cells','scene_local_to_world']:
                    if not torch.isfinite(sample[key]).all():
                        raise ValueError(f'Nonfinite actual reader output: {key}')
                if not sample['crop_aug_occupancy'].any() or not sample['exact_depth_valid_mask'].any():
                    raise ValueError('Empty GT occupancy or exact depth')
                if np.max(np.abs(debug['gt_local'])) > .50001:
                    raise ValueError('GT target outside generation cube')
                checks.append(dict(pair_key=sample['physical_pair_key'], requested_variant=variant,
                    actual_variant=sample['amodal_input_variant'], context=audit['related_objects'],
                    relation_ids=audit['relation_ids'], crop_mode=audit['effective_mode'],
                    fallback_reason=audit['fallback_reason'], floor_z=floor,
                    occupancy_cells=int(sample['crop_aug_occupancy'].sum()),
                    exact_depth_cells=int(sample['exact_depth_valid_mask'].sum())))
                print(json.dumps(checks[-1]), flush=True)
            targets += 1
            if targets >= args.maximum_targets: break
        if targets >= args.maximum_targets: break
    if not checks: raise ValueError('No accepted targets')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(actual_reader='pixal3d.ss_ordered.rendered.RenderedReader',
        targets=targets, checks=checks, latent_encoder_executed=False,
        model_forward_backward_executed=False), indent=2)+'\n')


if __name__=='__main__': main()
