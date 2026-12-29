"""Exact global mixture and target-uniform draws within rendered sources."""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..datasets.comob_stage2_ss import ComobStage2SSReadError
from ..ss_nearest_surface_field_v1.geometry import _local_floor_plane
from ..tetris_crop_runtime.depth_dataset import (
    DepthEvidenceInteractionCropTwoStageSSDataset, TetrisDepthEvidenceInteractionCropSSDataset,
)
from .index import read
from .order import slots, seed_for
from .rendered import RenderedReader


class OnlineLegacy(DepthEvidenceInteractionCropTwoStageSSDataset):
    """Explicit geometry-only path. Existing cached readers remain strict."""
    online_geometry_only = True


def annotate_sample(sample, debug):
    """Carry the plane independently for CFG and mask unknown relations per cell."""
    info = sample['_interaction_crop_debug']
    field = info['field']
    plane = _local_floor_plane(info['local_to_world'], field['field_floor_z_world'])
    sample['ordered_plane'] = torch.tensor([*plane[0], plane[1]], dtype=torch.float64)
    known = np.ones((16, 16, 16), dtype=bool)
    audit = info['audit']
    for ordinal, key in enumerate(field['source_ids']):
        if audit.get('role', {}).get(key.split(':', 2)[-1]) == 'unknown':
            known[field['nearest_source_ordinal'] == ordinal] = False
    sample['ordered_relation_known'] = torch.from_numpy(known)
    sample['ordered_source'] = torch.tensor({'comob': 0, 'front': 1}.get(sample['corpus_name'], 2))
    sample['ordered_variant'] = torch.tensor(
        ['complete', 'synthetic', 'natural'].index(audit['requested_input_variant']))
    sample['ordered_neighbors'] = torch.tensor(len(field['source_ids']))
    if float(sample['interaction_crop_target_outside_fraction']) != 0:
        raise RuntimeError('crop clipped the target')
    if not debug:
        del sample['_interaction_crop_debug']
    return sample


class OrderedDataset(TetrisDepthEvidenceInteractionCropSSDataset):
    """Epoch changes the camera tie-breakers and permutations without worker state."""
    stage2_child_dataset_cls = OnlineLegacy

    def __init__(self, *args, ordered_index, nearby=2, ordered_seed=20261221, **kwargs):
        super().__init__(*args, **kwargs)
        self.index = Path(ordered_index)
        self.meta = read(self.index / 'index.json')
        expected = {f'{s}.{ext}' for s in ('comob', 'front') for ext in ('jsonl', 'npy')}
        if self.meta['version'] != 'ordered-rooms-v1' or set(self.meta['files']) != expected:
            raise ValueError('invalid ordered index')
        for name, sha in self.meta['files'].items():
            if hashlib.sha256((self.index / name).read_bytes()).hexdigest() != sha:
                raise ValueError(f'index checksum failure for {name}')
        self.targets = {s: np.load(self.index / (s + '.npy'), mmap_mode='r', allow_pickle=False)
                        for s in ['comob', 'front']}
        self.seed = ordered_seed
        self.reader = RenderedReader(self.children[0], self.seed, nearby)
        self.ends = np.cumsum([self.corpus_repeats[spec.name] * (len(child) // 4)
                               for spec, child in zip(self.corpus_specs, self.children)]).tolist()
        self._logical_sample_count = ((len(self.targets['front']) + 3) // 4) * 16
        self.header = {**self.header, 'logical_sample_count': len(self),
                       'sampling_policy': 'ordered-4-2-2-per-eight-v1'}
        self.permutations = {}

    @property
    def resume_identity(self):
        return dict(parent=super().resume_identity, version='ordered-4-2-2-v1', index=self.meta,
                    seed=self.seed, nearby=self.reader.nearby, length=len(self))

    def _slot(self, index, epoch):
        if not 0 <= index < len(self):
            raise IndexError(index)
        block, offset = divmod(index, 8)
        group = slots(block, epoch, self.seed)
        source, variant = group[offset]
        size = 4 if source == 'comob' else 2
        position = (epoch * (len(self) // 8) + block) * size + sum(s == source for s, _ in group[:offset])
        count = self.ends[-1] if source == 'legacy' else len(self.targets[source])
        cycle, pos = divmod(position, count)
        if self.permutations.get(source, (None,))[0] != cycle:
            rng = np.random.default_rng(seed_for(self.seed, 'shuffle', source, cycle))
            self.permutations[source] = cycle, rng.permutation(count)
        return source, variant, int(self.permutations[source][1][pos])

    def variant_at(self, index):
        return self._slot(index, 0)[1]

    def row_at(self, source, pos):
        offset, target = self.targets[source][pos]
        with (self.index / (source + '.jsonl')).open('rb') as fp:
            fp.seek(int(offset))
            row = json.loads(fp.readline())
        return row, row['targets'][target]

    def _legacy(self, pos, variant, epoch, occurrence):
        j = bisect_right(self.ends, pos)
        child = self.children[j]
        child._crop_aug_epoch = epoch
        offset = pos - (self.ends[j-1] if j else 0)
        for retry in range(8):
            try:
                record = child._record_at((offset + retry) % (len(child) // 4))
                sample = child._load_pair(record, include_debug=True, input_variant=variant,
                                          variant_occurrence=occurrence)
                return self._tag_sample(sample, j)
            except ComobStage2SSReadError as exc:
                print(f'[ORDERED] legacy read failure {j=} {pos=} {retry=} {exc}', flush=True)
                if retry == 7:
                    raise

    def _fetch(self, key, debug):
        index, epoch = key if isinstance(key, tuple) else (key, 0)
        source, variant, pos = self._slot(index, epoch)
        if source == 'legacy':
            sample = self._legacy(pos, variant, epoch, index)
        else:
            row, tid = self.row_at(source, pos)
            sample = self.reader.load(source, row, tid, variant=variant, epoch=epoch, occurrence=index)
        return annotate_sample(sample, debug)

    def __getitem__(self, key):
        return self._fetch(key, False)

    def debug_sample(self, key):
        return self._fetch(key, True)
