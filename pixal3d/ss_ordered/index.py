"""Compile target-uniform indices and auditable room contact proposals offline."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def read(path):
    with open(path, 'rb') as stream:
        return json.load(stream)


def mesh(obj, transform='source_local_to_render_world'):
    """Read one materialized mesh in render units or original source meters."""
    g = obj['geometry']
    matrix = np.asarray(obj[transform], dtype=np.float64)
    with np.load(g['path'], allow_pickle=False) as data:
        verts = data[g['vertices_key']].astype(np.float64) / g['vertices_grid_denominator']
        faces = data[g['faces_key']].astype(np.int64)
    verts = verts @ matrix[:3, :3].T + matrix[:3, 3]
    if not np.isfinite(verts).all() or faces.min() < 0 or faces.max() >= len(verts):
        raise ValueError('invalid mesh')
    return verts, faces


@lru_cache(maxsize=2)
def house(path):
    src = read(path)
    return ({r['instanceid']: r for r in src['scene']['room']},
            {g['uid']: g['xyz'][1::3] for g in src['mesh'] if g['type'] == 'Floor'})


def floor_m(meta):
    """Read the architecture, independent of the furniture in the room."""
    rooms, planes = house(meta['source_json'])
    room = rooms[meta['front_room_id']]
    children = [c for c in room['children'] if c['ref'] in planes]
    for obj in [room] + children:
        if obj['pos'] != [0, 0, 0] or obj['scale'] != [1, 1, 1] or obj['rot'] != [0, 0, 0, 1]:
            raise ValueError('unsupported transformed floor')
    heights = [h for c in children for h in planes[c['ref']]]
    if not heights or np.ptp(heights) > 1.e-4:
        raise ValueError('missing or non-planar floor')
    return float(np.median(heights))


def propose(a, b, meshes, boxes):
    """Conservative proxy, never label occlusion, proximity or penetration as support."""
    import igl

    gap = np.maximum(boxes[a][0] - boxes[b][1], boxes[b][0] - boxes[a][1])
    distance = float(np.linalg.norm(np.maximum(0, gap)))
    if distance > .02:
        return None
    result = dict(a=a, b=b, bbox_gap_m=distance, type='unknown', status='unreviewed')
    evidence = []
    minimum = float('inf')
    for src, dst in [(a, b), (b, a)]:
        verts, _ = meshes(src)
        points = verts[((verts >= boxes[dst][0] - .021) &
                        (verts <= boxes[dst][1] + .021)).all(axis=1)]
        if not len(points):
            continue
        points = points[::max(1, (len(points) + 8191) // 8192)]
        v, f = meshes(dst)
        dist, _, _ = igl.point_mesh_squared_distance(points, v, f)
        near = points[dist <= .005**2]
        minimum = min(minimum, np.sqrt(dist.min()))
        if len(near):
            evidence.append(near)
    if np.isfinite(minimum):
        result['closest_witness_m'] = float(minimum)
    if not evidence:
        return result
    pts = np.unique(np.round(np.concatenate(evidence), 3), axis=0)
    span = float(np.linalg.norm(np.ptp(pts, axis=0)))
    result.update(witnesses=len(pts), span_m=span)
    if len(pts) < 3 or span < .02:
        return result
    for base, top in [(a, b), (b, a)]:
        dz = float(boxes[top][0, 2] - boxes[base][1, 2])
        overlap = np.minimum(boxes[a][1], boxes[b][1]) - np.maximum(boxes[a][0], boxes[b][0])
        if abs(dz) <= .005 and min(overlap[:2]) >= .02 and np.ptp(pts[:, :2], axis=0).min() >= .01:
            result.update(type='onto', a=base, b=top, vertical_gap_m=dz)
            return result
    if gap.max() >= -.005:
        result.update(type='contact')
    return result


def annotate(row):
    scene = Path(row['scene_dir'])
    meta = read(scene / 'mesh_instances.json')
    objects = {o['object_id']: o for o in meta['objects']}
    boxes = {k: np.asarray(o['source_world_bounds']) for k, o in objects.items()}
    views, cameras = {}, {}
    for t in row['accepted_targets']:
        tid = t['target']
        camera = read(scene / 'targets' / tid / 'cameras.json')
        for v in camera['views']:
            key = str(v['room_view_index'])
            signature = v['cam2world'], v['intrinsics_K']
            if cameras.setdefault(key, signature) != signature:
                raise ValueError('room camera mismatch')
            views.setdefault(key, []).append(tid)

    @lru_cache(maxsize=8)
    def meshes(key):
        return mesh(objects[key], 'source_local_to_source_world')

    pairs = sorted({pair for ids in views.values() for pair in combinations(sorted(ids), 2)})
    candidates = [record for a, b in pairs if (record := propose(a, b, meshes, boxes))]
    meshes.cache_clear()
    return dict(scene=row['scene_id'], path=str(scene), targets=sorted({t for ids in views.values() for t in ids}), floor_m=floor_m(meta), views=views,
                shared_pairs=len(pairs), candidates=candidates)


def compile_index(source, path, out, workers):
    """Store byte offsets, never duplicate RGB, meshes, depth or latents."""
    entries = []
    counts = Counter()
    digest = hashlib.sha256()
    with path.open('rb') as inp, (out / (source + '.jsonl')).open('wb') as stream, Pool(workers) as pool:
        def records():
            for raw in inp:
                digest.update(raw)
                yield json.loads(raw)

        for i, record in enumerate(pool.imap(annotate, records(), 4) if source == 'front' else records(), 1):
            if source == 'front':
                counts.update(x['type'] for x in record['candidates'])
                counts['shared_pairs'] += record['shared_pairs']
                targets = sorted({t for ids in record['views'].values() for t in ids})
            else:
                targets = [t['target'] for t in record['accepted_targets']]
                counts[record['kind']] += len(targets)
                record = dict(scene=record['scene_id'], kind=record['kind'], targets=targets,
                              path=record['scene_dir'])
            offset = stream.tell()
            entries.extend((offset, j) for j in range(len(targets)))
            stream.write((json.dumps(record, separators=(',', ':')) + '\n').encode())
            if i % 500 == 0 and source == 'front':
                print(source, i, len(entries), counts, flush=True)
    np.save(out / (source + '.npy'), np.array(entries, dtype=np.int64))
    print(source, i, len(entries), counts, flush=True)
    return dict(scenes=i, targets=len(entries), counts=counts, manifest_digest=digest.hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comob', type=Path, required=True)
    parser.add_argument('--front', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {s: compile_index(s, getattr(args, s), args.output, args.workers) for s in ('comob', 'front')}
    meta['version'] = 'ordered-rooms-v1'
    meta['files'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for s in ('comob','front')
                     for f in [args.output / (s + '.jsonl'), args.output / (s + '.npy')]}
    (args.output / 'index.json').write_text(json.dumps(meta, indent=2) + '\n')
