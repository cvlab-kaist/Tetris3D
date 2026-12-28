"""Optional GPU decomposition, with persistent content-bound native artifacts.

Preparation opts in to building. Generation can read these artifacts without
creating a GPU context, and keeps the original-source physics admission gates.
"""
from functools import lru_cache
import fcntl
import io
import json
import os
from pathlib import Path
import time

import numpy as np

POLICY = 'source-cuacd-v1'
OPTIONS = dict(threshold=.025, width=30, width2=5, depth=2, quick_depth=0,
    max_iters=100, max_n_cutting=16, n_concave_edges=16,
    decompose_components=True, merge_hulls=True)
PREPROCESS_RESOLUTION = 128  # CuACD's documented counterpart to CPU resolution 50.


@lru_cache(maxsize=1)
def implementation():
    import cuacd
    from importlib.metadata import version
    from comob_generator.common import file_sha
    root = Path(cuacd.__file__).parent
    return {'package': 'cuacd', 'version': version('cuacd'),
        'python_sha256': file_sha(root/'__init__.py'),
        'kernels_sha256': file_sha(root/'kernels.fatbin'),
        'adapter_sha256': file_sha(__file__)}


def identity(surface_id):
    return {'policy': POLICY, 'options': OPTIONS, 'surface_id': surface_id,
        'preprocess_mode': 'audit_auto', 'preprocess_resolution': PREPROCESS_RESOLUTION,
        'normalized_longest_extent': 2., 'implementation': implementation()}


def native_path(root, surface_id):
    from comob_generator.common import digest
    return Path(root)/'cuacd'/f'{digest(identity(surface_id))}.npz'


def context():
    import cuacd
    return cuacd.Context(device=int(os.environ.get('COMOB_CUACD_DEVICE', '1')),
        pool_bytes=int(os.environ.get('COMOB_CUACD_POOL_BYTES', str(8*1024**3))))


def decompose(vertices, faces):
    import trimesh
    started = time.monotonic()
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    low, high = mesh.bounds
    center = (low+high)/2
    scale = float((high-low).max())/2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid CuACD normalization extent')
    vertices = np.ascontiguousarray((mesh.vertices-center)/scale, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    # Match CoACD's whole-mesh signed orientation correction.
    if mesh.is_watertight and mesh.volume < 0:
        faces = np.ascontiguousarray(faces[:, [0, 2, 1]])
    ctx = context()
    try:
        audit = ctx.check_mesh(vertices, faces)
        before = time.monotonic()
        if audit['needs_remesh']:
            vertices, faces = ctx.preprocess(vertices, faces, resolution=PREPROCESS_RESOLUTION)
        preprocess_seconds = time.monotonic()-before
        before = time.monotonic()
        result = ctx.lookahead_decompose(vertices, faces, **OPTIONS)
        decomposition_seconds = time.monotonic()-before
        parts = tuple((np.asarray(hv, dtype=float)*scale+center,
                       np.asarray(ht, dtype=np.int32)) for _, _, hv, ht in result)
        if not parts or any(len(v)<4 or len(f)<4 or not np.isfinite(v).all() for v,f in parts):
            raise ValueError('CuACD returned empty or invalid hulls')
        details = {'gpu_audit': audit, 'preprocess_seconds': preprocess_seconds,
            'decomposition_seconds': decomposition_seconds,
            'gpu_pool_high_water_bytes': ctx.pool_usage(),
            'gpu_device': int(os.environ.get('COMOB_CUACD_DEVICE', '1')),
            'gpu_context_policy': 'fresh bounded context per source; close after success or failure',
            'gpu_pool_bytes': int(os.environ.get('COMOB_CUACD_POOL_BYTES',str(8*1024**3))),
            'maximum_hull_vertices': max(len(v) for v,_ in parts),
            'bit_reproducible': False,
            'cache_reproducibility': 'Persist first native result; bind downstream caches to its file SHA256'}
        ctx.heap_compact()
        return parts, {**details, 'build_seconds': time.monotonic()-started}
    finally:
        ctx.close()



def materialize(row, vertices, faces, root, *, strict_cavity=True, envelope_vertices=None):
    from comob_generator.common import atomic_bytes, digest, json_bytes
    from comob_generator.collision import _cavity_free_space
    from comob_v2.contracts.errors import ContractError
    from .collision_bounds import cached_clip
    raw_identity = identity(row.surface_id)
    key = digest(raw_identity)
    path = native_path(root, row.surface_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(data['metadata'].tobytes())
                if metadata['identity'] != raw_identity:
                    raise ContractError('gpu_collision_cache_identity_mismatch')
                parts = tuple((data[f'v{i}'].copy(), data[f'f{i}'].copy())
                    for i in range(metadata['parts']))
        else:
            if os.environ.get('COMOB_CUACD_BUILD') != '1':
                raise ContractError('gpu_collision_requires_preparation')
            parts, details = decompose(vertices, faces)
            metadata = {**raw_identity, **details, 'identity': raw_identity,
                'cache_key': key, 'method': 'source_cuacd', 'parts': len(parts)}
            arrays = {'metadata': np.frombuffer(json_bytes(metadata), dtype=np.uint8)}
            for i,(v,f) in enumerate(parts): arrays.update({f'v{i}':v, f'f{i}':f})
            stream = io.BytesIO();np.savez_compressed(stream, **arrays)
            atomic_bytes(path, stream.getvalue())
    parts, metadata = cached_clip(parts, vertices, metadata, root, path,envelope_vertices=envelope_vertices)
    if len(parts)>int(os.environ.get('COMOB_MAX_COLLISION_PARTS','1024')):
        raise ContractError(f'source_decomposition_part_count:{len(parts)}')
    cavity = row.record.get('can_contain', {})
    if cavity.get('eligible'):
        validations = []
        for witness in cavity['witnesses']:
            item = {'region_id': witness.get('region_id', witness['candidate_id'])}
            try:item.update(valid=True, obstructed_fraction=_cavity_free_space(parts,witness))
            except ContractError as exc:item.update(valid=False, reason=str(exc))
            validations.append(item)
        if strict_cavity and not any(v['valid'] for v in validations):
            raise ContractError('collision_fills_all_source_cavities')
        metadata = {**metadata, 'cavity_validations': validations,
            'cavity_obstructed_fraction': [v['obstructed_fraction'] for v in validations if v['valid']]}
    return parts, metadata
