"""Persist exact bounds extrema and deterministic source samples once per asset."""
from functools import lru_cache
import fcntl
import inspect
import io
import json
import os
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def implementation_identity():
    from comob_generator.common import digest
    from comob_generator.source_tags import surface_samples
    from .composition import _exact_bounds_vertices
    return digest({'bounds':inspect.getsource(_exact_bounds_vertices),
                   'samples':inspect.getsource(surface_samples)})


def get(row, vertices, faces):
    from comob_generator.common import ROOT,atomic_bytes,digest,json_bytes
    from comob_generator.source_tags import surface_samples
    from .composition import _exact_bounds_vertices
    identity={'policy':'exact-physics-helpers-v1','surface_id':row.surface_id,
        'item_id':row.item_id,'asset_id':row.asset_id,'implementation':implementation_identity()}
    root=Path(os.environ.get('COMOB_COLLISION_CACHE_ROOT',str(ROOT/'pools/collision-cache-v2')))/'source-helpers'
    root.mkdir(parents=True,exist_ok=True);key=digest(identity);path=root/f'{key}.npz'
    with (root/f'{key}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            with np.load(path,allow_pickle=False) as arrays:
                if json.loads(arrays['identity'].tobytes())!=identity:
                    raise ValueError('Source helper cache identity mismatch')
                return arrays['bounds_vertices'].copy(),arrays['surface_samples'].copy()
        bounds=_exact_bounds_vertices(vertices);samples=surface_samples(vertices,faces)
        stream=io.BytesIO()
        np.savez_compressed(stream,identity=np.frombuffer(json_bytes(identity),dtype=np.uint8),
                            bounds_vertices=bounds,surface_samples=samples)
        atomic_bytes(path,stream.getvalue())
        return bounds,samples
