"""Validate compound collision geometry once, before scene retries."""
from functools import lru_cache
import inspect
import os
from pathlib import Path
import time
import numpy as np


@lru_cache(maxsize=1)
def implementation():
    import mujoco
    from .composition import _add_collision_part
    from comob_generator.common import digest,file_sha
    return digest({'module':file_sha(__file__),'collider':inspect.getsource(_add_collision_part),'mujoco':mujoco.__version__})


def validate(asset):
    import mujoco
    from .composition import _add_collision_part
    from comob_generator.common import ROOT,atomic_json,digest,read_json
    from comob_v2.contracts.errors import ContractError
    identity={'policy':'compound-compile-v1','collision_key':asset.collision_metadata['cache_key'],
        'implementation':implementation(),'scale_m':.4}
    root=Path(os.environ.get('COMOB_COLLISION_CACHE_ROOT',str(ROOT/'pools/collision-cache-v2')))/'compile-validation'
    path=root/f'{digest(identity)}.json'
    if path.exists():result=read_json(path)
    else:
        started=time.monotonic();spec=mujoco.MjSpec();spec.compiler.usethread=False
        body=spec.worldbody.add_body();body.add_freejoint()
        for i,(v,f) in enumerate(asset.collision_parts):_add_collision_part(spec,body,f'part_{i}',v,f,.4,[1,1,1,1])
        try:
            model=spec.compile()
            valid=bool(np.isfinite(model.body_mass[1]) and model.body_mass[1]>0 and np.all(model.body_inertia[1]>0))
            result={'valid':valid,'mass_kg':float(model.body_mass[1]),'parts':len(asset.collision_parts)}
            if not valid:result['reason']='nonpositive_mass_or_inertia'
        except (ValueError,RuntimeError) as exc:result={'valid':False,'reason':str(exc)}
        result.update(identity=identity,seconds=time.monotonic()-started);atomic_json(path,result)
    if not result['valid']:raise ContractError('source_collision_compile:'+result['reason'])
    return result
