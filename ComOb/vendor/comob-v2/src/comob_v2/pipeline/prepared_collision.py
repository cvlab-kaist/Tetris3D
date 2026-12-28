"""Resolve exactly the collider certified by a prepared source record."""
import json
from pathlib import Path
import numpy as np
from comob_v2.contracts.errors import ContractError


def load(row, root):
    saved = row.record.get('interaction_collision')
    if not saved:
        return None
    key = saved.get('cache_key')
    if not isinstance(key,str) or len(key)!=64 or any(c not in '0123456789abcdef' for c in key):
        raise ContractError('invalid_prepared_collision_key')
    # Older pools stored the native CoACD key before bounded colliders were
    # certified. Retain their established materialization path; a raw record
    # is not a certificate for a derived source-envelope artifact.
    if saved.get('policy') == 'source-coacd-v2' and 'parent_sha256' not in saved:
        if saved.get('surface_id') != row.surface_id:
            raise ContractError('prepared_collision_artifact_binding_mismatch')
        return None
    path = Path(root)/'source-bounds'/f'{key}.npz'
    if not path.exists():
        raise ContractError('prepared_collision_artifact_missing:'+key)
    with np.load(path,allow_pickle=False) as data:
        meta = json.loads(data['metadata'].tobytes())
        if (meta.get('cache_key')!=key or meta.get('surface_id')!=row.surface_id
                or meta.get('parent_sha256')!=saved.get('parent_sha256')):
            raise ContractError('prepared_collision_artifact_binding_mismatch')
        parts = tuple((data[f'v{i}'].copy(),data[f'f{i}'].copy()) for i in range(meta['parts']))
    for name in ('cavity_validations','cavity_obstructed_fraction'):
        if name in saved:meta[name]=saved[name]
    if row.record.get('can_contain',{}).get('eligible'):
        if meta.get('cavity_validations') and not any(x['valid'] for x in meta['cavity_validations']):
            raise ContractError('collision_fills_all_source_cavities')
    return parts,meta
