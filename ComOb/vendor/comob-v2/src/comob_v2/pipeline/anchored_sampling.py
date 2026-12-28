"""Keep the requested source in every proposal; sample reusable companions."""
from __future__ import annotations
import numpy as np
from . import composition as e, region_placement as old, region_placement_v4 as current
from .usage_balance import Counts
from comob_v2.contracts.errors import ContractError


def select(inventory,anchor,category,ordinal,attempt,seed,counts=None):
    counts=counts or Counts();rng=np.random.default_rng(e._hash_u64(seed,category,ordinal,attempt,'anchored-selection'))
    used={anchor.surface_id}
    def partner(candidates,role):
        chosen=current.choose(candidates,category,role,used,counts,rng);used.add(chosen.surface_id);return chosen
    if category=='stacking':
        if attempt%2 and anchor.record['stack_provider']['eligible'] and old.provider_options(anchor):
            provider=current.provider(anchor,counts,rng)
            top=partner([r for r in inventory if r.record['stable_standing']['witnesses']],'top')
            return ((provider,'provider',4),(top,'top',4))
        candidates=[r for r in inventory if r.record['stack_provider']['eligible'] and old.provider_options(r)]
        provider=partner(candidates,'provider');provider=current.provider(provider,counts,rng)
        return ((provider,'provider',4),(anchor,'top',4))
    if category=='containing':
        cavities={}
        for row in inventory:
            if not e._role_eligible(row,'container'):continue
            validations=row.record.get('interaction_collision',{}).get('cavity_validations',[])
            valid={v['region_id'] for v in validations if v['valid']}
            witnesses=[w for w in row.record['can_contain']['witnesses'] if not validations or w.get('region_id',w['candidate_id']) in valid]
            if witnesses:cavities[row.surface_id]=witnesses
        primary_container=bool(attempt%2 and anchor.surface_id in cavities)
        container=anchor if primary_container else partner([r for r in inventory if r.surface_id in cavities],'container')
        witness=min(cavities[container.surface_id],key=lambda w:(counts.regions[(container.surface_id,w.get('region_id',w['candidate_id']))],float(rng.random())))
        container=old.selected_witness(container,cavity=witness)
        payload=partner(inventory,'payload') if primary_container else anchor
        return ((container,'container',4),(payload,'payload',4))
    if category=='leaning':
        references=[r for r in inventory if e._role_eligible(r,'reference')]
        def height_fraction(row):
            size=np.array([e._fraction_value(v) for v in row.record['general_object']['normalized_extent_xyz']])
            q=row.record['stable_standing']['witnesses'][0]['final_quaternion_wxyz']
            rotated=np.abs(e._rotation_matrix(q))@size
            return rotated[2]/max(rotated)
        useful=[r for r in references if height_fraction(r)>=.2]
        reference=partner(useful or references,'reference')
        return ((reference,'reference',4),(anchor,'subject',4))
    if category=='touching':
        reference=partner(inventory,'member')
        return ((reference,'member',4),(anchor,'member',4))
    if category=='piled':
        stable=[r for r in inventory if r.record['stable_standing']['witnesses']]
        foundations=[r for r in stable if r.record['stack_provider']['eligible'] and old.provider_options(r)]
        candidates=foundations if len({r.surface_id for r in foundations}-used)>=2 else stable or inventory
        reference=partner(candidates,'member');second=partner(candidates,'member')
        if reference in foundations:reference=current.provider(reference,counts,rng)
        if second in foundations:second=current.provider(second,counts,rng)
        return ((reference,'member',4),(second,'member',4),(anchor,'member',4))
    raise ContractError(f'unknown_interaction:{category}')
