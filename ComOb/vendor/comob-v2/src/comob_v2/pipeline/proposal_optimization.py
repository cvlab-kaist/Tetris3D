"""Pre-release corrections using the same collision geometry as the rollout."""
from __future__ import annotations
import numpy as np


def oriented_contact_place(objects, category, ordinal, attempt, seed):
    """Preserve the chosen long-axis pose; let gravity establish lateral contact."""
    from . import composition as e
    first,second=objects
    axis=int(e._hash_u64(seed,category,ordinal,attempt,'contact-axis')%2)
    rng=np.random.default_rng(e._hash_u64(seed,category,ordinal,attempt,'oriented-contact'))
    if category=='leaning':
        # _build_scene_objects has already put the subject's long axis upright.
        # The legacy placer replaced it with its unrelated resting pose.
        low,high=e._rotated_bounds(second);size=high-low
        tipping=np.degrees(np.arctan2(size[axis],max(size[2],1e-9)))
        angle=float(np.clip(tipping+rng.uniform(6.,16.),20.,65.))
        signed=-angle if axis==0 else angle
    else:
        # Tilt away before release: relaxing toward the stable pose closes the
        # contact, whereas tipping toward it can open a gap on a broad base.
        angle=float(rng.uniform(1.,6.));signed=angle if axis==0 else -angle
    second.quaternion=e._qmul(e._axis_quaternion(1-axis,np.radians(signed)),second.quaternion)
    for obj in objects:e._ground(obj)
    _,high=e._rotated_bounds(first);low,_=e._rotated_bounds(second)
    second.position[axis]=first.position[axis]+high[axis]-low[axis]+.001
    return {'attempt':attempt,'proposal_ordinal':ordinal,
        'sampler_u64':e._hash_u64(seed,category,ordinal,attempt),'contact_axis':'xy'[axis],
        'initial_gap_m':.001,'initial_contact_tilt_degrees':angle,
        'contact_orientation_policy':'preserve_upright_subject_and_gravity_closing_touch_v1'}


def align_collision_ground(objects, category, parameters):
    """Keep source and collider above ground; no changes after physics release."""
    from . import composition as e
    grounded = (1 if category in ('stacking','containing') else
                parameters['ground_layer_count'] if category=='piled' else len(objects))
    offsets=np.zeros(len(objects));evidence=[]
    for i,obj in enumerate(objects[:grounded]):
        parts=obj.materialized.collision_parts
        if not parts:continue
        rotation=e._rotation_matrix(obj.quaternion)
        bottom=min(float((vertices*obj.scale@rotation.T)[:,2].min()+obj.position[2]) for vertices,_ in parts)
        equilibrated={row['object_id'] for row in parameters.get('equilibrium_ground_placement',[])}
        offsets[i]=0. if obj.object_id in equilibrated and bottom>=-.001 else max(0., .0002-bottom)
        evidence.append({'object_id':obj.object_id,'source_bottom_before_m':float(e._rotated_bounds(obj)[0][2]+obj.position[2]),
            'collision_bottom_before_m':bottom,'initial_lift_m':float(offsets[i])})
    if grounded<len(objects):offsets[grounded:]=float(max(offsets[:grounded]))
    for obj,dz in zip(objects,offsets):obj.position[2]+=dz
    if category=='stacking':
        for region in parameters.get('selected_support_regions',[]):
            dz=float(offsets[0])
            for key in ('candidate_surface_points_xyz_m','predicted_contact_points_xyz_m'):
                for point in region.get(key,[]):point[2]+=dz
        for check in parameters.get('initial_balance',[]):check['combined_com_xyz_m'][2]+=float(offsets[0])
    if 'drop_release_bottom_z_m' in parameters:
        parameters['drop_release_bottom_z_m']=[float(z+dz) for z,dz in zip(parameters['drop_release_bottom_z_m'],offsets[grounded:])]
    parameters['collision_ground_alignment']=evidence
    parameters['proposal_optimization']='collision-ground-and-batched-rollout-v1'
    return parameters
