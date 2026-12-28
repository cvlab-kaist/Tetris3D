"""Start grounded contact proposals from measured independent equilibria."""
import numpy as np


def orient(objects):
    for obj in objects:
        obj.quaternion=obj.stable_quaternion


def place(objects,ordinal,attempt,seed,config):
    from . import composition as e
    rng=np.random.default_rng(e._hash_u64(seed,ordinal,attempt,'equilibrium-touch'))
    evidence=[]
    for obj in objects:
        e._ground(obj)
        prior=obj.independent_pose_prior or {}
        if prior.get('applied') and prior.get('minimum_collision_z_m') is not None:
            # Gap between source and collider scales with geometry. Static
            # contact compression is a length set by gravity/solver time scale.
            compression=prior['minimum_collision_z_m']
            gap=(prior['minimum_source_z_m']-compression)*obj.scale/prior['scale_m']
            obj.position[2]=-e._rotated_bounds(obj)[0][2]+gap+compression
            evidence.append({'object_id':obj.object_id,'cache_key':prior['cache_key'],
                'initial_source_bottom_m':float(gap+compression),
                'initial_collision_bottom_m':float(compression),
                'reference_scale_m':prior['scale_m']})
    first,second=objects;axis=int(rng.integers(2))
    high=e._rotated_bounds(first)[1];low=e._rotated_bounds(second)[0]
    second.position[axis]=first.position[axis]+high[axis]-low[axis]+.001
    offset=float(rng.uniform(-.02,.02))
    second.position[1-axis]+=offset
    return {'attempt':attempt,'proposal_ordinal':ordinal,'contact_axis':'xy'[axis],
        'initial_gap_m':.001,'contact_lateral_offset_m':offset,
        'equilibrium_ground_placement':evidence,
        'contact_orientation_policy':'independent_equilibrium_with_random_yaw_and_position_v1'}
