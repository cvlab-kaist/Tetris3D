"""Cache independently settled source poses before building interactions.

The main interaction still receives a full rollout. This cache is an initial-pose
prior, certified with the same source-ground, velocity, drift and balance gates.
"""
from functools import lru_cache
import fcntl
import inspect
import os
from pathlib import Path
import time
import numpy as np

POLICY='independent-source-equilibrium-v1'
SECONDS=30.;TIMESTEP=.002;QUIET_SECONDS=3.;SIZE=.4


@lru_cache(maxsize=1)
def implementation():
    import mujoco
    from comob_generator.common import digest,file_sha
    from . import composition as e
    from .region_placement import BalanceRecorder
    return digest({'module':file_sha(__file__),'spec':inspect.getsource(e._build_spec),
        'collider':inspect.getsource(e._add_collision_part),'balance':inspect.getsource(BalanceRecorder),
        'mujoco':mujoco.__version__,'numpy':np.__version__})


def _measure(row,materialized,quaternion):
    import mujoco
    from . import composition as e
    from .region_placement_v4 import BalanceRecorder
    from comob_v2.contracts.errors import ContractError
    rotation=e._rotation_matrix(quaternion)
    bounds=materialized.bounds_vertices
    if bounds is None:bounds=materialized.surface_vertices
    scale=SIZE/float(np.ptp(bounds@rotation.T,axis=0).max())
    collision=np.concatenate([v for v,_ in materialized.collision_parts])*scale@rotation.T
    low,high=collision.min(0),collision.max(0)
    position=np.array([-(low[0]+high[0])/2,-(low[1]+high[1])/2,-low[2]+.0002])
    obj=e.SceneObject('single','member',row,materialized,4,position,quaternion,quaternion,scale_m_override=scale)
    spec=e._build_spec([obj],{'timestep_seconds':TIMESTEP})
    try:model=spec.compile()
    except (ValueError,RuntimeError) as exc:
        return {'compiled':False,'valid':False,'reason':'source_collision_compile:'+str(exc)}
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    balance=BalanceRecorder(model,[1],['single'],[scale],[False],'stacking')
    steps=round(SECONDS/TIMESTEP);quiet=round(QUIET_SECONDS/TIMESTEP)
    result={'compiled':True,'valid':False,'scale_m':scale,'steps':steps,'quiet_steps':quiet,
        'mass_kg':float(model.body_mass[1]),'principal_inertia_kg_m2':model.body_inertia[1].tolist()}
    try:
        balance.start(data)
        mujoco.mj_step(model,data,nstep=steps-quiet)
        start=data.qpos.copy();linear=angular=translation=angle=0.;ground=0;minimum=0.
        for i in range(quiet):
            mujoco.mj_step(model,data)
            linear=max(linear,float(np.linalg.norm(data.qvel[:3])))
            angular=max(angular,float(np.linalg.norm(data.qvel[3:6])))
            translation=max(translation,float(np.linalg.norm(data.qpos[:3]-start[:3])))
            angle=max(angle,e._quaternion_angle_degrees(start[3:7],data.qpos[3:7]))
            contacts=[data.contact[j] for j in range(data.ncon) if 0 in (data.contact[j].geom1,data.contact[j].geom2)]
            ground+=bool(contacts)
            minimum=min(minimum,min((float(c.dist) for c in contacts),default=0.))
            if i%25==0 or i==quiet-1:balance.capture(data)
        result.update(maximum_linear_speed_m_s=linear,maximum_angular_speed_rad_s=angular,
            quiet_translation_m=translation,quiet_angle_degrees=angle,ground_contact_fraction=ground/quiet,
            minimum_ground_distance_m=minimum,final_quaternion_wxyz=data.qpos[3:7].tolist(),
            rotation_from_initial_degrees=e._quaternion_angle_degrees(quaternion,data.qpos[3:7]))
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():raise ContractError('independent_nonfinite')
        if any(data.warning[k].number for k in (mujoco.mjtWarning.mjWARN_BADQPOS,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQACC)):
            raise ContractError('independent_solver_warning')
        if linear>.01 or angular>.05:raise ContractError('independent_not_quiet')
        if translation>.002 or angle>2:raise ContractError('independent_pose_drift')
        if ground/quiet<.8 or minimum<-.001:raise ContractError('independent_ground_contact')
        source_low=float((bounds*scale@e._rotation_matrix(data.qpos[3:7]).T+data.qpos[:3])[:,2].min())
        result['minimum_source_z_m']=source_low
        collision_vertices=np.concatenate([v for v,_ in materialized.collision_parts])
        result['minimum_collision_z_m']=float((collision_vertices*scale@e._rotation_matrix(data.qpos[3:7]).T+data.qpos[:3])[:,2].min())
        if not -.001<=source_low<=.002:raise ContractError('independent_source_ground_gap_or_penetration')
        result['balance']=balance.finish();result['valid']=True
    except ContractError as exc:result['reason']=str(exc)
    return result


@lru_cache(maxsize=256)
def _read(path):
    from comob_generator.common import read_json
    return read_json(path)


def get(row,materialized,quaternion):
    from comob_generator.common import ROOT,atomic_json,digest
    quaternion=tuple(float(x) for x in quaternion)
    identity={'policy':POLICY,'implementation':implementation(),'surface_id':row.surface_id,
        'collision_key':materialized.collision_metadata['cache_key'],'quaternion_wxyz':quaternion,
        'seconds':SECONDS,'timestep':TIMESTEP,'quiet_seconds':QUIET_SECONDS,'size_m':SIZE}
    key=digest(identity)
    root=Path(os.environ.get('COMOB_COLLISION_CACHE_ROOT',str(ROOT/'pools/collision-cache-v2')))/'independent-poses'
    root.mkdir(parents=True,exist_ok=True);path=root/f'{key}.json'
    if path.exists():return _read(str(path))
    with (root/f'{key}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            started=time.monotonic();result=_measure(row,materialized,quaternion)
            result.update(identity=identity,cache_key=key,compute_seconds=time.monotonic()-started)
            atomic_json(path,result)
    return _read(str(path))
