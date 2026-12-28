"""Comparable object sizes; cached regions guide placement, not object resizing."""
from __future__ import annotations
from collections import Counter
import math
import numpy as np
import trimesh
from comob_v2.contracts.errors import ContractError
from . import region_placement as previous
from .usage_balance import Counts

POLICY={**previous.POLICY,'name':'comparable-size-balanced-v4',
        'normalization':'initial_rotated_source_aabb_longest_axis',
        'object_size_m':.4,'size_jitter_fraction':.1,'maximum_final_size_ratio':1.5,
        'provider_region_use':'proposal_hint_only; actual source contact and loaded COM decide support',
        'appearance_balance':'published_count_plus_inflight_reservations_by_surface_and_role'}
POLICY.pop('support_footprint_ratio')


class BalanceRecorder(previous.BalanceRecorder):
    def finish(self):
        return {**super().finish(),'policy':POLICY}


def choose(candidates,category,role,used,counts,rng):
    candidates=[r for r in candidates if r.surface_id not in used]
    if not candidates:raise ContractError(f'proposal_partner_unavailable:{category}:{role}')
    available=[r for r in candidates if counts.attempts[(r.surface_id,category,role)]<8
               or counts.role[(r.surface_id,category,role)]>0]
    if available:candidates=available
    # One ticket per source geometry, irrespective of scale-bin or pose count.
    keyed=[(counts.score(r.surface_id,category,role,used),float(rng.random()),r) for r in candidates]
    return min(keyed,key=lambda x:(x[0],x[1]))[2]


def provider(row,counts,rng):
    options=previous.provider_options(row)
    groups={w.get('physical_group_id',w['region_id']) for w,s in options}
    group=min(sorted(groups),key=lambda g:(counts.regions[(row.surface_id,g)],float(rng.random())))
    variants=[(w,s) for w,s in options if w.get('physical_group_id',w['region_id'])==group]
    w,s=variants[int(rng.integers(len(variants)))]
    return previous.selected_witness(row,w,s)


def select(inventory,category,ordinal,attempt,seed,failures,selection_index,counts=None):
    from . import composition as e
    counts=counts or Counts()
    rng=np.random.default_rng(e._hash_u64(seed,category,ordinal,attempt,'comparable-selection'))
    used=set();selected=[]
    def add(candidates,role,as_provider=False,cavity=None):
        row=choose(candidates,category,role,used,counts,rng)
        if as_provider:row=provider(row,counts,rng)
        if cavity is not None:
            choices=cavity[row.surface_id]
            witness=min(choices,key=lambda w:(counts.regions[(row.surface_id,w.get('region_id',w['candidate_id']))],float(rng.random())))
            row=previous.selected_witness(row,cavity=witness)
        selected.append((row,role,4));used.add(row.surface_id)
        return row
    if category=='stacking':
        providers=[r for r in inventory if r.record['stack_provider']['eligible'] and previous.provider_options(r)]
        if not providers:raise ContractError('empty_candidate_pool:stacking:provider')
        add(providers,'provider',True)
        if ordinal%2:add(providers,'provider',True)
        add([r for r in inventory if r.record['stable_standing']['witnesses']],'top')
    elif category=='containing':
        cavities={}
        for row in inventory:
            if not e._role_eligible(row,'container'):continue
            validations=row.record.get('interaction_collision',{}).get('cavity_validations',[])
            valid={x['region_id'] for x in validations if x['valid']}
            witnesses=[w for w in row.record['can_contain']['witnesses']
                       if not validations or w.get('region_id',w['candidate_id']) in valid]
            if witnesses:cavities[row.surface_id]=witnesses
        if not cavities:raise ContractError('empty_candidate_pool:containing:container')
        add([r for r in inventory if r.surface_id in cavities],'container',cavity=cavities)
        add(inventory,'payload')
    elif category=='leaning':
        add([r for r in inventory if e._role_eligible(r,'reference')],'reference')
        add(inventory,'subject')
    elif category=='touching':
        for _ in range(2):add(inventory,'member')
    else:
        for _ in range(3+ordinal%3):add(inventory,'member')
    return tuple(selected)


def normalize_sizes(objects,category,ordinal,attempt,seed,config):
    from . import composition as e
    base=float(config.get('object_size_m',.4));jitter=float(config.get('size_jitter_fraction',.1))
    rows=[]
    for i,obj in enumerate(objects):
        rng=np.random.default_rng(e._hash_u64(seed,category,ordinal,attempt,i,'size-jitter'))
        target=base*float(rng.uniform(1-jitter,1+jitter))
        low,high=e._rotated_bounds(obj)
        obj.scale_m_override=obj.scale*target/float(max(high-low))
        rows.append({'object_id':obj.object_id,'target_longest_extent_m':target,
                     'uniform_mesh_scale_m':obj.scale,'normalization':POLICY['normalization']})
    return rows


def ray_heights(mesh,xy,up=False):
    if len(mesh.faces)<131072:
        return ray_heights_grid(mesh,xy,up)
    from .vertical_queries import ray_heights_indexed
    return ray_heights_indexed(mesh,xy,up)


def ray_heights_grid(mesh,xy,up=False):
    """Query actual triangles. Missing rays stay missing; no bounding-box fill."""
    xy=np.asarray(xy,float)
    cache=mesh.metadata.get('_vertical_query_index')
    if cache is None:
        triangles=np.asarray(mesh.triangles);txy=triangles[:,:,:2]
        den=(txy[:,1,1]-txy[:,2,1])*(txy[:,0,0]-txy[:,2,0])+(txy[:,2,0]-txy[:,1,0])*(txy[:,0,1]-txy[:,2,1])
        origin=mesh.bounds[0,:2];span=np.maximum(np.ptp(mesh.bounds,axis=0)[:2],1e-9)
        low=np.clip(np.floor((txy.min(1)-origin)/span*32).astype(int),0,31)
        high=np.clip(np.floor((txy.max(1)-origin)/span*32).astype(int),0,31)
        valid=np.flatnonzero(np.abs(den)>1e-14)
        if not len(valid):return np.full(len(xy),np.nan),np.zeros(len(xy))
        width=high[valid,0]-low[valid,0]+1;counts=width*(high[valid,1]-low[valid,1]+1)
        buckets=None
        if counts.sum()<2_000_000:
            ids=np.repeat(valid,counts)
            offsets=np.arange(len(ids))-np.repeat(np.r_[0,np.cumsum(counts[:-1])],counts)
            widths=np.repeat(width,counts)
            cells=(low[ids,1]+offsets//widths)*32+low[ids,0]+offsets%widths
            order=np.argsort(cells,kind='stable');bounds=np.r_[0,np.cumsum(np.bincount(cells,minlength=1024))]
            ids=ids[order];buckets=[ids[bounds[i]:bounds[i+1]] for i in range(1024)]
        cache=(triangles,txy,den,origin,span,low,high,valid,buckets,np.abs(mesh.face_normals[:,2]))
        mesh.metadata['_vertical_query_index']=cache
    triangles,txy,den,origin,span,low,high,valid,buckets,normal_z=cache
    heights=np.full(len(xy),np.nan);normals=np.zeros(len(xy))
    for i,point in enumerate(xy):
        coordinate=(point-origin)/span
        if np.any(coordinate < -1e-8) or np.any(coordinate > 1+1e-8):continue
        cell=np.clip(np.floor(coordinate*32).astype(int),0,31)
        ids=buckets[cell[1]*32+cell[0]] if buckets is not None else valid[np.all((low[valid]<=cell)&(high[valid]>=cell),axis=1)]
        if not len(ids):continue
        t=txy[ids];d=den[ids];x,y=point
        a=((t[:,1,1]-t[:,2,1])*(x-t[:,2,0])+(t[:,2,0]-t[:,1,0])*(y-t[:,2,1]))/d
        b=((t[:,2,1]-t[:,0,1])*(x-t[:,2,0])+(t[:,0,0]-t[:,2,0])*(y-t[:,2,1]))/d
        c=1-a-b;inside=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
        if not inside.any():continue
        ids=ids[inside];z=a[inside]*triangles[ids,0,2]+b[inside]*triangles[ids,1,2]+c[inside]*triangles[ids,2,2]
        j=int(np.argmin(z) if up else np.argmax(z))
        heights[i]=z[j];normals[i]=normal_z[ids[j]]
    return heights,normals


def actual_patch(lower):
    from . import composition as e
    vertices=lower.materialized.surface_vertices*lower.scale @ e._rotation_matrix(lower.quaternion).T+lower.position
    mesh=trimesh.Trimesh(vertices=vertices,faces=lower.materialized.surface_faces,process=False)
    low,high=mesh.bounds
    xs=np.linspace(low[0],high[0],26)[1:-1];ys=np.linspace(low[1],high[1],26)[1:-1]
    x,y=np.meshgrid(xs,ys);xy=np.c_[x.ravel(),y.ravel()]
    z,normal=ray_heights(mesh,xy)
    w=lower.provider_witness
    # The cached full source samples identify the height to search around.
    frame=w['sample_frame'];rotation=e._rotation_matrix(tuple(frame['quaternion']))
    height=float(np.median(w['usable_sample_heights']))
    local=(np.array([0.,0.,height])*frame['extent']+frame['minimum']) @ rotation
    plane=float((local*lower.scale @ e._rotation_matrix(lower.quaternion).T+lower.position)[2])
    band=max(.002,.03*float(max(high-low)))
    valid=np.isfinite(z)&(np.abs(z-plane)<=band)&(normal>=.9)
    points=np.c_[xy[valid],z[valid]]
    if len(points)<3:raise ContractError('source_provider_patch_unresolved')
    return mesh,points,float((xs[1]-xs[0])*(ys[1]-ys[0])*valid.sum()),plane,band


def bottom_queries(upper):
    from . import composition as e
    vertices=upper.materialized.surface_vertices*upper.scale @ e._rotation_matrix(upper.quaternion).T
    mesh=trimesh.Trimesh(vertices=vertices,faces=upper.materialized.surface_faces,process=False)
    low,high=mesh.bounds
    xs=np.linspace(low[0]+1e-6,high[0]-1e-6,20);ys=np.linspace(low[1]+1e-6,high[1]-1e-6,20)
    x,y=np.meshgrid(xs,ys);xy=np.c_[x.ravel(),y.ravel()]
    # Keep small feet/endpoints which the uniform footprint grid could miss.
    feet=vertices[vertices[:,2]<=low[2]+.002]
    if len(feet):xy=np.r_[xy,feet[::max(1,len(feet)//100),:2]]
    z,_=ray_heights(mesh,xy,up=True);valid=np.isfinite(z)
    return xy[valid],z[valid]


def stack_place(objects,ordinal,attempt,seed,config):
    from . import composition as e
    rng=np.random.default_rng(e._hash_u64(seed,ordinal,attempt,'source-contact-placement'))
    for obj in objects:e._ground(obj)
    physical=previous.properties(objects,config)
    selected=[];gaps=[];interfaces=[]
    for i in range(1,len(objects)):
        lower,upper=objects[i-1],objects[i]
        mesh,patch,area,plane,band=actual_patch(lower)
        xy,bottom=bottom_queries(upper)
        if len(xy)<3:raise ContractError('source_payload_bottom_unresolved')
        local_com=np.array(physical[upper.object_id]['local_com_m']) @ e._rotation_matrix(upper.quaternion).T
        distance=previous.gap('stacking',float(config.get('object_size_m',.4)),rng)
        chosen=None
        for trial in range(16):
            # Cover the measured surface around the tag, not its inscribed square.
            center=patch[:,:2].mean(0)
            anchor=center+rng.uniform(.05,.8)*(patch[int(rng.integers(len(patch))),:2]-center)
            upper.position[:2]=anchor-local_com[:2]
            top,normal=ray_heights(mesh,xy+upper.position[:2])
            valid=np.isfinite(top)
            if valid.sum()<3:continue
            clearance=top[valid]-bottom[valid]
            release=float(clearance.max())
            contacts=valid.copy();contacts[valid]=(clearance>=release-.001)&(normal[valid]>=.8)
            points=np.c_[xy[contacts]+upper.position[:2],top[contacts]]
            if len(points)<3 or abs(float(np.median(points[:,2]))-plane)>band:continue
            upper.position[2]=release+distance
            com=previous.world_com(upper,physical)
            margin,polygon=previous.polygon_margin(points,com)
            if margin<.001:continue
            chosen=(points,margin,polygon);break
        if chosen is None:raise ContractError('source_contact_cannot_support_payload')
        points,margin,polygon=chosen
        interfaces.append(points)
        gaps.append(distance)
        w=lower.provider_witness
        selected.append({'provider':lower.object_id,'upper':upper.object_id,'region_id':w['region_id'],
            'physical_group_id':w.get('physical_group_id'),'candidate_surface_points_xyz_m':patch.tolist(),
            'actual_exposed_patch_area_m2':area,'predicted_contact_points_xyz_m':points.tolist(),
            'predicted_contact_margin_m':margin,'region_is_hint_not_boundary':True})
    checks=[]
    for start,obj in enumerate(objects):
        loaded=objects[start:];masses=[physical[o.object_id]['mass_kg'] for o in loaded]
        com=np.average([previous.world_com(o,physical) for o in loaded],axis=0,weights=masses)
        points=previous.bottom_points(obj) if start==0 else interfaces[start-1]
        margin,polygon=previous.polygon_margin(points,com)
        if margin<.001:raise ContractError(f'initial_loaded_contact_balance:{obj.object_id}:{margin:.6g}')
        checks.append({'loaded_bodies':[o.object_id for o in loaded],'combined_com_xyz_m':com.tolist(),
            'actual_source_contact_polygon_xy_m':polygon,'margin_m':margin})
    return {'placement_policy':POLICY,'drop_gaps_m':gaps,'selected_support_regions':selected,
            'initial_balance':checks,'physical_properties':physical,'attempt':attempt,'proposal_ordinal':ordinal}


def place(objects,category,ordinal,attempt,seed,config):
    from . import composition as e
    if category=='stacking':
        normalization=normalize_sizes(objects,category,ordinal,attempt,seed,config)
        params=stack_place(objects,ordinal,attempt,seed,config)
    elif config.get('optimize_proposals') and category == 'touching':
        from . import touch_placement
        touch_placement.orient(objects)
        normalization=normalize_sizes(objects,category,ordinal,attempt,seed,config)
        params=touch_placement.place(objects,ordinal,attempt,seed,config)
    elif config.get('optimize_proposals') and category == 'piled' and len(objects) == 3:
        from . import pile_placement
        pile_placement.orient(objects, ordinal, attempt, seed)
        normalization=normalize_sizes(objects,category,ordinal,attempt,seed,config)
        params=pile_placement.place(objects,ordinal,attempt,seed,config)
    elif config.get('optimize_proposals') and category == 'leaning':
        from .proposal_optimization import oriented_contact_place
        initial_quaternions=[obj.quaternion for obj in objects]
        oriented_contact_place(objects,category,ordinal,attempt,seed)
        normalization=normalize_sizes(objects,category,ordinal,attempt,seed,config)
        for obj,q in zip(objects,initial_quaternions):obj.quaternion=q
        params=oriented_contact_place(objects,category,ordinal,attempt,seed)
    else:
        initial_quaternions=[obj.quaternion for obj in objects]
        e._place(objects,category,ordinal,attempt,seed)
        normalization=normalize_sizes(objects,category,ordinal,attempt,seed,config)
        # Re-evaluate placement at the new dimensions, with exactly the same
        # orientation seed. This happens before any physical rollout.
        for obj,q in zip(objects,initial_quaternions):obj.quaternion=q
        params=previous.place(objects,category,ordinal,attempt,seed,config)
    if config.get('optimize_proposals'):
        from .proposal_optimization import align_collision_ground
        align_collision_ground(objects,category,params)
    params['placement_policy']=POLICY
    params['size_normalization']=normalization
    params['size_settings']={'object_size_m':float(config.get('object_size_m',.4)),
        'size_jitter_fraction':float(config.get('size_jitter_fraction',.1))}
    extents=[float(max(e._rotated_bounds(o)[1]-e._rotated_bounds(o)[0])) for o in objects]
    ratio=max(extents)/min(extents)
    limit=float(config.get('maximum_final_size_ratio',1.5))
    if ratio>limit+1e-9:raise ContractError(f'initial_comparable_size_ratio:{ratio:.6g}')
    params['initial_world_size_ratio']=ratio
    params['maximum_final_size_ratio']=limit
    return params
