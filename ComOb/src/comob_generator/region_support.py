"""Contact regions joined at bounded steps, without inventing contact in gaps.

This operates on immutable source samples, not triangles. Original candidates
remain available; derived samples retain the exact owning face and float64 height.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

from comob_v2.tags.essential import _rotation_matrix
from .common import digest
from .source_tags import _rectangle

GRID = 64
GRID_XY = np.indices((GRID, GRID)).reshape(2, -1)[::-1].T
FIELDS = ('cells', 'heights', 'faces', 'usable', 'headroom', 'ceiling_faces', 'outside_ray_parity', 'exposed')


def sample_arrays(payload, region):
    if 'derived_arrays' in region:
        return {k:np.asarray(v, dtype=np.float64 if k in ('heights','headroom') else np.int64)
                for k,v in region['derived_arrays'].items()}
    prefix=region['array_prefix'];letter,index=prefix[0],int(prefix[1:])
    return {key[len(letter)+1:-len('_offsets')]:payload[key[:-len('_offsets')]][payload[key][index]:payload[key][index+1]]
            for key in payload if key.startswith(letter+'_') and key.endswith('_offsets')}


def mask_bits(cells):
    mask=np.zeros(GRID*GRID,np.uint8);mask[cells]=1
    return int.from_bytes(np.packbits(mask,bitorder='little').tobytes(),'little')


@lru_cache(maxsize=32)
def dilation_shifts(radius):
    offsets=[];n=math.ceil(radius)
    for dy in range(-n,n+1):
        for dx in range(-n,n+1):
            if math.hypot(dx,dy)>radius+1e-12:continue
            valid=((GRID_XY[:,0]+dx>=0)&(GRID_XY[:,0]+dx<GRID)&(GRID_XY[:,1]+dy>=0)&(GRID_XY[:,1]+dy<GRID))
            offsets.append((dy*GRID+dx,mask_bits(np.flatnonzero(valid))))
    return offsets


def dilated(bits,radius):
    out=0
    for shift,valid in dilation_shifts(radius):
        value=bits&valid
        out|=value<<shift if shift>=0 else value>>-shift
    return out


def horizontal_extent(data,frame):
    # Project the original object bounds. The shorter horizontal dimension is
    # the width reference; an elongated bench must not be judged by its length.
    ext=np.asarray(data['geometry']['extent_xyz_normalized'])
    rot=_rotation_matrix(tuple(frame['quaternion']))
    return float(np.min(np.abs(rot[:2])@ext))


def support_square(mask,extent):
    """Largest filled square in the sampled support frame, not an empty AABB.

    Search the occupied crop with integral sums. Bounds are pixel-edge indices;
    lengths use the outer sample centres, consistently with support polygons.
    No dilation, hull filling or closing can contribute to this measurement.
    """
    y,x=np.nonzero(mask)
    empty={'support_bbox_short_side_normalized':0.,'support_bbox_long_side_normalized':0.,
           'support_bbox_area_normalized':0.,'support_bbox_aspect_ratio':None,
           'usable_square_side_normalized':0.,'usable_square_area_normalized':0.,
           'usable_square_cell_bounds':None}
    if not len(x):return empty
    x0,x1,y0,y1=int(x.min()),int(x.max())+1,int(y.min()),int(y.max())+1
    crop=mask[y0:y1,x0:x1].astype(np.int32)
    sums=np.pad(crop,((1,0),(1,0))).cumsum(0).cumsum(1)
    low,high=0,min(crop.shape);bounds=None
    while low<high:
        size=(low+high+1)//2
        totals=sums[size:,size:]-sums[:-size,size:]-sums[size:,:-size]+sums[:-size,:-size]
        fits=np.flatnonzero(totals==size*size)
        if len(fits):
            low=size;iy,ix=np.unravel_index(int(fits[0]),totals.shape)
            bounds=[int(x0+ix),int(y0+iy),int(x0+ix+size),int(y0+iy+size)]
        else:high=size-1
    short,long=sorted(((x1-x0-1)*extent/GRID,(y1-y0-1)*extent/GRID))
    side=max(0,low-1)*extent/GRID
    return {**empty,'support_bbox_short_side_normalized':short,'support_bbox_long_side_normalized':long,
            'support_bbox_area_normalized':short*long,'support_bbox_aspect_ratio':long/short if short else None,
            'usable_square_side_normalized':side,'usable_square_area_normalized':side*side,
            'usable_square_cell_bounds':bounds}


def square_witness(region,frame,values):
    bounds=region['metrics']['usable_square_cell_bounds'];polygon=[]
    if bounds and region['metrics']['usable_square_side_normalized']>0:
        x0,y0,x1,y1=bounds;xy=GRID_XY[values['cells']]
        inside=(xy[:,0]>=x0)&(xy[:,0]<x1)&(xy[:,1]>=y0)&(xy[:,1]<y1)&values['usable'].astype(bool)
        if int(inside.sum())!=(x1-x0)*(y1-y0):raise ValueError('Support square includes an unmeasured cell')
        height=float(np.median(values['heights'][inside]))
        corners=np.array([[x0+.5,y0+.5],[x1-.5,y0+.5],[x1-.5,y1-.5],[x0+.5,y1-.5]])
        polygon=((np.c_[corners/GRID,np.full(4,height)]*frame['extent']+frame['minimum'])@_rotation_matrix(tuple(frame['quaternion']))).tolist()
    region['witness']['support_square_polygon_normalized']=polygon
    region['witness']['support_square_method']='largest_filled_sample_square_in_support_frame'


def contact_shape(cells,extent):
    mask=np.zeros((GRID,GRID),bool);mask.flat[cells]=True
    xy=GRID_XY[cells];hull=mask.copy();boundary=[]
    if len(xy)>=3:
        try:
            convex=ConvexHull(xy)
            hull=np.all(GRID_XY@convex.equations[:,:2].T+convex.equations[:,2]<=1e-9,axis=1).reshape(GRID,GRID)
            boundary=xy[convex.vertices]+.5
        except QhullError:pass
    distance=ndimage.distance_transform_edt(~mask)
    interior=ndimage.binary_fill_holes(mask)
    return {**support_square(mask,extent),'contact_density':float(mask.sum()/max(1,hull.sum())),
            'unsupported_radius_normalized':float(distance[interior].max()*extent/GRID) if interior.any() else 0.,
            'convex_envelope_void_radius_normalized':float(distance[hull].max()*extent/GRID) if hull.any() else 0.,
            'contact_area_normalized':float(mask.sum()*extent**2/GRID**2),
            'contact_envelope_area_normalized':float(hull.sum()*extent**2/GRID**2),
            'contact_envelope_cells':int(hull.sum())},mask,hull,boundary


def refine_supports(data,arrays,policy,source_meta=None,source_arrays=None):
    """Return all original candidates plus source-bound, same-pose unions.

    A group's total range of component plane heights is bounded: a staircase
    cannot grow by chaining individually small steps. No closing/filling is
    applied to contact samples. Convex envelopes are placement proposals only.
    """
    result=copy.deepcopy(data);regions=result['regions']['stack_provider']
    cfg=policy['support_merging'];by_frame={};shapes={};top_fields={};pose_angles={}
    if source_meta is not None:
        normals=[_rotation_matrix(tuple(w['final_quaternion_wxyz']))[2] for w in source_meta['stable_standing'].get('witnesses',[])]
        for fi,frame in enumerate(data['frames']):
            pose_angles[fi]=min((float(np.degrees(np.arccos(np.clip(np.dot(n,frame['normal']),-1,1)))) for n in normals),default=180.)
            if fi==0:
                top_fields[fi]=(source_arrays['cavity_height'].ravel(),source_arrays['cavity_owner'].ravel())
            else:
                for i,f in enumerate(source_meta['stack_frames']):
                    if np.allclose(f['quaternion'],frame['quaternion'],atol=1e-12,rtol=0):
                        top_fields[fi]=(source_arrays[f'stack_{i}_height'].ravel(),source_arrays[f'stack_{i}_owner'].ravel());break
    for index,r in enumerate(regions):
        a=sample_arrays(arrays,r);usable=a['usable'].astype(bool);cells=a['cells'][usable]
        frame=data['frames'][r['frame_index']];m=r['metrics']
        m['usable_width_normalized']=m['usable_width_fraction']
        m['horizontal_width_reference_normalized']=horizontal_extent(data,frame)
        m['usable_width_fraction']=m['usable_width_normalized']/max(1e-12,m['horizontal_width_reference_normalized'])
        shape,_,_,_=contact_shape(cells,frame['extent'])
        m.update(shape)
        if r['frame_index'] in pose_angles:m['stable_pose_deviation_degrees']=pose_angles[r['frame_index']]
        r['witness']['measurements']=m
        square_witness(r,frame,a)
        if not len(cells):continue
        height=float(np.median(a['heights'][usable]))*frame['extent']
        bits=mask_bits(cells)
        item=(index,height,bits,a,usable)
        by_frame.setdefault(r['frame_index'],[]).append(item)
        shapes[index]=item
    original_count=len(regions)
    for fi,nodes in sorted(by_frame.items()):
        frame=data['frames'][fi];extent=frame['extent']
        nodes.sort(key=lambda n:(n[1],regions[n[0]]['region_id']))
        parent=list(range(len(nodes)));low=np.array([n[1] for n in nodes]);high=low.copy()
        def find(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        step=cfg['height_step_normalized_max'];radius=round(cfg['planar_gap_normalized_max']/extent*GRID+1,10)
        for i,node in enumerate(nodes):
            nearby=dilated(node[2],radius)
            for j in range(i+1,len(nodes)):
                other=nodes[j]
                if other[1]-node[1]>step+1e-12:break
                if not nearby&other[2]:continue
                a,b=find(i),find(j)
                if a==b or max(high[a],high[b])-min(low[a],low[b])>step+1e-12:continue
                parent[b]=a;low[a]=min(low[a],low[b]);high[a]=max(high[a],high[b])
        groups={}
        for i,node in enumerate(nodes):groups.setdefault(find(i),[]).append(node)
        for group in groups.values():
            if len(group)<2:continue
            members=sorted(n[0] for n in group)
            parts={k:np.concatenate([n[3][k][n[4]] for n in group]) for k in FIELDS}
            # At overlapping samples retain the upper real face. Every selected
            # value comes from one parent sample; never average heights or faces.
            order=np.lexsort((parts['faces'],parts['heights'],parts['cells']))
            cells=parts['cells'][order];keep=order[np.r_[cells[:-1]!=cells[1:],True]]
            a={k:v[keep] for k,v in parts.items()};cells=a['cells']
            # Small corrugations may lack a nearly-horizontal triangle even
            # though their measured surface stays close to the support plane.
            # Add only existing, exposed source triangles in the bounded height
            # band near the planar anchors. Empty rays and raised obstacles are
            # never filled, and samples below an overhead object are untouched.
            transitions=np.empty(0,np.int64)
            if fi in top_fields:
                top,owners=top_fields[fi]
                center=(min(n[1] for n in group)+max(n[1] for n in group))/2
                band=policy['stack_provider']['plane_band_fraction']+step/2
                eligible=(owners>=0)&(np.abs(top*extent-center)<=band+1e-12)
                anchors=np.zeros((GRID,GRID),bool);anchors.flat[cells]=True
                close=ndimage.distance_transform_edt(~anchors)*extent/GRID<=cfg['planar_gap_normalized_max']+1e-12
                transitions=np.flatnonzero(eligible&close.ravel()&~anchors.ravel())
                if len(transitions):
                    additions={'cells':transitions,'heights':top[transitions],'faces':owners[transitions],
                        'usable':np.ones(len(transitions),np.uint8),'headroom':np.full(len(transitions),-1.),
                        'ceiling_faces':np.full(len(transitions),-1,np.int64),'outside_ray_parity':np.ones(len(transitions),np.uint8),
                        'exposed':np.ones(len(transitions),np.uint8)}
                    order=np.argsort(np.r_[a['cells'],transitions])
                    a={k:np.concatenate([v,additions[k]])[order] for k,v in a.items()};cells=a['cells']
            shape,mask,hull,boundary=contact_shape(cells,extent)
            height=float(np.median(a['heights']));spread=float(np.ptp([n[1] for n in group]))
            footprint=max(regions[i]['metrics']['usable_cells']/max(regions[i]['metrics']['area_footprint_fraction'],1e-30) for i in members)
            # The placement polygon must not span a raised obstruction or a
            # large unsampled gap. Its interior is a proposal envelope; the
            # exact contact/unsupported masks are still stored separately.
            proposal=hull&(ndimage.distance_transform_edt(~mask)*extent/GRID<=cfg['proposal_gap_radius_normalized_max'])
            if fi in top_fields:
                top,owners=top_fields[fi]
                obstacle=(owners>=0)&(top*extent>max(n[1] for n in group)+policy['stack_provider']['plane_band_fraction']+step/2)
                proposal&=~obstacle.reshape(GRID,GRID)|mask
            rectangle=_rectangle(proposal)
            width=proposal_area=0.
            if rectangle:
                x0,y0,x1,y1=rectangle
                width=min(x1-x0-1,y1-y0-1)*extent/GRID
                proposal_area=(x1-x0-1)*(y1-y0-1)*extent**2/GRID**2
                boundary=np.array([[x0+.5,y0+.5],[x1-.5,y0+.5],[x1-.5,y1-.5],[x0+.5,y1-.5]])
            else:boundary=[]
            finite=a['headroom'][a['headroom']>=0]
            normalmax=max(regions[i]['metrics']['normal_deviation_degrees_max'] for i in members)
            m={**shape,'area_footprint_fraction':float(len(cells)/footprint),'geometric_area_footprint_fraction':float(len(cells)/footprint),
               'usable_cells':len(cells),'geometric_cells':len(cells),'usable_width_normalized':width,
               'horizontal_width_reference_normalized':horizontal_extent(data,frame),
               'usable_width_fraction':width/max(1e-12,horizontal_extent(data,frame)),
               'usable_area_normalized':float(proposal_area),
               'usable_area_footprint_fraction':float(proposal_area/max(1e-30,footprint*extent**2/GRID**2)),
               'hole_fraction':float((ndimage.binary_fill_holes(mask).sum()-mask.sum())/max(1,ndimage.binary_fill_holes(mask).sum())),
               'normal_deviation_degrees_max':normalmax,'plane_deviation_normalized_max':float(np.abs(a['heights']-height).max()*extent),
               'plane_height_step_normalized':spread,'height_range_normalized':float(np.ptp(a['heights'])*extent),
               'distance_from_top_normalized':float((frame['top']-height)*extent),
               'vertical_access_fraction':float(np.mean(a['exposed'])),
               'minimum_headroom_normalized':float(finite.min()) if len(finite) else None}
            m['measured_transition_cells']=len(transitions)
            if fi in pose_angles:m['stable_pose_deviation_degrees']=pose_angles[fi]
            if len(transitions):
                m['anchor_normal_deviation_degrees_max']=m['normal_deviation_degrees_max']
                m['normal_deviation_degrees_max']=None
            rotation=_rotation_matrix(tuple(frame['quaternion']))
            polygon=((np.c_[np.asarray(boundary)/GRID,np.full(len(boundary),height)]*extent+frame['minimum'])@rotation).tolist() if len(boundary) else []
            member_ids=[regions[i]['region_id'] for i in members]
            rid='sm_'+digest([data['key'],frame['frame_id'],cfg,member_ids,a['cells'].tolist(),a['faces'].tolist()])
            witness={'region_id':rid,'orientation_quaternion_wxyz':frame['quaternion'],'normal_object':frame['normal'],
                'orientation_source':frame['orientation_source'],'geometry':'original_surface',
                'support_polygon_normalized':polygon,'support_polygon_kind':'contact_envelope_not_solid_surface',
                'contact_origin_normalized':np.mean(polygon,axis=0).tolist() if polygon else None,
                'local_extent_normalized':width,'area_score_normalized':m['usable_area_normalized'],
                'region_area_normalized':shape['contact_area_normalized'],'region_face_count':len(np.unique(a['faces'])),
                'region_normal_cosine_min':None if len(transitions) else float(math.cos(math.radians(normalmax))),
                'region_plane_band_fraction':policy['stack_provider']['plane_band_fraction'],'source_support_cells':len(cells),
                'hole_fraction':m['hole_fraction'],'measurements':m,
                'approach':'vertical' if m['vertical_access_fraction']==1 else 'lateral_clearance_required',
                'physics_validation':'placement_and_stability_still_required',
                'member_region_ids':member_ids,'contact_mask_hex':np.packbits(mask.ravel(),bitorder='little').tobytes().hex(),
                'unsupported_mask_hex':np.packbits((hull&~mask).ravel(),bitorder='little').tobytes().hex()}
            witness['planarity_method']='bounded_source_height_profile_with_planar_anchors' if len(transitions) else 'original_planar_samples'
            regions.append({'region_id':rid,'role':'stack_provider','frame_index':fi,'array_prefix':f's{len(regions)}',
                'metrics':m,'witness':witness,'member_region_ids':member_ids,'derived_arrays':{k:v.tolist() for k,v in a.items()},
                'transition_cells':transitions.tolist(),
                'geometry_passes':None,'failed_thresholds':[]})
            square_witness(regions[-1],frame,a)
    result['support_refinement']={'schema':'bounded-step-contact-unions-v1','original_candidate_count':original_count,
        'derived_candidate_count':len(regions)-original_count,'policy':cfg,
        'source_geometry_key':data['key'],'source_array_sha256':data['array_sha256'],
        'gap_semantics':'Gaps remain unsupported; envelope polygons are proposals requiring mesh collision and stability validation.'}
    return result


def physical_groups(regions,frames,arrays,policy):
    """Group repeated pose observations; retain every exact pose/sample variant."""
    cfg=policy['support_merging'];groups=[];observations={}
    accepted=sorted((r for r in regions if r['accepted']),key=lambda r:(r['frame_index'],-r['metrics']['usable_area_normalized'],r['region_id']))
    for r in accepted:
        frame=frames[r['frame_index']];a=sample_arrays(arrays,r);use=a['usable'].astype(bool);cells=a['cells'][use]
        xyz=np.c_[(GRID_XY[cells]+.5)/GRID,a['heights'][use]]
        points=(xyz*frame['extent']+frame['minimum'])@_rotation_matrix(tuple(frame['quaternion']))
        observations[r['region_id']]=(r,points,cKDTree(points))
        match=None
        for group in groups:
            prior,other,tree=observations[group['representative_region_id']]
            if prior['frame_index']==r['frame_index']:continue
            if np.dot(prior['witness']['normal_object'],r['witness']['normal_object'])<math.cos(math.radians(cfg['pose_normal_degrees_max'])):continue
            tolerance=max(frame['extent'],frames[prior['frame_index']]['extent'])*1.5/GRID
            if (tree.query(points)[0]<=tolerance).mean()<cfg['pose_overlap_fraction_min']:continue
            if (observations[r['region_id']][2].query(other)[0]<=tolerance).mean()<cfg['pose_overlap_fraction_min']:continue
            match=group;break
        if match is None:
            match={'representative_region_id':r['region_id'],'region_ids':[],'frame_indices':[]};groups.append(match)
        match['region_ids'].append(r['region_id']);match['frame_indices'].append(r['frame_index'])
    for g in groups:
        g['group_id']='spg_'+digest(g['region_ids'])
        for rid in g['region_ids']:
            observations[rid][0]['physical_group_id']=g['group_id']
            observations[rid][0]['witness']['physical_group_id']=g['group_id']
    return groups
