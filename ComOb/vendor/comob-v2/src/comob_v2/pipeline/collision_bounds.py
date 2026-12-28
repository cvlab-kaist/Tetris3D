"""Intersect decomposed convex parts with a conservative source envelope.

Voxel preprocessing can add material outside the original mesh's bounds. These
half-space intersections remove that material; they never close a source cavity
or remove source points that belonged to the input collider. Degenerate source
axes use an explicit, small collision thickness instead of a zero-volume hull.
"""
import fcntl
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from comob_generator.common import atomic_bytes, digest, file_sha, json_bytes
from comob_v2.contracts.errors import ContractError

POLICY='source-coacd-bounds-v2'
MIN_AXIS_THICKNESS=.001  # canonical longest dimension is 1; ~0.4 mm at 0.4 m scale
MIN_DEGENERATE_PART_THICKNESS=.0001  # 40 micrometres at the nominal 0.4 m object scale


def condition_degenerate_part(vertices,faces,relative_rank_tolerance=1e-10):
    """Give rank-deficient native fragments finite thickness, retaining their points.

    The source envelope is applied afterwards. This handles arbitrary plane
    directions; it is not a model-ID exception or an axis-aligned box substitute.
    """
    vertices=np.asarray(vertices,dtype=float);center=vertices.mean(0)
    _,singular,basis=np.linalg.svd(vertices-center,full_matrices=len(vertices)<3)
    rank=int(np.count_nonzero(singular>max(1e-12,singular[0]*relative_rank_tolerance))) if len(singular) else 0
    if rank==3:return (vertices,faces),False
    from itertools import product
    missing=basis[rank:]
    offsets=np.array(list(product((-.5,.5),repeat=3-rank)))@missing*MIN_DEGENERATE_PART_THICKNESS
    repaired=hull_mesh((vertices[:,None,:]+offsets[None,:,:]).reshape(-1,3))
    if repaired is None:raise ContractError('degenerate_collision_part_cannot_be_conditioned')
    return repaired,True


def _hull_point_subsets(points):
    """Try all original points first, then original representatives of roundoff duplicates."""
    yield np.arange(len(points))
    from scipy.spatial import cKDTree
    tree=cKDTree(points)
    # These canonical distances are at most 1/100 of the unchanged 1e-9
    # containment check. Every returned coordinate is still an input point.
    for radius in (1e-13,1e-12,1e-11):
        keep=np.ones(len(points),dtype=bool)
        for index in range(len(points)):
            if keep[index]:
                neighbors=np.asarray(tree.query_ball_point(points[index],radius),dtype=int)
                keep[neighbors[neighbors>index]]=False
        selected=np.flatnonzero(keep)
        if 4<=len(selected)<len(points):yield selected


def _radial_vertex_order(vertices,faces):
    """Reindex recovered hulls without changing any coordinate or triangle.

    Lexicographic near-coplanar vertices can make the unchanged downstream
    cavity Qhull repeatedly repartition the same facets. Start with outer
    points instead; this changes input traversal, not the convex geometry.
    """
    center=(vertices.min(0)+vertices.max(0))/2
    order=np.argsort(-np.sum((vertices-center)**2,axis=1),kind='stable')
    inverse=np.empty(len(order),dtype=np.int32);inverse[order]=np.arange(len(order))
    return vertices[order],inverse[faces]


def hull_mesh(points):
    points=np.unique(np.asarray(points,dtype=float),axis=0)
    if len(points)<4:return None
    world_equations=None;merged_retry=False
    try:hull=ConvexHull(points);volume=hull.volume
    except QhullError:
        # Retry in a centered, normalized principal frame without perturbing
        # any vertex. The returned mesh still uses the original point bytes.
        center=points.mean(0)
        _,singular,basis=np.linalg.svd(points-center,full_matrices=False)
        if singular[-1]<=64*np.finfo(float).eps*singular[0]:return None
        local=(points-center)@basis.T;scale=np.ptp(local,axis=0)
        if not np.isfinite(scale).all() or np.any(scale<=0):return None
        # A successful Qhull call alone does not certify that no input points
        # were lost in a nearly coplanar facet merge. Use the same bounded,
        # original-coordinate containment check as source-envelope clipping.
        from .collision_envelope import violating_planes
        for selected in _hull_point_subsets(points):
            for options in (None,'Qx','Qx Qs','Qs'):
                # Try the full input and existing solvers before removing only
                # near-coincident points from the numerical hull input. Check
                # every original point, including every omitted duplicate.
                try:hull=ConvexHull(local[selected]/scale,qhull_options=options)
                except QhullError:continue
                normal=(hull.equations[:,:3]/scale)@basis
                length=np.linalg.norm(normal,axis=1)
                world_equations=np.c_[normal,hull.equations[:,3]-normal@center]/length[:,None]
                if (not np.isfinite(world_equations).all()
                        or violating_planes(points,world_equations,1e-9).any()):continue
                volume=hull.volume*np.prod(scale)
                if np.isfinite(volume) and volume>0:
                    merged_retry=options is not None or len(selected)!=len(points)
                    points=points[selected]
                    break
            else:continue
            break
        else:return None
    # Preserve every finite positive-volume intersection through conditioning
    # and clipping. Microscopic fragments must reach the compiler-backed
    # cleanup policy; a volume cutoff here silently treats them as exterior.
    if not np.isfinite(volume) or volume<=0:return None
    faces=hull.simplices.copy()
    triangles=points[faces]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    equations=hull.equations if world_equations is None else world_equations
    flip=np.einsum('ij,ij->i',normals,equations[:,:3])<0
    faces[flip]=faces[flip][:,[0,2,1]]
    used=hull.vertices;remap=np.full(len(points),-1,dtype=np.int32);remap[used]=np.arange(len(used))
    if merged_retry:
        # Nearly collinear triangles can have an indeterminate cross product.
        # Orient shared edges consistently without moving/removing any vertex
        # or changing a face's three vertex indices.
        import trimesh
        mesh=trimesh.Trimesh(points[used],remap[faces],process=False)
        trimesh.repair.fix_winding(mesh)
        if mesh.volume<0:mesh.faces=mesh.faces[:,[0,2,1]]
        if (not mesh.is_watertight or not mesh.is_winding_consistent
                or not np.isfinite(mesh.volume) or mesh.volume<=0):return None
        return _radial_vertex_order(points[used],np.asarray(mesh.faces,dtype=np.int32).copy())
    result=points[used],remap[faces]
    return _radial_vertex_order(*result) if world_equations is not None else result


def intersect_box(vertices,faces,low,high):
    """Exact convex clipping, including edge/plane intersection vertices."""
    vertices=np.asarray(vertices,dtype=float);faces=np.asarray(faces,dtype=np.int32)
    for axis in range(3):
        for sign,limit in ((-1.,-low[axis]),(1.,high[axis])):
            distance=vertices[:,axis]*sign-limit
            keep=distance<=0.
            if keep.all():continue
            if not keep.any():return None
            edges=np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
            crossing=keep[edges[:,0]]!=keep[edges[:,1]]
            edges=edges[crossing]
            left,right=edges[:,0],edges[:,1]
            fraction=distance[left]/(distance[left]-distance[right])
            intersections=vertices[left]+fraction[:,None]*(vertices[right]-vertices[left])
            intersections[:,axis]=limit/sign
            result=hull_mesh(np.concatenate((vertices[keep],intersections)))
            if result is None:return None
            vertices,faces=result
    return vertices,faces


def clip_parts(parts,source_bounds,relative_rank_tolerance=1e-10):
    bounds=np.asarray(source_bounds,dtype=float);center=bounds.mean(0)
    half=np.maximum((bounds[1]-bounds[0])/2,MIN_AXIS_THICKNESS/2)
    low,high=center-half,center+half
    result=[];modified=0;conditioned=0
    for vertices,faces in parts:
        (vertices,faces),changed=condition_degenerate_part(vertices,faces,relative_rank_tolerance)
        conditioned+=changed
        if np.all(vertices>=low) and np.all(vertices<=high):
            result.append((vertices,faces));continue
        modified+=1
        clipped=intersect_box(vertices,faces,low,high)
        if clipped is not None:result.append(clipped)
    if not result:raise ContractError('source_bounds_removed_all_collision_parts')
    before=np.concatenate([v for v,_ in parts]);after=np.concatenate([v for v,_ in result])
    def overshoot(points):return np.maximum(0,np.maximum(bounds[0]-points.min(0),points.max(0)-bounds[1])).tolist()
    evidence={'source_bounds':bounds.tolist(),'collision_envelope':[low.tolist(),high.tolist()],
        'minimum_canonical_axis_thickness':MIN_AXIS_THICKNESS,'modified_parts':modified,
        'discarded_exterior_parts':len(parts)-len(result),'before_overshoot_xyz':overshoot(before),
        'after_overshoot_xyz':overshoot(after),'source_geometry_modified':False,
        'conditioned_degenerate_parts':conditioned,
        'degenerate_part_thickness_canonical':MIN_DEGENERATE_PART_THICKNESS,
        'operation':'convex_part_intersection_with_source_bounds'}
    return tuple(result),evidence


def cached_clip(parts,vertices,metadata,root,raw_path,*,envelope_vertices=None):
    from . import collision_cleanup
    bounds=np.array([vertices.min(0),vertices.max(0)])
    identity={'policy':POLICY,'implementation_sha256':file_sha(__file__),
        'parent_cache_key':metadata['cache_key'],'parent_sha256':file_sha(raw_path),
        'source_bounds':bounds.tolist(),'minimum_canonical_axis_thickness':MIN_AXIS_THICKNESS,
        'degenerate_part_thickness_canonical':MIN_DEGENERATE_PART_THICKNESS,
        'numerical_cleanup':collision_cleanup.identity()}
    rank_tolerance=1e-7 if metadata['method']=='source_cuacd' else 1e-10
    if rank_tolerance!=1e-10:identity['relative_rank_tolerance']=rank_tolerance
    envelope=os.environ.get('COMOB_COLLISION_ENVELOPE','aabb')
    if envelope not in ('aabb','source-hull'):raise ValueError('Unknown collision envelope')
    if envelope=='source-hull':
        from . import collision_envelope
        identity['source_envelope']={'policy':'original-source-convex-envelope-v1',
            'implementation_sha256':file_sha(collision_envelope.__file__)}
    key=digest(identity);root=Path(root)/'source-bounds';root.mkdir(parents=True,exist_ok=True)
    path=root/f'{key}.npz'
    with (root/f'{key}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                meta=json.loads(data['metadata'].tobytes())
                result=tuple((data[f'v{i}'].copy(),data[f'f{i}'].copy()) for i in range(meta['parts']))
            return result,meta
        started=time.monotonic();result,evidence=clip_parts(parts,bounds,rank_tolerance)
        envelope_evidence=None
        if envelope=='source-hull':
            result,envelope_evidence=collision_envelope.clip(result,vertices if envelope_vertices is None else envelope_vertices)
        result,cleanup_evidence=collision_cleanup.clean(result,source_bounds=bounds)
        elapsed=time.monotonic()-started
        meta={**metadata,**identity,'raw_policy':metadata['policy'],'cache_key':key,'parts':len(result),
            'method':metadata['method']+'_bounded','bounds_clipping':evidence,'clip_seconds':elapsed,
            'numerical_cleanup_evidence':cleanup_evidence,
            'build_seconds':metadata['build_seconds']+elapsed}
        if envelope_evidence is not None:meta['source_envelope_clipping']=envelope_evidence
        arrays={'metadata':np.frombuffer(json_bytes(meta),dtype=np.uint8)}
        for i,(v,f) in enumerate(result):arrays.update({f'v{i}':v,f'f{i}':f})
        stream=io.BytesIO();np.savez_compressed(stream,**arrays);atomic_bytes(path,stream.getvalue())
        return result,meta
