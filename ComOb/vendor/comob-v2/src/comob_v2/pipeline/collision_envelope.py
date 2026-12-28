"""Intersect convex collision fragments with the original surface's convex hull.

This only removes material outside the original source's convex envelope. It
cannot fill a cavity or remove a source point already covered by a fragment.
Keep the existing thin-source policy when the source hull is not volumetric.
"""
import time
import numpy as np
from scipy.spatial import ConvexHull,QhullError,HalfspaceIntersection
from comob_v2.contracts.errors import ContractError
from .collision_bounds import hull_mesh

SLACK=1e-10
MAX_SEQUENTIAL_PLANES=256
MAX_SEQUENTIAL_VERTICES=4096


def maximum_plane_distances(points,planes):
    """Reduce the same affine distances without an O(vertices * planes) array."""
    points=np.asarray(points,dtype=float);planes=np.asarray(planes,dtype=float)
    if not len(points):raise ValueError('Cannot reduce distances from an empty point set')
    maximum=np.full(len(planes),-np.inf)
    # Each temporary is at most 8 MiB, independent of source mesh complexity.
    for start in range(0,len(planes),2048):
        selected=planes[start:start+2048]
        result=maximum[start:start+len(selected)]
        for first in range(0,len(points),512):
            distances=points[first:first+512]@selected[:,:3].T
            distances+=selected[:,3]
            np.maximum(result,np.max(distances,axis=0),out=result)
    return maximum


def violating_planes(points,planes,threshold,*,minimum_pairs=64_000_000,stats=None):
    """Classify affine maxima, pruning spatial bounds with a rounding margin.

    Close comparisons are recomputed using the original point/plane blocks.
    No planes, vertices, or tolerances are changed by this optimization.
    """
    points=np.asarray(points,dtype=float);planes=np.asarray(planes,dtype=float)
    if (len(points)<512 or len(points)*len(planes)<minimum_pairs
            or not np.isfinite(threshold) or not np.isfinite(points).all()
            or not np.isfinite(planes).all()):
        return maximum_plane_distances(points,planes)>threshold
    magnitude=np.max(np.abs(points),axis=0)
    with np.errstate(over='ignore',invalid='ignore'):
        guard=64*np.finfo(float).eps*(1+np.abs(planes[:,3])+np.abs(planes[:,:3])@magnitude)
        extent=np.ptp(points,axis=0)
    if not np.isfinite(guard).all() or not np.isfinite(extent).all():
        return maximum_plane_distances(points,planes)>threshold
    from scipy.spatial import cKDTree
    tree=cKDTree(points,leafsize=32,compact_nodes=True,balanced_tree=True)
    nodes=[]
    def collect(node):
        index=len(nodes);nodes.append(None)
        if node.split_dim<0:
            subset=points[node.indices]
            nodes[index]=(subset.min(0),subset.max(0),None,None,node.indices)
        else:
            left=collect(node.lesser);right=collect(node.greater)
            nodes[index]=(np.minimum(nodes[left][0],nodes[right][0]),
                          np.maximum(nodes[left][1],nodes[right][1]),left,right,None)
        return index
    collect(tree.tree)
    violated=np.zeros(len(planes),dtype=bool);ambiguous=violated.copy()
    stack=[(0,np.arange(len(planes)))];visits=0;leaf_pairs=0
    while stack:
        index,query=stack.pop();query=query[~violated[query]]
        if not len(query):continue
        low,high,left,right,indices=nodes[index]
        selected=planes[query];normal=selected[:,:3]
        upper=np.maximum(normal,0)@high+np.minimum(normal,0)@low+selected[:,3]
        query=query[upper>threshold-guard[query]]
        if not len(query):continue
        selected=planes[query];normal=selected[:,:3]
        lower=np.maximum(normal,0)@low+np.minimum(normal,0)@high+selected[:,3]
        certain=lower>threshold+guard[query]
        violated[query[certain]]=True;query=query[~certain]
        if not len(query):continue
        visits+=1
        if indices is None:
            stack.append((right,query));stack.append((left,query))
        else:
            values=maximum_plane_distances(points[indices],planes[query])
            leaf_pairs+=len(indices)*len(query)
            violated[query[values>threshold+guard[query]]]=True
            ambiguous[query[np.abs(values-threshold)<=guard[query]]]=True
    uncertain=np.flatnonzero(ambiguous&~violated);blocks=np.unique(uncertain//2048)
    # Preserve the original BLAS block dimensions for threshold-adjacent values.
    for block in blocks:
        start=int(block)*2048;stop=min(start+2048,len(planes))
        violated[start:stop]=maximum_plane_distances(points,planes[start:stop])>threshold
    if stats is not None:
        stats.update(nodes=len(nodes),node_visits=visits,leaf_pairs=leaf_pairs,
                     dense_pairs=len(points)*len(planes),ambiguous_planes=len(uncertain),
                     fallback_blocks=len(blocks))
    return violated


def intersect_plane(vertices,faces,normal,offset):
    distances=vertices@normal+offset
    keep=distances<=0.
    if keep.all():return vertices,faces
    if not keep.any():return None
    edges=np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    edges=edges[keep[edges[:,0]]!=keep[edges[:,1]]]
    left,right=edges[:,0],edges[:,1]
    fractions=distances[left]/(distances[left]-distances[right])
    intersections=vertices[left]+fractions[:,None]*(vertices[right]-vertices[left])
    return hull_mesh(np.concatenate((vertices[keep],intersections)))


def _sequential_intersection(vertices,source_planes,original_planes):
    """Bounded fallback for a numerically unstable dual intersection.

    Each operation intersects existing convex edges with the same source plane.
    Failure to build a volumetric hull is inconclusive, never an empty result.
    The caller retains its original error if this fallback cannot be certified.
    """
    if (len(source_planes)>MAX_SEQUENTIAL_PLANES
            or len(vertices)>MAX_SEQUENTIAL_VERTICES):return None
    current=hull_mesh(vertices)
    if current is None:return None
    for plane in source_planes:
        current=intersect_plane(*current,plane[:3],plane[3])
        if current is None or len(current[0])>MAX_SEQUENTIAL_VERTICES:return None
    points=current[0]
    if (not np.isfinite(points).all()
            or violating_planes(points,original_planes,1e-9).any()):return None
    # Do not accept a numerically shrunken hull that lost surviving input points.
    retained=vertices[~np.any(vertices@source_planes[:,:3].T+source_planes[:,3]>0.,axis=1)]
    if len(retained) and violating_planes(retained,ConvexHull(points).equations,1e-9).any():return None
    return current


def intersect_halfspaces(vertices,source_planes,*,stats=None):
    """Dual convex-hull intersection avoids rebuilding after every source facet."""
    origin=vertices.mean(0)
    scale=float(np.ptp(vertices,axis=0).max())
    if scale<=1e-12:return None
    transform=np.eye(3)*scale
    local=(vertices-origin)/scale
    part=ConvexHull(local)
    local_source=np.c_[source_planes[:,:3]@transform.T,source_planes[:,:3]@origin+source_planes[:,3]]
    local_source/=np.linalg.norm(local_source[:,:3],axis=1)[:,None]
    planes=np.concatenate((part.equations,local_source))
    center=local.mean(0)
    if np.max(planes[:,:3]@center+planes[:,3])>=-1e-12:
        from scipy.optimize import linprog,OptimizeWarning
        import warnings
        # Four-variable Chebyshev center. HiGHS receives threads=1 via SciPy's
        # documented passthrough; it must not expand the worker CPU allowance.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
            answer=linprog([0.,0.,0.,-1.],A_ub=np.c_[planes[:,:3],np.ones(len(planes))],
                b_ub=-planes[:,3],bounds=[(None,None)]*3+[(0,None)],method='highs',options={'threads':1})
        if not answer.success or answer.x[3]<=1e-12:return None
        center=answer.x[:3]
    original_part=ConvexHull(vertices)
    original_planes=np.concatenate((original_part.equations,source_planes))
    last_error=None
    # Search all points for the initial dual simplex. Some near-parallel facet
    # sets are unstable under Qx alone. Every result is checked against the
    # original inequalities; no random perturbation or widened constraints.
    for options in ('Qs','Qx Qs','Qt Qs',''):
        try:local_points=HalfspaceIntersection(planes,center,qhull_options=options).intersections
        except QhullError as exc:last_error=exc;continue
        points=local_points@transform+origin
        if (np.isfinite(points).all() and np.isfinite(original_planes).all()
                and not violating_planes(points,original_planes,1e-9).any()):
            reconstructed=hull_mesh(points)
            if reconstructed is not None:return reconstructed
            # A feasible dual intersection is not proven empty when rebuilding
            # its hull fails numerically. Try the remaining solvers, then fail
            # explicitly rather than silently discarding a collision fragment.
            last_error=ContractError('source_envelope_intersection_hull_reconstruction_failed')
            continue
        violation=float(np.max(maximum_plane_distances(points,original_planes)))
        error=ContractError(f'source_envelope_intersection_numerical_violation:{violation}')
        error.intersection_debug={'vertices':vertices,'source_planes':source_planes,'points':points,
            'local_points':local_points,'local_planes':planes,'local_center':center,'origin':origin,'transform':transform,
            'part_violation':np.max(maximum_plane_distances(points,original_part.equations)),
            'source_violation':np.max(maximum_plane_distances(points,source_planes)),
            'input_part_violation':np.max(maximum_plane_distances(vertices,original_part.equations)),
            'local_violation':np.max(maximum_plane_distances(local_points,planes)),
            'center_clearance':-np.max(planes[:,:3]@center+planes[:,3])}
        last_error=error
    # A near-planar source can make the dual solver's feasible point unreliable.
    # Use edge/plane clipping only after all unchanged dual variants failed.
    try:sequential=_sequential_intersection(vertices,source_planes,original_planes)
    except QhullError:sequential=None
    if sequential is not None:
        if stats is not None:stats['sequential_fallback_parts']=stats.get('sequential_fallback_parts',0)+1
        return sequential
    raise last_error


def clip(parts,source_vertices):
    started=time.monotonic()
    try:hull=ConvexHull(np.asarray(source_vertices,dtype=float))
    except QhullError:
        return parts,{'applied':False,'reason':'nonvolumetric_source_envelope','seconds':time.monotonic()-started}
    # Keep original equations; rounding only groups redundant coplanar facets.
    _,indices=np.unique(np.round(hull.equations,10),axis=0,return_index=True)
    planes=hull.equations[np.sort(indices)].copy();planes[:,3]-=SLACK
    result=[];modified=0;intersections=0;solver_stats={}
    for vertices,faces in parts:
        vertices=np.asarray(vertices,dtype=float);faces=np.asarray(faces,dtype=np.int32)
        # Nonviolated planes stay satisfied under any convex intersection.
        violated=np.flatnonzero(violating_planes(vertices,planes,SLACK))
        if not len(violated):result.append((vertices,faces));continue
        modified+=1;intersections+=len(violated)
        current=intersect_halfspaces(vertices,planes[violated],stats=solver_stats)
        if current is not None:result.append(current)
    if not result:raise ContractError('source_convex_envelope_removed_all_parts')
    return tuple(result),{'applied':True,'source_hull_vertices':len(hull.vertices),'source_hull_planes':len(planes),
        'modified_parts':modified,'discarded_exterior_parts':len(parts)-len(result),
        'plane_intersections':intersections,'canonical_plane_slack':SLACK,
        'source_geometry_modified':False,'operation':'intersection_with_original_source_convex_envelope',
        'solver':'dual_halfspace_intersection_with_single_threaded_chebyshev_center',
        'maximum_part_vertices_before':max(len(v) for v,_ in parts),
        'maximum_part_vertices_after':max(len(v) for v,_ in result),
        'seconds':time.monotonic()-started,**solver_stats}
