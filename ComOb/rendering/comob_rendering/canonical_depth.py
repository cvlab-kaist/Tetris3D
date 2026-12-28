"""Planar depth from canonical triangles and the unchanged raster coverage."""
import numpy as np

POLICY = 'canonical-triangle-planar-z-v1'


def planar_depth(vertices, faces, triangle_indices, view, near, far, chunk_size=65536):
    """Preserve coverage, using the nearest projected edge for boundary samples.

    Floating raster coverage can include a pixel just outside the exact
    projected triangle. Clamping only two barycentric coordinates produces
    incorrect depth on thin triangles. Recompute all three coordinates in
    float64 and record an explicit surface-distance upper bound for every pixel.
    Background remains infinity, as required by the native postprocessor.
    """
    ids=np.asarray(triangle_indices)
    if ids.ndim!=2 or not np.issubdtype(ids.dtype,np.integer):
        raise ValueError('Invalid triangle raster')
    height,width=ids.shape
    valid=ids>=0
    if not valid.any() or np.max(ids[valid])>=len(faces):
        raise ValueError('Empty or out-of-range triangle coverage')
    c=np.asarray(view['cam2world'],dtype=np.float64)
    k=np.asarray(view['intrinsics_K'],dtype=np.float64)
    if c.shape!=(4,4) or k.shape!=(3,3) or not np.isfinite(c).all() or not np.isfinite(k).all():
        raise ValueError('Invalid camera contract')
    inverse=np.linalg.inv(c)
    camera=np.asarray(vertices,dtype=np.float64)@inverse[:3,:3].T+inverse[:3,3]
    output=np.full((height,width),np.inf,dtype=np.float32)
    yy,xx=np.nonzero(valid)
    selected=ids[valid]
    edge_count=0;max_coverage=0.;max_surface=0.
    for begin in range(0,len(selected),chunk_size):
        end=min(len(selected),begin+chunk_size)
        y,x=yy[begin:end],xx[begin:end]
        triangles=camera[faces[selected[begin:end]]]
        z=-triangles[...,2]
        if not np.isfinite(z).all() or (z<=0).any():
            raise ValueError('Triangle crosses the camera plane')
        uv=np.stack((k[0,0]*triangles[...,0]/z+k[0,2],
                     k[1,2]-k[1,1]*triangles[...,1]/z),axis=-1)
        points=np.column_stack((x+.5,y+.5))
        a=uv[:,1]-uv[:,0];b=uv[:,2]-uv[:,0];p=points-uv[:,0]
        def cross(u,v):return u[:,0]*v[:,1]-u[:,1]*v[:,0]
        det=cross(a,b)
        with np.errstate(divide='ignore',invalid='ignore'):
            w1=cross(p,b)/det;w2=cross(a,p)/det
        weights=np.column_stack((1-w1-w2,w1,w2))
        inside=np.isfinite(weights).all(axis=1)&(weights>=0).all(axis=1)&(weights<=1).all(axis=1)
        outside=np.flatnonzero(~inside)
        if len(outside):
            best=np.full(len(outside),np.inf);chosen=np.zeros((len(outside),3))
            for ia,ib in ((0,1),(1,2),(2,0)):
                start=uv[outside,ia];edge=uv[outside,ib]-start
                length=(edge*edge).sum(axis=1)
                t=np.divide(((points[outside]-start)*edge).sum(axis=1),length,
                            out=np.zeros_like(length),where=length>0)
                t=np.clip(t,0,1)
                distance=((start+t[:,None]*edge-points[outside])**2).sum(axis=1)
                better=distance<best
                best[better]=distance[better];chosen[better]=0
                chosen[better,ia]=1-t[better];chosen[better,ib]=t[better]
            weights[outside]=chosen
            edge_count+=len(outside)
            max_coverage=max(max_coverage,float(np.sqrt(best).max()))
        perspective=weights/z
        depth=(1/perspective.sum(axis=1)).astype(np.float32)
        if not np.isfinite(depth).all() or (depth<=near).any() or (depth>=far).any():
            raise ValueError('Canonical depth violates clipping bounds')
        perspective/=perspective.sum(axis=1,keepdims=True)
        surface=(perspective[...,None]*triangles).sum(axis=1)
        saved=depth.astype(np.float64)
        pixel=np.column_stack(((x+.5-k[0,2])*saved/k[0,0],
                               -(y+.5-k[1,2])*saved/k[1,1],-saved))
        upper=np.linalg.norm(pixel-surface,axis=1)/(saved/max(k[0,0],k[1,1]))
        if not np.isfinite(upper).all() or (perspective<0).any():
            raise ValueError('Invalid canonical depth surface proof')
        max_surface=max(max_surface,float(upper.max()))
        output[y,x]=depth
    if max_surface>=.25:
        raise ValueError(f'Native coverage exceeds quarter-pixel surface bound: {max_surface}')
    return output,dict(policy=POLICY,foreground_pixels_checked=int(valid.sum()),
                       outside_exact_triangle_pixels=edge_count,
                       maximum_coverage_distance_pixels=max_coverage,
                       maximum_surface_upper_bound_pixels=max_surface)
