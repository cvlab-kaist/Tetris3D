"""Source rasterization with the pinned detector's exact arithmetic and cell order.

Only construction of triangle/cell pairs is vectorized. The maximum/owner tie
rules, sample locations, tolerances, winding handling and floating operations
are unchanged. No triangles or orientations are dropped.
"""
from __future__ import annotations
import numpy as np
from comob_v2.tags.surface_cavity import GRID_SIZE


def raster_top_surface(coordinates, faces):
    tolerance=1e-12
    triangles=np.asarray(coordinates[faces],dtype=np.float64)
    xy=triangles[:,:,:2]
    denominators=((xy[:,1,1]-xy[:,2,1])*(xy[:,0,0]-xy[:,2,0])
                  +(xy[:,2,0]-xy[:,1,0])*(xy[:,0,1]-xy[:,2,1]))
    lows=np.ceil(np.min(xy,axis=1)*GRID_SIZE-.5).astype(np.int64)
    highs=np.floor(np.max(xy,axis=1)*GRID_SIZE-.5).astype(np.int64)
    lows=np.maximum(lows,0);highs=np.minimum(highs,GRID_SIZE-1)
    valid=np.flatnonzero((np.abs(denominators)>tolerance)&np.all(highs>=lows,axis=1))
    widths=highs[valid,0]-lows[valid,0]+1
    counts=widths*(highs[valid,1]-lows[valid,1]+1)
    cumulative=np.cumsum(counts,dtype=np.int64)
    pair_limit=1<<20

    def pair_chunks():
        start=0
        while start<len(valid):
            previous=int(cumulative[start-1]) if start else 0
            # The reference emits immediately after accumulated pairs reach the
            # limit, including the entire last face. Preserve those boundaries.
            stop=min(len(valid),int(np.searchsorted(cumulative,previous+pair_limit,side='left'))+1)
            local_counts=counts[start:stop]
            face_ids=np.repeat(valid[start:stop],local_counts)
            beginnings=np.r_[0,np.cumsum(local_counts[:-1],dtype=np.int64)]
            offsets=np.arange(len(face_ids),dtype=np.int64)-np.repeat(beginnings,local_counts)
            width=np.repeat(widths[start:stop],local_counts)
            cells=(lows[face_ids,1]+offsets//width)*GRID_SIZE+lows[face_ids,0]+offsets%width
            yield cells,face_ids
            start=stop

    def elevations(cell_ids,face_ids):
        x=(cell_ids%GRID_SIZE+.5)/GRID_SIZE
        y=(cell_ids//GRID_SIZE+.5)/GRID_SIZE
        face_xy=xy[face_ids]
        denominator=denominators[face_ids]
        first=((face_xy[:,1,1]-face_xy[:,2,1])*(x-face_xy[:,2,0])
               +(face_xy[:,2,0]-face_xy[:,1,0])*(y-face_xy[:,2,1]))/denominator
        second=((face_xy[:,2,1]-face_xy[:,0,1])*(x-face_xy[:,2,0])
                +(face_xy[:,0,0]-face_xy[:,2,0])*(y-face_xy[:,2,1]))/denominator
        third=1.-first-second
        inside=(first>=-tolerance)&(second>=-tolerance)&(third>=-tolerance)
        cells=cell_ids[inside];retained=face_ids[inside];triangle=triangles[retained]
        z=first[inside]*triangle[:,0,2]+second[inside]*triangle[:,1,2]+third[inside]*triangle[:,2,2]
        return cells,retained,z

    height=np.full(GRID_SIZE*GRID_SIZE,-np.inf,dtype=np.float64)
    for cells,faces_ in pair_chunks():
        selected,_,z=elevations(cells,faces_)
        np.maximum.at(height,selected,z)
    sentinel=np.iinfo(np.int64).max
    owner=np.full(GRID_SIZE*GRID_SIZE,sentinel,dtype=np.int64)
    for cells,faces_ in pair_chunks():
        selected,retained,z=elevations(cells,faces_)
        tied=np.abs(z-height[selected])<=tolerance
        np.minimum.at(owner,selected[tied],retained[tied])
    owner[owner==sentinel]=-1
    return height.reshape((GRID_SIZE,GRID_SIZE)),owner.reshape((GRID_SIZE,GRID_SIZE))
