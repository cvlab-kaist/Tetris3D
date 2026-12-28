"""Exact vertical triangle queries, indexed by projected bounding-box size.

Each size band has a double-precision KD tree. A Chebyshev query conservatively
selects every projected triangle box covering XY, then the original float64
barycentric test computes the actual surface intersection. No mesh is simplified.
"""
import numpy as np
from scipy.spatial import cKDTree
from trimesh.util import TOL_ZERO

POLICY = 'projected-box-bands-float64-v1'


class VerticalIndex:
    def __init__(self, mesh):
        self.vertices = np.asarray(mesh.vertices)
        self.faces = np.asarray(mesh.faces)
        groups = {}
        # Bound construction scratch space even for multi-million-face meshes.
        for start in range(0, len(self.faces), 262144):
            ids = np.arange(start, min(start+262144, len(self.faces)))
            t = self.vertices[self.faces[ids], :2]
            den = ((t[:,1,1]-t[:,2,1])*(t[:,0,0]-t[:,2,0])
                   +(t[:,2,0]-t[:,1,0])*(t[:,0,1]-t[:,2,1]))
            valid = np.abs(den) > 1e-14
            t = t[valid]; ids = ids[valid]
            if not len(ids):
                continue
            low, high = t.min(axis=1), t.max(axis=1)
            centers = (low+high)/2
            radius = np.max((high-low)/2, axis=1)
            bands = np.ceil(np.log2(np.maximum(radius, 1e-300))).astype(int)
            for band in np.unique(bands):
                select = bands == band
                groups.setdefault(int(band), []).append((centers[select], ids[select]))
        self.bands = []
        for band, chunks in sorted(groups.items()):
            centers = np.concatenate([c for c,_ in chunks])
            ids = np.concatenate([i for _,i in chunks])
            radius = 2.**band
            # Original barycentric tolerance extends triangles very slightly.
            radius = radius*(1+4e-9)+1e-12
            self.bands.append((cKDTree(centers), ids, radius))
        self.last_xy = None
        self.last_candidates = None

    def candidates(self, xy):
        if self.last_xy is not None and np.array_equal(xy, self.last_xy):
            return self.last_candidates
        gathered = [[] for _ in xy]
        for tree, ids, radius in self.bands:
            found = tree.query_ball_point(xy, radius, p=np.inf, workers=1)
            for values, query in zip(found, gathered):
                if len(values):
                    query.append(ids[values])
        candidates = [np.sort(np.concatenate(parts)) if parts else np.empty(0,dtype=np.int64)
                      for parts in gathered]
        self.last_xy = xy.copy(); self.last_candidates = candidates
        return candidates

    def query(self, xy, up=False):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        heights = np.full(len(xy), np.nan); normals = np.zeros(len(xy))
        for index, (point, ids) in enumerate(zip(xy, self.candidates(xy))):
            if not len(ids):
                continue
            triangles = self.vertices[self.faces[ids]]
            t = triangles[:,:,:2];x,y = point
            den = ((t[:,1,1]-t[:,2,1])*(t[:,0,0]-t[:,2,0])
                   +(t[:,2,0]-t[:,1,0])*(t[:,0,1]-t[:,2,1]))
            a = ((t[:,1,1]-t[:,2,1])*(x-t[:,2,0])+(t[:,2,0]-t[:,1,0])*(y-t[:,2,1]))/den
            b = ((t[:,2,1]-t[:,0,1])*(x-t[:,2,0])+(t[:,0,0]-t[:,2,0])*(y-t[:,2,1]))/den
            c = 1-a-b
            inside = (a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
            if not inside.any():
                continue
            tri = triangles[inside]
            z = a[inside]*tri[:,0,2]+b[inside]*tri[:,1,2]+c[inside]*tri[:,2,2]
            chosen = int(np.argmin(z) if up else np.argmax(z))
            heights[index] = z[chosen]
            cross = np.cross(tri[chosen,1]-tri[chosen,0],tri[chosen,2]-tri[chosen,0])
            norm = np.linalg.norm(cross)
            normals[index] = abs(cross[2])/norm if norm>TOL_ZERO else 0.
        return heights, normals


def ray_heights_indexed(mesh, xy, up=False):
    index = mesh.metadata.get('_vertical_exact_index')
    if index is None:
        index = VerticalIndex(mesh)
        mesh.metadata['_vertical_exact_index'] = index
    return index.query(xy, up)
