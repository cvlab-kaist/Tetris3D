"""Independent distance fallback for contradictory native CCD witnesses.

Used only to propose initial contact positions. Main physics, original-surface
validation, and the quiet-window relation tests remain authoritative.
"""
import numpy as np


class ProposalDistance:
    def __init__(self, model):
        self.model = model
        self.shapes = {}
        self.fallbacks = 0

    def _shape(self, index):
        import fcl
        import mujoco
        if index in self.shapes:
            return self.shapes[index]
        model = self.model
        kind = model.geom_type[index]
        size = model.geom_size[index]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            shape = fcl.Box(*(2 * size))
        elif kind == mujoco.mjtGeom.mjGEOM_MESH:
            # MuJoCo collides against the convex hull of the compiled vertices,
            # in geom coordinates (including compiler centering/scaling).
            import trimesh
            mesh = int(model.geom_dataid[index])
            begin = int(model.mesh_vertadr[mesh])
            vertices = np.asarray(model.mesh_vert[begin:begin+model.mesh_vertnum[mesh]], dtype=float)
            hull = trimesh.convex.convex_hull(vertices)
            faces = np.column_stack((np.full(len(hull.faces), 3), hull.faces)).reshape(-1)
            shape = fcl.Convex(hull.vertices, len(hull.faces), faces)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            shape = fcl.Sphere(size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            shape = fcl.Ellipsoid(*size)
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            shape = fcl.Capsule(size[0], 2*size[1])
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            shape = fcl.Cylinder(size[0], 2*size[1])
        else:
            raise ValueError(f'unsupported proposal-distance geom: {kind}')
        self.shapes[index] = shape
        return shape

    def distance(self, data, first, second, cutoff, segment):
        import mujoco
        value = float(mujoco.mj_geomDistance(self.model, data, first, second, cutoff, segment))
        if value != 0.0 or np.linalg.norm(segment[3:]-segment[:3]) <= max(4*self.model.opt.ccd_tolerance, 1e-7):
            return value
        # Exact zero accompanied by separated witness points is not a reliable
        # contact certificate (MuJoCo issue 3383). Query the same convex shapes,
        # not their AABBs, with the already-required independent FCL backend.
        import fcl
        objects = [fcl.CollisionObject(self._shape(i), fcl.Transform(
            data.geom_xmat[i].reshape(3, 3), data.geom_xpos[i])) for i in (first, second)]
        result = fcl.DistanceResult()
        independent = float(fcl.distance(*objects, fcl.DistanceRequest(enable_nearest_points=True), result))
        if not np.isfinite(independent):
            raise ValueError('nonfinite independent proposal distance')
        self.fallbacks += 1
        # Unsigned FCL distance returns a negative sentinel for overlap. Native
        # zero is then consistent with contact; penetration remains checked by
        # the subsequent full rollout and original-surface validation.
        return min(cutoff, max(0.0, independent))
