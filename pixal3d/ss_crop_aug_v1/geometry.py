"""Scale-only cube policy with the existing camera projection convention."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import numpy as np

from ..modules.spatial_control.adaptive_scene_geometry import _project_camera_points
from ..ss_nearest_surface_field_v1.geometry import _transform_points, _validate_affine
from .errors import CropAugGeometryRejected


CORNERS = np.array(list(product((-.5, .5), repeat=3)), dtype=np.float64)


@dataclass(frozen=True)
class CropGeometry:
    local_to_world: np.ndarray
    full_to_crop: np.ndarray
    crop_box: np.ndarray
    cube_pixels: np.ndarray
    scale: float


def square_box_affine(pixels: np.ndarray, padding: float, output_size: int = 512):
    """Fit projected continuous points, retaining unclamped pixel coordinates."""
    points = np.asarray(pixels, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("crop requires finite projected points [N,2]")
    if not np.isfinite(padding) or padding < 1 or output_size <= 0:
        raise ValueError("invalid image padding/output size")
    low, high = points.min(0), points.max(0)
    side = float((high-low).max()) * padding
    if side <= 0:
        raise ValueError("degenerate projected crop")
    center = (low+high)/2
    box = np.r_[center-side/2, center+side/2]
    factor = output_size/side
    affine = np.array([[factor, 0, -factor*box[0]], [0, factor, -factor*box[1]], [0, 0, 1]], dtype=np.float64)
    return box, affine


def scale_cube_v1(base: np.ndarray, *, scale: float, image_padding: float,
                  intrinsics: np.ndarray, cam2world: np.ndarray) -> CropGeometry:
    matrix = _validate_affine(base, label="base cube").copy()
    linear = matrix[:3, :3]
    sides = np.linalg.norm(linear, axis=0)
    if (not np.allclose(sides, sides[0], atol=1e-10, rtol=1e-8)
            or not np.allclose(linear.T @ linear, np.eye(3)*sides[0]**2, atol=1e-10, rtol=1e-8)):
        raise ValueError("cube must have an orthogonal isotropic frame")
    if isinstance(scale, bool) or not np.isfinite(scale) or scale < 1:
        raise ValueError("scale-only policy requires a >= 1")
    camera = _validate_affine(cam2world, label="cam2world")
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0:
        raise ValueError("invalid original intrinsics")
    matrix[:3, :3] *= float(scale)
    points = _transform_points(CORNERS, np.linalg.inv(camera) @ matrix)
    pixels, depth = _project_camera_points(points, k)
    if not np.isfinite(depth).all() or np.any(depth <= 1e-8):
        raise CropAugGeometryRejected("augmented cube crosses the camera near plane")
    box, affine = square_box_affine(pixels, image_padding)
    return CropGeometry(matrix, affine, box, pixels, float(scale))


POLICIES = {"scale_cube_v1": scale_cube_v1}


def depth_projection_for_cube(matrix, intrinsics, cam2world, image_shape):
    """Assemble the existing depth-field ABI from its exact R16 projection."""
    import torch
    from ..utils.fixed_grid_occluded_amodal import reconstruct_r16_projection
    from ..modules.spatial_control.projection_geometry import ProjectionGeometry
    from ..ss_nearest_surface_field_v1.geometry import r16_nodes_local

    height, width = image_shape
    projection = reconstruct_r16_projection(matrix, intrinsics, cam2world,
                                             image_height=height, image_width=width)
    points = _transform_points(r16_nodes_local(), np.linalg.inv(cam2world) @ matrix)
    norms = np.linalg.norm(points, axis=1)
    cosine = np.divide(projection.node_camera_depth, norms, out=np.zeros_like(norms), where=norms>0)
    def batched(array):
        return torch.from_numpy(np.ascontiguousarray(array))[None]
    geometry = ProjectionGeometry(
        feature_queries_ndc=batched(projection.feature_queries_ndc),
        depth_queries_ndc=batched(projection.depth_queries_ndc),
        grid_depth=batched(projection.node_camera_depth.astype(np.float32)),
        in_camera=batched(projection.in_camera_mask),
        cell_size=torch.tensor([[np.linalg.norm(matrix[:3,0])/15]], dtype=torch.float32),
        grid_resolution=16, depth_distance_mode="signed_camera_ray_v1",
        ray_forward_cosine=batched(cosine.astype(np.float32)))
    return projection, geometry
