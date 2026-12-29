from __future__ import annotations

import numpy as np

from data_toolkit.scene_object_training_pairs.shape_latent_sidecar import dual_grid_r16_tensors
from ..ss_nearest_surface_field_v1.geometry import _transform_points, _validate_affine
from .errors import CropAugGeometryRejected


def prepare_support_runtime_for_workers():
    """Import the CPU rasterizer in the rank before DataLoader fork.

    o_voxel's package also imports flex_gemm, whose import queries CUDA's
    device name. Forked workers must inherit those loaded bindings rather
    than attempting CUDA initialization themselves. The rasterization call
    below uses only the CPU mesh_to_flexible_dual_grid backend.
    """
    from torch.utils.data import get_worker_info
    if get_worker_info() is not None:
        raise RuntimeError("prepare the voxelizer in the training rank before fork")
    import o_voxel  # noqa: F401 -- intentional rank-local initialization


def _r64_support_from_indices(indices: np.ndarray) -> np.ndarray:
    """Return occupied xyz in the lexicographic order used by np.unique."""
    xyz = np.asarray(indices, dtype=np.int32) // 16
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("production dual-grid requires xyz triples")
    if not len(xyz):
        raise CropAugGeometryRejected("GT rasterization produced empty R64 support")
    if xyz.min() < 0 or xyz.max() >= 64:
        raise ValueError("production dual-grid produced invalid R64 support")
    occupied = np.zeros((64, 64, 64), dtype=np.bool_)
    occupied[tuple(xyz.T)] = True
    return np.ascontiguousarray(np.argwhere(occupied), dtype=np.int32)


def support_from_world_mesh(vertices: np.ndarray, faces: np.ndarray,
                            local_to_world: np.ndarray) -> np.ndarray:
    matrix = _validate_affine(local_to_world, label="GT cube")
    local = _transform_points(np.asarray(vertices, dtype=np.float64), np.linalg.inv(matrix))
    if len(local) and np.isfinite(local).all() and np.abs(local.astype(np.float32)).max() > .5:
        raise CropAugGeometryRejected("selected cube cannot contain GT dual-grid vertices")
    dual = dual_grid_r16_tensors(local, faces, source_label="crop-aug GT", indices_only=True)
    return _r64_support_from_indices(dual["voxel_indices"].numpy())


def occupancy_from_coords(coords: np.ndarray) -> np.ndarray:
    value = np.asarray(coords)
    if (value.ndim != 2 or value.shape[1] != 3 or not len(value)
            or value.dtype.kind not in "iu" or np.any(value < 0) or np.any(value >= 64)):
        raise ValueError("occupancy requires nonempty integer R64 xyz coordinates")
    grid = np.zeros((1,64,64,64), dtype=np.bool_)
    grid[0,value[:,0],value[:,1],value[:,2]] = True
    return grid
