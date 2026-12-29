"""Coordinate bridges used when placing generated GLBs into a scene."""

from __future__ import annotations

import numpy as np


O_VOXEL_GLB_TO_MODEL_NATIVE = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
O_VOXEL_AXIS_BRIDGE_VERSION = "o-voxel-glb-to-model-native-v1"


def o_voxel_glb_to_world_matrix(local_to_world: object) -> np.ndarray:
    """Compose the GLB serialization inverse with R16-local scene placement.

    ``local_to_world`` maps model-native/OpenGL-camera-local coordinates into
    the shared scene world.  It must never be applied directly to vertices
    returned by ``to_glb`` because those vertices have already undergone the
    fixed Y/Z conversion documented above.
    """

    matrix = np.asarray(local_to_world, dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(
            matrix[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-12
        )
    ):
        raise ValueError("local_to_world must be a finite affine [4,4] matrix")
    if float(np.linalg.det(matrix[:3, :3])) <= 0.0:
        raise ValueError("local_to_world must preserve right-handed winding")
    bridge = np.asarray(O_VOXEL_GLB_TO_MODEL_NATIVE, dtype=np.float64)
    composed = np.ascontiguousarray(matrix @ bridge)
    if float(np.linalg.det(composed[:3, :3])) <= 0.0:
        raise RuntimeError("o_voxel axis bridge changed scene handedness")
    return composed


__all__ = [
    "O_VOXEL_AXIS_BRIDGE_VERSION",
    "O_VOXEL_GLB_TO_MODEL_NATIVE",
    "o_voxel_glb_to_world_matrix",
]
