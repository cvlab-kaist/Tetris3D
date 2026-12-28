"""Screen compiler-rejected microscopic fragments by rotation-invariant size.

The diameter limit is the diagonal of the existing minimum-thickness cube.
Original volume, compiler-error, scale-envelope and removed-volume-fraction
gates are retained. Every retained vertex/face array is returned unchanged.
"""
from functools import lru_cache
import math

import numpy as np

from comob_v2.contracts.errors import ContractError
from . import collision_cleanup as original


POLICY = 'compiler-rejected-microscopic-fragments-diameter-v1'
DIAMETER_RELATIVE_ROUNDOFF = 1e-12


@lru_cache(maxsize=1)
def identity():
    from comob_generator.common import file_sha
    baseline = original.identity()
    return {**baseline, 'policy': POLICY, 'implementation_sha256': file_sha(__file__),
        'baseline_cleanup_implementation_sha256': baseline['implementation_sha256'],
        'size_screen': 'diameter-bounded-by-original-minimum-thickness-cube-diagonal',
        'maximum_part_diameter_canonical': math.sqrt(3) * baseline['maximum_part_extent_canonical'],
        'diameter_relative_roundoff': DIAMETER_RELATIVE_ROUNDOFF}


def diameter(vertices):
    """Exact all-pairs diameter with bounded temporary storage, without a hull."""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ContractError('invalid_microscopic_diameter_vertices')
    maximum_squared = 0.
    for first in range(0, len(vertices), 128):
        a = vertices[first:first + 128]
        for second in range(first, len(vertices), 128):
            delta = a[:, None, :] - vertices[None, second:second + 128, :]
            maximum_squared = max(maximum_squared, float(np.max(np.einsum('ijk,ijk->ij', delta, delta))))
    return math.sqrt(maximum_squared)


def clean(parts, *, source_bounds=None):
    policy = identity()
    limit = policy['maximum_part_diameter_canonical'] * (1 + DIAMETER_RELATIVE_ROUNDOFF)
    retained, removed = [], []
    scales = original.validation_scales(source_bounds)
    for index, (vertices, faces) in enumerate(parts):
        extent = float(np.ptp(vertices, axis=0).max())
        part_volume = original.volume(vertices, faces) if extent <= limit else None
        error = rejected_scale = measured_diameter = None
        if part_volume is not None and np.isfinite(part_volume) and part_volume <= original.SCREEN_VOLUME:
            measured_diameter = diameter(vertices)
            if measured_diameter <= limit:
                for scale in scales:
                    error = original.rejected_volume(vertices, faces, scale)
                    if error:
                        rejected_scale = scale
                        break
        if error:
            removed.append(dict(part_index=index, volume_canonical=part_volume,
                maximum_extent_canonical=extent, diameter_canonical=measured_diameter,
                compiler_error=error, rejected_uniform_scale_m=rejected_scale))
        else:
            retained.append((vertices, faces))
    if not retained:
        raise ContractError('numerical_cleanup_would_remove_all_collision_parts')
    fraction = 0.
    if removed:
        retained_volume = sum(original.volume(vertices, faces) for vertices, faces in retained)
        if not np.isfinite(retained_volume) or retained_volume <= 0:
            raise ContractError('numerical_cleanup_has_no_volumetric_remainder')
        fraction = sum(row['volume_canonical'] for row in removed) / retained_volume
        if fraction > original.MAX_REMOVED_VOLUME_FRACTION:
            raise ContractError(f'numerical_cleanup_volume_fraction_exceeded:{fraction}')
    return tuple(retained), dict(identity=policy, removed_parts=removed,
        validation_uniform_scales_m=list(scales), removed_volume_fraction=fraction,
        source_geometry_modified=False, retained_collider_arrays_modified=False,
        parts_before=len(parts), parts_after=len(retained))
