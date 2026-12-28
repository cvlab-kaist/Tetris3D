"""Remove only microscopic fragments rejected by the original mesh compiler.

The rendered source and every retained collider vertex/face remain unchanged.
The extent cap equals the existing canonical minimum axis thickness. A native
fragment is removed only after MuJoCo reports its mesh volume is too small,
and only if the total removed volume is negligible beside retained material.
"""
from functools import lru_cache
import inspect
import numpy as np
from comob_v2.contracts.errors import ContractError

POLICY = 'compiler-rejected-microscopic-fragments-v2'
VALIDATION_SCALE = .4
TARGET_EXTENT_RANGE = (.36, .44)
SCREEN_VOLUME = 1e-12
MAX_REMOVED_VOLUME_FRACTION = 1e-8


@lru_cache(maxsize=1)
def identity():
    import mujoco
    from comob_generator.common import file_sha, digest
    from .composition import _add_collision_part
    from .collision_bounds import MIN_AXIS_THICKNESS
    return {'policy':POLICY,'implementation_sha256':file_sha(__file__),
            'collider_implementation_sha256':digest(inspect.getsource(_add_collision_part)),
            'mujoco_version':mujoco.__version__,'validation_scale_m':VALIDATION_SCALE,
            'target_longest_extent_range_m':list(TARGET_EXTENT_RANGE),
            'scale_bounds_policy':'rotated_source_aabb_bounded_by_source_diagonal_and_longest_axis',
            'maximum_part_extent_canonical':MIN_AXIS_THICKNESS,
            'screen_volume_canonical':SCREEN_VOLUME,
            'maximum_removed_volume_fraction':MAX_REMOVED_VOLUME_FRACTION}


def volume(vertices, faces):
    vertices = np.asarray(vertices, dtype=float)
    centered = vertices - vertices.mean(0)
    total = 0.
    for first in range(0, len(faces), 4096):
        triangles = centered[faces[first:first+4096]]
        total += float(np.einsum('ij,ij->i',triangles[:,0],
                       np.cross(triangles[:,1],triangles[:,2])).sum())
    return abs(total)/6


def validation_scales(source_bounds=None):
    # For every rotation, its longest AABB axis is at most the source
    # diagonal and at least its original longest axis / sqrt(3). This covers
    # the full .36-.44 m target extent range, including pose normalization.
    bounds = np.asarray(source_bounds if source_bounds is not None else
                        [[-.5,-.5,-.5],[.5,.5,.5]], dtype=float)
    if bounds.shape != (2,3) or not np.all(np.isfinite(bounds)):
        raise ContractError('invalid_compile_scale_source_bounds')
    extent = bounds[1]-bounds[0]
    if np.any(extent < 0) or extent.max() <= 0:
        raise ContractError('invalid_compile_scale_source_bounds')
    lower = TARGET_EXTENT_RANGE[0]/float(np.linalg.norm(extent))
    upper = TARGET_EXTENT_RANGE[1]*np.sqrt(3)/float(extent.max())
    return tuple(sorted({float(lower), VALIDATION_SCALE, float(upper)}))


def rejected_volume(vertices, faces, scale=VALIDATION_SCALE):
    import mujoco
    from .composition import _add_collision_part
    spec = mujoco.MjSpec(); spec.compiler.usethread = False
    body = spec.worldbody.add_body()
    _add_collision_part(spec,body,'fragment',vertices,faces,scale,[1,1,1,1])
    try:
        spec.compile()
    except ValueError as exc:
        if 'mesh volume is too small' in str(exc):
            return str(exc)
        raise
    return None


def clean(parts, *, source_bounds=None):
    from .collision_bounds import MIN_AXIS_THICKNESS
    retained = []; removed = []; scales = validation_scales(source_bounds)
    for index, (vertices, faces) in enumerate(parts):
        extent = float(np.ptp(vertices,axis=0).max())
        part_volume = volume(vertices,faces) if extent <= MIN_AXIS_THICKNESS else None
        error = None; rejected_scale = None
        if part_volume is not None and np.isfinite(part_volume) and part_volume <= SCREEN_VOLUME:
            for scale in scales:
                error = rejected_volume(vertices,faces,scale)
                if error:
                    rejected_scale = scale
                    break
        if error:
            removed.append({'part_index':index,'volume_canonical':part_volume,
                            'maximum_extent_canonical':extent,'compiler_error':error,
                            'rejected_uniform_scale_m':rejected_scale})
        else:
            retained.append((vertices,faces))
    if not retained:
        raise ContractError('numerical_cleanup_would_remove_all_collision_parts')
    fraction = 0.
    if removed:
        retained_volume = sum(volume(v,f) for v,f in retained)
        removed_volume = sum(row['volume_canonical'] for row in removed)
        if not np.isfinite(retained_volume) or retained_volume <= 0:
            raise ContractError('numerical_cleanup_has_no_volumetric_remainder')
        fraction = removed_volume/retained_volume
        if fraction > MAX_REMOVED_VOLUME_FRACTION:
            raise ContractError(f'numerical_cleanup_volume_fraction_exceeded:{fraction}')
    return tuple(retained), {'identity':identity(),'removed_parts':removed,
        'validation_uniform_scales_m':list(scales),
        'removed_volume_fraction':fraction,'source_geometry_modified':False,
        'retained_collider_arrays_modified':False,'parts_before':len(parts),'parts_after':len(retained)}
