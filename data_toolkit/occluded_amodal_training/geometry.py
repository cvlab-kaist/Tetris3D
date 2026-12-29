"""Compatibility re-export for shared occluded-amodal R16 geometry.

The implementation lives under :mod:`pixal3d.utils` so public inference never
depends on the offline data toolkit. Existing preprocessing imports remain
stable through this narrow module.
"""

from pixal3d.utils.occluded_amodal_geometry import (
    ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES,
    OccludedAmodalPairGeometry,
    OccludedAmodalPairGeometryError,
    build_visible_derived_pair_geometry,
)


__all__ = [
    "ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES",
    "OccludedAmodalPairGeometry",
    "OccludedAmodalPairGeometryError",
    "build_visible_derived_pair_geometry",
]
