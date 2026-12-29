"""R16 nearest-context-surface conditioning for sparse-structure training."""

from .config import SSNearestSurfaceFieldSpec
from .geometry import (
    NearestSurfaceField,
    NearestSurfaceFieldBuilder,
    build_nearest_surface_field,
)
from .relation import (
    NearestSurfaceRelationField,
    build_nearest_surface_relation_field,
)

__all__ = [
    "NearestSurfaceField",
    "NearestSurfaceFieldBuilder",
    "NearestSurfaceRelationField",
    "SSNearestSurfaceFieldSpec",
    "build_nearest_surface_field",
    "build_nearest_surface_relation_field",
]
