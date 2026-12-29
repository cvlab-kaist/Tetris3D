"""Shape-SLat nearest-surface control contracts.

Geometry querying intentionally lives outside this model-facing package.  Model,
attention, trainer, and sampler code may import this package without gaining an
accidental path to recompute a surface query inside the denoising loop.
"""

from .condition import (
    SLatSurfaceFieldConditionError,
    validate_surface_field_condition,
)
from .runtime_identity import (
    QUERY_RUNTIME_IDENTITY_SCHEMA,
    QueryRuntimeIdentityError,
    build_current_query_runtime_identity,
    build_query_runtime_identity,
    current_query_runtime_identity_digest,
    current_query_source_path,
    current_query_source_sha256,
    query_runtime_identity_digest,
    validate_query_runtime_identity,
)
from .contract import (
    DEFAULT_SURFACE_FIELD_SPEC,
    DISTANCE_WEIGHTING_NORMALIZED_TUDF,
    DISTANCE_WEIGHTING_SURFACE_PROXIMITY,
    DROPPED_FACE_REASON_CODES,
    INACTIVE_SURFACE_ROW_EXACT_ZERO,
    INACTIVE_SURFACE_ROW_LEARNABLE_NULL,
    SURFACE_FIELD_AUDIT_SCHEMA,
    SURFACE_FIELD_MODE,
    SURFACE_FIELD_WIDTH,
    SURFACE_NORMAL_ORIENTATIONS,
    SurfaceFieldContractError,
    SurfaceFieldSpec,
    SurfaceInteractionSpec,
    ValidatedSurfaceFieldAudit,
    canonical_dropped_face_payload,
    canonical_unoriented_normal,
    coords_to_cell_centers,
    validate_surface_field_audit,
    validate_surface_field_descriptor,
)

__all__ = [
    "DEFAULT_SURFACE_FIELD_SPEC",
    "DISTANCE_WEIGHTING_NORMALIZED_TUDF",
    "DISTANCE_WEIGHTING_SURFACE_PROXIMITY",
    "DROPPED_FACE_REASON_CODES",
    "INACTIVE_SURFACE_ROW_EXACT_ZERO",
    "INACTIVE_SURFACE_ROW_LEARNABLE_NULL",
    "SURFACE_FIELD_AUDIT_SCHEMA",
    "SURFACE_FIELD_MODE",
    "SURFACE_FIELD_WIDTH",
    "SURFACE_NORMAL_ORIENTATIONS",
    "SLatSurfaceFieldConditionError",
    "SurfaceFieldContractError",
    "SurfaceFieldSpec",
    "SurfaceInteractionSpec",
    "ValidatedSurfaceFieldAudit",
    "canonical_dropped_face_payload",
    "canonical_unoriented_normal",
    "coords_to_cell_centers",
    "validate_surface_field_audit",
    "validate_surface_field_descriptor",
    "validate_surface_field_condition",
    "QUERY_RUNTIME_IDENTITY_SCHEMA",
    "QueryRuntimeIdentityError",
    "build_current_query_runtime_identity",
    "build_query_runtime_identity",
    "current_query_runtime_identity_digest",
    "current_query_source_path",
    "current_query_source_sha256",
    "query_runtime_identity_digest",
    "validate_query_runtime_identity",
]
