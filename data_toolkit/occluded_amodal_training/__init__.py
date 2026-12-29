"""Visible-derived preprocessing for occluded-image amodal SS training."""

from .geometry import (
    OccludedAmodalPairGeometry,
    OccludedAmodalPairGeometryError,
    build_visible_derived_pair_geometry,
)
from .index import seal_occluded_amodal_training_index
from .materialize import (
    load_primary_3dfront_pair,
    materialize_primary_pair,
    voxelize_target_surface_r64,
)
from .preflight import (
    OccludedAmodalPreflightError,
    PreflightEvaluation,
    run_deterministic_primary_preflight,
)
from .publication import (
    commit_primary_stage,
    validate_primary_root,
    write_primary_completion_manifest,
)

__all__ = [
    "OccludedAmodalPairGeometry",
    "OccludedAmodalPairGeometryError",
    "OccludedAmodalPreflightError",
    "PreflightEvaluation",
    "build_visible_derived_pair_geometry",
    "commit_primary_stage",
    "load_primary_3dfront_pair",
    "materialize_primary_pair",
    "run_deterministic_primary_preflight",
    "seal_occluded_amodal_training_index",
    "voxelize_target_surface_r64",
    "validate_primary_root",
    "write_primary_completion_manifest",
]
