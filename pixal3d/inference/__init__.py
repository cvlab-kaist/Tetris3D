"""Reusable live scene spatial-control inference APIs.

Only the NumPy-based request contracts are imported eagerly.  In particular,
``from pixal3d.inference.checkpoint import ...`` must remain a stdlib/NumPy
preflight boundary and may not pull Torch in through this package initializer.
Preparation symbols are exposed lazily for backwards-compatible imports.
"""

from .contracts import (
    CanonicalArrayIdentity,
    DepthCameraSemantics,
    ProducerIdentity,
    SceneSpatialControlRequest,
    SpatialInferenceSpec,
    canonical_array_sha256,
    create_content_bound_request,
)
from .fixed_grid_complete_partial import (
    CompletePartialInferenceRouteError,
    PreparedCompletePartialInferenceRoute,
    amodal_alpha_from_rgba,
    validate_complete_partial_inference_route,
)


def __getattr__(name: str):
    """Lazily expose Torch-backed preparation without eager model imports."""
    if name in {
        "PreparedSceneSpatialControl",
        "prepare_scene_spatial_control_geometry",
    }:
        from .preprocessing import (
            PreparedSceneSpatialControl,
            prepare_scene_spatial_control_geometry,
        )

        return {
            "PreparedSceneSpatialControl": PreparedSceneSpatialControl,
            "prepare_scene_spatial_control_geometry": (
                prepare_scene_spatial_control_geometry
            ),
        }[name]
    if name in {
        "LiveOccludedAmodalMesh",
        "OccludedAmodalLiveRequest",
        "PreparedOccludedAmodalCondition",
        "PreparedOccludedAmodalSpatialControl",
        "build_occluded_amodal_spatial_condition",
        "create_occluded_amodal_live_request",
        "prepare_occluded_amodal_spatial_control",
        "validate_occluded_amodal_model_compatibility",
    }:
        from .occluded_amodal import (
            LiveOccludedAmodalMesh,
            OccludedAmodalLiveRequest,
            PreparedOccludedAmodalCondition,
            PreparedOccludedAmodalSpatialControl,
            build_occluded_amodal_spatial_condition,
            create_occluded_amodal_live_request,
            prepare_occluded_amodal_spatial_control,
            validate_occluded_amodal_model_compatibility,
        )

        return {
            "LiveOccludedAmodalMesh": LiveOccludedAmodalMesh,
            "OccludedAmodalLiveRequest": OccludedAmodalLiveRequest,
            "PreparedOccludedAmodalCondition": (
                PreparedOccludedAmodalCondition
            ),
            "PreparedOccludedAmodalSpatialControl": (
                PreparedOccludedAmodalSpatialControl
            ),
            "build_occluded_amodal_spatial_condition": (
                build_occluded_amodal_spatial_condition
            ),
            "create_occluded_amodal_live_request": (
                create_occluded_amodal_live_request
            ),
            "prepare_occluded_amodal_spatial_control": (
                prepare_occluded_amodal_spatial_control
            ),
            "validate_occluded_amodal_model_compatibility": (
                validate_occluded_amodal_model_compatibility
            ),
        }[name]
    raise AttributeError(name)

__all__ = [
    "CanonicalArrayIdentity",
    "CompletePartialInferenceRouteError",
    "DepthCameraSemantics",
    "LiveOccludedAmodalMesh",
    "OccludedAmodalLiveRequest",
    "PreparedCompletePartialInferenceRoute",
    "PreparedSceneSpatialControl",
    "PreparedOccludedAmodalCondition",
    "PreparedOccludedAmodalSpatialControl",
    "ProducerIdentity",
    "SceneSpatialControlRequest",
    "SpatialInferenceSpec",
    "canonical_array_sha256",
    "amodal_alpha_from_rgba",
    "build_occluded_amodal_spatial_condition",
    "create_occluded_amodal_live_request",
    "create_content_bound_request",
    "prepare_occluded_amodal_spatial_control",
    "prepare_scene_spatial_control_geometry",
    "validate_occluded_amodal_model_compatibility",
    "validate_complete_partial_inference_route",
]
