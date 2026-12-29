from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from ..utils.adaptive_scene_conditioning_contract import (
    ADAPTIVE_SCENE_REQUEST_SCHEMA,
    AdaptiveSceneRunContract,
)
from ..utils.adaptive_scene_preprocessing import (
    AdaptiveSceneSource,
    PreparedAdaptiveSceneConditioning,
    prepare_adaptive_scene_conditioning,
)


@dataclass(frozen=True)
class AdaptiveSceneConditioningRequest:

    source: AdaptiveSceneSource
    run_contract: AdaptiveSceneRunContract
    schema_version: str = ADAPTIVE_SCENE_REQUEST_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != ADAPTIVE_SCENE_REQUEST_SCHEMA:
            raise ValueError("adaptive request schema mismatch")
        if not isinstance(self.source, AdaptiveSceneSource):
            raise TypeError("request.source must be AdaptiveSceneSource")
        if not isinstance(self.run_contract, AdaptiveSceneRunContract):
            raise TypeError("request.run_contract must be AdaptiveSceneRunContract")


def prepare_adaptive_scene_conditioning_request(
    request: AdaptiveSceneConditioningRequest,
) -> PreparedAdaptiveSceneConditioning:
    """Run the exact pure helper used by packer and dataset CPU audit."""
    if not isinstance(request, AdaptiveSceneConditioningRequest):
        raise TypeError("request must be AdaptiveSceneConditioningRequest")
    return prepare_adaptive_scene_conditioning(request.source, request.run_contract)


def adaptive_scene_model_tensors(
    prepared: PreparedAdaptiveSceneConditioning,
    *,
    x_0: Optional[np.ndarray | torch.Tensor] = None,
) -> dict[str, Any]:
    """Convert one prepared sample into the dataset/trainer tensor schema."""
    if not isinstance(prepared, PreparedAdaptiveSceneConditioning):
        raise TypeError("prepared must be PreparedAdaptiveSceneConditioning")
    geometry = prepared.geometry
    projection = geometry.projection
    result: dict[str, Any] = {
        "cond": torch.from_numpy(prepared.crop_rgb8).permute(2, 0, 1).float().div_(255.0),
        "scene_cond": torch.from_numpy(prepared.scene_rgb8).permute(2, 0, 1).float().div_(255.0),
        "depth": torch.from_numpy(
            prepared.conditioning_depth_planar_world[None]
        ),
        "scene_feature_queries_ndc": projection.feature_queries_ndc[0].clone(),
        "scene_depth_queries_ndc": projection.depth_queries_ndc[0].clone(),
        "scene_grid_camera_depth": projection.grid_depth[0].clone(),
        "scene_grid_ray_forward_cosine": (
            projection.ray_forward_cosine[0].clone()
        ),
        "scene_in_camera_mask": projection.in_camera[0].clone(),
        "scene_cell_size_camera_metric": projection.cell_size[0].clone(),
        "scene_target_support_mask": torch.from_numpy(
            prepared.target_support_mask
        ),
        "scene_depth_estimator_valid_mask": torch.from_numpy(
            prepared.target_visible_support
        ),
        "scene_roi_center": geometry.roi_center_scene.clone(),
        "scene_roi_side": geometry.roi_side_scene.reshape(1).clone(),
        "scene_z_start_camera": geometry.z_start_camera.reshape(1).clone(),
        "scene_local_to_world": geometry.local_to_world.clone(),
        "scene_crop_box": torch.from_numpy(prepared.crop_box_full.copy()),
        "scene_a_crop": torch.from_numpy(
            prepared.a_crop_full_to_output.copy()
        ),
        "scene_k_crop_audit": torch.from_numpy(prepared.k_crop_audit.copy()),
        "scene_roi_support_category_counts": (
            geometry.support_category_counts.clone()
        ),
        "scene_geometry_algorithm": geometry.roi_algorithm,
        "logical_key": prepared.logical_key,
        "run_contract_sha256": prepared.run_contract_sha256,
        "_dataset_name": "adaptive-scene-conditioning",
        "_sha256": prepared.logical_key,
    }
    if x_0 is not None:
        tensor = x_0 if isinstance(x_0, torch.Tensor) else torch.from_numpy(np.asarray(x_0))
        if tuple(tensor.shape) != (8, 16, 16, 16) or not torch.is_floating_point(tensor):
            raise ValueError("x_0 must be floating point [8,16,16,16]")
        result["x_0"] = tensor.float().clone()
    return result


__all__ = [
    "AdaptiveSceneConditioningRequest",
    "adaptive_scene_model_tensors",
    "prepare_adaptive_scene_conditioning_request",
]
