"""Camera-frame Stage 3 contract layered on the frozen visible-clamped V3."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping

from .adaptive_scene_conditioning_contract import AdaptiveSceneContractError
from .visible_clamped_scene_conditioning_contract import (
    STAGE_3_PLAN_R1_SHA256,
    VISIBLE_CLAMPED_CACHE_SCHEMA,
    VISIBLE_CLAMPED_RUN_CONTRACT_SCHEMA,
    VisibleClampedAdaptiveSceneRunContract,
)


CAMERA_ALIGNED_RUN_CONTRACT_SCHEMA = (
    "camera-aligned-visible-clamped-adaptive-scene-run-contract-v4"
)
CAMERA_ALIGNED_CACHE_SCHEMA = "camera-aligned-visible-clamped-scene-cache-v4"
OWNER_CAMERA_FRAME_REQUIREMENT_SHA256 = (
    "f6942c2a8efab9d9e684a5f5fa7c8f8b00346f7e7a4b175b0f499d7c016823df"
)
CAMERA_FRAME_POLICY = "selected-opengl-camera-frame-v1"
SCENE_GRID_TO_WORLD_POLICY = "exact-selected-cam2world-v1"
HIGH_RESOLUTION_RAYFILL_FRAME_POLICY = (
    "continuous-selected-camera-rayfill-field-v1"
)
R16_BASIS_POLICY = "same-selected-camera-basis-v1"


@dataclass(frozen=True)
class CameraAlignedVisibleClampedAdaptiveSceneRunContract(
    VisibleClampedAdaptiveSceneRunContract
):
    """V4 contract requiring one camera frame for high-res rayfill and R16."""

    schema_version: str = CAMERA_ALIGNED_RUN_CONTRACT_SCHEMA
    frozen_plan_sha256: str = OWNER_CAMERA_FRAME_REQUIREMENT_SHA256
    cache_schema: str = CAMERA_ALIGNED_CACHE_SCHEMA
    scene_frame_policy: str = CAMERA_FRAME_POLICY
    scene_grid_to_world_policy: str = SCENE_GRID_TO_WORLD_POLICY
    high_resolution_rayfill_frame_policy: str = (
        HIGH_RESOLUTION_RAYFILL_FRAME_POLICY
    )
    r16_basis_policy: str = R16_BASIS_POLICY

    def __post_init__(self) -> None:
        exact = {
            "schema_version": CAMERA_ALIGNED_RUN_CONTRACT_SCHEMA,
            "frozen_plan_sha256": OWNER_CAMERA_FRAME_REQUIREMENT_SHA256,
            "cache_schema": CAMERA_ALIGNED_CACHE_SCHEMA,
            "scene_frame_policy": CAMERA_FRAME_POLICY,
            "scene_grid_to_world_policy": SCENE_GRID_TO_WORLD_POLICY,
            "high_resolution_rayfill_frame_policy": (
                HIGH_RESOLUTION_RAYFILL_FRAME_POLICY
            ),
            "r16_basis_policy": R16_BASIS_POLICY,
        }
        for name, expected in exact.items():
            if getattr(self, name) != expected:
                raise AdaptiveSceneContractError(
                    f"{name}={getattr(self, name)!r} does not match {expected!r}"
                )

        visible_fields = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(
                VisibleClampedAdaptiveSceneRunContract
            )
        }
        visible_fields.update(
            {
                "schema_version": VISIBLE_CLAMPED_RUN_CONTRACT_SCHEMA,
                "frozen_plan_sha256": STAGE_3_PLAN_R1_SHA256,
                "cache_schema": VISIBLE_CLAMPED_CACHE_SCHEMA,
                "scene_frame_policy": "sealed-scene-grid-to-world-v1",
            }
        )
        VisibleClampedAdaptiveSceneRunContract(**visible_fields)

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> "CameraAlignedVisibleClampedAdaptiveSceneRunContract":
        """Decode only the exact V4 field set; V3/V4 mixtures fail closed."""
        return super().from_mapping(value)


__all__ = [
    "CAMERA_ALIGNED_CACHE_SCHEMA",
    "CAMERA_ALIGNED_RUN_CONTRACT_SCHEMA",
    "CAMERA_FRAME_POLICY",
    "HIGH_RESOLUTION_RAYFILL_FRAME_POLICY",
    "OWNER_CAMERA_FRAME_REQUIREMENT_SHA256",
    "R16_BASIS_POLICY",
    "SCENE_GRID_TO_WORLD_POLICY",
    "CameraAlignedVisibleClampedAdaptiveSceneRunContract",
]
