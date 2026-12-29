from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping

from ..modules.spatial_control.visible_clamped_scene_cube import (
    VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION,
    VISIBLE_CLAMPED_SUPPORT_SET_IDENTITY,
)
from .adaptive_scene_conditioning_contract import (
    ADAPTIVE_SCENE_CACHE_SCHEMA,
    ADAPTIVE_SCENE_RUN_CONTRACT_SCHEMA,
    FROZEN_PLAN_SHA256,
    AdaptiveSceneContractError,
    AdaptiveSceneRunContract,
)


VISIBLE_CLAMPED_RUN_CONTRACT_SCHEMA = (
    "visible-clamped-adaptive-scene-run-contract-v3"
)
VISIBLE_CLAMPED_CACHE_SCHEMA = "visible-clamped-adaptive-scene-cache-v3"
STAGE_3_PLAN_R1_SHA256 = (
    "1144d4f210433dd0048b6ab6f1b120e92ae29dca9b107bd04eee4a2a7263f578"
)
STAGE_3_PLAN_R2_SHA256 = (
    "0ddbd9295b99f8443f3818591e8d0f57ea54e2f8b8d8946e22cb4fa214288b53"
)


@dataclass(frozen=True)
class VisibleClampedAdaptiveSceneRunContract(AdaptiveSceneRunContract):

    schema_version: str = VISIBLE_CLAMPED_RUN_CONTRACT_SCHEMA
    frozen_plan_sha256: str = STAGE_3_PLAN_R1_SHA256
    roi_algorithm: str = VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION
    cache_schema: str = VISIBLE_CLAMPED_CACHE_SCHEMA
    outlier_filter_mode: str = "none-v1"
    stage3_depth_plan_sha256: str = STAGE_3_PLAN_R2_SHA256
    hard_geometry_support_identity: str = VISIBLE_CLAMPED_SUPPORT_SET_IDENTITY
    center_policy: str = "desired-center-componentwise-visible-interval-clamp-v1"
    front_policy: str = "nearest-cube-no-later-than-z-start-with-slack-v1"
    visible_support_padding_cells: float = 1.0
    side_tolerance_world: float = 1e-9
    front_tolerance_world: float = 1e-5

    def __post_init__(self) -> None:
        exact = {
            "schema_version": VISIBLE_CLAMPED_RUN_CONTRACT_SCHEMA,
            "frozen_plan_sha256": STAGE_3_PLAN_R1_SHA256,
            "stage3_depth_plan_sha256": STAGE_3_PLAN_R2_SHA256,
            "roi_algorithm": VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION,
            "cache_schema": VISIBLE_CLAMPED_CACHE_SCHEMA,
            "outlier_filter_mode": "none-v1",
            "hard_geometry_support_identity": (
                VISIBLE_CLAMPED_SUPPORT_SET_IDENTITY
            ),
            "center_policy": (
                "desired-center-componentwise-visible-interval-clamp-v1"
            ),
            "front_policy": (
                "nearest-cube-no-later-than-z-start-with-slack-v1"
            ),
            "visible_support_padding_cells": 1.0,
        }
        for name, expected in exact.items():
            if getattr(self, name) != expected:
                raise AdaptiveSceneContractError(
                    f"{name}={getattr(self, name)!r} does not match {expected!r}"
                )

        base_fields = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(AdaptiveSceneRunContract)
        }
        base_fields.update(
            {
                "schema_version": ADAPTIVE_SCENE_RUN_CONTRACT_SCHEMA,
                "frozen_plan_sha256": FROZEN_PLAN_SHA256,
                "roi_algorithm": (
                    "crop-frustum-front-anchored-r16-v2"
                ),
                "cache_schema": ADAPTIVE_SCENE_CACHE_SCHEMA,
            }
        )
        AdaptiveSceneRunContract(**base_fields)

        for name in ("side_tolerance_world", "front_tolerance_world"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise AdaptiveSceneContractError(
                    f"{name} must be finite and non-negative"
                )
        if self.front_tolerance_world <= 0.0:
            raise AdaptiveSceneContractError(
                "front_tolerance_world must be strictly positive"
            )

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
    ) -> "VisibleClampedAdaptiveSceneRunContract":
        """Decode only the exact v3 field set; unknown v2/v3 mixing fails."""
        return super().from_mapping(value)


__all__ = [
    "STAGE_3_PLAN_R1_SHA256",
    "STAGE_3_PLAN_R2_SHA256",
    "VISIBLE_CLAMPED_CACHE_SCHEMA",
    "VISIBLE_CLAMPED_RUN_CONTRACT_SCHEMA",
    "VisibleClampedAdaptiveSceneRunContract",
]
