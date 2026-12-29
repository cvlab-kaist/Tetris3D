"""Explicit provider boundaries; Stage 2 never fabricates DINO or SS outputs."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from .contracts import (
    ObjectLevelPreprocessError,
    ProductionCapabilityUnavailable,
    canonical_metadata_identity,
)


@runtime_checkable
class SceneDinoProvider(Protocol):

    @property
    def identity(self) -> Mapping[str, Any]: ...

    def encode_scene(self, scene_rgb8: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class TargetSSProducer(Protocol):
    """Future interface for decoded mesh -> R64 -> deterministic x0."""

    @property
    def identity(self) -> Mapping[str, Any]: ...

    def encode_target(
        self,
        vertices_local: np.ndarray,
        faces: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class UnavailableSceneDinoProvider:
    """Fail-closed placeholder used until exact DINO identity is selected."""

    @property
    def identity(self) -> Mapping[str, Any]:
        raise ProductionCapabilityUnavailable(
            "scene DINO provider identity has not been approved"
        )

    def encode_scene(self, scene_rgb8: np.ndarray) -> np.ndarray:
        del scene_rgb8
        raise ProductionCapabilityUnavailable(
            "scene DINO execution is unavailable in Stage 2"
        )


class UnavailableTargetSSProducer:
    """Fail-closed placeholder used until genuine R64/x0 encoding is sealed."""

    @property
    def identity(self) -> Mapping[str, Any]:
        raise ProductionCapabilityUnavailable(
            "target SS producer identity has not been approved"
        )

    def encode_target(
        self,
        vertices_local: np.ndarray,
        faces: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        del vertices_local, faces
        raise ProductionCapabilityUnavailable(
            "target mesh-to-R64-to-x0 execution is unavailable in Stage 2"
        )


def validate_provider_identity(
    identity: Mapping[str, Any],
    *,
    expected_kind: str,
) -> dict[str, Any]:
    """Validate the minimum provenance fields of a future genuine provider."""
    if not isinstance(identity, Mapping):
        raise ObjectLevelPreprocessError("provider identity must be a mapping")
    value = dict(identity)
    required = {
        "provider_kind",
        "provider_id",
        "implementation_sha256",
        "weights_sha256",
        "runtime_identity",
        "publication_tier",
    }
    if set(value) != required:
        raise ObjectLevelPreprocessError(
            "provider identity schema mismatch; "
            f"missing={sorted(required - set(value))}, "
            f"unknown={sorted(set(value) - required)}"
        )
    if value["provider_kind"] != expected_kind:
        raise ObjectLevelPreprocessError("provider kind mismatch")
    if value["publication_tier"] != "production-approved-v1":
        raise ProductionCapabilityUnavailable(
            "development/test provider cannot publish production artifacts"
        )
    canonical_metadata_identity(value)
    return value


def require_genuine_providers(
    *,
    scene_dino_provider: SceneDinoProvider | None,
    target_ss_producer: TargetSSProducer | None,
) -> None:
    """Fail before any write when either required provider is absent/unsealed."""
    if scene_dino_provider is None:
        raise ProductionCapabilityUnavailable("scene DINO provider is required")
    if target_ss_producer is None:
        raise ProductionCapabilityUnavailable("target SS producer is required")
    if not isinstance(scene_dino_provider, SceneDinoProvider):
        raise ObjectLevelPreprocessError("scene_dino_provider violates its Protocol")
    if not isinstance(target_ss_producer, TargetSSProducer):
        raise ObjectLevelPreprocessError("target_ss_producer violates its Protocol")
    validate_provider_identity(
        scene_dino_provider.identity,
        expected_kind="scene-dino-v1",
    )
    validate_provider_identity(
        target_ss_producer.identity,
        expected_kind="target-ss-v1",
    )
    raise ProductionCapabilityUnavailable(
        "Stage 2 cannot authorize production providers or publish a final dataset"
    )
