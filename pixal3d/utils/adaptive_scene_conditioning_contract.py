"""Sealed contracts for adaptive scene rayfill/depth conditioning."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..modules.spatial_control.adaptive_scene_geometry import (
    ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION,
    FRUSTUM_OVERLAP_AUDIT_VERSION,
    LOCAL_GRID_RESOLUTION,
    ROI_SUPPORT_CATEGORY_COUNTS_SCHEMA,
    ROI_SUPPORT_SET_PIPELINE_VERSION,
)


ADAPTIVE_SCENE_RUN_CONTRACT_SCHEMA = "adaptive-scene-run-contract-v2"
ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA = "adaptive-scene-source-bundle-v3"
ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA = (
    "adaptive-scene-source-provenance-v2"
)
ADAPTIVE_SCENE_CACHE_SCHEMA = "adaptive-scene-conditioning-cache-v2"
ADAPTIVE_SCENE_MANIFEST_SCHEMA = "adaptive-scene-conditioning-manifest-v2"
ADAPTIVE_SCENE_REQUEST_SCHEMA = "adaptive-scene-conditioning-request-v2"
ADAPTIVE_SCENE_X0_PRODUCTION_RECEIPT_SCHEMA = (
    "adaptive-scene-x0-production-receipt-v1"
)
ADAPTIVE_SCENE_X0_DEVELOPMENT_RECEIPT_SCHEMA = (
    "adaptive-scene-x0-development-receipt-v1"
)

DEVELOPMENT_SOURCE_ARTIFACT_PROFILE = "synthetic-development-artifacts-v1"
PRODUCTION_SOURCE_ARTIFACT_PROFILE = "production-root-confined-artifacts-v1"
DEVELOPMENT_MANIFEST_PUBLICATION_TIER = "development-only-v1"
PRODUCTION_MANIFEST_PUBLICATION_TIER = "production-runnable-v1"

APPROVED_BASE_CHECKPOINT_SHA256 = (
    "6d0147bb347eb61fa81c304cc68c7fd69d447e91870357a549b47e1d0fd77242"
)
APPROVED_BASE_CHECKPOINT_CONFIG_SHA256 = (
    "2b3ef4c63b72a3de8adf745bd9d9d36b7960bdd7ba3740a6fa4d18fea6c475dd"
)
APPROVED_PIPELINE_JSON_SHA256 = (
    "1647217de06e32477702d14895e826fea73497d94537b809a53637f13482a237"
)

APPROVED_LATENT_ENCODER_IDENTITY_SHA256: str | None = None
PRODUCTION_LATENT_RELEASE_GATE = "closed-awaiting-genuine-r64-x0-producer-v1"

FROZEN_PLAN_SHA256 = (
    "eaf14f5f14ec77a50261adb8958dc962b8f4f3c774eb39f27166263b83817ec7"
)
PARENT_CONTRACT_SHA256 = (
    "168868bf87d3415df0480c38cacd0cd1b0f3e5c86c22b1026b31d8a5297e78f6"
)
CONTRACT_PRECEDENCE_IDENTITY = "adaptive-scene-visible-points-override-v1"
INPUT_PROFILE = "amodal-scene-visible-points-v1"
TARGET_MESH_AUDIT_ONLY_POLICY = "target-full-mesh-audit-only-v1"
TARGET_MESH_HARD_REJECT_POLICY = "target-full-mesh-hard-reject-v1"


class AdaptiveSceneContractError(ValueError):
    """Raised before mixed/unsealed adaptive artifacts reach the model."""


def _sha256_text(value: str, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise AdaptiveSceneContractError(f"{label} must be lowercase SHA-256")
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize built-ins with one deterministic UTF-8 JSON representation."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_logical_key_sha256(keys: list[str] | tuple[str, ...]) -> str:
    if any(not isinstance(key, str) or not key for key in keys):
        raise AdaptiveSceneContractError("logical keys must be non-empty strings")
    return canonical_json_sha256(list(keys))


def require_approved_latent_encoder_identity(identity_sha256: str) -> None:
    """Fail closed until a genuine latent producer identity is released."""
    _sha256_text(identity_sha256, label="latent encoder identity")
    approved = APPROVED_LATENT_ENCODER_IDENTITY_SHA256
    if approved is None:
        raise AdaptiveSceneContractError(
            "production latent release gate is closed; a genuine mesh->R64->x0 "
            "producer identity has not been approved"
        )
    _sha256_text(approved, label="approved latent encoder identity")
    if identity_sha256 != approved:
        raise AdaptiveSceneContractError(
            "latent encoder identity is not the approved production release"
        )


@dataclass(frozen=True)
class AdaptiveSceneRunContract:
    """Complete run-level identity for crop/frustum/R16 preprocessing."""

    schema_version: str = ADAPTIVE_SCENE_RUN_CONTRACT_SCHEMA
    frozen_plan_sha256: str = FROZEN_PLAN_SHA256
    parent_contract_sha256: str = PARENT_CONTRACT_SHA256
    contract_precedence_identity: str = CONTRACT_PRECEDENCE_IDENTITY
    input_profile: str = INPUT_PROFILE
    roi_algorithm: str = ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION
    target_mesh_containment_policy: str = TARGET_MESH_AUDIT_ONLY_POLICY
    source_artifact_profile: str = DEVELOPMENT_SOURCE_ARTIFACT_PROFILE
    manifest_publication_tier: str = DEVELOPMENT_MANIFEST_PUBLICATION_TIER
    source_schema: str = ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA
    cache_schema: str = ADAPTIVE_SCENE_CACHE_SCHEMA
    support_pipeline: str = ROI_SUPPORT_SET_PIPELINE_VERSION
    support_category_counts_schema: str = ROI_SUPPORT_CATEGORY_COUNTS_SCHEMA
    frustum_audit_schema: str = FRUSTUM_OVERLAP_AUDIT_VERSION
    scene_frame_policy: str = "sealed-scene-grid-to-world-v1"
    scene_bounds_membership_policy: str = "dataset-adapter-explicit-v1"
    stable_point_id_policy: str = "raw-point-order-v1"
    visible_point_depth_policy: str = "keep-all-roi-valid-winners-v1"
    scene_rgb_mode: str = "supplied-or-pointcloud-amodal-composite-v1"
    scene_rgb_coverage_policy: str = (
        "supplied-complete-or-winners-over-amodal-union-v1"
    )
    scene_image_height: int = 1024
    scene_image_width: int = 1024
    crop_image_size: int = 512
    crop_margin_fraction_per_side: float = 0.10
    background_rgb: tuple[int, int, int] = (0, 0, 0)
    minimum_scene_rgb_coverage: float = 0.0
    outlier_filter_mode: str = "mad-symmetric-v1"
    outlier_mad_threshold: float = 3.5
    z_start_quantile: float = 0.05
    quantile_method: str = "linear"
    quantile_library: str = "numpy"
    quantile_library_version: str = np.__version__
    minimum_roi_valid_support: int = 64
    minimum_post_filter_support: int = 48
    minimum_containment_inliers: int = 32
    roi_side_multiplier: float = 1.25
    min_roi_side_world: float = 0.05
    max_roi_side_world: float = 10.0
    visible_point_containment_tolerance: float = 1e-5
    crop_matrix_tolerance: float = 1e-9
    projection_tolerance_pixels: float = 1e-5
    frustum_halfspace_convention: str = (
        "camera-negative-z-positive-outside-left-right-top-bottom-front-v1"
    )
    frustum_audit_epsilon_world: float = 1e-9
    frustum_audit_epsilon_pixels: float = 1e-9
    local_grid_resolution: int = LOCAL_GRID_RESOLUTION
    local_grid_sampling: str = "endpoint-aligned-v1"
    flatten_order: str = "xyz-z-fastest-v1"
    depth_distance_mode: str = "signed_camera_ray_v1"
    depth_band_radius: int = 1
    cosine_epsilon: float = 1e-6
    depth_boundary_tolerance: float = 1e-6
    dino_identity_sha256: str = "0" * 64
    latent_encoder_identity_sha256: str = "0" * 64
    inference_matched: bool = True
    requires_exact_unprefetched_resume: bool = True
    min_free_space_gib: float = 20.0
    allowed_physical_gpus: tuple[int, ...] = (4, 5, 6, 7)

    def __post_init__(self) -> None:
        exact = {
            "schema_version": ADAPTIVE_SCENE_RUN_CONTRACT_SCHEMA,
            "frozen_plan_sha256": FROZEN_PLAN_SHA256,
            "parent_contract_sha256": PARENT_CONTRACT_SHA256,
            "contract_precedence_identity": CONTRACT_PRECEDENCE_IDENTITY,
            "input_profile": INPUT_PROFILE,
            "roi_algorithm": ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION,
            "target_mesh_containment_policy": TARGET_MESH_AUDIT_ONLY_POLICY,
            "source_schema": ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA,
            "cache_schema": ADAPTIVE_SCENE_CACHE_SCHEMA,
            "support_pipeline": ROI_SUPPORT_SET_PIPELINE_VERSION,
            "support_category_counts_schema": ROI_SUPPORT_CATEGORY_COUNTS_SCHEMA,
            "frustum_audit_schema": FRUSTUM_OVERLAP_AUDIT_VERSION,
            "scene_rgb_coverage_policy": (
                "supplied-complete-or-winners-over-amodal-union-v1"
            ),
            "frustum_halfspace_convention": (
                "camera-negative-z-positive-outside-left-right-top-bottom-front-v1"
            ),
            "stable_point_id_policy": "raw-point-order-v1",
            "visible_point_depth_policy": "keep-all-roi-valid-winners-v1",
            "background_rgb": (0, 0, 0),
            "local_grid_resolution": LOCAL_GRID_RESOLUTION,
            "local_grid_sampling": "endpoint-aligned-v1",
            "flatten_order": "xyz-z-fastest-v1",
            "depth_distance_mode": "signed_camera_ray_v1",
            "requires_exact_unprefetched_resume": True,
        }
        for name, expected in exact.items():
            if getattr(self, name) != expected:
                raise AdaptiveSceneContractError(
                    f"{name}={getattr(self, name)!r} does not match {expected!r}"
                )
        _sha256_text(self.dino_identity_sha256, label="dino identity")
        _sha256_text(
            self.latent_encoder_identity_sha256, label="latent encoder identity"
        )
        if self.scene_rgb_mode not in {
            "supplied-or-pointcloud-amodal-composite-v1",
            "supplied-full-scene-rgb-v1",
            "pointcloud-amodal-composite-v1",
        }:
            raise AdaptiveSceneContractError("unsupported scene_rgb_mode")
        valid_tiers = {
            DEVELOPMENT_SOURCE_ARTIFACT_PROFILE: (
                DEVELOPMENT_MANIFEST_PUBLICATION_TIER
            ),
            PRODUCTION_SOURCE_ARTIFACT_PROFILE: (
                PRODUCTION_MANIFEST_PUBLICATION_TIER
            ),
        }
        if self.source_artifact_profile not in valid_tiers:
            raise AdaptiveSceneContractError("unsupported source_artifact_profile")
        if self.manifest_publication_tier != valid_tiers[
            self.source_artifact_profile
        ]:
            raise AdaptiveSceneContractError(
                "source artifact profile/publication tier mismatch"
            )
        for name in ("scene_image_height", "scene_image_width", "crop_image_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise AdaptiveSceneContractError(f"{name} must be a positive integer")
        if self.scene_image_height != self.scene_image_width:
            raise AdaptiveSceneContractError("initial adaptive contract requires square scene")
        if self.crop_image_size % 16 or self.scene_image_height % 16:
            raise AdaptiveSceneContractError("DINO image sizes must be multiples of 16")
        if (
            len(self.background_rgb) != 3
            or any(
                isinstance(channel, bool)
                or not isinstance(channel, int)
                or not 0 <= channel <= 255
                for channel in self.background_rgb
            )
        ):
            raise AdaptiveSceneContractError("background_rgb must be three uint8 values")
        for name in (
            "crop_margin_fraction_per_side",
            "minimum_scene_rgb_coverage",
            "z_start_quantile",
            "visible_point_containment_tolerance",
            "crop_matrix_tolerance",
            "projection_tolerance_pixels",
            "depth_boundary_tolerance",
            "frustum_audit_epsilon_world",
            "frustum_audit_epsilon_pixels",
        ):
            value = getattr(self, name)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise AdaptiveSceneContractError(f"{name} must be finite and non-negative")
        if self.crop_margin_fraction_per_side > 2:
            raise AdaptiveSceneContractError("crop margin is unreasonably large")
        if not 0 <= self.minimum_scene_rgb_coverage <= 1:
            raise AdaptiveSceneContractError("minimum scene RGB coverage must be in [0,1]")
        if not 0 <= self.z_start_quantile <= 1:
            raise AdaptiveSceneContractError("z_start_quantile must be in [0,1]")
        if self.outlier_filter_mode not in {"none-v1", "mad-symmetric-v1"}:
            raise AdaptiveSceneContractError("unsupported outlier filter")
        if self.quantile_method not in {
            "linear",
            "lower",
            "higher",
            "midpoint",
            "nearest",
        }:
            raise AdaptiveSceneContractError("unsupported quantile_method")
        if self.quantile_library != "numpy" or self.quantile_library_version != np.__version__:
            raise AdaptiveSceneContractError("quantile NumPy runtime identity mismatch")
        for name in (
            "minimum_roi_valid_support",
            "minimum_post_filter_support",
            "minimum_containment_inliers",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise AdaptiveSceneContractError(f"{name} must be positive")
        if self.minimum_post_filter_support > self.minimum_roi_valid_support:
            raise AdaptiveSceneContractError(
                "post-filter minimum cannot exceed ROI-valid minimum"
            )
        if self.minimum_containment_inliers > self.minimum_post_filter_support:
            raise AdaptiveSceneContractError(
                "containment minimum cannot exceed post-filter minimum"
            )
        for name in (
            "outlier_mad_threshold",
            "roi_side_multiplier",
            "min_roi_side_world",
            "max_roi_side_world",
            "cosine_epsilon",
        ):
            value = getattr(self, name)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise AdaptiveSceneContractError(f"{name} must be finite and positive")
        if self.max_roi_side_world < self.min_roi_side_world:
            raise AdaptiveSceneContractError("ROI side clamp is reversed")
        if (
            isinstance(self.depth_band_radius, bool)
            or not isinstance(self.depth_band_radius, int)
            or self.depth_band_radius < 0
        ):
            raise AdaptiveSceneContractError("depth_band_radius must be non-negative")
        if self.min_free_space_gib < 20:
            raise AdaptiveSceneContractError("storage floor cannot be below 20 GiB")
        if tuple(self.allowed_physical_gpus) != (4, 5, 6, 7):
            raise AdaptiveSceneContractError("physical GPU policy must be exactly 4-7")
        if not isinstance(self.inference_matched, bool):
            raise AdaptiveSceneContractError("inference_matched must be bool")

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["background_rgb"] = list(self.background_rgb)
        value["allowed_physical_gpus"] = list(self.allowed_physical_gpus)
        return value

    @property
    def sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AdaptiveSceneRunContract":
        if not isinstance(value, Mapping):
            raise AdaptiveSceneContractError("run contract must be a mapping")
        expected = {field.name for field in dataclasses.fields(cls)}
        actual = set(value)
        if actual != expected:
            raise AdaptiveSceneContractError(
                "run contract schema mismatch; "
                f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        normalized = dict(value)
        normalized["background_rgb"] = tuple(normalized["background_rgb"])
        normalized["allowed_physical_gpus"] = tuple(
            normalized["allowed_physical_gpus"]
        )
        return cls(**normalized)


def validate_scoped_mesh_policy(
    *,
    parent_contract_sha256: str,
    contract_precedence_identity: str | None,
    input_profile: str,
    roi_algorithm: str,
    target_mesh_containment_policy: str,
) -> None:
    scoped_tuple = (
        parent_contract_sha256 == PARENT_CONTRACT_SHA256
        and contract_precedence_identity == CONTRACT_PRECEDENCE_IDENTITY
        and input_profile == INPUT_PROFILE
        and roi_algorithm == ADAPTIVE_SCENE_ROI_ALGORITHM_VERSION
    )
    if target_mesh_containment_policy == TARGET_MESH_AUDIT_ONLY_POLICY:
        if not scoped_tuple:
            raise AdaptiveSceneContractError(
                "target mesh audit-only policy is outside its exact precedence scope"
            )
        return
    if target_mesh_containment_policy != TARGET_MESH_HARD_REJECT_POLICY:
        raise AdaptiveSceneContractError("unknown target mesh containment policy")


def validate_manifest_header(value: Mapping[str, Any]) -> AdaptiveSceneRunContract:
    required = {
        "record_type",
        "schema_version",
        "sample_count",
        "ordered_logical_key_sha256",
        "run_contract",
        "run_contract_sha256",
        "dino_identity",
        "latent_encoder_identity",
        "publication_tier",
        "source_artifact_profile",
    }
    if set(value) != required:
        raise AdaptiveSceneContractError("adaptive manifest header schema mismatch")
    if value["record_type"] != "header" or value["schema_version"] != ADAPTIVE_SCENE_MANIFEST_SCHEMA:
        raise AdaptiveSceneContractError("adaptive manifest header identity mismatch")
    count = value["sample_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise AdaptiveSceneContractError("adaptive manifest sample_count must be positive")
    _sha256_text(value["ordered_logical_key_sha256"], label="logical-key order")
    _sha256_text(value["run_contract_sha256"], label="run contract")
    if not isinstance(value["dino_identity"], Mapping):
        raise AdaptiveSceneContractError("manifest dino_identity must be a mapping")
    if not isinstance(value["latent_encoder_identity"], Mapping):
        raise AdaptiveSceneContractError(
            "manifest latent_encoder_identity must be a mapping"
        )
    contract = AdaptiveSceneRunContract.from_mapping(value["run_contract"])
    if contract.sha256 != value["run_contract_sha256"]:
        raise AdaptiveSceneContractError("manifest run contract hash mismatch")
    if canonical_json_sha256(value["dino_identity"]) != contract.dino_identity_sha256:
        raise AdaptiveSceneContractError("manifest DINO identity hash mismatch")
    if (
        canonical_json_sha256(value["latent_encoder_identity"])
        != contract.latent_encoder_identity_sha256
    ):
        raise AdaptiveSceneContractError(
            "manifest latent encoder identity hash mismatch"
        )
    if value["publication_tier"] != contract.manifest_publication_tier:
        raise AdaptiveSceneContractError("manifest publication tier mismatch")
    if value["source_artifact_profile"] != contract.source_artifact_profile:
        raise AdaptiveSceneContractError("manifest source artifact profile mismatch")
    if contract.manifest_publication_tier == PRODUCTION_MANIFEST_PUBLICATION_TIER:
        require_approved_latent_encoder_identity(
            contract.latent_encoder_identity_sha256
        )
    return contract


__all__ = [
    "ADAPTIVE_SCENE_CACHE_SCHEMA",
    "ADAPTIVE_SCENE_MANIFEST_SCHEMA",
    "ADAPTIVE_SCENE_REQUEST_SCHEMA",
    "ADAPTIVE_SCENE_RUN_CONTRACT_SCHEMA",
    "ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA",
    "ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA",
    "ADAPTIVE_SCENE_X0_DEVELOPMENT_RECEIPT_SCHEMA",
    "ADAPTIVE_SCENE_X0_PRODUCTION_RECEIPT_SCHEMA",
    "APPROVED_BASE_CHECKPOINT_CONFIG_SHA256",
    "APPROVED_BASE_CHECKPOINT_SHA256",
    "APPROVED_LATENT_ENCODER_IDENTITY_SHA256",
    "APPROVED_PIPELINE_JSON_SHA256",
    "CONTRACT_PRECEDENCE_IDENTITY",
    "DEVELOPMENT_MANIFEST_PUBLICATION_TIER",
    "DEVELOPMENT_SOURCE_ARTIFACT_PROFILE",
    "FROZEN_PLAN_SHA256",
    "INPUT_PROFILE",
    "PARENT_CONTRACT_SHA256",
    "PRODUCTION_MANIFEST_PUBLICATION_TIER",
    "PRODUCTION_LATENT_RELEASE_GATE",
    "PRODUCTION_SOURCE_ARTIFACT_PROFILE",
    "TARGET_MESH_AUDIT_ONLY_POLICY",
    "TARGET_MESH_HARD_REJECT_POLICY",
    "AdaptiveSceneContractError",
    "AdaptiveSceneRunContract",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "ordered_logical_key_sha256",
    "require_approved_latent_encoder_identity",
    "sha256_file",
    "validate_manifest_header",
    "validate_scoped_mesh_policy",
]
