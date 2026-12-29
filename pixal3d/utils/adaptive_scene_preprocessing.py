"""Pure source-to-crop/R16 preprocessing for adaptive scene conditioning."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..modules.spatial_control import (
    AdaptiveSceneGeometry,
    AdaptiveSceneGeometryError,
    compute_adaptive_scene_geometry,
    compute_depth_aware_field,
)
from .adaptive_scene_conditioning_contract import (
    ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA,
    ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA,
    DEVELOPMENT_SOURCE_ARTIFACT_PROFILE,
    PRODUCTION_SOURCE_ARTIFACT_PROFILE,
    AdaptiveSceneContractError,
    AdaptiveSceneRunContract,
    canonical_json_sha256,
)
from .camera_aligned_scene_conditioning_contract import (
    CameraAlignedVisibleClampedAdaptiveSceneRunContract,
)
from .scene_roi_image_preprocessing import warp_scene_roi_rgb8
from .visible_clamped_scene_conditioning_contract import (
    VisibleClampedAdaptiveSceneRunContract,
)


@dataclass(frozen=True)
class AdaptiveSceneSource:
    """Normalized owner input before deterministic scene-canvas processing."""

    scene_id: str
    view_id: str
    target_instance_id: int
    instance_ids: np.ndarray
    per_object_amodal_rgb8: np.ndarray
    per_object_amodal_mask: np.ndarray
    intrinsics_source: np.ndarray
    cam2world: np.ndarray
    scene_grid_to_world: np.ndarray
    visible_points_xyz: np.ndarray
    points_to_world: np.ndarray
    visible_point_instance_id: np.ndarray
    source_pixel_uv: np.ndarray
    provider_valid_mask: np.ndarray
    stable_point_id: np.ndarray
    source_provenance: Mapping[str, object]
    supplied_scene_rgb8: Optional[np.ndarray] = None
    zbuffer_winner_provenance: Optional[np.ndarray] = None
    target_mesh_vertices_world: Optional[np.ndarray] = None
    inference_matched: bool = True


def _artifact_identity(
    value: object,
    *,
    label: str,
    artifact_profile: str,
) -> dict[str, str]:
    """Validate profile-specific raw identity without pretending to open it."""
    key = (
        "uri"
        if artifact_profile == DEVELOPMENT_SOURCE_ARTIFACT_PROFILE
        else "path"
    )
    if artifact_profile not in {
        DEVELOPMENT_SOURCE_ARTIFACT_PROFILE,
        PRODUCTION_SOURCE_ARTIFACT_PROFILE,
    }:
        raise AdaptiveSceneContractError("unknown source artifact profile")
    expected_keys = {key, "sha256"}
    if artifact_profile == PRODUCTION_SOURCE_ARTIFACT_PROFILE:
        expected_keys.add("semantic_role")
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise AdaptiveSceneContractError(
            f"{label} production/development artifact schema mismatch"
        )
    uri = value[key]
    digest = value["sha256"]
    if not isinstance(uri, str) or not uri:
        raise AdaptiveSceneContractError(f"{label}.{key} must be non-empty")
    if artifact_profile == DEVELOPMENT_SOURCE_ARTIFACT_PROFILE:
        if not uri.startswith("synthetic://"):
            raise AdaptiveSceneContractError(
                f"{label}.uri must use the synthetic:// development namespace"
            )
    else:
        relative = Path(uri)
        if relative.is_absolute() or ".." in relative.parts:
            raise AdaptiveSceneContractError(
                f"{label}.path must be root-relative without traversal"
            )
        if value["semantic_role"] != label:
            raise AdaptiveSceneContractError(
                f"{label}.semantic_role mismatch"
            )
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise AdaptiveSceneContractError(f"{label}.sha256 must be lowercase SHA-256")
    result = {key: uri, "sha256": digest}
    if artifact_profile == PRODUCTION_SOURCE_ARTIFACT_PROFILE:
        result["semantic_role"] = label
    return result


def _validate_source_provenance(
    value: object,
    *,
    instance_ids: np.ndarray,
    supplied_scene_rgb_present: bool,
) -> dict[str, object]:
    """Normalize the owner-input artifact/provider receipt fail-closed."""
    if not isinstance(value, Mapping):
        raise AdaptiveSceneContractError("source_provenance must be a mapping")
    required = {
        "schema_version",
        "source_artifact_profile",
        "camera_artifact",
        "camera_convention",
        "distortion_model",
        "distortion_artifact",
        "point_artifact",
        "point_provider_identity",
        "point_frame",
        "point_unit_to_world_scale",
        "points_to_world_sha256",
        "scene_normalization_artifact",
        "scene_bounds_membership_policy",
        "supplied_scene_rgb_artifact",
        "amodal_artifacts",
        "mesh_artifacts",
    }
    if set(value) != required:
        raise AdaptiveSceneContractError(
            "source_provenance schema mismatch; "
            f"missing={sorted(required - set(value))}, "
            f"unknown={sorted(set(value) - required)}"
        )
    if value["schema_version"] != ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA:
        raise AdaptiveSceneContractError("source provenance identity mismatch")
    artifact_profile = value["source_artifact_profile"]
    if artifact_profile not in {
        DEVELOPMENT_SOURCE_ARTIFACT_PROFILE,
        PRODUCTION_SOURCE_ARTIFACT_PROFILE,
    }:
        raise AdaptiveSceneContractError("invalid source_artifact_profile")
    camera = _artifact_identity(
        value["camera_artifact"],
        label="camera",
        artifact_profile=artifact_profile,
    )
    distortion = _artifact_identity(
        value["distortion_artifact"],
        label="distortion",
        artifact_profile=artifact_profile,
    )
    points = _artifact_identity(
        value["point_artifact"],
        label="visible_points",
        artifact_profile=artifact_profile,
    )
    normalization = _artifact_identity(
        value["scene_normalization_artifact"],
        label="scene_normalization",
        artifact_profile=artifact_profile,
    )
    string_fields = (
        "camera_convention",
        "distortion_model",
        "point_provider_identity",
        "point_frame",
        "scene_bounds_membership_policy",
    )
    for name in string_fields:
        if not isinstance(value[name], str) or not value[name]:
            raise AdaptiveSceneContractError(f"{name} must be non-empty")
    for name in ("points_to_world_sha256",):
        digest = value[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise AdaptiveSceneContractError(f"{name} must be lowercase SHA-256")
    unit_scale = value["point_unit_to_world_scale"]
    if (
        isinstance(unit_scale, bool)
        or not isinstance(unit_scale, (int, float))
        or not np.isfinite(unit_scale)
        or unit_scale <= 0
    ):
        raise AdaptiveSceneContractError(
            "point_unit_to_world_scale must be finite and positive"
        )

    expected_instances = {int(item) for item in instance_ids.tolist()}
    amodal_raw = value["amodal_artifacts"]
    if not isinstance(amodal_raw, (list, tuple)):
        raise AdaptiveSceneContractError("amodal_artifacts must be a sequence")
    amodal: list[dict[str, object]] = []
    amodal_seen: set[int] = set()
    for index, item in enumerate(amodal_raw):
        if not isinstance(item, Mapping) or set(item) != {
            "instance_id",
            "rgb",
            "mask",
        }:
            raise AdaptiveSceneContractError(
                f"amodal_artifacts[{index}] schema mismatch"
            )
        instance_id = item["instance_id"]
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise AdaptiveSceneContractError("amodal artifact instance_id must be int")
        if instance_id in amodal_seen:
            raise AdaptiveSceneContractError("duplicate amodal artifact instance_id")
        amodal_seen.add(instance_id)
        amodal.append(
            {
                "instance_id": instance_id,
                "rgb": _artifact_identity(
                    item["rgb"],
                    label=f"amodal/{instance_id}/rgb",
                    artifact_profile=artifact_profile,
                ),
                "mask": _artifact_identity(
                    item["mask"],
                    label=f"amodal/{instance_id}/mask",
                    artifact_profile=artifact_profile,
                ),
            }
        )
    if amodal_seen != expected_instances:
        raise AdaptiveSceneContractError(
            "amodal artifact instance set does not match instance_ids"
        )

    mesh_raw = value["mesh_artifacts"]
    if not isinstance(mesh_raw, (list, tuple)):
        raise AdaptiveSceneContractError("mesh_artifacts must be a sequence")
    meshes: list[dict[str, object]] = []
    mesh_seen: set[int] = set()
    for index, item in enumerate(mesh_raw):
        if not isinstance(item, Mapping) or set(item) != {
            "instance_id",
            "mesh",
            "object_to_world",
            "semantic_role",
            "included_in_scene_bounds",
        }:
            raise AdaptiveSceneContractError(
                f"mesh_artifacts[{index}] schema mismatch"
            )
        instance_id = item["instance_id"]
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise AdaptiveSceneContractError("mesh artifact instance_id must be int")
        if instance_id in mesh_seen:
            raise AdaptiveSceneContractError("duplicate mesh artifact instance_id")
        mesh_seen.add(instance_id)
        if not isinstance(item["semantic_role"], str) or not item["semantic_role"]:
            raise AdaptiveSceneContractError("mesh semantic_role must be non-empty")
        if not isinstance(item["included_in_scene_bounds"], bool):
            raise AdaptiveSceneContractError(
                "included_in_scene_bounds must be bool"
            )
        meshes.append(
            {
                "instance_id": instance_id,
                "mesh": _artifact_identity(
                    item["mesh"],
                    label=f"mesh/{instance_id}/geometry",
                    artifact_profile=artifact_profile,
                ),
                "object_to_world": _artifact_identity(
                    item["object_to_world"],
                    label=f"mesh/{instance_id}/object_to_world",
                    artifact_profile=artifact_profile,
                ),
                "semantic_role": item["semantic_role"],
                "included_in_scene_bounds": item["included_in_scene_bounds"],
            }
        )
    if mesh_seen != expected_instances:
        raise AdaptiveSceneContractError(
            "mesh artifact instance set does not match instance_ids"
        )
    scene_rgb_artifact = value["supplied_scene_rgb_artifact"]
    if supplied_scene_rgb_present:
        scene_rgb_artifact = _artifact_identity(
            scene_rgb_artifact,
            label="supplied_scene_rgb",
            artifact_profile=artifact_profile,
        )
    elif scene_rgb_artifact is not None:
        raise AdaptiveSceneContractError(
            "supplied_scene_rgb_artifact must be null when RGB is absent"
        )

    normalized = {
        "schema_version": ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA,
        "source_artifact_profile": artifact_profile,
        "camera_artifact": camera,
        "camera_convention": value["camera_convention"],
        "distortion_model": value["distortion_model"],
        "distortion_artifact": distortion,
        "point_artifact": points,
        "point_provider_identity": value["point_provider_identity"],
        "point_frame": value["point_frame"],
        "point_unit_to_world_scale": float(unit_scale),
        "points_to_world_sha256": value["points_to_world_sha256"],
        "scene_normalization_artifact": normalization,
        "scene_bounds_membership_policy": value[
            "scene_bounds_membership_policy"
        ],
        "supplied_scene_rgb_artifact": scene_rgb_artifact,
        "amodal_artifacts": sorted(amodal, key=lambda item: item["instance_id"]),
        "mesh_artifacts": sorted(meshes, key=lambda item: item["instance_id"]),
    }
    return json.loads(
        json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    )


def _array_content_sha256(value: np.ndarray) -> str:
    """Hash dtype/shape plus C-order bytes, avoiding cross-shape ambiguity."""
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _iter_provenance_artifacts(
    provenance: Mapping[str, object],
) -> list[tuple[str, Mapping[str, str]]]:
    """Return every raw artifact in a deterministic semantic-role order."""
    artifacts: list[tuple[str, Mapping[str, str]]] = [
        ("camera", provenance["camera_artifact"]),
        ("distortion", provenance["distortion_artifact"]),
        ("visible_points", provenance["point_artifact"]),
        ("scene_normalization", provenance["scene_normalization_artifact"]),
    ]
    scene_rgb = provenance["supplied_scene_rgb_artifact"]
    if scene_rgb is not None:
        artifacts.append(("supplied_scene_rgb", scene_rgb))
    for item in provenance["amodal_artifacts"]:
        instance_id = int(item["instance_id"])
        artifacts.extend(
            [
                (f"amodal/{instance_id}/rgb", item["rgb"]),
                (f"amodal/{instance_id}/mask", item["mask"]),
            ]
        )
    for item in provenance["mesh_artifacts"]:
        instance_id = int(item["instance_id"])
        artifacts.extend(
            [
                (f"mesh/{instance_id}/geometry", item["mesh"]),
                (f"mesh/{instance_id}/object_to_world", item["object_to_world"]),
            ]
        )
    return artifacts


def verify_source_artifact_bytes(
    source: AdaptiveSceneSource,
    artifact_root: str | Path,
) -> str:
    provenance = _validate_source_provenance(
        source.source_provenance,
        instance_ids=np.asarray(source.instance_ids),
        supplied_scene_rgb_present=source.supplied_scene_rgb8 is not None,
    )
    if (
        provenance["source_artifact_profile"]
        != PRODUCTION_SOURCE_ARTIFACT_PROFILE
    ):
        raise AdaptiveSceneContractError(
            "raw artifact verification requires the production source profile"
        )
    root = Path(artifact_root).expanduser().resolve()
    if not root.is_dir():
        raise AdaptiveSceneContractError("production artifact root is not a directory")
    verified: list[dict[str, str]] = []
    payload_by_role: dict[str, bytes] = {}
    for role, artifact in _iter_provenance_artifacts(provenance):
        relative = artifact["path"]
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise AdaptiveSceneContractError(
                f"raw artifact path escapes root: {role}"
            ) from exc
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise AdaptiveSceneContractError(
                f"raw artifact digest mismatch: {role}"
            ) from exc
        if hashlib.sha256(payload).hexdigest() != artifact["sha256"]:
            raise AdaptiveSceneContractError(
                f"raw artifact digest mismatch: {role}"
            )
        verified.append(
            {"semantic_role": role, "path": relative, "sha256": artifact["sha256"]}
        )
        payload_by_role[role] = payload

    def load_npz(
        payload: bytes, expected_keys: set[str], label: str
    ) -> dict[str, np.ndarray]:
        try:
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                if not isinstance(archive, np.lib.npyio.NpzFile):
                    raise AdaptiveSceneContractError(f"{label} must be NPZ")
                if set(archive.files) != expected_keys:
                    raise AdaptiveSceneContractError(f"{label} NPZ schema mismatch")
                return {name: np.asarray(archive[name]) for name in archive.files}
        except (OSError, ValueError) as exc:
            raise AdaptiveSceneContractError(f"failed to decode {label}") from exc

    def load_npy(payload: bytes, label: str) -> np.ndarray:
        try:
            value = np.load(io.BytesIO(payload), allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise AdaptiveSceneContractError(f"failed to decode {label}") from exc
        if isinstance(value, np.lib.npyio.NpzFile):
            value.close()
            raise AdaptiveSceneContractError(f"{label} must be NPY")
        return np.asarray(value)

    def exact_array(actual: np.ndarray, expected: object, label: str) -> None:
        expected_array = np.asarray(expected)
        if (
            actual.dtype != expected_array.dtype
            or actual.shape != expected_array.shape
            or not np.array_equal(actual, expected_array)
        ):
            raise AdaptiveSceneContractError(
                f"raw/normalized semantic array mismatch: {label}"
            )

    camera_arrays = load_npz(
        payload_by_role["camera"],
        {"intrinsics_source", "cam2world", "scene_grid_to_world"},
        "camera",
    )
    exact_array(camera_arrays["intrinsics_source"], source.intrinsics_source, "camera/K")
    exact_array(camera_arrays["cam2world"], source.cam2world, "camera/cam2world")
    exact_array(
        camera_arrays["scene_grid_to_world"],
        source.scene_grid_to_world,
        "camera/scene_grid_to_world",
    )
    point_expected = {
        "visible_points_xyz": source.visible_points_xyz,
        "points_to_world": source.points_to_world,
        "visible_point_instance_id": source.visible_point_instance_id,
        "source_pixel_uv": source.source_pixel_uv,
        "provider_valid_mask": source.provider_valid_mask,
        "stable_point_id": source.stable_point_id,
        "zbuffer_winner_provenance": (
            source.zbuffer_winner_provenance
            if source.zbuffer_winner_provenance is not None
            else np.empty((0,), dtype=np.bool_)
        ),
    }
    point_arrays = load_npz(
        payload_by_role["visible_points"], set(point_expected), "visible_points"
    )
    for name, expected in point_expected.items():
        exact_array(point_arrays[name], expected, f"visible_points/{name}")
    exact_array(
        load_npy(payload_by_role["scene_normalization"], "scene_normalization"),
        source.scene_grid_to_world,
        "scene_normalization",
    )
    try:
        distortion = json.loads(payload_by_role["distortion"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise AdaptiveSceneContractError("failed to decode distortion receipt") from exc
    if distortion != {"distortion_model": provenance["distortion_model"]}:
        raise AdaptiveSceneContractError("distortion receipt semantic mismatch")
    if source.supplied_scene_rgb8 is not None:
        exact_array(
            load_npy(payload_by_role["supplied_scene_rgb"], "supplied_scene_rgb"),
            source.supplied_scene_rgb8,
            "supplied_scene_rgb",
        )
    instance_to_index = {
        int(instance_id): index
        for index, instance_id in enumerate(np.asarray(source.instance_ids).tolist())
    }
    for instance_id, index in instance_to_index.items():
        exact_array(
            load_npy(payload_by_role[f"amodal/{instance_id}/rgb"], "amodal RGB"),
            source.per_object_amodal_rgb8[index],
            f"amodal/{instance_id}/rgb",
        )
        exact_array(
            load_npy(payload_by_role[f"amodal/{instance_id}/mask"], "amodal mask"),
            source.per_object_amodal_mask[index],
            f"amodal/{instance_id}/mask",
        )
        mesh = load_npy(
            payload_by_role[f"mesh/{instance_id}/geometry"], "mesh geometry"
        )
        if mesh.ndim != 2 or mesh.shape[1] != 3 or not np.isfinite(mesh).all():
            raise AdaptiveSceneContractError("mesh geometry must be finite [V,3]")
        if instance_id == int(source.target_instance_id):
            if source.target_mesh_vertices_world is None:
                raise AdaptiveSceneContractError(
                    "production target mesh vertices are required"
                )
            exact_array(mesh, source.target_mesh_vertices_world, "target mesh vertices")
        object_to_world = load_npy(
            payload_by_role[f"mesh/{instance_id}/object_to_world"],
            "object_to_world",
        )
        if (
            object_to_world.shape != (4, 4)
            or not np.isfinite(object_to_world).all()
            or not np.allclose(
                object_to_world[3], [0.0, 0.0, 0.0, 1.0], atol=1e-10
            )
        ):
            raise AdaptiveSceneContractError(
                "object_to_world artifact must be finite affine [4,4]"
            )
    return canonical_json_sha256(verified)


def _validate_points_to_world(
    source: AdaptiveSceneSource,
    provenance: Mapping[str, object],
) -> None:
    """Bind the transform to the declared point frame and metric unit scale."""
    transform = np.asarray(source.points_to_world, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise AdaptiveSceneContractError("points_to_world must be finite [4,4]")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-10):
        raise AdaptiveSceneContractError("points_to_world must be affine")
    if _array_content_sha256(transform) != provenance["points_to_world_sha256"]:
        raise AdaptiveSceneContractError("points_to_world provenance hash mismatch")

    scale = float(provenance["point_unit_to_world_scale"])
    linear = transform[:3, :3]
    column_scales = np.linalg.norm(linear, axis=0)
    if not np.allclose(column_scales, scale, rtol=0.0, atol=1e-9):
        raise AdaptiveSceneContractError(
            "points_to_world scale differs from point_unit_to_world_scale"
        )
    basis = linear / scale
    if not np.allclose(basis.T @ basis, np.eye(3), rtol=0.0, atol=1e-8):
        raise AdaptiveSceneContractError("points_to_world rotation is not orthonormal")
    if not np.isclose(np.linalg.det(basis), 1.0, rtol=0.0, atol=1e-8):
        raise AdaptiveSceneContractError("points_to_world must be right-handed")

    point_frame = provenance["point_frame"]
    if point_frame == "world":
        expected_basis = np.eye(3, dtype=np.float64)
        expected_translation = np.zeros(3, dtype=np.float64)
    elif point_frame == "camera":
        camera = np.asarray(source.cam2world, dtype=np.float64)
        if camera.shape != (4, 4) or not np.isfinite(camera).all():
            raise AdaptiveSceneContractError("cam2world must be finite [4,4]")
        expected_basis = camera[:3, :3]
        expected_translation = camera[:3, 3]
    else:
        raise AdaptiveSceneContractError(
            "initial source profile supports only camera or world point_frame"
        )
    if not np.allclose(basis, expected_basis, rtol=0.0, atol=1e-8):
        raise AdaptiveSceneContractError("points_to_world/point_frame rotation mismatch")
    if not np.allclose(
        transform[:3, 3], expected_translation, rtol=0.0, atol=1e-8
    ):
        raise AdaptiveSceneContractError(
            "points_to_world/point_frame translation mismatch"
        )


@dataclass(frozen=True)
class VisiblePointReplay:
    """Original-camera point projection and deterministic z-buffer categories."""

    points_world: np.ndarray
    camera_points: np.ndarray
    projected_pixels_uv: np.ndarray
    planar_depth: np.ndarray
    in_camera_mask: np.ndarray
    zbuffer_winner_mask: np.ndarray
    target_winner_mask: np.ndarray
    roi_valid_support_mask: np.ndarray
    pixel_rows: np.ndarray
    pixel_columns: np.ndarray
    winner_stable_id_by_pixel: np.ndarray
    provenance_mode: str


@dataclass(frozen=True)
class PreparedAdaptiveSceneConditioning:
    """CPU-prepared model arrays plus detailed geometry/provenance audit."""

    logical_key: str
    run_contract_sha256: str
    scene_rgb8: np.ndarray
    crop_rgb8: np.ndarray
    target_mask_scene: np.ndarray
    conditioning_depth_planar_world: np.ndarray
    target_visible_support: np.ndarray
    a_scene: np.ndarray
    k_scene: np.ndarray
    crop_box_full: np.ndarray
    a_crop_full_to_output: np.ndarray
    k_crop_audit: np.ndarray
    geometry: AdaptiveSceneGeometry
    point_replay: VisiblePointReplay
    depth_valid_mask: np.ndarray
    sampled_depth: np.ndarray
    delta_cells: np.ndarray
    target_support_mask: np.ndarray
    reprojection_error_pixels: np.ndarray
    mesh_audit: Mapping[str, object]
    receipt: Mapping[str, object]

    def fixed_model_arrays(self) -> dict[str, np.ndarray]:
        """Return fixed-shape arrays stored in cache and collated for training."""
        geometry = self.geometry
        projection = geometry.projection
        audit = geometry.frustum_overlap_audit
        return {
            "scene_rgb8": np.ascontiguousarray(self.scene_rgb8),
            "crop_rgb8": np.ascontiguousarray(self.crop_rgb8),
            "conditioning_depth_planar_world": np.ascontiguousarray(
                self.conditioning_depth_planar_world.astype(np.float32)
            ),
            "target_visible_support": np.ascontiguousarray(
                self.target_visible_support.astype(np.bool_)
            ),
            "feature_queries_ndc": np.ascontiguousarray(
                projection.feature_queries_ndc[0].numpy()
            ),
            "depth_queries_ndc": np.ascontiguousarray(
                projection.depth_queries_ndc[0].numpy()
            ),
            "grid_camera_depth": np.ascontiguousarray(
                projection.grid_depth[0].numpy()
            ),
            "grid_ray_forward_cosine": np.ascontiguousarray(
                projection.ray_forward_cosine[0].numpy()
            ),
            "in_camera_mask": np.ascontiguousarray(
                projection.in_camera[0].numpy()
            ),
            "cell_size_camera_metric": np.ascontiguousarray(
                projection.cell_size[0].numpy()
            ),
            "depth_valid_mask": np.ascontiguousarray(self.depth_valid_mask),
            "sampled_depth": np.ascontiguousarray(self.sampled_depth),
            "delta_cells": np.ascontiguousarray(self.delta_cells),
            "target_support_mask": np.ascontiguousarray(self.target_support_mask),
            "grid_indices_xyz": np.ascontiguousarray(
                geometry.grid_indices_xyz.numpy()
            ),
            "local_points_xyz": np.ascontiguousarray(
                geometry.local_points_xyz.numpy()
            ),
            "world_points": np.ascontiguousarray(geometry.world_points.numpy()),
            "camera_points": np.ascontiguousarray(geometry.camera_points.numpy()),
            "original_pixels_uv": np.ascontiguousarray(
                geometry.original_pixels_uv.numpy()
            ),
            "local_to_world": np.ascontiguousarray(geometry.local_to_world.numpy()),
            "world_to_local": np.ascontiguousarray(geometry.world_to_local.numpy()),
            "local_to_scene": np.ascontiguousarray(geometry.local_to_scene.numpy()),
            "roi_center_world": np.ascontiguousarray(
                geometry.roi_center_world.numpy()
            ),
            "roi_center_scene": np.ascontiguousarray(
                geometry.roi_center_scene.numpy()
            ),
            "roi_side_world": np.asarray(
                [geometry.roi_side_world.item()], dtype=np.float32
            ),
            "roi_side_scene": np.asarray(
                [geometry.roi_side_scene.item()], dtype=np.float32
            ),
            "cross_section_side_world": np.asarray(
                [geometry.cross_section_side_world.item()], dtype=np.float32
            ),
            "z_start_camera": np.asarray(
                [geometry.z_start_camera.item()], dtype=np.float32
            ),
            "nearest_cube_support_depth": np.asarray(
                [geometry.nearest_cube_support_depth.item()], dtype=np.float32
            ),
            "crop_frustum_corners_world": np.ascontiguousarray(
                geometry.crop_frustum_corners_world.numpy()
            ),
            "support_category_counts": np.ascontiguousarray(
                geometry.support_category_counts.numpy()
            ),
            "a_scene": np.ascontiguousarray(self.a_scene.astype(np.float64)),
            "k_scene": np.ascontiguousarray(self.k_scene.astype(np.float64)),
            "crop_box_full": np.ascontiguousarray(
                self.crop_box_full.astype(np.float64)
            ),
            "a_crop_full_to_output": np.ascontiguousarray(
                self.a_crop_full_to_output.astype(np.float64)
            ),
            "k_crop_audit": np.ascontiguousarray(
                self.k_crop_audit.astype(np.float64)
            ),
            "reprojection_error_pixels": np.ascontiguousarray(
                self.reprojection_error_pixels.astype(np.float64)
            ),
            "frustum_inside_ratios": np.asarray(
                [audit.corner_inside_ratio, audit.node_inside_ratio],
                dtype=np.float64,
            ),
            "frustum_inside_counts": np.asarray(
                [
                    audit.corner_inside_count,
                    audit.corner_total_count,
                    audit.node_inside_count,
                    audit.node_total_count,
                ],
                dtype=np.int64,
            ),
            "frustum_max_signed_lateral_violation_pixels": np.ascontiguousarray(
                audit.max_signed_lateral_violation_pixels.astype(np.float64)
            ),
            "frustum_max_signed_violation_world": np.ascontiguousarray(
                audit.max_signed_violation_world.astype(np.float64)
            ),
            "frustum_max_lateral_overhang_pixels": np.asarray(
                [audit.max_lateral_overhang_pixels], dtype=np.float64
            ),
            "frustum_max_lateral_overhang_world": np.asarray(
                [audit.max_lateral_overhang_world], dtype=np.float64
            ),
        }

    def variable_audit_arrays(self) -> dict[str, np.ndarray]:
        """Point-length arrays kept out of the training batch."""
        partition = self.geometry.support_partition
        return {
            "point_world": np.ascontiguousarray(self.point_replay.points_world),
            "point_pixel_uv": np.ascontiguousarray(
                self.point_replay.projected_pixels_uv
            ),
            "point_planar_depth": np.ascontiguousarray(
                self.point_replay.planar_depth
            ),
            "target_winners": np.ascontiguousarray(partition.target_winners),
            "roi_valid_support": np.ascontiguousarray(partition.roi_valid_support),
            "roi_filter_excluded": np.ascontiguousarray(
                partition.roi_filter_excluded
            ),
            "roi_post_filter_support": np.ascontiguousarray(
                partition.roi_post_filter_support
            ),
            "front_quantile_excluded": np.ascontiguousarray(
                partition.front_quantile_excluded
            ),
            "containment_inliers": np.ascontiguousarray(
                partition.containment_inliers
            ),
            "hard_outside": np.ascontiguousarray(
                self.geometry.hard_outside_mask
            ),
        }


def adaptive_scene_source_to_bundle(
    source: AdaptiveSceneSource,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Serialize a normalized request source without pickle/object arrays."""
    _validate_source(source)
    supplied_scene = (
        np.asarray(source.supplied_scene_rgb8)
        if source.supplied_scene_rgb8 is not None
        else np.empty((0, 0, 3), dtype=np.uint8)
    )
    winner = (
        np.asarray(source.zbuffer_winner_provenance)
        if source.zbuffer_winner_provenance is not None
        else np.empty((0,), dtype=np.bool_)
    )
    mesh = (
        np.asarray(source.target_mesh_vertices_world, dtype=np.float64)
        if source.target_mesh_vertices_world is not None
        else np.empty((0, 3), dtype=np.float64)
    )
    arrays = {
        "instance_ids": np.ascontiguousarray(source.instance_ids),
        "per_object_amodal_rgb8": np.ascontiguousarray(
            source.per_object_amodal_rgb8
        ),
        "per_object_amodal_mask": np.ascontiguousarray(
            source.per_object_amodal_mask
        ),
        "intrinsics_source": np.ascontiguousarray(
            np.asarray(source.intrinsics_source, dtype=np.float64)
        ),
        "cam2world": np.ascontiguousarray(
            np.asarray(source.cam2world, dtype=np.float64)
        ),
        "scene_grid_to_world": np.ascontiguousarray(
            np.asarray(source.scene_grid_to_world, dtype=np.float64)
        ),
        "visible_points_xyz": np.ascontiguousarray(
            np.asarray(source.visible_points_xyz, dtype=np.float64)
        ),
        "points_to_world": np.ascontiguousarray(
            np.asarray(source.points_to_world, dtype=np.float64)
        ),
        "visible_point_instance_id": np.ascontiguousarray(
            source.visible_point_instance_id
        ),
        "source_pixel_uv": np.ascontiguousarray(
            np.asarray(source.source_pixel_uv, dtype=np.float64)
        ),
        "provider_valid_mask": np.ascontiguousarray(source.provider_valid_mask),
        "stable_point_id": np.ascontiguousarray(source.stable_point_id),
        "supplied_scene_rgb8": np.ascontiguousarray(supplied_scene),
        "zbuffer_winner_provenance": np.ascontiguousarray(winner),
        "target_mesh_vertices_world": np.ascontiguousarray(mesh),
    }
    provenance = _validate_source_provenance(
        source.source_provenance,
        instance_ids=np.asarray(source.instance_ids),
        supplied_scene_rgb_present=source.supplied_scene_rgb8 is not None,
    )
    metadata: dict[str, object] = {
        "schema_version": ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA,
        "scene_id": source.scene_id,
        "view_id": source.view_id,
        "target_instance_id": int(source.target_instance_id),
        "inference_matched": source.inference_matched,
        "supplied_scene_rgb_present": source.supplied_scene_rgb8 is not None,
        "zbuffer_winner_provenance_present": (
            source.zbuffer_winner_provenance is not None
        ),
        "target_mesh_vertices_present": source.target_mesh_vertices_world is not None,
        "source_provenance": provenance,
        "source_provenance_sha256": canonical_json_sha256(provenance),
        "array_content_sha256": {
            name: _array_content_sha256(value) for name, value in arrays.items()
        },
    }
    return metadata, arrays


def adaptive_scene_source_from_bundle(
    metadata: Mapping[str, object],
    arrays: Mapping[str, np.ndarray],
) -> AdaptiveSceneSource:
    """Load the no-pickle source bundle used by packer and dataset audit."""
    expected_metadata = {
        "schema_version",
        "scene_id",
        "view_id",
        "target_instance_id",
        "inference_matched",
        "supplied_scene_rgb_present",
        "zbuffer_winner_provenance_present",
        "target_mesh_vertices_present",
        "source_provenance",
        "source_provenance_sha256",
        "array_content_sha256",
    }
    if set(metadata) != expected_metadata:
        raise AdaptiveSceneContractError("source metadata schema mismatch")
    if metadata["schema_version"] != ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA:
        raise AdaptiveSceneContractError("source bundle schema mismatch")
    expected_arrays = {
        "instance_ids",
        "per_object_amodal_rgb8",
        "per_object_amodal_mask",
        "intrinsics_source",
        "cam2world",
        "scene_grid_to_world",
        "visible_points_xyz",
        "points_to_world",
        "visible_point_instance_id",
        "source_pixel_uv",
        "provider_valid_mask",
        "stable_point_id",
        "supplied_scene_rgb8",
        "zbuffer_winner_provenance",
        "target_mesh_vertices_world",
    }
    if set(arrays) != expected_arrays:
        raise AdaptiveSceneContractError("source bundle array schema mismatch")
    provenance = _validate_source_provenance(
        metadata["source_provenance"],
        instance_ids=np.asarray(arrays["instance_ids"]),
        supplied_scene_rgb_present=metadata["supplied_scene_rgb_present"] is True,
    )
    if canonical_json_sha256(provenance) != metadata["source_provenance_sha256"]:
        raise AdaptiveSceneContractError("source provenance hash mismatch")
    array_hashes = metadata["array_content_sha256"]
    if not isinstance(array_hashes, Mapping) or set(array_hashes) != expected_arrays:
        raise AdaptiveSceneContractError("source array digest schema mismatch")
    for name, array in arrays.items():
        if _array_content_sha256(array) != array_hashes[name]:
            raise AdaptiveSceneContractError(
                f"source array content digest mismatch: {name}"
            )
    source = AdaptiveSceneSource(
        scene_id=str(metadata["scene_id"]),
        view_id=str(metadata["view_id"]),
        target_instance_id=int(metadata["target_instance_id"]),
        instance_ids=np.asarray(arrays["instance_ids"]),
        per_object_amodal_rgb8=np.asarray(arrays["per_object_amodal_rgb8"]),
        per_object_amodal_mask=np.asarray(arrays["per_object_amodal_mask"]),
        intrinsics_source=np.asarray(arrays["intrinsics_source"]),
        cam2world=np.asarray(arrays["cam2world"]),
        scene_grid_to_world=np.asarray(arrays["scene_grid_to_world"]),
        visible_points_xyz=np.asarray(arrays["visible_points_xyz"]),
        points_to_world=np.asarray(arrays["points_to_world"]),
        visible_point_instance_id=np.asarray(
            arrays["visible_point_instance_id"]
        ),
        source_pixel_uv=np.asarray(arrays["source_pixel_uv"]),
        provider_valid_mask=np.asarray(arrays["provider_valid_mask"]),
        stable_point_id=np.asarray(arrays["stable_point_id"]),
        source_provenance=provenance,
        supplied_scene_rgb8=(
            np.asarray(arrays["supplied_scene_rgb8"])
            if metadata["supplied_scene_rgb_present"] is True
            else None
        ),
        zbuffer_winner_provenance=(
            np.asarray(arrays["zbuffer_winner_provenance"])
            if metadata["zbuffer_winner_provenance_present"] is True
            else None
        ),
        target_mesh_vertices_world=(
            np.asarray(arrays["target_mesh_vertices_world"])
            if metadata["target_mesh_vertices_present"] is True
            else None
        ),
        inference_matched=bool(metadata["inference_matched"]),
    )
    _validate_source(source)
    return source


def compute_scene_canvas_affine(
    source_height: int,
    source_width: int,
    output_height: int,
    output_width: int,
) -> np.ndarray:
    """Return one centered letterbox affine in continuous pixel-edge space."""
    for name, value in (
        ("source_height", source_height),
        ("source_width", source_width),
        ("output_height", output_height),
        ("output_width", output_width),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    scale = min(output_width / source_width, output_height / source_height)
    tx = (output_width - scale * source_width) / 2.0
    ty = (output_height - scale * source_height) / 2.0
    return np.asarray(
        [[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _warp_mask_nearest(
    source_mask: np.ndarray,
    source_to_output_affine: np.ndarray,
    output_shape: tuple[int, int],
) -> np.ndarray:
    mask = np.asarray(source_mask)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise TypeError("amodal mask must be bool [H,W]")
    affine = np.asarray(source_to_output_affine, dtype=np.float64)
    if affine.shape != (3, 3) or not np.isfinite(affine).all():
        raise ValueError("mask affine must be finite [3,3]")
    output_height, output_width = output_shape
    columns = np.arange(output_width, dtype=np.float64) + 0.5
    rows = np.arange(output_height, dtype=np.float64) + 0.5
    x, y = np.meshgrid(columns, rows, indexing="xy")
    output_h = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    source_h = output_h @ np.linalg.inv(affine).T
    source_xy = source_h[:, :2] / source_h[:, 2:3]
    source_height, source_width = mask.shape
    ndc = np.empty_like(source_xy, dtype=np.float32)
    ndc[:, 0] = 2.0 * source_xy[:, 0] / source_width - 1.0
    ndc[:, 1] = 2.0 * source_xy[:, 1] / source_height - 1.0
    sampled = F.grid_sample(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        torch.from_numpy(ndc).reshape(1, output_height, output_width, 2),
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    return np.ascontiguousarray((sampled > 0.5).numpy())


def square_crop_from_mask(
    mask: np.ndarray,
    *,
    margin_fraction_per_side: float,
    output_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute an unclamped pixel-edge square and its full→crop affine."""
    value = np.asarray(mask)
    if value.ndim != 2 or value.dtype != np.bool_:
        raise TypeError("mask must be bool [H,W]")
    rows, columns = np.nonzero(value)
    if len(rows) == 0:
        raise AdaptiveSceneContractError("target amodal mask is empty")
    if (
        not isinstance(margin_fraction_per_side, (float, int))
        or margin_fraction_per_side < 0
    ):
        raise ValueError("margin_fraction_per_side must be non-negative")
    if isinstance(output_size, bool) or not isinstance(output_size, int) or output_size <= 0:
        raise ValueError("output_size must be positive")
    left = float(columns.min())
    right = float(columns.max() + 1)
    top = float(rows.min())
    bottom = float(rows.max() + 1)
    base_side = max(right - left, bottom - top)
    side = base_side * (1.0 + 2.0 * float(margin_fraction_per_side))
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    crop = np.asarray(
        [
            center_x - side / 2.0,
            center_y - side / 2.0,
            center_x + side / 2.0,
            center_y + side / 2.0,
        ],
        dtype=np.float64,
    )
    scale = output_size / side
    affine = np.asarray(
        [
            [scale, 0.0, -scale * crop[0]],
            [0.0, scale, -scale * crop[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return crop, affine


def _validate_source(source: AdaptiveSceneSource) -> tuple[int, int, int]:
    if not isinstance(source.scene_id, str) or not source.scene_id:
        raise AdaptiveSceneContractError("scene_id must be non-empty")
    if not isinstance(source.view_id, str) or not source.view_id:
        raise AdaptiveSceneContractError("view_id must be non-empty")
    instance_ids = np.asarray(source.instance_ids)
    rgb = np.asarray(source.per_object_amodal_rgb8)
    masks = np.asarray(source.per_object_amodal_mask)
    if instance_ids.ndim != 1 or not np.issubdtype(instance_ids.dtype, np.integer):
        raise AdaptiveSceneContractError("instance_ids must be integer [I]")
    if len(np.unique(instance_ids)) != len(instance_ids):
        raise AdaptiveSceneContractError("instance_ids must be unique")
    if source.target_instance_id not in set(instance_ids.tolist()):
        raise AdaptiveSceneContractError("target_instance_id is absent")
    provenance = _validate_source_provenance(
        source.source_provenance,
        instance_ids=instance_ids,
        supplied_scene_rgb_present=source.supplied_scene_rgb8 is not None,
    )
    _validate_points_to_world(source, provenance)
    if rgb.ndim != 4 or rgb.shape[0] != len(instance_ids) or rgb.shape[-1] != 3:
        raise AdaptiveSceneContractError("per-object RGB must have shape [I,H,W,3]")
    if rgb.dtype != np.uint8:
        raise AdaptiveSceneContractError("per-object RGB must be uint8")
    if masks.shape != rgb.shape[:3] or masks.dtype != np.bool_:
        raise AdaptiveSceneContractError("per-object mask must be bool [I,H,W]")
    point_count = len(np.asarray(source.visible_points_xyz))
    expected_vectors = {
        "visible_point_instance_id": source.visible_point_instance_id,
        "provider_valid_mask": source.provider_valid_mask,
        "stable_point_id": source.stable_point_id,
    }
    for name, value in expected_vectors.items():
        if np.asarray(value).shape != (point_count,):
            raise AdaptiveSceneContractError(f"{name} must have shape [P]")
    if np.asarray(source.provider_valid_mask).dtype != np.bool_:
        raise AdaptiveSceneContractError("provider_valid_mask must be bool")
    stable = np.asarray(source.stable_point_id)
    if not np.issubdtype(stable.dtype, np.integer) or len(np.unique(stable)) != point_count:
        raise AdaptiveSceneContractError("stable_point_id must be unique integer [P]")
    if source.zbuffer_winner_provenance is not None and (
        np.asarray(source.zbuffer_winner_provenance).shape != (point_count,)
        or np.asarray(source.zbuffer_winner_provenance).dtype != np.bool_
    ):
        raise AdaptiveSceneContractError(
            "zbuffer_winner_provenance must be optional bool [P]"
        )
    if not isinstance(source.inference_matched, bool):
        raise AdaptiveSceneContractError("source inference_matched must be bool")
    return len(instance_ids), rgb.shape[1], rgb.shape[2]


def replay_visible_point_zbuffer(
    *,
    points_world: np.ndarray,
    point_instance_id: np.ndarray,
    stable_point_id: np.ndarray,
    provider_valid_mask: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    target_instance_id: int,
    target_amodal_mask: np.ndarray,
    image_shape: tuple[int, int],
    supplied_winner_provenance: Optional[np.ndarray],
) -> VisiblePointReplay:
    """Project points and replay nearest-depth/stable-ID visibility per pixel."""
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise AdaptiveSceneContractError("points_world must be finite [P,3]")
    count = len(points)
    ids = np.asarray(point_instance_id)
    stable = np.asarray(stable_point_id)
    provider = np.asarray(provider_valid_mask)
    if ids.shape != (count,) or stable.shape != (count,) or provider.shape != (count,):
        raise AdaptiveSceneContractError("point metadata length mismatch")
    if provider.dtype != np.bool_:
        raise AdaptiveSceneContractError("provider_valid_mask must be bool")
    camera = np.asarray(cam2world, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    point_h = np.concatenate(
        [points, np.ones((count, 1), dtype=np.float64)], axis=1
    )
    camera_points = (point_h @ np.linalg.inv(camera).T)[:, :3]
    depth = -camera_points[:, 2]
    safe = np.where(depth > 0, depth, 1.0)
    pixels = np.empty((count, 2), dtype=np.float64)
    pixels[:, 0] = k[0, 0] * camera_points[:, 0] / safe + k[0, 2]
    pixels[:, 1] = -k[1, 1] * camera_points[:, 1] / safe + k[1, 2]
    height, width = image_shape
    columns = np.floor(pixels[:, 0]).astype(np.int64)
    rows = np.floor(pixels[:, 1]).astype(np.int64)
    in_camera = (
        provider
        & np.isfinite(pixels).all(axis=1)
        & np.isfinite(depth)
        & (depth > 0)
        & (columns >= 0)
        & (columns < width)
        & (rows >= 0)
        & (rows < height)
    )
    winner = np.zeros(count, dtype=np.bool_)
    winner_by_pixel = np.full((height, width), -1, dtype=np.int64)
    valid_indices = np.flatnonzero(in_camera)
    order = np.lexsort(
        (
            stable[valid_indices].astype(np.int64, copy=False),
            depth[valid_indices],
            columns[valid_indices],
            rows[valid_indices],
        )
    )
    for index in valid_indices[order]:
        row = rows[index]
        column = columns[index]
        if winner_by_pixel[row, column] < 0:
            winner[index] = True
            winner_by_pixel[row, column] = int(stable[index])
    if supplied_winner_provenance is not None and not np.array_equal(
        winner, np.asarray(supplied_winner_provenance)
    ):
        raise AdaptiveSceneContractError(
            "visible-point z-buffer provenance differs from deterministic replay"
        )
    target_winner = winner & (ids == target_instance_id)
    mask_support = np.zeros(count, dtype=np.bool_)
    valid_pixel = in_camera
    mask_support[valid_pixel] = target_amodal_mask[
        rows[valid_pixel], columns[valid_pixel]
    ]
    roi_valid = target_winner & provider & mask_support
    return VisiblePointReplay(
        points_world=np.ascontiguousarray(points),
        camera_points=np.ascontiguousarray(camera_points),
        projected_pixels_uv=np.ascontiguousarray(pixels),
        planar_depth=np.ascontiguousarray(depth),
        in_camera_mask=np.ascontiguousarray(in_camera),
        zbuffer_winner_mask=np.ascontiguousarray(winner),
        target_winner_mask=np.ascontiguousarray(target_winner),
        roi_valid_support_mask=np.ascontiguousarray(roi_valid),
        pixel_rows=np.ascontiguousarray(rows),
        pixel_columns=np.ascontiguousarray(columns),
        winner_stable_id_by_pixel=winner_by_pixel,
        provenance_mode=(
            "supplied-and-replayed-v1"
            if supplied_winner_provenance is not None
            else "generated-by-visible-point-replay-v1"
        ),
    )


def _scene_rgb_from_points(
    *,
    rgb_by_instance: np.ndarray,
    instance_ids: np.ndarray,
    replay: VisiblePointReplay,
    point_instance_id: np.ndarray,
    expected_scene_support: np.ndarray,
    background_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, float, int, int]:
    height, width = replay.winner_stable_id_by_pixel.shape
    scene = np.empty((height, width, 3), dtype=np.uint8)
    scene[...] = np.asarray(background_rgb, dtype=np.uint8)
    instance_to_index = {
        int(instance_id): index for index, instance_id in enumerate(instance_ids)
    }
    winner_indices = np.flatnonzero(replay.zbuffer_winner_mask)
    expected = np.asarray(expected_scene_support)
    if expected.shape != (height, width) or expected.dtype != np.bool_:
        raise AdaptiveSceneContractError(
            "expected scene RGB support must be bool [H,W]"
        )
    expected_count = int(expected.sum())
    if expected_count == 0:
        raise AdaptiveSceneContractError("scene RGB expected support is empty")
    covered_pixels = np.zeros((height, width), dtype=np.bool_)
    for point_index in winner_indices:
        instance_id = int(point_instance_id[point_index])
        if instance_id not in instance_to_index:
            raise AdaptiveSceneContractError(
                f"visible point references unknown instance {instance_id}"
            )
        row = int(replay.pixel_rows[point_index])
        column = int(replay.pixel_columns[point_index])
        scene[row, column] = rgb_by_instance[
            instance_to_index[instance_id], row, column
        ]
        covered_pixels[row, column] = True
    covered = int((covered_pixels & expected).sum())
    coverage = covered / expected_count
    return np.ascontiguousarray(scene), float(coverage), covered, expected_count


def _mesh_audit(
    vertices_world: Optional[np.ndarray],
    world_to_local: np.ndarray,
) -> dict[str, object]:
    if vertices_world is None:
        return {
            "available": False,
            "vertex_count": 0,
            "inside_count": 0,
            "out_of_cube_fraction": None,
            "used_for_roi_or_acceptance": False,
        }
    vertices = np.asarray(vertices_world, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise AdaptiveSceneContractError("target mesh vertices must be finite [V,3]")
    homogeneous = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
    )
    local = (homogeneous @ world_to_local.T)[:, :3]
    inside = (np.abs(local) <= 0.5).all(axis=1)
    return {
        "available": True,
        "vertex_count": int(len(vertices)),
        "inside_count": int(inside.sum()),
        "out_of_cube_fraction": float(1.0 - inside.mean()) if len(vertices) else 0.0,
        "used_for_roi_or_acceptance": False,
    }


def prepare_adaptive_scene_conditioning(
    source: AdaptiveSceneSource,
    run_contract: AdaptiveSceneRunContract,
) -> PreparedAdaptiveSceneConditioning:
    """Prepare one sample with the exact helper shared by all entry paths."""
    if not isinstance(source, AdaptiveSceneSource):
        raise TypeError("source must be AdaptiveSceneSource")
    if not isinstance(run_contract, AdaptiveSceneRunContract):
        raise TypeError("run_contract must be AdaptiveSceneRunContract")
    instance_count, source_height, source_width = _validate_source(source)
    if source.inference_matched != run_contract.inference_matched:
        raise AdaptiveSceneContractError("source/run inference_matched mismatch")
    if (
        source.source_provenance["source_artifact_profile"]
        != run_contract.source_artifact_profile
    ):
        raise AdaptiveSceneContractError(
            "source/run source_artifact_profile mismatch"
        )
    output_shape = (
        run_contract.scene_image_height,
        run_contract.scene_image_width,
    )
    a_scene = compute_scene_canvas_affine(
        source_height,
        source_width,
        *output_shape,
    )
    k_scene = a_scene @ np.asarray(source.intrinsics_source, dtype=np.float64)
    processed_rgb = np.stack(
        [
            warp_scene_roi_rgb8(image, a_scene, output_shape)
            for image in np.asarray(source.per_object_amodal_rgb8)
        ],
        axis=0,
    )
    processed_masks = np.stack(
        [
            _warp_mask_nearest(mask, a_scene, output_shape)
            for mask in np.asarray(source.per_object_amodal_mask)
        ],
        axis=0,
    )
    background = np.asarray(run_contract.background_rgb, dtype=np.uint8)
    processed_rgb = np.where(
        processed_masks[..., None],
        processed_rgb,
        background[None, None, None, :],
    ).astype(np.uint8, copy=False)
    instance_ids = np.asarray(source.instance_ids)
    target_index = int(np.flatnonzero(instance_ids == source.target_instance_id)[0])
    target_mask = processed_masks[target_index]
    crop_box, a_crop = square_crop_from_mask(
        target_mask,
        margin_fraction_per_side=run_contract.crop_margin_fraction_per_side,
        output_size=run_contract.crop_image_size,
    )
    crop_rgb = warp_scene_roi_rgb8(
        processed_rgb[target_index], a_crop, run_contract.crop_image_size
    )
    k_crop = a_crop @ k_scene

    points_xyz = np.asarray(source.visible_points_xyz, dtype=np.float64)
    points_to_world = np.asarray(source.points_to_world, dtype=np.float64)
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3 or not np.isfinite(points_xyz).all():
        raise AdaptiveSceneContractError("visible_points_xyz must be finite [P,3]")
    if points_to_world.shape != (4, 4) or not np.isfinite(points_to_world).all():
        raise AdaptiveSceneContractError("points_to_world must be finite [4,4]")
    point_h = np.concatenate(
        [points_xyz, np.ones((len(points_xyz), 1), dtype=np.float64)], axis=1
    )
    world_h = point_h @ points_to_world.T
    if (np.abs(world_h[:, 3]) <= 1e-12).any():
        raise AdaptiveSceneContractError("points_to_world produced invalid homogeneous w")
    points_world = world_h[:, :3] / world_h[:, 3:4]
    source_pixels = np.asarray(source.source_pixel_uv, dtype=np.float64)
    if source_pixels.shape != (len(points_world), 2) or not np.isfinite(source_pixels).all():
        raise AdaptiveSceneContractError("source_pixel_uv must be finite [P,2]")
    source_pixel_h = np.concatenate(
        [source_pixels, np.ones((len(source_pixels), 1), dtype=np.float64)], axis=1
    )
    scene_pixel_h = source_pixel_h @ a_scene.T
    scene_pixels = scene_pixel_h[:, :2] / scene_pixel_h[:, 2:3]
    replay = replay_visible_point_zbuffer(
        points_world=points_world,
        point_instance_id=np.asarray(source.visible_point_instance_id),
        stable_point_id=np.asarray(source.stable_point_id),
        provider_valid_mask=np.asarray(source.provider_valid_mask),
        intrinsics=k_scene,
        cam2world=np.asarray(source.cam2world, dtype=np.float64),
        target_instance_id=source.target_instance_id,
        target_amodal_mask=target_mask,
        image_shape=output_shape,
        supplied_winner_provenance=source.zbuffer_winner_provenance,
    )
    if not np.allclose(
        replay.projected_pixels_uv, scene_pixels, rtol=0.0, atol=1e-4
    ):
        raise AdaptiveSceneContractError(
            "visible point source pixels do not match camera after A_scene"
        )
    winner_indices = np.flatnonzero(replay.zbuffer_winner_mask)
    instance_to_index = {
        int(instance_id): index for index, instance_id in enumerate(instance_ids)
    }
    for point_index in winner_indices:
        instance_id = int(source.visible_point_instance_id[point_index])
        if instance_id not in instance_to_index:
            raise AdaptiveSceneContractError(
                f"visible point references unknown instance {instance_id}"
            )
        row = int(replay.pixel_rows[point_index])
        column = int(replay.pixel_columns[point_index])
        if not processed_masks[instance_to_index[instance_id], row, column]:
            raise AdaptiveSceneContractError(
                "visible z-buffer winner lies outside its per-object amodal mask"
            )

    supplied_scene = source.supplied_scene_rgb8
    if supplied_scene is not None:
        if run_contract.scene_rgb_mode == "pointcloud-amodal-composite-v1":
            raise AdaptiveSceneContractError("run contract forbids supplied scene RGB")
        supplied = np.asarray(supplied_scene)
        if supplied.shape != (source_height, source_width, 3) or supplied.dtype != np.uint8:
            raise AdaptiveSceneContractError("supplied scene RGB must match source canvas")
        scene_rgb = warp_scene_roi_rgb8(supplied, a_scene, output_shape)
        scene_rgb_source = "supplied-full-scene-rgb-v1"
        coverage = 1.0
        coverage_covered_pixels = output_shape[0] * output_shape[1]
        coverage_expected_pixels = coverage_covered_pixels
        coverage_denominator = "supplied-canvas-v1"
    else:
        if run_contract.scene_rgb_mode == "supplied-full-scene-rgb-v1":
            raise AdaptiveSceneContractError("run contract requires supplied scene RGB")
        (
            scene_rgb,
            coverage,
            coverage_covered_pixels,
            coverage_expected_pixels,
        ) = _scene_rgb_from_points(
            rgb_by_instance=processed_rgb,
            instance_ids=instance_ids,
            replay=replay,
            point_instance_id=np.asarray(source.visible_point_instance_id),
            expected_scene_support=processed_masks.any(axis=0),
            background_rgb=run_contract.background_rgb,
        )
        scene_rgb_source = "pointcloud-amodal-composite-v1"
        coverage_denominator = "union-of-processed-amodal-masks-v1"
    if coverage < run_contract.minimum_scene_rgb_coverage:
        raise AdaptiveSceneContractError(
            f"scene RGB coverage {coverage:.6f} is below the sealed threshold"
        )

    if isinstance(
        run_contract,
        CameraAlignedVisibleClampedAdaptiveSceneRunContract,
    ):
        source_camera = np.asarray(source.cam2world, dtype=np.float64)
        source_scene_grid = np.asarray(
            source.scene_grid_to_world, dtype=np.float64
        )
        if not np.array_equal(source_scene_grid, source_camera):
            raise AdaptiveSceneContractError(
                "camera-aligned V4 requires scene_grid_to_world == cam2world"
            )

    geometry_kwargs = dict(
        intrinsics=k_scene,
        cam2world=np.asarray(source.cam2world, dtype=np.float64),
        scene_grid_to_world=np.asarray(source.scene_grid_to_world, dtype=np.float64),
        crop_box_full=crop_box,
        image_resolution=output_shape,
        visible_points_world=points_world,
        source_pixel_uv=replay.projected_pixels_uv,
        stable_point_id=np.asarray(source.stable_point_id),
        target_winners=replay.target_winner_mask,
        roi_valid_support=replay.roi_valid_support_mask,
        roi_side_multiplier=run_contract.roi_side_multiplier,
        min_roi_side_world=run_contract.min_roi_side_world,
        max_roi_side_world=run_contract.max_roi_side_world,
        outlier_filter_mode=run_contract.outlier_filter_mode,
        outlier_mad_threshold=run_contract.outlier_mad_threshold,
        z_start_quantile=run_contract.z_start_quantile,
        quantile_method=run_contract.quantile_method,
        minimum_roi_valid_support=run_contract.minimum_roi_valid_support,
        minimum_post_filter_support=run_contract.minimum_post_filter_support,
        minimum_containment_inliers=run_contract.minimum_containment_inliers,
        visible_point_containment_tolerance=(
            run_contract.visible_point_containment_tolerance
        ),
        frustum_audit_epsilon_world=run_contract.frustum_audit_epsilon_world,
        frustum_audit_epsilon_pixels=run_contract.frustum_audit_epsilon_pixels,
    )
    if isinstance(run_contract, VisibleClampedAdaptiveSceneRunContract):
        geometry_kwargs.update(
            visible_support_padding_cells=(
                run_contract.visible_support_padding_cells
            ),
            side_tolerance_world=run_contract.side_tolerance_world,
            front_tolerance_world=run_contract.front_tolerance_world,
        )
    geometry = compute_adaptive_scene_geometry(**geometry_kwargs)

    depth_image = np.zeros(output_shape, dtype=np.float32)
    support_image = np.zeros(output_shape, dtype=np.bool_)
    valid_indices = np.flatnonzero(replay.roi_valid_support_mask)
    depth_image[
        replay.pixel_rows[valid_indices], replay.pixel_columns[valid_indices]
    ] = replay.planar_depth[valid_indices].astype(np.float32)
    support_image[
        replay.pixel_rows[valid_indices], replay.pixel_columns[valid_indices]
    ] = True
    field = compute_depth_aware_field(
        torch.from_numpy(depth_image)[None, None],
        geometry.projection,
        depth_band_radius=run_contract.depth_band_radius,
        boundary_tolerance=run_contract.depth_boundary_tolerance,
        cosine_epsilon=run_contract.cosine_epsilon,
    )
    sampled_depth = field.sampled_depth[0].numpy()
    target_support_mask = sampled_depth > 0

    node_pixels = geometry.original_pixels_uv.numpy().astype(np.float64)
    full_h = np.concatenate(
        [node_pixels, np.ones((len(node_pixels), 1), dtype=np.float64)], axis=1
    )
    crop_from_full_h = full_h @ a_crop.T
    crop_from_full = crop_from_full_h[:, :2] / crop_from_full_h[:, 2:3]
    camera_points = geometry.camera_points.numpy().astype(np.float64)
    node_depth = -camera_points[:, 2]
    safe_depth = np.where(node_depth > 0, node_depth, 1.0)
    crop_direct = np.empty_like(crop_from_full)
    crop_direct[:, 0] = k_crop[0, 0] * camera_points[:, 0] / safe_depth + k_crop[0, 2]
    crop_direct[:, 1] = -k_crop[1, 1] * camera_points[:, 1] / safe_depth + k_crop[1, 2]
    reprojection_error = np.linalg.norm(crop_from_full - crop_direct, axis=1)
    matrix_error = float(np.abs(k_crop - a_crop @ k_scene).max())
    if matrix_error > run_contract.crop_matrix_tolerance:
        raise AdaptiveSceneContractError("K_crop != A_crop @ K_scene")
    if float(reprojection_error.max(initial=0.0)) > run_contract.projection_tolerance_pixels:
        raise AdaptiveSceneContractError("full/crop projection sync tolerance exceeded")

    mesh_audit = _mesh_audit(
        source.target_mesh_vertices_world,
        geometry.world_to_local.numpy().astype(np.float64),
    )
    logical_key = f"{source.scene_id}/{source.view_id}/{source.target_instance_id}"
    receipt = {
        "schema_version": ADAPTIVE_SCENE_SOURCE_BUNDLE_SCHEMA,
        "logical_key": logical_key,
        "run_contract_sha256": run_contract.sha256,
        "scene_rgb_source": scene_rgb_source,
        "scene_rgb_coverage": coverage,
        "scene_rgb_coverage_policy": run_contract.scene_rgb_coverage_policy,
        "scene_rgb_coverage_denominator": coverage_denominator,
        "scene_rgb_covered_pixels": coverage_covered_pixels,
        "scene_rgb_expected_pixels": coverage_expected_pixels,
        "zbuffer_provenance_mode": replay.provenance_mode,
        "stable_point_id_policy": run_contract.stable_point_id_policy,
        "source_provenance_sha256": canonical_json_sha256(
            _validate_source_provenance(
                source.source_provenance,
                instance_ids=np.asarray(source.instance_ids),
                supplied_scene_rgb_present=source.supplied_scene_rgb8 is not None,
            )
        ),
        "point_provider_identity": source.source_provenance[
            "point_provider_identity"
        ],
        "point_frame": source.source_provenance["point_frame"],
        "point_unit_to_world_scale": source.source_provenance[
            "point_unit_to_world_scale"
        ],
        "camera_convention": source.source_provenance["camera_convention"],
        "distortion_model": source.source_provenance["distortion_model"],
        "scene_bounds_membership_policy": source.source_provenance[
            "scene_bounds_membership_policy"
        ],
        "quantile_identity": dict(geometry.support_partition.quantile_identity),
        "support_category_counts_schema": (
            run_contract.support_category_counts_schema
        ),
        "support_category_counts": geometry.support_category_counts.tolist(),
        "frustum_audit": {
            "schema_version": geometry.frustum_overlap_audit.schema_version,
            "halfspace_names": list(
                geometry.frustum_overlap_audit.halfspace_names
            ),
            "halfspace_convention": run_contract.frustum_halfspace_convention,
            "epsilon_world": run_contract.frustum_audit_epsilon_world,
            "epsilon_pixels": run_contract.frustum_audit_epsilon_pixels,
            "corner_inside_count": (
                geometry.frustum_overlap_audit.corner_inside_count
            ),
            "corner_total_count": (
                geometry.frustum_overlap_audit.corner_total_count
            ),
            "node_inside_count": geometry.frustum_overlap_audit.node_inside_count,
            "node_total_count": geometry.frustum_overlap_audit.node_total_count,
            "max_signed_lateral_violation_pixels": (
                geometry.frustum_overlap_audit.max_signed_lateral_violation_pixels.tolist()
            ),
            "max_signed_violation_world": (
                geometry.frustum_overlap_audit.max_signed_violation_world.tolist()
            ),
            "max_lateral_overhang_pixels": (
                geometry.frustum_overlap_audit.max_lateral_overhang_pixels
            ),
            "max_lateral_overhang_world": (
                geometry.frustum_overlap_audit.max_lateral_overhang_world
            ),
        },
        "mesh_audit": dict(mesh_audit),
        "inference_matched": source.inference_matched,
    }
    if isinstance(run_contract, VisibleClampedAdaptiveSceneRunContract):
        solution = geometry.visible_clamped_cube_solution
        if solution is None or geometry.front_slack_world is None:
            raise RuntimeError("v3 geometry did not return its sealed audit")
        receipt["visible_clamped_geometry"] = {
            **dict(solution.receipt()),
            "front_policy": run_contract.front_policy,
            "front_tolerance_world": run_contract.front_tolerance_world,
            "front_slack_world": float(geometry.front_slack_world.item()),
        }
    if isinstance(
        run_contract,
        CameraAlignedVisibleClampedAdaptiveSceneRunContract,
    ):
        camera_from_local = np.linalg.inv(
            np.asarray(source.cam2world, dtype=np.float64)
        ) @ geometry.local_to_world.numpy().astype(np.float64)
        scene_from_local = np.linalg.inv(
            np.asarray(source.scene_grid_to_world, dtype=np.float64)
        ) @ geometry.local_to_world.numpy().astype(np.float64)
        side = float(geometry.roi_side_world.item())
        normalized_basis = camera_from_local[:3, :3] / side
        basis_error = float(np.abs(normalized_basis - np.eye(3)).max())
        shared_transform_error = float(
            np.abs(camera_from_local - scene_from_local).max()
        )
        if basis_error > 1e-12 or shared_transform_error != 0.0:
            raise AdaptiveSceneContractError(
                "camera-aligned high-resolution/R16 transform invariant failed"
            )
        receipt["camera_aligned_geometry"] = {
            "scene_frame_policy": run_contract.scene_frame_policy,
            "scene_grid_to_world_policy": (
                run_contract.scene_grid_to_world_policy
            ),
            "high_resolution_rayfill_frame_policy": (
                run_contract.high_resolution_rayfill_frame_policy
            ),
            "r16_basis_policy": run_contract.r16_basis_policy,
            "camera_local_r16_basis_max_abs_error": basis_error,
            "high_res_r16_transform_max_abs_error": shared_transform_error,
            "camera_from_local": camera_from_local.tolist(),
        }
    receipt = {**receipt, "receipt_sha256": canonical_json_sha256(receipt)}
    return PreparedAdaptiveSceneConditioning(
        logical_key=logical_key,
        run_contract_sha256=run_contract.sha256,
        scene_rgb8=np.ascontiguousarray(scene_rgb),
        crop_rgb8=np.ascontiguousarray(crop_rgb),
        target_mask_scene=np.ascontiguousarray(target_mask),
        conditioning_depth_planar_world=depth_image,
        target_visible_support=support_image,
        a_scene=a_scene,
        k_scene=k_scene,
        crop_box_full=crop_box,
        a_crop_full_to_output=a_crop,
        k_crop_audit=k_crop,
        geometry=geometry,
        point_replay=replay,
        depth_valid_mask=np.ascontiguousarray(
            field.depth_valid_mask[0, :, 0].numpy()
        ),
        sampled_depth=np.ascontiguousarray(sampled_depth),
        delta_cells=np.ascontiguousarray(field.delta_cells[0].numpy()),
        target_support_mask=np.ascontiguousarray(target_support_mask),
        reprojection_error_pixels=np.ascontiguousarray(reprojection_error),
        mesh_audit=mesh_audit,
        receipt=receipt,
    )


__all__ = [
    "AdaptiveSceneSource",
    "PreparedAdaptiveSceneConditioning",
    "VisiblePointReplay",
    "adaptive_scene_source_from_bundle",
    "adaptive_scene_source_to_bundle",
    "compute_scene_canvas_affine",
    "prepare_adaptive_scene_conditioning",
    "replay_visible_point_zbuffer",
    "square_crop_from_mask",
    "verify_source_artifact_bytes",
]
