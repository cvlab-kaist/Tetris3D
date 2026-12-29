"""Public live adapter for occluded-image to amodal SS conditioning.

The adapter deliberately shares the training crop, visible-depth cube, mask
warp, DINO forward, query sampling, and seven-key condition builder.  It does
not require a target mesh because that mesh does not exist before generation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..modules.spatial_control import (
    FEATURE_DIMENSION,
    GLOBAL_TOKEN_COUNT,
    SCENE_PATCH_GRID_SIZE,
    ProjectionGeometry,
    SpatialControlSpec,
    build_spatial_control_condition_with_field,
)
from ..utils.occluded_amodal_conditioning import (
    MIN_TARGET_VISIBLE_SUPPORT,
    OccludedDinoInputs,
    PixelRoles,
    build_occluded_dino_inputs,
    derive_pixel_roles,
    make_pair_key,
    patch_valid_fraction,
    sample_query_valid_weight,
)
from ..utils.occluded_amodal_geometry import (
    OccludedAmodalPairGeometryError,
    build_visible_derived_pair_geometry,
)
from ..utils.preoccupied_surface import SurfaceMesh
from .contracts import SpatialInferenceSpec
from .dino_features import DinoFeatureProvider, build_masked_crop_context


LIVE_REQUEST_SCHEMA = "live-occluded-amodal-request-v1"
LIVE_PREPARED_SCHEMA = "live-occluded-amodal-prepared-v2"
LIVE_CONDITION_SCHEMA = "live-occluded-amodal-condition-v2"


class OccludedAmodalLiveInferenceError(RuntimeError):
    """Stable fail-closed error for malformed or incompatible live input."""


def _array_identity(value: np.ndarray) -> dict[str, object]:
    array = np.ascontiguousarray(value)
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _canonical_array(
    value: object,
    *,
    name: str,
    dtype: np.dtype,
    ndim: int,
) -> np.ndarray:
    source = np.asarray(value)
    if source.ndim != ndim:
        raise OccludedAmodalLiveInferenceError(
            f"{name} must have {ndim} dimensions"
        )
    if name == "segmentation":
        if source.dtype.kind not in "iu" or source.dtype.kind == "b":
            raise OccludedAmodalLiveInferenceError(
                "segmentation must be an integer raster"
            )
        if source.size and (
            int(source.min()) < 0 or int(source.max()) > np.iinfo(np.int32).max
        ):
            raise OccludedAmodalLiveInferenceError(
                "segmentation IDs must fit non-negative int32"
            )
    elif source.dtype != dtype:
        raise OccludedAmodalLiveInferenceError(
            f"{name} must have exact dtype {dtype.name}"
        )
    result = np.ascontiguousarray(source, dtype=dtype.newbyteorder("<")).copy()
    result.flags.writeable = False
    return result


def _positive_ids(values: Iterable[int], *, name: str) -> tuple[int, ...]:
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise OccludedAmodalLiveInferenceError(
                f"{name} must contain integers"
            )
        integer = int(value)
        if integer <= 0:
            raise OccludedAmodalLiveInferenceError(
                f"{name} must contain positive IDs"
            )
        result.append(integer)
    if len(result) != len(set(result)):
        raise OccludedAmodalLiveInferenceError(f"{name} contains duplicates")
    return tuple(sorted(result))


@dataclass(frozen=True)
class LiveOccludedAmodalMesh:
    """One content-bound world-space scene mesh used for context occupancy."""

    instance_id: int
    vertices_world: np.ndarray
    faces: np.ndarray
    identity: Mapping[str, object]

    @classmethod
    def create(
        cls,
        *,
        instance_id: int,
        vertices_world: np.ndarray,
        faces: np.ndarray,
    ) -> "LiveOccludedAmodalMesh":
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise OccludedAmodalLiveInferenceError(
                "mesh instance_id must be an integer"
            )
        if instance_id <= 0:
            raise OccludedAmodalLiveInferenceError(
                "mesh instance_id must be positive"
            )
        vertices = np.asarray(vertices_world)
        triangles = np.asarray(faces)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or vertices.dtype.kind != "f"
            or not np.isfinite(vertices).all()
        ):
            raise OccludedAmodalLiveInferenceError(
                "mesh vertices must be finite floating [V,3]"
            )
        if (
            triangles.ndim != 2
            or triangles.shape[1] != 3
            or len(triangles) == 0
            or triangles.dtype.kind not in "iu"
            or int(triangles.min()) < 0
            or int(triangles.max()) >= len(vertices)
        ):
            raise OccludedAmodalLiveInferenceError(
                "mesh faces must be valid integer triangles"
            )
        vertices = np.ascontiguousarray(vertices, dtype="<f8").copy()
        triangles = np.ascontiguousarray(triangles, dtype="<i8").copy()
        vertices.flags.writeable = False
        triangles.flags.writeable = False
        identity = {
            "instance_id": int(instance_id),
            "vertices": _array_identity(vertices),
            "faces": _array_identity(triangles),
        }
        return cls(int(instance_id), vertices, triangles, identity)

    def validate(self) -> None:
        current = {
            "instance_id": self.instance_id,
            "vertices": _array_identity(self.vertices_world),
            "faces": _array_identity(self.faces),
        }
        if current != dict(self.identity):
            raise OccludedAmodalLiveInferenceError(
                f"scene mesh {self.instance_id} changed after request sealing"
            )


@dataclass(frozen=True)
class OccludedAmodalLiveRequest:
    """Copied, hash-bound live raster/camera/mesh inputs."""

    schema_version: str
    scene_id: str
    object_id: str
    view_index: int
    scene_rgb: np.ndarray
    segmentation: np.ndarray
    metric_depth: np.ndarray
    intrinsics: np.ndarray
    cam2world: np.ndarray
    target_instance_id: int
    instance_inventory: tuple[int, ...]
    void_ids: tuple[int, ...]
    scene_meshes: tuple[LiveOccludedAmodalMesh, ...]
    array_identities: Mapping[str, Mapping[str, object]]
    request_sha256: str

    @property
    def pair_key(self) -> str:
        return make_pair_key(self.scene_id, self.object_id, self.view_index)

    def validated_arrays(self) -> dict[str, np.ndarray]:
        """Re-hash every in-memory input immediately before preparation."""
        if self.schema_version != LIVE_REQUEST_SCHEMA:
            raise OccludedAmodalLiveInferenceError(
                "live request schema version is invalid"
            )
        _ = self.pair_key
        if (
            self.instance_inventory
            != _positive_ids(
                self.instance_inventory, name="instance_inventory"
            )
            or self.void_ids != _positive_ids(self.void_ids, name="void_ids")
            or self.target_instance_id not in self.instance_inventory
            or bool(set(self.instance_inventory) & set(self.void_ids))
        ):
            raise OccludedAmodalLiveInferenceError(
                "live request instance inventory is invalid"
            )
        arrays = {
            "scene_rgb": self.scene_rgb,
            "segmentation": self.segmentation,
            "metric_depth": self.metric_depth,
            "intrinsics": self.intrinsics,
            "cam2world": self.cam2world,
        }
        if set(self.array_identities) != set(arrays):
            raise OccludedAmodalLiveInferenceError(
                "live request array identity field set is invalid"
            )
        rgb, labels, depth = (
            arrays["scene_rgb"],
            arrays["segmentation"],
            arrays["metric_depth"],
        )
        k, camera = arrays["intrinsics"], arrays["cam2world"]
        exact_arrays = (
            rgb.dtype == np.dtype("uint8")
            and rgb.ndim == 3
            and rgb.shape[2:] == (3,)
            and labels.dtype == np.dtype("<i4")
            and labels.shape == rgb.shape[:2]
            and depth.dtype == np.dtype("<f4")
            and depth.shape == rgb.shape[:2]
            and k.dtype == np.dtype("<f8")
            and k.shape == (3, 3)
            and camera.dtype == np.dtype("<f8")
            and camera.shape == (4, 4)
            and all(value.flags.c_contiguous for value in arrays.values())
            and all(not value.flags.writeable for value in arrays.values())
        )
        if not exact_arrays:
            raise OccludedAmodalLiveInferenceError(
                "live request arrays are not canonical immutable tensors"
            )
        if (
            (labels.size and int(labels.min()) < 0)
            or bool(np.isinf(depth).any())
            or bool((depth[np.isfinite(depth)] < 0).any())
            or not np.isfinite(k).all()
            or not np.isfinite(camera).all()
        ):
            raise OccludedAmodalLiveInferenceError(
                "live request arrays contain invalid numeric values"
            )
        rotation = camera[:3, :3]
        if (
            not np.array_equal(k[2], np.asarray([0.0, 0.0, 1.0]))
            or k[0, 1] != 0.0
            or k[1, 0] != 0.0
            or k[0, 0] <= 0.0
            or k[1, 1] <= 0.0
            or not np.array_equal(
                camera[3], np.asarray([0.0, 0.0, 0.0, 1.0])
            )
            or not np.allclose(
                rotation.T @ rotation,
                np.eye(3),
                rtol=0.0,
                atol=1e-8,
            )
            or not np.isclose(
                np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-8
            )
        ):
            raise OccludedAmodalLiveInferenceError(
                "live request camera contract is invalid"
            )
        if any(
            not isinstance(mesh, LiveOccludedAmodalMesh)
            for mesh in self.scene_meshes
        ):
            raise OccludedAmodalLiveInferenceError(
                "live request mesh inventory is invalid"
            )
        mesh_ids = tuple(mesh.instance_id for mesh in self.scene_meshes)
        if (
            len(mesh_ids) != len(set(mesh_ids))
            or set(mesh_ids) - set(self.instance_inventory)
            or (set(self.instance_inventory) - {self.target_instance_id})
            - set(mesh_ids)
        ):
            raise OccludedAmodalLiveInferenceError(
                "live request mesh inventory is invalid"
            )
        current = {name: _array_identity(value) for name, value in arrays.items()}
        if current != {
            name: dict(value) for name, value in self.array_identities.items()
        }:
            raise OccludedAmodalLiveInferenceError(
                "live request array changed after content binding"
            )
        for mesh in self.scene_meshes:
            mesh.validate()
        if _request_digest(self, current) != self.request_sha256:
            raise OccludedAmodalLiveInferenceError(
                "live request identity changed after sealing"
            )
        return arrays


def _request_digest(
    request: OccludedAmodalLiveRequest,
    array_identities: Mapping[str, Mapping[str, object]],
) -> str:
    value = {
        "schema_version": request.schema_version,
        "scene_id": request.scene_id,
        "object_id": request.object_id,
        "view_index": request.view_index,
        "target_instance_id": request.target_instance_id,
        "instance_inventory": list(request.instance_inventory),
        "void_ids": list(request.void_ids),
        "array_identities": {
            key: dict(value) for key, value in array_identities.items()
        },
        "scene_mesh_identities": [dict(mesh.identity) for mesh in request.scene_meshes],
    }
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def create_occluded_amodal_live_request(
    *,
    scene_id: str,
    object_id: str,
    view_index: int,
    scene_rgb: np.ndarray,
    segmentation: np.ndarray,
    metric_depth: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    target_instance_id: int,
    instance_inventory: Iterable[int],
    scene_meshes: Sequence[LiveOccludedAmodalMesh] = (),
    void_ids: Iterable[int] = (),
) -> OccludedAmodalLiveRequest:
    """Copy and seal one live request without reading a target/amodal image."""
    rgb = _canonical_array(
        scene_rgb, name="scene_rgb", dtype=np.dtype(np.uint8), ndim=3
    )
    if rgb.shape[2:] != (3,):
        raise OccludedAmodalLiveInferenceError(
            "scene_rgb must have shape [H,W,3]"
        )
    labels = _canonical_array(
        segmentation,
        name="segmentation",
        dtype=np.dtype(np.int32),
        ndim=2,
    )
    depth = _canonical_array(
        metric_depth,
        name="metric_depth",
        dtype=np.dtype(np.float32),
        ndim=2,
    )
    k = _canonical_array(
        intrinsics, name="intrinsics", dtype=np.dtype(np.float64), ndim=2
    )
    camera = _canonical_array(
        cam2world, name="cam2world", dtype=np.dtype(np.float64), ndim=2
    )
    if labels.shape != rgb.shape[:2] or depth.shape != rgb.shape[:2]:
        raise OccludedAmodalLiveInferenceError(
            "RGB, segmentation, and depth must share one pixel lattice"
        )
    if k.shape != (3, 3) or camera.shape != (4, 4):
        raise OccludedAmodalLiveInferenceError(
            "camera matrices must have shapes [3,3] and [4,4]"
        )
    if not np.isfinite(k).all() or not np.isfinite(camera).all():
        raise OccludedAmodalLiveInferenceError("camera matrices must be finite")
    if (
        not np.array_equal(k[2], np.asarray([0.0, 0.0, 1.0]))
        or k[0, 1] != 0.0
        or k[1, 0] != 0.0
        or k[0, 0] <= 0.0
        or k[1, 1] <= 0.0
    ):
        raise OccludedAmodalLiveInferenceError(
            "intrinsics must be positive-focal, zero-skew pinhole K"
        )
    if not np.array_equal(camera[3], np.asarray([0.0, 0.0, 0.0, 1.0])):
        raise OccludedAmodalLiveInferenceError(
            "cam2world must be an affine transform"
        )
    rotation = camera[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-8):
        raise OccludedAmodalLiveInferenceError(
            "cam2world rotation must be orthonormal"
        )
    if not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-8):
        raise OccludedAmodalLiveInferenceError(
            "cam2world rotation must be right-handed"
        )
    if bool(np.isinf(depth).any()) or bool((depth[np.isfinite(depth)] < 0).any()):
        raise OccludedAmodalLiveInferenceError(
            "metric depth cannot contain infinity or negative values"
        )
    inventory = _positive_ids(instance_inventory, name="instance_inventory")
    void = _positive_ids(void_ids, name="void_ids")
    if (
        isinstance(target_instance_id, bool)
        or not isinstance(target_instance_id, int)
        or target_instance_id not in inventory
    ):
        raise OccludedAmodalLiveInferenceError(
            "target_instance_id must belong to instance_inventory"
        )
    if set(inventory) & set(void):
        raise OccludedAmodalLiveInferenceError(
            "instance_inventory and void_ids must be disjoint"
        )
    meshes = tuple(scene_meshes)
    if any(not isinstance(mesh, LiveOccludedAmodalMesh) for mesh in meshes):
        raise OccludedAmodalLiveInferenceError(
            "scene_meshes must contain LiveOccludedAmodalMesh values"
        )
    mesh_ids = tuple(mesh.instance_id for mesh in meshes)
    if len(mesh_ids) != len(set(mesh_ids)):
        raise OccludedAmodalLiveInferenceError(
            "scene mesh instance IDs must be unique"
        )
    undeclared_meshes = sorted(set(mesh_ids) - set(inventory))
    missing_context = sorted(
        (set(inventory) - {target_instance_id}) - set(mesh_ids)
    )
    if undeclared_meshes or missing_context:
        raise OccludedAmodalLiveInferenceError(
            "scene mesh inventory mismatch: "
            f"undeclared={undeclared_meshes}, missing_context={missing_context}"
        )
    arrays = {
        "scene_rgb": rgb,
        "segmentation": labels,
        "metric_depth": depth,
        "intrinsics": k,
        "cam2world": camera,
    }
    identities = {name: _array_identity(value) for name, value in arrays.items()}
    provisional = OccludedAmodalLiveRequest(
        schema_version=LIVE_REQUEST_SCHEMA,
        scene_id=scene_id,
        object_id=object_id,
        view_index=view_index,
        scene_rgb=rgb,
        segmentation=labels,
        metric_depth=depth,
        intrinsics=k,
        cam2world=camera,
        target_instance_id=int(target_instance_id),
        instance_inventory=inventory,
        void_ids=void,
        scene_meshes=meshes,
        array_identities=identities,
        request_sha256="",
    )
    _ = provisional.pair_key
    digest = _request_digest(provisional, identities)
    request = OccludedAmodalLiveRequest(
        **{**provisional.__dict__, "request_sha256": digest}
    )
    request.validated_arrays()
    return request


@dataclass(frozen=True)
class OccludedAmodalLiveGeometry:
    """Small geometry view expected by generation/debug export code."""

    projection: ProjectionGeometry
    local_to_world: torch.Tensor
    world_to_local: torch.Tensor
    roi_side_world: float


@dataclass(frozen=True)
class PreparedOccludedAmodalSpatialControl:
    """Training-parity CPU inputs and R16 evidence for live inference."""

    request: OccludedAmodalLiveRequest
    spec: SpatialInferenceSpec
    scene_rgb_1024: np.ndarray
    crop_rgb_512: np.ndarray
    target_mask: np.ndarray
    canonical_depth: np.ndarray
    crop_box_pixel_edges: np.ndarray
    full_to_crop: np.ndarray
    geometry: OccludedAmodalLiveGeometry
    images: OccludedDinoInputs
    crop_patch_valid_ratio: np.ndarray
    scene_patch_valid_ratio: np.ndarray
    image_valid_weight: np.ndarray
    cached_sampled_depth: np.ndarray
    cached_depth_delta_cells: np.ndarray
    cached_depth_support_mask: np.ndarray
    preoccupied_mask: np.ndarray
    preoccupied_surface_normal: np.ndarray
    audit: Mapping[str, object]


@dataclass(frozen=True)
class PreparedOccludedAmodalCondition:
    """Model-ready online DINO condition; no training-only feature codec."""

    prepared: PreparedOccludedAmodalSpatialControl
    geometry: ProjectionGeometry
    crop_global_native: torch.Tensor
    scene_patch_native: torch.Tensor
    projected_features: torch.Tensor
    cond: dict[str, torch.Tensor]
    neg_cond: dict[str, torch.Tensor]
    depth_field: object
    audit: dict[str, object]


def _projection_from_arrays(arrays: Mapping[str, np.ndarray]) -> ProjectionGeometry:
    queries = torch.from_numpy(arrays["feature_queries_ndc"])[None].float()
    in_camera = torch.from_numpy(
        arrays["in_camera_mask"].astype(np.bool_)
    )[None]
    zeros = torch.zeros(1, 16 ** 3, dtype=torch.float32)
    return ProjectionGeometry(
        feature_queries_ndc=queries,
        depth_queries_ndc=queries.clone(),
        grid_depth=zeros,
        in_camera=in_camera,
        cell_size=torch.ones(1, 1, dtype=torch.float32),
        grid_resolution=16,
        depth_distance_mode="signed_camera_ray_v1",
        ray_forward_cosine=torch.ones_like(zeros),
    )


def prepare_occluded_amodal_spatial_control(
    request: OccludedAmodalLiveRequest,
    spec: SpatialInferenceSpec,
    *,
    crop_first_side_scale: float | None = None,
    crop_support_mask: np.ndarray | None = None,
    depth_support_policy: str = "legacy_projected_v1",
) -> PreparedOccludedAmodalSpatialControl:
    """Prepare live inputs, optionally enlarging the crop before lifting to 3D.

    The opt-in crop-first policy does not change the default or training path.
    Explicit crop support changes the crop/cube, never RGB/depth visibility.
    """
    if not isinstance(request, OccludedAmodalLiveRequest):
        raise TypeError("request must be OccludedAmodalLiveRequest")
    if not isinstance(spec, SpatialInferenceSpec):
        raise TypeError("spec must be SpatialInferenceSpec")
    if spec.occlusion_null_capability not in {
        "masked_null_mix_v2",
        "masked_null_mix_v3",
    }:
        raise OccludedAmodalLiveInferenceError(
            "occluded-amodal live inference requires masked_null_mix_v2|v3 "
            "capability"
        )
    if spec.depth_feature_mode != "embedding" or not spec.use_rayfill:
        raise OccludedAmodalLiveInferenceError(
            "occluded-amodal live inference requires rayfill and embedding depth mode"
        )
    arrays = request.validated_arrays()
    roles = derive_pixel_roles(
        arrays["segmentation"],
        target_instance_id=request.target_instance_id,
        instance_inventory=request.instance_inventory,
        void_ids=request.void_ids,
        live_unknown_as_ignore=True,
        minimum_visible_support=MIN_TARGET_VISIBLE_SUPPORT,
    )
    try:
        pair_geometry = build_visible_derived_pair_geometry(
            scene_rgb8=arrays["scene_rgb"],
            segmentation=arrays["segmentation"],
            metric_depth=arrays["metric_depth"],
            intrinsics=arrays["intrinsics"],
            cam2world=arrays["cam2world"],
            target_instance_id=request.target_instance_id,
            instance_inventory=request.instance_inventory,
            target_vertices_world=None,
            context_meshes=request.scene_meshes,
            void_ids=request.void_ids,
            live_unknown_as_ignore=True,
            crop_first_side_scale=crop_first_side_scale,
            crop_support_mask=crop_support_mask,
            depth_support_policy=depth_support_policy,
        )
    except OccludedAmodalPairGeometryError as exc:
        raise OccludedAmodalLiveInferenceError(
            f"visible-derived geometry rejected: {exc.code}"
        ) from exc
    geometry_arrays = pair_geometry.arrays
    masked = spec.occlusion_feature_mode == "masked_null_mix"
    images = build_occluded_dino_inputs(
        arrays["scene_rgb"],
        arrays["segmentation"],
        roles,
        target_instance_id=request.target_instance_id,
        full_to_crop=geometry_arrays["full_to_crop"],
        masked=masked,
    )
    crop_patch_valid_ratio = patch_valid_fraction(
        images.crop.ignore_resample_support
    )
    patch_valid_ratio = patch_valid_fraction(
        images.scene.ignore_resample_support
    )
    image_valid_weight = sample_query_valid_weight(
        patch_valid_ratio,
        geometry_arrays["feature_queries_ndc"],
        geometry_arrays["in_camera_mask"].astype(np.bool_),
    )
    if not masked and not np.array_equal(
        image_valid_weight,
        geometry_arrays["in_camera_mask"].astype(np.float32),
    ):
        raise RuntimeError("runtime-off query validity drifted from ray mask")
    projection = _projection_from_arrays(geometry_arrays)
    local_to_world = torch.from_numpy(
        np.array(geometry_arrays["local_to_world"], copy=True)
    ).to(torch.float64)
    world_to_local = torch.linalg.inv(local_to_world)
    roi_side = float(torch.linalg.vector_norm(local_to_world[:3, 0]))
    live_geometry = OccludedAmodalLiveGeometry(
        projection=projection,
        local_to_world=local_to_world,
        world_to_local=world_to_local,
        roi_side_world=roi_side,
    )
    canonical_depth = np.zeros_like(arrays["metric_depth"], dtype="<f4")
    target_depth = roles.target_visible & np.isfinite(arrays["metric_depth"]) & (
        arrays["metric_depth"] > 0
    )
    canonical_depth[target_depth] = arrays["metric_depth"][target_depth]
    audit = {
        "schema_version": LIVE_PREPARED_SCHEMA,
        "request_sha256": request.request_sha256,
        "pair_key": request.pair_key,
        "occlusion_feature_mode": spec.occlusion_feature_mode,
        "unknown_labels": list(roles.unknown_labels),
        "unknown_pixel_count": roles.unknown_pixel_count,
        "target_visible_pixel_count": int(roles.target_visible.sum()),
        "target_depth_pixel_count": int(target_depth.sum()),
        "crop_ignore_fraction": float(
            images.crop.ignore_resample_support.mean()
        ),
        "scene_ignore_fraction": float(
            images.scene.ignore_resample_support.mean()
        ),
        "crop_patch_valid_mean": float(crop_patch_valid_ratio.mean()),
        "patch_valid_mean": float(patch_valid_ratio.mean()),
        "query_valid_mean_on_rays": float(
            image_valid_weight[
                geometry_arrays["in_camera_mask"].astype(np.bool_)
            ].mean()
        ),
        "ray_valid_voxel_count": int(
            geometry_arrays["in_camera_mask"].sum()
        ),
        "depth_surface_voxel_count": int(
            geometry_arrays["depth_surface_valid_mask"].sum()
        ),
        "preoccupied_voxel_count": int(
            geometry_arrays["preoccupied_mask"].sum()
        ),
        "target_mesh_used_for_geometry": False,
    }
    if pair_geometry.depth_support_audit is not None:
        audit["depth_support_check"] = dict(pair_geometry.depth_support_audit)
    if crop_first_side_scale is not None:
        audit["crop_cube_policy"] = {
            "name": "visible_crop_first_v1",
            "crop_side_scale": float(crop_first_side_scale),
            "additional_cube_multiplier": 1.0,
            "visible_support_padding_r16_cells": 0.5,
            "depth_reference": "visible_planar_depth_quantile_0.05",
            "cube_solver": "existing_visible_clamped_scene_cube",
        }
        if crop_support_mask is not None:
            audit["crop_cube_policy"].update(
                name="explicit_support_crop_first_v1",
                crop_support_pixels=int(np.count_nonzero(crop_support_mask)),
                depth_support="target_visible_only",
                rgb_support="target_visible_only" if masked else "legacy_runtime_off",
            )
    return PreparedOccludedAmodalSpatialControl(
        request=request,
        spec=spec,
        scene_rgb_1024=images.scene.rgb8,
        crop_rgb_512=images.crop.rgb8,
        target_mask=roles.target_visible,
        canonical_depth=np.ascontiguousarray(canonical_depth),
        crop_box_pixel_edges=np.array(
            geometry_arrays["visible_crop_box_pixel_edges"], copy=True
        ),
        full_to_crop=np.array(geometry_arrays["full_to_crop"], copy=True),
        geometry=live_geometry,
        images=images,
        crop_patch_valid_ratio=crop_patch_valid_ratio,
        scene_patch_valid_ratio=patch_valid_ratio,
        image_valid_weight=image_valid_weight,
        cached_sampled_depth=np.array(
            geometry_arrays["sampled_surface_depth"], copy=True
        ),
        cached_depth_delta_cells=np.array(
            geometry_arrays["depth_delta_cells"], copy=True
        ),
        cached_depth_support_mask=np.array(
            geometry_arrays["depth_surface_valid_mask"].astype(np.bool_),
            copy=True,
        ),
        preoccupied_mask=np.array(
            geometry_arrays["preoccupied_mask"].astype(np.bool_), copy=True
        ).reshape(16, 16, 16),
        preoccupied_surface_normal=np.array(
            geometry_arrays["preoccupied_normal_local"], copy=True
        ).reshape(16, 16, 16, 3),
        audit=audit,
    )


def _geometry_to_device(
    geometry: ProjectionGeometry, device: torch.device
) -> ProjectionGeometry:
    return ProjectionGeometry(
        feature_queries_ndc=geometry.feature_queries_ndc.to(device),
        depth_queries_ndc=geometry.depth_queries_ndc.to(device),
        grid_depth=geometry.grid_depth.to(device),
        in_camera=geometry.in_camera.to(device),
        cell_size=geometry.cell_size.to(device),
        grid_resolution=geometry.grid_resolution,
        depth_distance_mode=geometry.depth_distance_mode,
        ray_forward_cosine=geometry.ray_forward_cosine.to(device),
    )


@torch.inference_mode()
def build_occluded_amodal_spatial_condition(
    prepared: PreparedOccludedAmodalSpatialControl,
    dino_provider: DinoFeatureProvider,
    *,
    device: torch.device | str,
) -> PreparedOccludedAmodalCondition:
    """Run exact online crop-then-scene DINO and build the seven-key CFG ABI."""
    if not isinstance(prepared, PreparedOccludedAmodalSpatialControl):
        raise TypeError("prepared must be PreparedOccludedAmodalSpatialControl")
    target = torch.device(device)
    dual_null = prepared.spec.occlusion_null_capability == "masked_null_mix_v3"
    if dual_null:
        if not hasattr(dino_provider, "extract_batch_with_crop_patches"):
            raise TypeError(
                "v3 DINO provider must expose ordered crop patch extraction"
            )
        crop_map, legacy_crop_global, scene_map = (
            dino_provider.extract_batch_with_crop_patches(
                prepared.crop_rgb_512[None],
                prepared.scene_rgb_1024[None],
                pair_keys=(prepared.request.pair_key,),
            )
        )
        crop_map = crop_map.to(target, dtype=torch.float32)
        crop_global, global_image_valid_weight = build_masked_crop_context(
            crop_map,
            torch.from_numpy(prepared.crop_patch_valid_ratio)[None].to(
                target, dtype=torch.float32
            ),
        )
    else:
        if not hasattr(dino_provider, "extract_batch"):
            raise TypeError("DINO provider must implement ordered extract_batch")
        legacy_crop_global, scene_map = dino_provider.extract_batch(
            prepared.crop_rgb_512[None],
            prepared.scene_rgb_1024[None],
            pair_keys=(prepared.request.pair_key,),
        )
        crop_global = legacy_crop_global.to(target, dtype=torch.float32)
        global_image_valid_weight = None
    scene_map = scene_map.to(target, dtype=torch.float32)
    if tuple(crop_global.shape) != (1, GLOBAL_TOKEN_COUNT, FEATURE_DIMENSION):
        raise OccludedAmodalLiveInferenceError("DINO crop output shape mismatch")
    if tuple(scene_map.shape) != (
        1,
        SCENE_PATCH_GRID_SIZE,
        SCENE_PATCH_GRID_SIZE,
        FEATURE_DIMENSION,
    ):
        raise OccludedAmodalLiveInferenceError("DINO scene output shape mismatch")
    if not bool(torch.isfinite(crop_global).all()) or not bool(
        torch.isfinite(scene_map).all()
    ):
        raise OccludedAmodalLiveInferenceError(
            "DINO output contains NaN or infinity"
        )
    geometry = _geometry_to_device(prepared.geometry.projection, target)
    scene_chw = scene_map.permute(0, 3, 1, 2)
    patch_valid_ratio = torch.from_numpy(
        prepared.scene_patch_valid_ratio
    ).to(target, dtype=scene_chw.dtype)[None, None]
    weighted_scene_chw = scene_chw * patch_valid_ratio
    projected = F.grid_sample(
        weighted_scene_chw,
        geometry.feature_queries_ndc.reshape(1, -1, 1, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(-1).permute(0, 2, 1)
    projected = projected * geometry.in_camera[..., None].to(projected.dtype)
    image_valid_weight = torch.from_numpy(
        prepared.image_valid_weight[:, None]
    ).to(target, dtype=projected.dtype)[None]
    occupancy = torch.from_numpy(prepared.preoccupied_mask).to(target)[None]
    normals = torch.from_numpy(
        prepared.preoccupied_surface_normal
    ).to(target)[None]
    cond, neg_cond, depth_field = build_spatial_control_condition_with_field(
        crop_global,
        projected,
        geometry,
        depth=None,
        cached_sampled_depth=torch.from_numpy(
            prepared.cached_sampled_depth
        ).to(target)[None],
        cached_depth_delta_cells=torch.from_numpy(
            prepared.cached_depth_delta_cells
        ).to(target)[None],
        cached_depth_support_mask=torch.from_numpy(
            prepared.cached_depth_support_mask
        ).to(target)[None],
        preoccupied_mask=occupancy if prepared.spec.use_occupancy else None,
        preoccupied_surface_normal=(
            normals if prepared.spec.use_occupancy else None
        ),
        global_image_valid_weight=global_image_valid_weight,
        image_valid_weight=image_valid_weight,
        config=prepared.spec.spatial_control_mapping(),
    )
    receipt = getattr(dino_provider, "last_batch_receipt", None)
    expected_pair_digest = hashlib.sha256(
        prepared.request.pair_key.encode("utf-8")
    ).hexdigest()
    expected_receipt = {
        "schema_version": (
            "local-dino-two-forward-dual-mask-batch-receipt-v2"
            if dual_null
            else "local-dino-two-forward-batch-receipt-v1"
        ),
        "batch_size": 1,
        "forward_count": 2,
        "forward_order": ["crop_512", "scene_1024"],
        "pair_order_sha256": expected_pair_digest,
        "crop_shape": [1, GLOBAL_TOKEN_COUNT, FEATURE_DIMENSION],
        "scene_shape": [
            1,
            SCENE_PATCH_GRID_SIZE,
            SCENE_PATCH_GRID_SIZE,
            FEATURE_DIMENSION,
        ],
    }
    if dual_null:
        expected_receipt["crop_patch_shape"] = [
            1,
            32,
            32,
            FEATURE_DIMENSION,
        ]
    if not isinstance(receipt, Mapping) or dict(receipt) != expected_receipt:
        raise OccludedAmodalLiveInferenceError(
            "DINO provider two-forward order/pair receipt mismatch"
        )
    audit = {
        "schema_version": LIVE_CONDITION_SCHEMA,
        "request_sha256": prepared.request.request_sha256,
        "condition_key_order": list(cond),
        "negative_condition_key_order": list(neg_cond),
        "dino_forward_receipt": dict(receipt),
        "global_finite": bool(torch.isfinite(cond["global"]).all()),
        "global_image_valid_weight": (
            cond.get("global_image_valid_weight").detach().cpu().tolist()
            if dual_null
            else None
        ),
        "projected_finite": bool(torch.isfinite(cond["proj"]).all()),
        "projected_nonzero_voxel_count_before_null": int(
            (projected.abs().sum(dim=-1) > 0).sum()
        ),
        "image_valid_weight_min": float(cond["image_valid_weight"].min()),
        "image_valid_weight_mean_on_rays": float(
            cond["image_valid_weight"][geometry.in_camera].mean()
        ),
        "image_valid_weight_max": float(cond["image_valid_weight"].max()),
        "partial_mix_query_count": int(
            (
                (cond["image_valid_weight"] > 0)
                & (cond["image_valid_weight"] < 1)
            ).sum()
        ),
        "negative_validity_equals_ray_mask": bool(
            torch.equal(
                neg_cond["image_valid_weight"],
                geometry.in_camera[..., None].to(
                    neg_cond["image_valid_weight"].dtype
                ),
            )
        ),
    }
    return PreparedOccludedAmodalCondition(
        prepared=prepared,
        geometry=geometry,
        crop_global_native=crop_global,
        scene_patch_native=scene_map,
        projected_features=projected,
        cond=cond,
        neg_cond=neg_cond,
        depth_field=depth_field,
        audit=audit,
    )


def validate_occluded_amodal_model_compatibility(
    condition: PreparedOccludedAmodalCondition,
    model: torch.nn.Module,
) -> None:
    """Reject a six-key or topology-mismatched checkpoint before sampling."""
    if not isinstance(condition, PreparedOccludedAmodalCondition):
        raise TypeError("condition must be PreparedOccludedAmodalCondition")
    model_spec = getattr(model, "spatial_control_spec", None)
    if not isinstance(model_spec, SpatialControlSpec):
        raise OccludedAmodalLiveInferenceError(
            "SS model has no canonical spatial-control capability"
        )
    requested = SpatialControlSpec.from_mapping(
        condition.prepared.spec.spatial_control_mapping()
    )
    if model_spec.occlusion_null_capability not in {
        "masked_null_mix_v2",
        "masked_null_mix_v3",
    }:
        raise OccludedAmodalLiveInferenceError(
            "checkpoint lacks masked_null_mix_v2|v3 topology"
        )
    exact_fields = (
        "depth_band_radius",
        "use_occupancy",
        "depth_feature_mode",
        "use_rayfill",
        "use_depth",
        "occlusion_null_capability",
    )
    mismatch = [
        name
        for name in exact_fields
        if getattr(model_spec, name) != getattr(requested, name)
    ]
    if mismatch:
        raise OccludedAmodalLiveInferenceError(
            "checkpoint/live spatial topology mismatch: " + ", ".join(mismatch)
        )
    if (
        requested.occlusion_feature_mode == "masked_null_mix"
        and model_spec.occlusion_feature_mode != "masked_null_mix"
    ):
        raise OccludedAmodalLiveInferenceError(
            "masked inference requires a masked_null_mix-trained checkpoint"
        )
    if tuple(condition.cond) != requested.condition_keys or tuple(
        condition.neg_cond
    ) != requested.condition_keys:
        raise OccludedAmodalLiveInferenceError(
            "condition key ABI differs from checkpoint capability"
        )


__all__ = [
    "LIVE_CONDITION_SCHEMA",
    "LIVE_PREPARED_SCHEMA",
    "LIVE_REQUEST_SCHEMA",
    "LiveOccludedAmodalMesh",
    "OccludedAmodalLiveInferenceError",
    "OccludedAmodalLiveRequest",
    "PreparedOccludedAmodalCondition",
    "PreparedOccludedAmodalSpatialControl",
    "build_occluded_amodal_spatial_condition",
    "create_occluded_amodal_live_request",
    "prepare_occluded_amodal_spatial_control",
    "validate_occluded_amodal_model_compatibility",
]
