"""Cached dual-DINO conditioner for 3D-FRONT scene-object training pairs."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from ....modules.spatial_control.feature_codec import (
    FEATURE_DIMENSION,
    GLOBAL_TOKEN_COUNT,
    R16_TOKEN_COUNT,
    SCENE_PATCH_GRID_SIZE,
    sample_patch_map_torch,
)

from ....modules.spatial_control import ProjectionGeometry


class CachedDualDinoSceneFeatureExtractor(nn.Module):
    """Decode cached crop-global/scene-spatial DINO without loading DINOv3."""

    sidecar_conditioning = True
    scene_roi_conditioning = True
    adaptive_scene_conditioning = True

    def __init__(
        self,
        *,
        grid_resolution: int = 16,
        feature_dimension: int = FEATURE_DIMENSION,
        expected_dino_identity: Mapping[str, Any],
        expected_run_identity_sha256: str,
    ) -> None:
        super().__init__()
        if grid_resolution != 16:
            raise ValueError("cached dual-DINO training requires R16")
        if feature_dimension != FEATURE_DIMENSION:
            raise ValueError("cached dual-DINO feature dimension must be 1024")
        if not isinstance(expected_dino_identity, Mapping):
            raise TypeError("expected_dino_identity must be a mapping")
        if (
            not isinstance(expected_run_identity_sha256, str)
            or len(expected_run_identity_sha256) != 64
        ):
            raise ValueError("expected_run_identity_sha256 must be a SHA-256")

        self.grid_resolution = grid_resolution
        self.embed_dim = feature_dimension
        self.proj_channels = feature_dimension
        self.runtime_identity = dict(expected_dino_identity)
        self.run_identity_sha256 = expected_run_identity_sha256

    @staticmethod
    def _geometry(
        feature_queries_ndc: torch.Tensor,
        in_camera_mask: torch.Tensor,
    ) -> ProjectionGeometry:
        if not isinstance(feature_queries_ndc, torch.Tensor):
            raise TypeError("feature_queries_ndc must be a tensor")
        if feature_queries_ndc.ndim != 3:
            raise ValueError("feature_queries_ndc must have shape [B,4096,2]")
        batch_size = feature_queries_ndc.shape[0]
        if tuple(feature_queries_ndc.shape) != (batch_size, R16_TOKEN_COUNT, 2):
            raise ValueError("feature_queries_ndc must have shape [B,4096,2]")
        if (
            not isinstance(in_camera_mask, torch.Tensor)
            or tuple(in_camera_mask.shape) != (batch_size, R16_TOKEN_COUNT)
            or in_camera_mask.dtype != torch.bool
        ):
            raise ValueError("in_camera_mask must be bool [B,4096]")
        if feature_queries_ndc.device != in_camera_mask.device:
            raise ValueError("cached query and camera mask must share a device")
        if not torch.is_floating_point(feature_queries_ndc) or not bool(
            torch.isfinite(feature_queries_ndc).all()
        ):
            raise ValueError("feature_queries_ndc must be finite floating point")

        zeros = torch.zeros(
            batch_size,
            R16_TOKEN_COUNT,
            dtype=torch.float32,
            device=feature_queries_ndc.device,
        )
        return ProjectionGeometry(
            feature_queries_ndc=feature_queries_ndc.float(),
            depth_queries_ndc=feature_queries_ndc.float(),
            grid_depth=zeros,
            in_camera=in_camera_mask,
            cell_size=torch.ones(
                batch_size, 1, dtype=torch.float32, device=zeros.device
            ),
            grid_resolution=16,
            depth_distance_mode="signed_camera_ray_v1",
            ray_forward_cosine=torch.ones_like(zeros),
        )

    def forward(
        self,
        crop_global: torch.Tensor,
        *,
        scene_patch_q: torch.Tensor,
        scene_patch_scale: torch.Tensor,
        feature_queries_ndc: torch.Tensor,
        in_camera_mask: torch.Tensor,
        return_geometry: bool = True,
        **unexpected: Any,
    ):
        if unexpected:
            raise ValueError(
                "cached dual-DINO conditioner received unsupported fields: "
                + ", ".join(sorted(unexpected))
            )
        if return_geometry is not True:
            raise ValueError("spatial control requires return_geometry=True")
        batch_size = feature_queries_ndc.shape[0]
        if tuple(crop_global.shape) != (
            batch_size,
            GLOBAL_TOKEN_COUNT,
            FEATURE_DIMENSION,
        ):
            raise ValueError("crop_global must have shape [B,5,1024]")
        if tuple(scene_patch_q.shape) != (
            batch_size,
            SCENE_PATCH_GRID_SIZE,
            SCENE_PATCH_GRID_SIZE,
            FEATURE_DIMENSION,
        ) or scene_patch_q.dtype != torch.int8:
            raise ValueError("scene_patch_q must be int8 [B,64,64,1024]")
        if tuple(scene_patch_scale.shape) != (batch_size, FEATURE_DIMENSION):
            raise ValueError("scene_patch_scale must have shape [B,1024]")
        if not torch.is_floating_point(scene_patch_scale) or not bool(
            torch.isfinite(scene_patch_scale).all()
        ) or not bool((scene_patch_scale > 0).all()):
            raise ValueError("scene_patch_scale must be finite positive floating point")

        device = feature_queries_ndc.device
        if any(
            value.device != device
            for value in (crop_global, scene_patch_q, scene_patch_scale, in_camera_mask)
        ):
            raise ValueError("all cached DINO tensors must share one device")
        scene_map = scene_patch_q.float() * scene_patch_scale.float()[:, None, None, :]
        projected = sample_patch_map_torch(
            scene_map,
            feature_queries_ndc.float(),
            in_camera_mask,
            grid_size=SCENE_PATCH_GRID_SIZE,
        )
        geometry = self._geometry(feature_queries_ndc, in_camera_mask)
        return crop_global.float(), projected, geometry


__all__ = ["CachedDualDinoSceneFeatureExtractor"]
