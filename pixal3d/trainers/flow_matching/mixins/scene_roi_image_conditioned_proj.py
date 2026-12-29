"""Dual-image DINO conditioner for original-scene rayfill R16 crops.

The cropped target image owns only global DINO tokens. Projected tokens are
sampled from the original scene image at precomputed original-camera queries.
Sampling at the projected coordinates avoids a dense
``R_scene ** 3 * C_DINO`` feature allocation.
"""

from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn.functional as F

from ....modules.spatial_control import ProjectionGeometry
from ....utils.scene_roi_provenance import (
    build_dino_runtime_identity,
    validate_dino_identity,
)
from .image_conditioned_proj import DinoV3ProjFeatureExtractor


class DinoV3SceneRoiFeatureExtractor(DinoV3ProjFeatureExtractor):
    """Encode crop-global tokens and original-scene projected R16 features."""

    def __init__(
        self,
        model_name: str,
        image_size: int = 512,
        scene_image_size: int = 1024,
        grid_resolution: int = 16,
        scene_grid_resolution: int = 128,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        expected_identity: Optional[Mapping[str, object]] = None,
    ) -> None:
        if grid_resolution != 16:
            raise ValueError("scene ROI PoC requires model-facing grid_resolution=16")
        if (
            isinstance(scene_grid_resolution, bool)
            or not isinstance(scene_grid_resolution, int)
            or scene_grid_resolution < grid_resolution
        ):
            raise ValueError("scene_grid_resolution must be an integer >= 16")
        if (
            isinstance(scene_image_size, bool)
            or not isinstance(scene_image_size, int)
            or scene_image_size <= 0
            or scene_image_size % 16 != 0
        ):
            raise ValueError("scene_image_size must be a positive multiple of 16")
        if not isinstance(revision, str) or not revision:
            raise ValueError("scene ROI DINO requires a pinned immutable revision")
        if not isinstance(expected_identity, Mapping):
            raise ValueError("scene ROI DINO requires expected_identity")
        validate_dino_identity(expected_identity)
        super().__init__(
            model_name=model_name,
            image_size=image_size,
            grid_resolution=grid_resolution,
            use_naf_upsample=False,
            cache_dir=cache_dir,
            revision=revision,
        )
        if image_size % int(self.patch_size) != 0:
            raise ValueError("image_size must be divisible by the DINO patch size")
        if scene_image_size % int(self.patch_size) != 0:
            raise ValueError(
                "scene_image_size must be divisible by the DINO patch size"
            )
        self.scene_image_size = scene_image_size
        self.scene_grid_resolution = scene_grid_resolution
        self.scene_roi_conditioning = True
        self.runtime_identity = build_dino_runtime_identity(
            model=self.model,
            model_id=model_name,
            revision=revision,
            cache_dir=self.cache_dir,
        )
        if self.runtime_identity != dict(expected_identity):
            raise ValueError("runtime DINO identity differs from expected_identity")

    @staticmethod
    def _require_image(
        value: torch.Tensor,
        *,
        name: str,
        size: int,
    ) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.ndim != 4 or value.shape[1] != 3:
            raise ValueError(f"{name} must have shape [B, 3, H, W]")
        if tuple(value.shape[-2:]) != (size, size):
            raise ValueError(f"{name} must have spatial size {size}x{size}")
        if not torch.is_floating_point(value):
            raise TypeError(f"{name} must be floating point")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite")
        if not bool(((value >= 0.0) & (value <= 1.0)).all()):
            raise ValueError(f"{name} must use the [0, 1] RGB range")
        return value

    def _extract_global(self, image: torch.Tensor) -> torch.Tensor:
        hidden = self.extract_features(self.transform(image))
        register_count = int(getattr(self.model.config, "num_register_tokens", 4))
        return torch.cat(
            (hidden[:, :1], hidden[:, 1:1 + register_count]), dim=1
        )

    def _extract_scene_map(self, image: torch.Tensor) -> torch.Tensor:
        hidden = self.extract_features(self.transform(image))
        register_count = int(getattr(self.model.config, "num_register_tokens", 4))
        patches = hidden[:, 1 + register_count:]
        patch_height = image.shape[-2] // int(self.patch_size)
        patch_width = image.shape[-1] // int(self.patch_size)
        expected = patch_height * patch_width
        if patches.shape[1] != expected:
            raise RuntimeError(
                f"DINO returned {patches.shape[1]} patches; expected {expected}"
            )
        return patches.reshape(
            image.shape[0], patch_height, patch_width, self.embed_dim
        )

    @staticmethod
    def _projection_geometry(
        *,
        feature_queries_ndc: torch.Tensor,
        depth_queries_ndc: torch.Tensor,
        grid_camera_depth: torch.Tensor,
        in_camera_mask: torch.Tensor,
        cell_size_camera_metric: torch.Tensor,
        grid_resolution: int,
        grid_ray_forward_cosine: Optional[torch.Tensor] = None,
    ) -> ProjectionGeometry:
        if not isinstance(feature_queries_ndc, torch.Tensor):
            raise TypeError("feature_queries_ndc must be a torch.Tensor")
        batch_size = feature_queries_ndc.shape[0]
        token_count = grid_resolution ** 3
        expected_query_shape = (batch_size, token_count, 2)
        if tuple(feature_queries_ndc.shape) != expected_query_shape:
            raise ValueError(
                f"feature_queries_ndc must have shape {expected_query_shape}"
            )
        if tuple(depth_queries_ndc.shape) != expected_query_shape:
            raise ValueError(
                f"depth_queries_ndc must have shape {expected_query_shape}"
            )
        if tuple(grid_camera_depth.shape) != (batch_size, token_count):
            raise ValueError("grid_camera_depth must have shape [B, 4096]")
        if tuple(in_camera_mask.shape) != (batch_size, token_count):
            raise ValueError("in_camera_mask must have shape [B, 4096]")
        if in_camera_mask.dtype != torch.bool:
            raise TypeError("in_camera_mask must be bool")
        cell_size = cell_size_camera_metric
        if cell_size.ndim == 1:
            cell_size = cell_size[:, None]
        if tuple(cell_size.shape) != (batch_size, 1):
            raise ValueError("cell_size_camera_metric must have shape [B] or [B,1]")
        floating = (
            feature_queries_ndc,
            depth_queries_ndc,
            grid_camera_depth,
            cell_size,
        )
        if any(not torch.is_floating_point(value) for value in floating):
            raise TypeError("scene ROI geometry arrays must be floating point")
        device = feature_queries_ndc.device
        if any(value.device != device for value in (*floating, in_camera_mask)):
            raise ValueError("scene ROI geometry arrays must share one device")
        if any(not bool(torch.isfinite(value).all()) for value in floating):
            raise ValueError("scene ROI geometry arrays must be finite")
        if not bool((cell_size > 0).all()):
            raise ValueError("cell_size_camera_metric must be positive")
        if grid_ray_forward_cosine is not None:
            if (
                not isinstance(grid_ray_forward_cosine, torch.Tensor)
                or tuple(grid_ray_forward_cosine.shape)
                != (batch_size, token_count)
                or not torch.is_floating_point(grid_ray_forward_cosine)
                or grid_ray_forward_cosine.device != device
                or not bool(torch.isfinite(grid_ray_forward_cosine).all())
            ):
                raise ValueError(
                    "grid_ray_forward_cosine must be finite floating [B,4096]"
                )
        return ProjectionGeometry(
            feature_queries_ndc=feature_queries_ndc.float(),
            depth_queries_ndc=depth_queries_ndc.float(),
            grid_depth=grid_camera_depth.float(),
            in_camera=in_camera_mask,
            cell_size=cell_size.float(),
            grid_resolution=grid_resolution,
            depth_distance_mode=(
                "signed_camera_ray_v1"
                if grid_ray_forward_cosine is not None
                else "planar_camera_z_v1"
            ),
            ray_forward_cosine=(
                grid_ray_forward_cosine.float()
                if grid_ray_forward_cosine is not None
                else None
            ),
        )

    def forward(
        self,
        image: torch.Tensor,
        *,
        scene_image: torch.Tensor,
        feature_queries_ndc: torch.Tensor,
        depth_queries_ndc: torch.Tensor,
        grid_camera_depth: torch.Tensor,
        in_camera_mask: torch.Tensor,
        cell_size_camera_metric: torch.Tensor,
        grid_ray_forward_cosine: Optional[torch.Tensor] = None,
        return_geometry: bool = True,
        **legacy_camera_args,
    ):
        """Return crop-global tokens, original-scene projection, and geometry."""
        if legacy_camera_args:
            non_null = {
                key: value
                for key, value in legacy_camera_args.items()
                if value is not None
            }
            if non_null:
                raise ValueError(
                    "scene ROI conditioner does not accept legacy fixed-front camera args: "
                    + ", ".join(sorted(non_null))
                )
        if not return_geometry:
            raise ValueError("scene ROI spatial control requires return_geometry=True")
        crop = self._require_image(image, name="image", size=self.image_size)
        scene = self._require_image(
            scene_image, name="scene_image", size=self.scene_image_size
        )
        if crop.shape[0] != scene.shape[0]:
            raise ValueError("crop and scene image batch sizes must match")
        device = next(self.model.parameters()).device
        if crop.device != device or scene.device != device:
            raise ValueError("crop/scene images and DINO model must share a device")
        geometry = self._projection_geometry(
            feature_queries_ndc=feature_queries_ndc,
            depth_queries_ndc=depth_queries_ndc,
            grid_camera_depth=grid_camera_depth,
            in_camera_mask=in_camera_mask,
            cell_size_camera_metric=cell_size_camera_metric,
            grid_resolution=self.grid_resolution,
            grid_ray_forward_cosine=grid_ray_forward_cosine,
        )
        if geometry.batch_size != crop.shape[0]:
            raise ValueError("image and scene ROI geometry batch sizes must match")

        with torch.no_grad():
            global_tokens = self._extract_global(crop)
            scene_map = self._extract_scene_map(scene).permute(0, 3, 1, 2)
            queries = geometry.feature_queries_ndc.to(
                device=scene_map.device, dtype=scene_map.dtype
            )
            projected = F.grid_sample(
                scene_map,
                queries.reshape(scene.shape[0], -1, 1, 2),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).squeeze(-1).permute(0, 2, 1)
            projected = projected * geometry.in_camera[..., None].to(
                projected.dtype
            )
        return global_tokens, projected, geometry


__all__ = ["DinoV3SceneRoiFeatureExtractor"]
