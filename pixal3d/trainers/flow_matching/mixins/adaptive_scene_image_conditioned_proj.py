"""Dual-image DINO conditioner for adaptive scene-canonical R16 cubes."""

from __future__ import annotations

from typing import Mapping, Optional

import torch

from .scene_roi_image_conditioned_proj import DinoV3SceneRoiFeatureExtractor


class DinoV3AdaptiveSceneFeatureExtractor(DinoV3SceneRoiFeatureExtractor):
    """Crop-global + full-scene projected features with signed-ray geometry."""

    def __init__(
        self,
        model_name: str,
        image_size: int = 512,
        scene_image_size: int = 1024,
        grid_resolution: int = 16,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        expected_identity: Optional[Mapping[str, object]] = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            image_size=image_size,
            scene_image_size=scene_image_size,
            grid_resolution=grid_resolution,
            scene_grid_resolution=grid_resolution,
            cache_dir=cache_dir,
            revision=revision,
            expected_identity=expected_identity,
        )
        self.adaptive_scene_conditioning = True

    def forward(
        self,
        image: torch.Tensor,
        *,
        scene_image: torch.Tensor,
        feature_queries_ndc: torch.Tensor,
        depth_queries_ndc: torch.Tensor,
        grid_camera_depth: torch.Tensor,
        grid_ray_forward_cosine: torch.Tensor,
        in_camera_mask: torch.Tensor,
        cell_size_camera_metric: torch.Tensor,
        return_geometry: bool = True,
        **legacy_camera_args,
    ):
        if grid_ray_forward_cosine is None:
            raise ValueError(
                "adaptive scene conditioner requires grid_ray_forward_cosine"
            )
        return super().forward(
            image,
            scene_image=scene_image,
            feature_queries_ndc=feature_queries_ndc,
            depth_queries_ndc=depth_queries_ndc,
            grid_camera_depth=grid_camera_depth,
            grid_ray_forward_cosine=grid_ray_forward_cosine,
            in_camera_mask=in_camera_mask,
            cell_size_camera_metric=cell_size_camera_metric,
            return_geometry=return_geometry,
            **legacy_camera_args,
        )


__all__ = ["DinoV3AdaptiveSceneFeatureExtractor"]
