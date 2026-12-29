"""Strict local online DINO conditioner for occluded-image amodal SS."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....inference.dino_features import (
    DEFAULT_DINO_SNAPSHOT,
    LocalDinoV3FeatureProvider,
    build_masked_crop_context,
    occluded_amodal_local_dino_runtime_identity,
)
from ....modules.spatial_control import FEATURE_DIMENSION, ProjectionGeometry
from .scene_roi_image_conditioned_proj import DinoV3SceneRoiFeatureExtractor


class OccludedAmodalLocalDinoFeatureExtractor(nn.Module):
    """Encode masked uint8 crop/scene batches with exactly two DINO forwards."""

    def __init__(
        self,
        *,
        snapshot: str | Path = DEFAULT_DINO_SNAPSHOT,
        expected_identity: Optional[Mapping[str, object]] = None,
        image_size: int = 512,
        scene_image_size: int = 1024,
        grid_resolution: int = 16,
    ) -> None:
        super().__init__()
        if image_size != 512 or scene_image_size != 1024:
            raise ValueError("occluded-amodal DINO sizes must be 512 and 1024")
        if grid_resolution != 16:
            raise ValueError("occluded-amodal model grid must be R16")
        initial_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.provider = LocalDinoV3FeatureProvider(
            snapshot=snapshot,
            device=initial_device,
            expected_identity=expected_identity,
        )
        self.image_size = image_size
        self.scene_image_size = scene_image_size
        self.grid_resolution = grid_resolution
        self.proj_channels = FEATURE_DIMENSION
        self.embed_dim = FEATURE_DIMENSION
        self.scene_roi_conditioning = True
        self.occluded_amodal_conditioning = True
        self.uint8_hwc_conditioning = True
        self.runtime_identity = occluded_amodal_local_dino_runtime_identity(
            snapshot
        )
        if self.runtime_identity["provider"] != dict(self.provider.identity):
            raise RuntimeError("conditioner/provider DINO identities diverged")
        self._debug_sink = None

    def cuda(self, device=None):
        super().cuda(device=device)
        self.provider.device = next(self.provider.model.parameters()).device
        return self

    def set_debug_sink(self, sink) -> None:
        """Attach an opt-in callable for one exact conditioner forward."""
        if sink is not None and not callable(sink):
            raise TypeError("conditioner debug sink must be callable or None")
        self._debug_sink = sink

    @staticmethod
    def _pair_keys(value, batch_size: int) -> Optional[Sequence[str]]:
        if value is None:
            return None
        if isinstance(value, str):
            value = [value]
        if (
            not isinstance(value, Sequence)
            or len(value) != batch_size
            or any(not isinstance(item, str) for item in value)
        ):
            raise ValueError("pair_key must collate to one ordered string per item")
        return tuple(value)

    def forward(
        self,
        image: torch.Tensor,
        *,
        scene_image: torch.Tensor,
        feature_queries_ndc: torch.Tensor,
        in_camera_mask: torch.Tensor,
        crop_patch_valid_ratio: torch.Tensor,
        scene_patch_valid_ratio: torch.Tensor,
        depth_queries_ndc: Optional[torch.Tensor] = None,
        grid_camera_depth: Optional[torch.Tensor] = None,
        cell_size_camera_metric: Optional[torch.Tensor] = None,
        grid_ray_forward_cosine: Optional[torch.Tensor] = None,
        pair_key=None,
        return_geometry: bool = True,
        **legacy_camera_args,
    ):
        if legacy_camera_args:
            non_null = {
                key: value
                for key, value in legacy_camera_args.items()
                if value is not None
            }
            if non_null:
                raise ValueError(
                    "occluded-amodal conditioner rejects legacy camera fields: "
                    + ", ".join(sorted(non_null))
                )
        if not return_geometry:
            raise ValueError("occluded-amodal spatial control requires geometry")
        if not isinstance(image, torch.Tensor) or not isinstance(
            scene_image, torch.Tensor
        ):
            raise TypeError("crop and scene images must be torch tensors")
        if tuple(image.shape[1:]) != (512, 512, 3) or image.dtype != torch.uint8:
            raise ValueError("crop image must be uint8 [B,512,512,3]")
        if (
            tuple(scene_image.shape[1:]) != (1024, 1024, 3)
            or scene_image.dtype != torch.uint8
        ):
            raise ValueError("scene image must be uint8 [B,1024,1024,3]")
        if image.shape[0] != scene_image.shape[0]:
            raise ValueError("crop and scene image batch sizes must match")

        geometry_values = (
            depth_queries_ndc,
            grid_camera_depth,
            cell_size_camera_metric,
        )
        if any(value is not None for value in geometry_values):
            if not all(value is not None for value in geometry_values):
                raise ValueError(
                    "online geometry must be complete or use cached-depth placeholders"
                )
            geometry = DinoV3SceneRoiFeatureExtractor._projection_geometry(
                feature_queries_ndc=feature_queries_ndc,
                depth_queries_ndc=depth_queries_ndc,
                grid_camera_depth=grid_camera_depth,
                in_camera_mask=in_camera_mask,
                cell_size_camera_metric=cell_size_camera_metric,
                grid_resolution=self.grid_resolution,
                grid_ray_forward_cosine=grid_ray_forward_cosine,
            )
        else:
            if (
                feature_queries_ndc.ndim != 3
                or tuple(feature_queries_ndc.shape[1:]) != (4096, 2)
                or not torch.is_floating_point(feature_queries_ndc)
                or not bool(torch.isfinite(feature_queries_ndc).all())
            ):
                raise ValueError(
                    "feature_queries_ndc must be finite floating [B,4096,2]"
                )
            if (
                not isinstance(in_camera_mask, torch.Tensor)
                or tuple(in_camera_mask.shape)
                != (feature_queries_ndc.shape[0], 4096)
                or in_camera_mask.dtype != torch.bool
            ):
                raise ValueError("in_camera_mask must be bool [B,4096]")
            zeros = torch.zeros(
                feature_queries_ndc.shape[0],
                4096,
                device=feature_queries_ndc.device,
                dtype=torch.float32,
            )
            geometry = ProjectionGeometry(
                feature_queries_ndc=feature_queries_ndc.float(),
                depth_queries_ndc=feature_queries_ndc.float(),
                grid_depth=zeros,
                in_camera=in_camera_mask,
                cell_size=torch.ones(
                    feature_queries_ndc.shape[0],
                    1,
                    device=zeros.device,
                    dtype=torch.float32,
                ),
                grid_resolution=16,
                depth_distance_mode="signed_camera_ray_v1",
                ray_forward_cosine=torch.ones_like(zeros),
            )
        batch_size = int(image.shape[0])
        if geometry.batch_size != batch_size:
            raise ValueError("image and geometry batch sizes must match")
        pair_keys = self._pair_keys(pair_key, batch_size)
        crop_patch_map, legacy_crop_global, scene_map = (
            self.provider.extract_tensor_batch_with_crop_patches(
                image,
                scene_image,
                pair_keys=pair_keys,
            )
        )
        if (
            crop_patch_map.is_inference()
            or legacy_crop_global.is_inference()
            or scene_map.is_inference()
        ):
            raise RuntimeError(
                "online DINO trainer outputs must be ordinary no-grad tensors"
            )
        if (
            not isinstance(crop_patch_valid_ratio, torch.Tensor)
            or tuple(crop_patch_valid_ratio.shape)
            != tuple(crop_patch_map.shape[:3])
            or not torch.is_floating_point(crop_patch_valid_ratio)
        ):
            raise ValueError(
                "crop_patch_valid_ratio must be floating [B,32,32]"
            )
        crop_context, global_image_valid_weight = build_masked_crop_context(
            crop_patch_map, crop_patch_valid_ratio
        )
        if (
            not isinstance(scene_patch_valid_ratio, torch.Tensor)
            or tuple(scene_patch_valid_ratio.shape)
            != tuple(scene_map.shape[:3])
            or not torch.is_floating_point(scene_patch_valid_ratio)
            or not bool(torch.isfinite(scene_patch_valid_ratio).all())
            or bool(
                (
                    (scene_patch_valid_ratio < 0)
                    | (scene_patch_valid_ratio > 1)
                ).any()
            )
        ):
            raise ValueError(
                "scene_patch_valid_ratio must be finite floating [B,64,64] "
                "in [0,1]"
            )
        valid_ratio = scene_patch_valid_ratio.to(
            device=scene_map.device,
            dtype=scene_map.dtype,
        )
        scene_channels_first = scene_map.permute(0, 3, 1, 2)
        weighted_scene = scene_channels_first * valid_ratio[:, None]
        queries = geometry.feature_queries_ndc.to(
            device=scene_channels_first.device,
            dtype=scene_channels_first.dtype,
        )
        projected = F.grid_sample(
            weighted_scene,
            queries.reshape(batch_size, -1, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(-1).permute(0, 2, 1)
        projected = projected * geometry.in_camera[..., None].to(
            projected.dtype
        )
        query_ignore_weight = F.grid_sample(
            (1.0 - valid_ratio)[:, None],
            queries.reshape(batch_size, -1, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(-1).permute(0, 2, 1).clamp_(0.0, 1.0)
        image_valid_weight = (
            (1.0 - query_ignore_weight)
            * geometry.in_camera[..., None].to(query_ignore_weight.dtype)
        )
        if not bool(torch.isfinite(crop_context).all()) or not bool(
            torch.isfinite(projected).all()
        ) or not bool(torch.isfinite(global_image_valid_weight).all()) or not bool(
            torch.isfinite(image_valid_weight).all()
        ):
            raise RuntimeError("online DINO produced NaN or infinity")
        self.last_forward_receipt = dict(self.provider.last_batch_receipt)
        self.last_forward_receipt.update(
            {
                "global_context_shape": list(crop_context.shape),
                "global_valid_weight_shape": list(
                    global_image_valid_weight.shape
                ),
                "legacy_crop_global_shape": list(legacy_crop_global.shape),
            }
        )
        if self._debug_sink is not None:
            self._debug_sink(
                {
                    "crop_rgb8": image,
                    "scene_rgb8": scene_image,
                    "crop_patch_valid_ratio": crop_patch_valid_ratio,
                    "scene_patch_valid_ratio": scene_patch_valid_ratio,
                    "crop_patch_map": crop_patch_map,
                    "legacy_crop_global": legacy_crop_global,
                    "crop_context_weighted": crop_context,
                    "global_image_valid_weight": global_image_valid_weight,
                    "scene_patch_map": scene_map,
                    "scene_patch_weighted": weighted_scene.permute(0, 2, 3, 1),
                    "projected_features_weighted": projected,
                    "image_valid_weight": image_valid_weight,
                    "feature_queries_ndc": geometry.feature_queries_ndc,
                    "in_camera_mask": geometry.in_camera,
                }
            )
        return (
            crop_context,
            projected,
            geometry,
            global_image_valid_weight,
            image_valid_weight,
        )


__all__ = ["OccludedAmodalLocalDinoFeatureExtractor"]
