"""
View-Aligned (Projection) Image Conditioned Mixin for Pixal3D

This module implements DINOv3-based feature extraction with view-aligned projection,
supporting camera-aware 3D-to-2D feature mapping.
"""

from typing import *
import copy
import json
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import DINOv3ViTModel
import numpy as np
from PIL import Image, ImageDraw

import torch.distributed as dist
from ....utils.dist_utils import read_file_dist
from ....modules.spatial_control import (
    ProjectionGeometry,
    ROI_SUPPORT_CATEGORY_NAMES,
    SPATIAL_CONTROL_MODE,
    compute_projection_geometry,
    resolve_conditioning_spec,
)
from ....utils.spatial_control_debug import (
    SpatialControlDebugSink,
    collect_code_identity,
)
from ....utils.storage_guard import (
    SpatialControlStorageError,
    guard_huggingface_cache,
    load_huggingface_pretrained,
    run_rank_zero_call,
)
from .spatial_control import (
    _build_spatial_control_condition_with_field,
    prepare_spatial_finetune_state_dict,
    validate_strict_state_dict,
    validate_spatial_control_setup,
)


def _load_finetune_state_dict_dist(
    path: Union[str, os.PathLike],
    *,
    device: Union[str, torch.device],
) -> Dict[str, torch.Tensor]:
    """Load a distributed finetune state dict from torch or safetensors."""
    if os.fspath(path).lower().endswith(".safetensors"):
        from ....utils.safetensors_compat import (
            load_bytes_compatible,
            load_file_compatible,
        )

        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return load_file_compatible(path, device=device)
        payload = read_file_dist(path)
        return load_bytes_compatible(
            payload.getvalue(), device=device, label=os.fspath(path)
        )
    payload = read_file_dist(path)
    return torch.load(payload, map_location=device, weights_only=True)


def project_points_to_image_batch(
    points_3d: torch.Tensor,
    transform_matrix: torch.Tensor,
    camera_angle_x: torch.Tensor,
    resolution: int = 518
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Project 3D points to 2D image coordinates (batch processing).

    Args:
        points_3d: torch.Tensor, shape [N, 3] or [B, N, 3], 3D point coordinates (in [-1, 1] range)
        transform_matrix: torch.Tensor, shape [B, 4, 4], camera transformation matrix
        camera_angle_x: torch.Tensor, shape [B], horizontal field of view angle (radians)
        resolution: int, image resolution, default 518

    Returns:
        points_2d: torch.Tensor, shape [B, N, 2], image coordinates [x, y]
        depth: torch.Tensor, shape [B, N], depth values
        valid_mask: torch.Tensor, shape [B, N], mask for points within view
    """
    device = points_3d.device
    B = transform_matrix.shape[0]

    if not isinstance(transform_matrix, torch.Tensor):
        transform_matrix = torch.tensor(transform_matrix, dtype=torch.float32, device=device)
    if not isinstance(points_3d, torch.Tensor):
        points_3d = torch.tensor(points_3d, dtype=torch.float32, device=device)
    if not isinstance(camera_angle_x, torch.Tensor):
        camera_angle_x = torch.tensor(camera_angle_x, dtype=torch.float32, device=device)

    if points_3d.dim() == 2:
        points_3d_batch = points_3d.unsqueeze(0).expand(B, -1, -1)
    else:
        points_3d_batch = points_3d
    N = points_3d_batch.shape[1]

    ones = torch.ones(B, N, 1, device=device, dtype=points_3d_batch.dtype)
    points_homogeneous = torch.cat([points_3d_batch, ones], dim=-1)

    world_to_camera = torch.linalg.inv(transform_matrix.float()).to(transform_matrix.dtype)

    points_camera = torch.bmm(points_homogeneous, world_to_camera.transpose(-2, -1))[..., :3]

    x_cam = points_camera[..., 0]
    y_cam = points_camera[..., 1]
    z_cam = points_camera[..., 2]

    depth = -z_cam

    sensor_width = 32.0
    focal_length = 16.0 / torch.tan(camera_angle_x / 2.0)
    focal_length_pixels = focal_length * resolution / sensor_width

    focal_length_pixels = focal_length_pixels.unsqueeze(1)

    x_ndc = focal_length_pixels * x_cam / (-z_cam + 1e-8)
    y_ndc = focal_length_pixels * y_cam / (-z_cam + 1e-8)

    x_pixel = x_ndc + resolution / 2.0
    y_pixel = -y_ndc + resolution / 2.0

    valid_mask = (
        (x_pixel >= 0) & (x_pixel < resolution) &
        (y_pixel >= 0) & (y_pixel < resolution) &
        (depth > 0)
    )

    points_2d = torch.stack([x_pixel, y_pixel], dim=-1)

    return points_2d, depth, valid_mask


def sample_features(fmap: torch.Tensor, queries_ndc: torch.Tensor) -> torch.Tensor:
    """
    Sample features from feature map at specified NDC coordinates.

    Args:
        fmap: torch.Tensor, shape [B, C, H, W], feature map
        queries_ndc: torch.Tensor, shape [B, K, 2], normalized device coordinates

    Returns:
        torch.Tensor, shape [B, C, K], sampled features
    """
    B, C, H, W = fmap.shape
    Bq, K, _ = queries_ndc.shape
    assert Bq == B, "Batch size mismatch"

    grid = queries_ndc.view(B, K, 1, 2)

    feat = F.grid_sample(
        fmap, grid, mode='bilinear',
        align_corners=False, padding_mode='border'
    )

    return feat.squeeze(-1)


class ProjGrid(nn.Module):
    """
    3D Grid Projection Module.

    Projects a 3D grid of points to 2D image coordinates and samples features
    from the image feature map at those locations.

    This is the core module for view-aligned feature extraction.
    """
    def __init__(self, grid_resolution: int = 16, image_resolution: int = 518):
        super().__init__()
        self.grid_resolution = grid_resolution
        self.image_resolution = image_resolution

        one_dim = torch.linspace(-1, 1, grid_resolution)
        x, y, z = torch.meshgrid(one_dim, one_dim, one_dim, indexing='ij')
        grid_points = torch.stack((x, y, z), dim=-1)

        rotation_matrix = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0]
        ])
        grid_points = torch.matmul(grid_points, rotation_matrix.T)
        grid_points = grid_points.reshape(-1, 3)
        self.register_buffer('grid_points', grid_points)

        front_view_transform_matrix = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])
        self.register_buffer("front_view_transform_matrix", front_view_transform_matrix)

    def forward(
        self,
        features_map: torch.Tensor,
        camera_angle_x: torch.Tensor,
        distance: torch.Tensor,
        mesh_scale: torch.Tensor,
        transform_matrix: Optional[torch.Tensor] = None,
        BHWC: bool = True,
        return_geometry: bool = False,
        projection_geometry: Optional[ProjectionGeometry] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ProjectionGeometry]]:
        """
        Project 3D grid points to image and sample features.

        Args:
            features_map: Feature map, shape [B, H, W, C] if BHWC else [B, C, H, W]
            camera_angle_x: Camera FOV angle, shape [B]
            distance: Camera distance, shape [B]
            mesh_scale: Mesh scale factor, shape [B]
            transform_matrix: Optional camera transform matrix, shape [B, 4, 4]
            BHWC: Whether features_map is in BHWC format

        Returns:
            Projected features, shape [B, grid_resolution³, C]
        """
        if BHWC:
            B, H, W, C = features_map.shape
        else:
            B, C, H, W = features_map.shape

        if projection_geometry is not None and not return_geometry:
            raise ValueError("projection_geometry requires return_geometry=True")
        if return_geometry:
            if transform_matrix is not None:
                raise ValueError(
                    "Spatial control Phase 1 supports only the fixed front-view transform"
                )
            geometry = projection_geometry
            if geometry is None:
                geometry = compute_projection_geometry(
                    self.grid_points.expand(B, -1, -1),
                    self.front_view_transform_matrix,
                    camera_angle_x=camera_angle_x,
                    distance=distance,
                    mesh_scale=mesh_scale,
                    image_resolution=self.image_resolution,
                    grid_resolution=self.grid_resolution,
                )
            if geometry.batch_size != B or geometry.grid_resolution != self.grid_resolution:
                raise ValueError("Provided projection geometry does not match feature grid")
            if geometry.feature_queries_ndc.device != features_map.device:
                raise ValueError("Projection geometry and feature map must share a device")
            if BHWC:
                features_map = features_map.permute(0, 3, 1, 2)
            feature_queries = geometry.feature_queries_ndc.to(
                device=features_map.device, dtype=features_map.dtype
            )
            x = sample_features(features_map, feature_queries).permute(0, 2, 1)
            return x, geometry

        grid_points = self.grid_points
        grid_points = grid_points.expand(B, -1, -1)
        grid_points = grid_points / mesh_scale.unsqueeze(-1).unsqueeze(-1) / 2
        assert transform_matrix is None, "transform_matrix is not None"
        if transform_matrix is None:
            transform_matrix = self.front_view_transform_matrix
            transform_matrix = transform_matrix.expand(B, -1, -1).clone()
            transform_matrix[:, 1, 3] = -distance

        image_points, depth, valid_mask = project_points_to_image_batch(
            grid_points, transform_matrix, camera_angle_x, self.image_resolution
        )

        image_points_norm = (image_points + 0.5) / self.image_resolution * 2 - 1

        if BHWC:
            features_map = features_map.permute(0, 3, 1, 2)

        x = sample_features(features_map, image_points_norm)
        x = x.permute(0, 2, 1)

        return x

    def visualize_projection(
        self,
        image: torch.Tensor,
        camera_angle_x: torch.Tensor,
        distance: torch.Tensor,
        mesh_scale: torch.Tensor,
        transform_matrix: Optional[torch.Tensor] = None,
        save_dir: Optional[str] = None,
        prefix: str = "proj_vis",
    ) -> List[Image.Image]:
        """
        Visualize the projected 3D grid points on the input image.

        Args:
            image: Input image tensor [B, C, H, W], assumed to be in [0, 1] range
            camera_angle_x: Camera FOV angle, shape [B]
            distance: Camera distance, shape [B]
            mesh_scale: Mesh scale factor, shape [B]
            transform_matrix: Optional camera transform matrix, shape [B, 4, 4]
            save_dir: Directory to save visualizations (optional)
            prefix: Prefix for saved files

        Returns:
            List of PIL Images with projected points overlaid
        """
        B = image.shape[0]

        grid_points = self.grid_points.expand(B, -1, -1)
        grid_points = grid_points / mesh_scale.unsqueeze(-1).unsqueeze(-1) / 2
        assert transform_matrix is None, "transform_matrix is not None"
        if transform_matrix is None:
            transform_matrix = self.front_view_transform_matrix
            transform_matrix = transform_matrix.expand(B, -1, -1).clone()
            transform_matrix[:, 1, 3] = -distance

        image_points, depth, valid_mask = project_points_to_image_batch(
            grid_points, transform_matrix, camera_angle_x, self.image_resolution
        )

        vis_images = []
        for b in range(B):
            img_np = image[b].cpu().permute(1, 2, 0).numpy()
            img_np = (img_np * 255).clip(0, 255).astype(np.uint8)

            pil_img = Image.fromarray(img_np)
            if pil_img.size != (self.image_resolution, self.image_resolution):
                pil_img = pil_img.resize((self.image_resolution, self.image_resolution), Image.LANCZOS)

            vis_img = pil_img.copy()
            draw = ImageDraw.Draw(vis_img)

            pts = image_points[b].cpu().numpy()
            depths = depth[b].cpu().numpy()
            mask = valid_mask[b].cpu().numpy()

            valid_depths = depths[mask]
            if len(valid_depths) > 0:
                d_min, d_max = valid_depths.min(), valid_depths.max()
                if d_max - d_min > 1e-6:
                    depths_norm = (depths - d_min) / (d_max - d_min)
                else:
                    depths_norm = np.ones_like(depths) * 0.5
            else:
                depths_norm = np.ones_like(depths) * 0.5

            R = self.grid_resolution
            for i, (pt, d, m, dn) in enumerate(zip(pts, depths, mask, depths_norm)):
                if not m:
                    continue

                x, y = pt

                r = int(255 * dn)
                g = int(255 * (1 - abs(2 * dn - 1)))
                b_color = int(255 * (1 - dn))
                color = (r, g, b_color)

                radius = 2
                draw.ellipse(
                    [x - radius, y - radius, x + radius, y + radius],
                    fill=color,
                    outline=color
                )

            vis_images.append(vis_img)

            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{prefix}_batch{b}.png")
                vis_img.save(save_path)
                print(f"Saved projection visualization to: {save_path}")

        return vis_images


class DinoV3ProjFeatureExtractor(nn.Module):
    """DINOv3 Feature Extractor with View-Aligned Projection."""
    def __init__(
        self,
        model_name: str,
        image_size: int = 512,
        grid_resolution: int = 16,
        use_naf_upsample: bool = False,
        naf_target_size: Optional[List[int]] = None,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.image_size = image_size
        self.grid_resolution = grid_resolution
        self.use_naf_upsample = use_naf_upsample
        self.revision = revision
        if naf_target_size is None:
            self.naf_target_size = (128, 128)
        elif isinstance(naf_target_size, int):
            self.naf_target_size = (naf_target_size, naf_target_size)
        else:
            self.naf_target_size = tuple(naf_target_size)

        self.cache_dir = guard_huggingface_cache(cache_dir)
        loader_kwargs = {"revision": revision} if revision is not None else {}
        self.model = load_huggingface_pretrained(
            DINOv3ViTModel.from_pretrained,
            model_name,
            cache_dir=self.cache_dir,
            **loader_kwargs,
        )
        self.model.eval()
        self.model.requires_grad_(False)

        self.transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.patch_size = self.model.config.patch_size
        self.patch_number = image_size // self.patch_size
        self.embed_dim = self.model.config.hidden_size

        self.proj_grid = ProjGrid(
            grid_resolution=grid_resolution,
            image_resolution=image_size
        )

        self.naf_model = None

        self.proj_channels = self.embed_dim * 2 if use_naf_upsample else self.embed_dim


    def _load_naf(self):
        """Lazy-load pretrained NAF model."""
        if self.naf_model is None:
            import torch.hub
            device = next(self.model.parameters()).device
            self.naf_model = torch.hub.load(
                "valeoai/NAF", "naf", pretrained=True, device=device, trust_repo=True
            )
            self.naf_model.eval()
            self.naf_model.requires_grad_(False)

    def to(self, device):
        super().to(device)
        self.model.to(device)
        self.proj_grid.to(device)
        if self.naf_model is not None:
            self.naf_model.to(device)
        return self

    def cuda(self):
        super().cuda()
        self.model.cuda()
        self.proj_grid.cuda()
        if self.naf_model is not None:
            self.naf_model.cuda()
        return self

    def cpu(self):
        super().cpu()
        self.model.cpu()
        self.proj_grid.cpu()
        if self.naf_model is not None:
            self.naf_model.cpu()
        return self

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """Extract features using DINOv3."""
        image = image.to(self.model.embeddings.patch_embeddings.weight.dtype)
        hidden_states = self.model.embeddings(image, bool_masked_pos=None)
        position_embeddings = self.model.rope_embeddings(image)

        for layer_module in self.model.layer:
            hidden_states = layer_module(
                hidden_states,
                position_embeddings=position_embeddings,
            )

        return F.layer_norm(hidden_states, hidden_states.shape[-1:])

    def forward(
        self,
        image: Union[torch.Tensor, List[Image.Image]],
        camera_angle_x: Optional[torch.Tensor] = None,
        distance: Optional[torch.Tensor] = None,
        mesh_scale: Optional[torch.Tensor] = None,
        transform_matrix: Optional[torch.Tensor] = None,
        return_geometry: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, ProjectionGeometry],
    ]:
        """
        Extract view-aligned features from the image.

        Args:
            image: Input image tensor [B, C, H, W] or list of PIL images
            camera_angle_x: Camera FOV angle in radians [B]
            distance: Camera distance [B]
            mesh_scale: Mesh scale factor [B]
            transform_matrix: Optional camera transform matrix [B, 4, 4]

        Returns:
            Tuple of (global_features, proj_features):
            - global_features: [B, num_global_tokens, embed_dim]
            - proj_features: [B, grid_resolution³, proj_channels]
              where proj_channels = embed_dim (no NAF) or embed_dim*2 (with NAF)
        """
        if isinstance(image, torch.Tensor):
            assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
        elif isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image), "Image list should be list of PIL images"
            image = [i.resize((self.image_size, self.image_size), Image.LANCZOS) for i in image]
            image = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in image]
            image = [torch.from_numpy(i).permute(2, 0, 1).float() for i in image]
            image = torch.stack(image).cuda()
        else:
            raise ValueError(f"Unsupported type of image: {type(image)}")

        B = image.shape[0]

        if self.use_naf_upsample:
            image_for_naf = image.clone()

        image = self.transform(image)

        with torch.no_grad():
            z = self.extract_features(image)

            z_clstoken = z[:, 0:1]
            num_reg = getattr(self.model.config, 'num_register_tokens', 4)
            z_regtokens = z[:, 1:1+num_reg]
            z_patchtokens = z[:, 1+num_reg:]

            z_patchtokens_spatial = z_patchtokens.reshape(
                B, self.patch_number, self.patch_number, -1
            )

            if camera_angle_x is None or distance is None or mesh_scale is None:
                raise ValueError("camera_angle_x, distance, and mesh_scale must be provided")

            if return_geometry:
                z_proj_lr, projection_geometry = self.proj_grid(
                    z_patchtokens_spatial,
                    camera_angle_x,
                    distance,
                    mesh_scale,
                    transform_matrix,
                    return_geometry=True,
                )
            else:
                z_proj_lr = self.proj_grid(
                    z_patchtokens_spatial,
                    camera_angle_x,
                    distance,
                    mesh_scale,
                    transform_matrix,
                )

            if self.use_naf_upsample:
                self._load_naf()
                lr_features_bchw = z_patchtokens_spatial.permute(0, 3, 1, 2)
                hr_features = self.naf_model(
                    image_for_naf, lr_features_bchw, self.naf_target_size
                )

                if return_geometry:
                    z_proj_hr, _ = self.proj_grid(
                        hr_features,
                        camera_angle_x,
                        distance,
                        mesh_scale,
                        transform_matrix,
                        BHWC=False,
                        return_geometry=True,
                        projection_geometry=projection_geometry,
                    )
                else:
                    z_proj_hr = self.proj_grid(
                        hr_features,
                        camera_angle_x,
                        distance,
                        mesh_scale,
                        transform_matrix,
                        BHWC=False
                    )

                z_proj = torch.cat([z_proj_lr, z_proj_hr], dim=-1)
            else:
                z_proj = z_proj_lr

            z_global = torch.cat([z_clstoken, z_regtokens], dim=1)


        if return_geometry:
            return z_global, z_proj, projection_geometry
        return z_global, z_proj

    @torch.no_grad()
    def visualize_projection(
        self,
        image: torch.Tensor,
        camera_angle_x: torch.Tensor,
        distance: torch.Tensor,
        mesh_scale: torch.Tensor,
        transform_matrix: Optional[torch.Tensor] = None,
        save_dir: Optional[str] = None,
        prefix: str = "proj_vis",
    ) -> List[Image.Image]:
        """
        Visualize the projected 3D grid points on the input image.

        This is a convenience method that delegates to ProjGrid.visualize_projection.

        Args:
            image: Input image tensor [B, C, H, W], in [0, 1] range (before ImageNet normalization)
            camera_angle_x: Camera FOV angle, shape [B]
            distance: Camera distance, shape [B]
            mesh_scale: Mesh scale factor, shape [B]
            transform_matrix: Optional camera transform matrix, shape [B, 4, 4]
            save_dir: Directory to save visualizations (optional)
            prefix: Prefix for saved files

        Returns:
            List of PIL Images with projected points overlaid
        """
        return self.proj_grid.visualize_projection(
            image=image,
            camera_angle_x=camera_angle_x,
            distance=distance,
            mesh_scale=mesh_scale,
            transform_matrix=transform_matrix,
            save_dir=save_dir,
            prefix=prefix,
        )


class DinoV3VaeProjFeatureExtractor(nn.Module):
    """DINOv3 + Flux VAE Feature Extractor with Gated Fusion and View-Aligned Projection."""
    def __init__(
        self,
        dino_model_name: str,
        vae_model_name: str = "black-forest-labs/FLUX.1-dev",
        image_size: int = 512,
        grid_resolution: int = 16,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.image_size = image_size
        self.grid_resolution = grid_resolution

        self.cache_dir = guard_huggingface_cache(cache_dir)
        self.dino_model = load_huggingface_pretrained(
            DINOv3ViTModel.from_pretrained,
            dino_model_name,
            cache_dir=self.cache_dir,
        )
        self.dino_model.eval()
        self.dino_model.requires_grad_(False)

        self.dino_transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.patch_size = self.dino_model.config.patch_size
        self.patch_number = image_size // self.patch_size
        self.embed_dim = self.dino_model.config.hidden_size

        self.vae_model_name = vae_model_name
        self._vae = None
        self.vae_channels = 16
        self.vae_downsample = 8

        self.proj_grid = ProjGrid(
            grid_resolution=grid_resolution,
            image_resolution=image_size,
        )

        self.dino_proj_channels = self.embed_dim
        self.vae_proj_channels = self.vae_channels
        self.proj_channels = self.embed_dim

    def _load_vae(self):
        """Lazy-load Flux VAE encoder."""
        if self._vae is not None:
            return
        from diffusers import AutoencoderKL
        device = next(self.dino_model.parameters()).device
        vae = load_huggingface_pretrained(
            AutoencoderKL.from_pretrained,
            self.vae_model_name,
            subfolder="vae",
            torch_dtype=torch.float32,
            cache_dir=self.cache_dir,
        )
        vae.eval()
        vae.requires_grad_(False)
        vae.to(device)
        self._vae = vae

    def to(self, device):
        super().to(device)
        self.dino_model.to(device)
        self.proj_grid.to(device)
        if self._vae is not None:
            self._vae.to(device)
        return self

    def cuda(self):
        super().cuda()
        self.dino_model.cuda()
        self.proj_grid.cuda()
        if self._vae is not None:
            self._vae.cuda()
        return self

    def cpu(self):
        super().cpu()
        self.dino_model.cpu()
        self.proj_grid.cpu()
        if self._vae is not None:
            self._vae.cpu()
        return self

    def _extract_dino_features(self, image: torch.Tensor) -> torch.Tensor:
        """Extract DINOv3 features from normalized image."""
        image = image.to(self.dino_model.embeddings.patch_embeddings.weight.dtype)
        hidden_states = self.dino_model.embeddings(image, bool_masked_pos=None)
        position_embeddings = self.dino_model.rope_embeddings(image)
        for layer_module in self.dino_model.layer:
            hidden_states = layer_module(
                hidden_states,
                position_embeddings=position_embeddings,
            )
        return F.layer_norm(hidden_states, hidden_states.shape[-1:])

    @torch.no_grad()
    def _extract_vae_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Extract Flux VAE latent from unnormalized image [0,1]."""
        self._load_vae()
        image_normalized = image * 2.0 - 1.0
        image_normalized = image_normalized.to(self._vae.dtype)
        posterior = self._vae.encode(image_normalized)
        latent = posterior.latent_dist.mode()
        latent = latent * self._vae.config.scaling_factor
        return latent.float()

    def forward(
        self,
        image: Union[torch.Tensor, List[Image.Image]],
        camera_angle_x: Optional[torch.Tensor] = None,
        distance: Optional[torch.Tensor] = None,
        mesh_scale: Optional[torch.Tensor] = None,
        transform_matrix: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract gated features from the image.

        Returns:
            Tuple of (global_features, proj_semantic, proj_color):
            - global_features: [B, num_global_tokens, embed_dim] (DINOv3 CLS + registers)
            - proj_semantic: [B, grid_res³, embed_dim] (DINOv3 projected features)
            - proj_color: [B, grid_res³, vae_channels] (VAE projected features)
        """
        if isinstance(image, torch.Tensor):
            assert image.ndim == 4
        elif isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image)
            image = [i.resize((self.image_size, self.image_size), Image.LANCZOS) for i in image]
            image = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in image]
            image = [torch.from_numpy(i).permute(2, 0, 1).float() for i in image]
            image = torch.stack(image).cuda()
        else:
            raise ValueError(f"Unsupported type of image: {type(image)}")

        B = image.shape[0]
        image_raw = image.clone()

        if camera_angle_x is None or distance is None or mesh_scale is None:
            raise ValueError("camera_angle_x, distance, and mesh_scale must be provided")

        with torch.no_grad():
            dino_input = self.dino_transform(image)
            z = self._extract_dino_features(dino_input)

            z_clstoken = z[:, 0:1]
            num_reg = getattr(self.dino_model.config, 'num_register_tokens', 4)
            z_regtokens = z[:, 1:1+num_reg]
            z_patchtokens = z[:, 1+num_reg:]

            z_patchtokens_spatial = z_patchtokens.reshape(
                B, self.patch_number, self.patch_number, -1
            )

            proj_semantic = self.proj_grid(
                z_patchtokens_spatial,
                camera_angle_x, distance, mesh_scale, transform_matrix,
            )

            z_global = torch.cat([z_clstoken, z_regtokens], dim=1)

            vae_latent = self._extract_vae_latent(image_raw)

            proj_color = self.proj_grid(
                vae_latent,
                camera_angle_x, distance, mesh_scale, transform_matrix,
                BHWC=False,
            )

        return z_global, proj_semantic, proj_color


class ImageConditionedProjMixin:
    """
    Mixin for image-conditioned models with view-aligned projection.

    This mixin adds support for extracting view-aligned features from images
    using camera parameters.

    Args:
        image_cond_model: Configuration for the image conditioning model.
    """
    def __init__(
        self,
        *args,
        image_cond_model: Optional[dict] = None,
        conditioning: Optional[dict] = None,
        spatial_control_debug: Optional[dict] = None,
        **kwargs,
    ):
        self.conditioning_spec = (
            resolve_conditioning_spec(conditioning) if conditioning is not None else None
        )
        if self.conditioning_spec is not None:
            expected_image_cond = self.conditioning_spec.trainer_image_cond_model()
            if image_cond_model is not None:
                duplicate = dict(image_cond_model)
                duplicate.setdefault(
                    'image_attn_mode', self.conditioning_spec.image_attn_mode
                )
                if duplicate != expected_image_cond:
                    raise ValueError(
                        "image_cond_model conflicts with canonical conditioning config"
                    )
            image_cond_model = expected_image_cond
        if image_cond_model is None:
            raise ValueError("image_cond_model or canonical conditioning is required")

        self.image_cond_model_config = image_cond_model
        self.image_cond_model = None
        self.image_attn_mode = (
            self.conditioning_spec.image_attn_mode
            if self.conditioning_spec is not None
            else image_cond_model.get(
                'image_attn_mode',
                image_cond_model.get('args', {}).get('image_attn_mode', 'cross'),
            )
        )
        self.spatial_control_spec = (
            self.conditioning_spec.spatial_control
            if self.conditioning_spec is not None
            else None
        )
        if self.image_attn_mode == SPATIAL_CONTROL_MODE and self.spatial_control_spec is None:
            raise ValueError(
                "spatial_control mode requires canonical trainer.args.conditioning"
            )
        self.spatial_control_debug_sink = SpatialControlDebugSink(spatial_control_debug)
        super().__init__(*args, **kwargs)

    def request_spatial_control_debug_export(
        self,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Arm the next spatial condition/model forward for one debug export."""
        if self.image_attn_mode != SPATIAL_CONTROL_MODE:
            raise ValueError("Spatial debug export requires spatial_control mode")
        if not self.spatial_control_debug_sink.enabled:
            return False
        metadata = dict(metadata or {})
        visible_ids = [
            value.strip()
            for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if value.strip()
        ]
        metadata.setdefault(
            "visible_physical_gpu_ids", visible_ids
        )
        metadata.setdefault("code_identity", collect_code_identity())
        metadata.setdefault(
            "checkpoint_identity",
            {
                **copy.deepcopy(getattr(self, "checkpoint_provenance", {})),
                "current_step": getattr(self, "step", None),
                "output_dir": getattr(self, "output_dir", None),
            },
        )
        metadata.setdefault(
            "precision_policy",
            {
                "legacy_projection": "existing ambient-autocast behavior",
                "spatial_geometry": "FP32 with ambient autocast disabled",
                "training_mode": getattr(self, "mix_precision_mode", None),
                "training_dtype": str(getattr(self, "mix_precision_dtype", None)),
                "control_masks": "torch.bool",
            },
        )
        return self.spatial_control_debug_sink.request_capture(metadata)

    def _maybe_request_training_debug_export(self) -> bool:
        """Arm rank-zero interval capture immediately before a train forward."""
        if self.image_attn_mode != SPATIAL_CONTROL_MODE:
            return False
        interval = self.spatial_control_debug_sink.config.interval
        step = int(getattr(self, 'step', 0))
        if interval is None or step % interval != 0:
            return False
        return self.request_spatial_control_debug_export(
            {
                "trigger": "training_interval",
                "training_step_before_update": step,
            }
        )

    def run_step(self, data_list):
        """Arm optional spatial debug export, then preserve the base train step."""
        self._maybe_request_training_debug_export()
        return super().run_step(data_list)

    def _raise_pending_spatial_control_debug_error(self) -> None:
        """Rank-zero callback used only by trainer-level safe rendezvous."""
        self.spatial_control_debug_sink.raise_pending_error()

    @staticmethod
    def _debug_scalar_camera_value(value, sample_index: int):
        if value is None:
            return None
        tensor = torch.as_tensor(value).detach().float().cpu().reshape(-1)
        if tensor.numel() == 0:
            return None
        index = 0 if tensor.numel() == 1 else sample_index
        if index >= tensor.numel():
            return None
        return float(tensor[index])

    def _spatial_debug_camera_metadata(
        self,
        *,
        camera_angle_x,
        distance,
        mesh_scale,
        scene_roi_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        sample = self.spatial_control_debug_sink.config.sample_index
        if scene_roi_metadata is not None:
            if scene_roi_metadata.get("adaptive_scene") is True:
                def sample_value(name):
                    value = scene_roi_metadata.get(name)
                    if isinstance(value, torch.Tensor) and value.ndim >= 1:
                        index = min(sample, value.shape[0] - 1)
                        return value[index].detach().cpu().tolist()
                    return value

                return {
                    "sample_index": sample,
                    "transform_policy": (
                        "crop-frustum-front-anchored-scene-canonical-r16"
                    ),
                    "roi_center_scene": sample_value("roi_center_scene"),
                    "roi_side_scene": sample_value("roi_side_scene"),
                    "z_start_camera": sample_value("z_start_camera"),
                    "support_category_counts": sample_value(
                        "support_category_counts"
                    ),
                }
            start = scene_roi_metadata.get("roi_start_ijk")
            if isinstance(start, torch.Tensor) and start.ndim >= 2:
                start = start[sample].detach().cpu().tolist()
            resolution = scene_roi_metadata.get("scene_grid_resolution")
            if isinstance(resolution, torch.Tensor):
                flat_resolution = resolution.detach().cpu().reshape(-1)
                resolution = (
                    int(flat_resolution[min(sample, flat_resolution.numel() - 1)])
                    if flat_resolution.numel()
                    else None
                )
            return {
                "sample_index": sample,
                "transform_policy": "original-camera-scene-roi",
                "scene_grid_resolution": resolution,
                "roi_start_ijk": start,
            }
        proj_grid = getattr(self.image_cond_model, "proj_grid", None)
        transform = getattr(proj_grid, "front_view_transform_matrix", None)
        return {
            "sample_index": sample,
            "camera_angle_x_radians": self._debug_scalar_camera_value(
                camera_angle_x, sample
            ),
            "distance": self._debug_scalar_camera_value(distance, sample),
            "mesh_scale": self._debug_scalar_camera_value(mesh_scale, sample),
            "transform_policy": "fixed-front-view",
            "front_view_transform_matrix": (
                transform.detach().float().cpu().tolist()
                if isinstance(transform, torch.Tensor)
                else None
            ),
        }

    def _init_image_cond_model(self):
        """Initialize the image conditioning model."""
        def build_model():
            model_name = self.image_cond_model_config['name']
            model_args = self.image_cond_model_config.get('args', {})

            if model_name == 'DinoV3ProjFeatureExtractor':
                self.image_cond_model = DinoV3ProjFeatureExtractor(**model_args)
            elif model_name == 'DinoV3VaeProjFeatureExtractor':
                self.image_cond_model = DinoV3VaeProjFeatureExtractor(**model_args)
            elif model_name == 'DinoV3SceneRoiFeatureExtractor':
                from .scene_roi_image_conditioned_proj import (
                    DinoV3SceneRoiFeatureExtractor,
                )
                self.image_cond_model = DinoV3SceneRoiFeatureExtractor(**model_args)
            elif model_name == 'DinoV3AdaptiveSceneFeatureExtractor':
                from .adaptive_scene_image_conditioned_proj import (
                    DinoV3AdaptiveSceneFeatureExtractor,
                )
                self.image_cond_model = DinoV3AdaptiveSceneFeatureExtractor(
                    **model_args
                )
            elif model_name == 'CachedDualDinoSceneFeatureExtractor':
                from .cached_dual_dino_conditioned_proj import (
                    CachedDualDinoSceneFeatureExtractor,
                )
                self.image_cond_model = CachedDualDinoSceneFeatureExtractor(
                    **model_args
                )
            elif model_name == 'OccludedAmodalLocalDinoFeatureExtractor':
                from .occluded_amodal_local_dino import (
                    OccludedAmodalLocalDinoFeatureExtractor,
                )
                self.image_cond_model = OccludedAmodalLocalDinoFeatureExtractor(
                    **model_args
                )
            elif model_name == 'SLatLocalDinoNafSparseFeatureExtractor':
                from .slat_local_dino_naf_sparse import (
                    SLatLocalDinoNafSparseFeatureExtractor,
                )
                self.image_cond_model = SLatLocalDinoNafSparseFeatureExtractor(
                    **model_args
                )
            elif model_name == 'SLatOccludedAmodalDinoNafFeatureExtractor':
                from .slat_occluded_amodal_dino_naf import (
                    SLatOccludedAmodalDinoNafFeatureExtractor,
                )
                self.image_cond_model = (
                    SLatOccludedAmodalDinoNafFeatureExtractor(**model_args)
                )
            elif model_name == 'PortableSLatDinoNafFeatureExtractor':
                from .slat_occluded_amodal_dino_naf import (
                    PortableSLatDinoNafFeatureExtractor,
                )
                self.image_cond_model = PortableSLatDinoNafFeatureExtractor(
                    **model_args
                )
            else:
                from . import image_conditioned
                self.image_cond_model = getattr(image_conditioned, model_name)(**model_args)

            self.image_cond_model.cuda()

            if hasattr(self.image_cond_model, 'proj_channels'):
                self._proj_channels = self.image_cond_model.proj_channels
            else:
                self._proj_channels = getattr(self.image_cond_model, 'embed_dim', None)
            self._vae_proj_channels = getattr(self.image_cond_model, 'vae_proj_channels', None)

        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            build_model()
            return

        device_count = max(torch.cuda.device_count(), 1)
        is_local_master = dist.get_rank() % device_count == 0

        def build_for_phase(should_build):
            local_error = None
            if should_build:
                try:
                    build_model()
                except Exception as exc:
                    local_error = {
                        'rank': dist.get_rank(),
                        'type': type(exc).__name__,
                        'message': str(exc)[:1000],
                    }
            errors = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(errors, local_error)
            failure = next((error for error in errors if error is not None), None)
            if failure is not None:
                message = (
                    'Image-conditioner initialization failed on rank '
                    f"{failure['rank']}: {failure['type']}: {failure['message']}"
                )
                if failure['type'] == SpatialControlStorageError.__name__:
                    raise SpatialControlStorageError(message)
                raise RuntimeError(message)

        build_for_phase(is_local_master)
        build_for_phase(not is_local_master)

    def init_models_and_more(self, **kwargs):
        """Override to handle image_cond_model initialization."""
        if self.image_cond_model is None:
            self._init_image_cond_model()

        if bool(getattr(self.image_cond_model, 'scene_roi_conditioning', False)):
            dataset_header = getattr(self.dataset, 'header', None)
            runtime_identity = getattr(self.image_cond_model, 'runtime_identity', None)
            if not isinstance(dataset_header, Mapping) or not isinstance(
                runtime_identity, Mapping
            ):
                raise ValueError(
                    "scene ROI training requires dataset and runtime DINO identities"
                )
            if dataset_header.get('dino_identity') != dict(runtime_identity):
                raise ValueError(
                    "scene ROI manifest DINO identity differs from runtime model"
                )
            cached_run_identity = getattr(
                self.image_cond_model, 'run_identity_sha256', None
            )
            if cached_run_identity is not None and dataset_header.get(
                'dino_run_identity_sha256'
            ) != cached_run_identity:
                raise ValueError(
                    "training index and cached DINO run identities differ"
                )

        self._image_cond_module = self.image_cond_model

        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            denoiser = self.models.get('denoiser')
            if denoiser is None:
                raise ValueError("Spatial control requires a denoiser model")
            self.spatial_control_validation = validate_spatial_control_setup(
                denoiser,
                self.image_cond_model,
                effective_mode=self.image_attn_mode,
                spatial_spec=self.spatial_control_spec,
            )
            if self.spatial_control_debug_sink.enabled:
                denoiser.set_spatial_control_debug_sink(
                    self.spatial_control_debug_sink
                )

        proj_params = [p for p in self.image_cond_model.parameters() if p.requires_grad]
        if self.is_master:
            if proj_params:
                print(f'\nWARNING: image_cond_model has {len(proj_params)} trainable params, '
                      f'but is NOT registered in self.models. These will NOT be trained!')
            else:
                print(f'\nimage_cond_model has no trainable parameters, skipping DDP/optimizer registration.')

        super().init_models_and_more(**kwargs)


    _IMAGE_COND_BACKBONE_PREFIX = 'model.'

    def _filter_image_cond_state_dict(self, state_dict: dict) -> dict:
        """Keep only non-backbone keys (proj_grid, etc.) from image_cond state_dict."""
        return {k: v for k, v in state_dict.items()
                if not k.startswith(self._IMAGE_COND_BACKBONE_PREFIX)}

    def _fill_denoiser_proj_linear_from_image_cond(
        self,
        denoiser_ckpt: dict,
        denoiser_state_dict: dict,
        image_cond_ckpt_path: Optional[str] = None,
    ) -> dict:
        """Fill missing per-block proj_linear weights in denoiser checkpoint."""
        if self.image_attn_mode != 'proj':
            return denoiser_ckpt

        proj_linear_keys = [k for k in denoiser_state_dict.keys()
                            if '.cross_attn.proj_linear.' in k]
        if not proj_linear_keys:
            return denoiser_ckpt

        for k in proj_linear_keys:
            if k in denoiser_ckpt:
                expected_shape = denoiser_state_dict[k].shape
                actual_shape = denoiser_ckpt[k].shape
                if expected_shape != actual_shape:
                    if k.endswith('.weight') and len(expected_shape) == 2:
                        out_f, new_in_f = expected_shape
                        _, old_in_f = actual_shape
                        if new_in_f > old_in_f and out_f == actual_shape[0]:
                            if self.is_master:
                                print(f'\n  [NAF Compat] Padding proj_linear weight {k}: '
                                      f'{actual_shape} -> {expected_shape} (zero-pad hr half)')
                            new_w = torch.zeros(expected_shape, dtype=denoiser_ckpt[k].dtype,
                                                device=denoiser_ckpt[k].device)
                            new_w[:, :old_in_f] = denoiser_ckpt[k]
                            denoiser_ckpt[k] = new_w
                        else:
                            if self.is_master:
                                print(f'\n  Warning: proj_linear {k} shape mismatch '
                                      f'{actual_shape} vs {expected_shape}, using model init')
                            denoiser_ckpt[k] = denoiser_state_dict[k]

        missing_proj_keys = [k for k in proj_linear_keys if k not in denoiser_ckpt]
        if not missing_proj_keys:
            return denoiser_ckpt

        if self.is_master:
            print(f'\n  [Compat] Denoiser ckpt missing {len(missing_proj_keys)} per-block proj_linear keys.')
            print(f'           Attempting to load from image_cond proj_linear: {image_cond_ckpt_path}')

        old_proj_linear_w = None
        old_proj_linear_b = None

        if image_cond_ckpt_path is not None:
            import os as _os
            if _os.path.exists(image_cond_ckpt_path):
                try:
                    ic_ckpt = _load_finetune_state_dict_dist(
                        image_cond_ckpt_path,
                        device=self.device,
                    )
                    old_proj_linear_w = ic_ckpt.get('proj_linear.weight')
                    old_proj_linear_b = ic_ckpt.get('proj_linear.bias')
                except Exception as e:
                    if self.is_master:
                        print(f'           Warning: Failed to load image_cond ckpt: {e}')

        if old_proj_linear_w is None:
            raise RuntimeError(
                f'Denoiser checkpoint is missing per-block proj_linear keys '
                f'(e.g. {missing_proj_keys[0]}), and no image_cond proj_linear '
                f'was found to broadcast from. Cannot proceed.'
            )

        if self.is_master:
            print(f'           Found image_cond proj_linear: weight {old_proj_linear_w.shape}, bias {old_proj_linear_b.shape}')
            print(f'           Broadcasting to {len(missing_proj_keys)} per-block keys...')

        for k in missing_proj_keys:
            if k.endswith('.weight'):
                expected_shape = denoiser_state_dict[k].shape
                if expected_shape != old_proj_linear_w.shape:
                    out_f, new_in_f = expected_shape
                    _, old_in_f = old_proj_linear_w.shape
                    if new_in_f > old_in_f and out_f == old_proj_linear_w.shape[0]:
                        new_w = torch.zeros(expected_shape, dtype=old_proj_linear_w.dtype)
                        new_w[:, :old_in_f] = old_proj_linear_w
                        denoiser_ckpt[k] = new_w
                    else:
                        denoiser_ckpt[k] = denoiser_state_dict[k]
                else:
                    denoiser_ckpt[k] = old_proj_linear_w.clone()
            elif k.endswith('.bias'):
                denoiser_ckpt[k] = old_proj_linear_b.clone()

        return denoiser_ckpt

    def _master_params_to_state_dicts(self, master_params):
        """Override to skip image_cond checkpoint entirely.

        image_cond model no longer has trainable parameters:
        - proj_linear has been moved to per-block ProjectAttention in the denoiser
        - DINOv3 backbone is frozen and loaded from pretrained weights
        - ProjGrid only contains fixed register_buffers (grid_points, front_view_transform_matrix)
        So there is nothing worth saving for image_cond.
        """
        state_dicts = super()._master_params_to_state_dicts(master_params)
        state_dicts.pop('image_cond', None)
        return state_dicts

    def _load_spatial_control_ema(self, load_dir, step):
        """Strictly load EMA on rank zero and fail every rank together."""
        import os as _os

        def load_spatial_ema():
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = {}
                for name, model in self.models.items():
                    ema_path = _os.path.join(
                        load_dir,
                        'ckpts',
                        f'{name}_ema{ema_rate}_step{step:07d}.pt',
                    )
                    ema_ckpt = torch.load(
                        ema_path,
                        map_location=self.device,
                        weights_only=True,
                    )
                    prepare_native = getattr(self, '_prepare_native_model_checkpoint', None)
                    if callable(prepare_native):
                        ema_ckpt = prepare_native(name, ema_ckpt, is_ema=True)
                    validate_strict_state_dict(
                        ema_ckpt,
                        model.state_dict(),
                        label=f'{name} EMA {ema_rate}',
                    )
                    ema_ckpts[name] = ema_ckpt
                self._state_dicts_to_master_params(self.ema_params[i], ema_ckpts)
            return True

        try:
            return run_rank_zero_call(
                load_spatial_ema,
                context='spatial-control EMA resume',
            )
        except Exception as exc:
            raise RuntimeError(f'Spatial-control EMA resume failed: {exc}') from exc

    def load(self, load_dir, step=0):
        """
        Override to handle:
        1. Old checkpoints that don't have image_cond_step*.pt
        2. Partial image_cond checkpoints (only proj_linear + proj_grid, no DINOv3 backbone)
        """
        import os as _os

        if self.is_master:
            print(f'\nLoading checkpoint from step {step}...', end='')

        misc_ckpt = torch.load(
            read_file_dist(
                _os.path.join(
                    load_dir, 'ckpts', f'misc_step{step:07d}.pt'
                )
            ),
            map_location=torch.device('cpu'),
            weights_only=False,
        )
        prepare_native_misc = getattr(self, '_prepare_native_misc_checkpoint', None)
        if callable(prepare_native_misc):
            misc_ckpt = prepare_native_misc(misc_ckpt)
        self._validate_paired_training_rng_resume(misc_ckpt)
        prepare_sampler_resume = getattr(
            self, '_prepare_data_sampler_checkpoint_load', None
        )
        if callable(prepare_sampler_resume):
            load_sampler_state = prepare_sampler_resume(misc_ckpt)
        else:
            load_sampler_state = True
        validate_sampler_resume = getattr(
            self, '_validate_data_sampler_resume_identity', None
        )
        if not callable(prepare_sampler_resume) and callable(
            validate_sampler_resume
        ):
            validate_sampler_resume(misc_ckpt.get('data_sampler'))
        elif not callable(prepare_sampler_resume):
            validate_identity = getattr(
                self.data_sampler,
                'validate_state_dict_identity',
                None,
            )
            if callable(validate_identity):
                validate_identity(misc_ckpt.get('data_sampler'))
            elif getattr(
                getattr(self, 'dataset', None),
                'requires_exact_unprefetched_resume',
                False,
            ):
                raise RuntimeError(
                    'exact-resume dataset requires a sampler identity '
                    'validator'
                )
        validate_consumption = getattr(
            self,
            '_validate_complete_partial_consumption_resume',
            None,
        )
        if callable(validate_consumption):
            validate_consumption(misc_ckpt)

        model_ckpts = {}
        for name, model in self.models.items():
            ckpt_path = _os.path.join(load_dir, 'ckpts', f'{name}_step{step:07d}.pt')

            if name == 'image_cond':
                if not _os.path.exists(ckpt_path):
                    if self.is_master:
                        print(f'\n  image_cond checkpoint not found at {ckpt_path}, using freshly initialised weights.')
                    model_ckpts[name] = model.state_dict()
                    continue

                try:
                    model_ckpt = torch.load(
                        read_file_dist(ckpt_path),
                        map_location=self.device, weights_only=True)
                except Exception as e:
                    if self.is_master:
                        print(f'\n  Failed to load image_cond checkpoint: {e}. Using freshly initialised weights.')
                    model_ckpts[name] = model.state_dict()
                    continue

                missing, unexpected = model.load_state_dict(model_ckpt, strict=False)
                non_backbone_missing = [k for k in missing
                                        if not k.startswith(self._IMAGE_COND_BACKBONE_PREFIX)]
                if non_backbone_missing and self.is_master:
                    print(f'\n  Warning: unexpected missing keys in image_cond ckpt: {non_backbone_missing}')
                if unexpected and self.is_master:
                    print(f'\n  Warning: unexpected keys in image_cond ckpt: {unexpected}')

                full_sd = model.state_dict()
                full_sd.update(model_ckpt)
                model_ckpts[name] = full_sd
            else:
                model_ckpt = torch.load(
                    read_file_dist(ckpt_path),
                    map_location=self.device, weights_only=True)
                if name == 'denoiser' and self.image_attn_mode == 'proj':
                    ic_ckpt_path = _os.path.join(load_dir, 'ckpts', f'image_cond_step{step:07d}.pt')
                    model_ckpt = self._fill_denoiser_proj_linear_from_image_cond(
                        model_ckpt, model.state_dict(), ic_ckpt_path)
                prepare_native = getattr(self, '_prepare_native_model_checkpoint', None)
                if callable(prepare_native):
                    model_ckpt = prepare_native(name, model_ckpt)
                model_ckpts[name] = model_ckpt
                model.load_state_dict(model_ckpt)

        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        del model_ckpts

        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            self._load_spatial_control_ema(load_dir, step)
        elif self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = {}
                for name, model in self.models.items():
                    ema_path = _os.path.join(
                        load_dir, 'ckpts',
                        f'{name}_ema{ema_rate}_step{step:07d}.pt')
                    if name == 'image_cond':
                        if not _os.path.exists(ema_path):
                            ema_ckpts[name] = model.state_dict()
                            continue
                        try:
                            ema_ckpt = torch.load(ema_path, map_location=self.device, weights_only=True)
                        except Exception:
                            ema_ckpts[name] = model.state_dict()
                            continue
                        full_sd = model.state_dict()
                        full_sd.update(ema_ckpt)
                        ema_ckpts[name] = full_sd
                    else:
                        ema_ckpt = torch.load(ema_path, map_location=self.device, weights_only=True)
                        if name == 'denoiser' and self.image_attn_mode == 'proj':
                            ic_ema_path = _os.path.join(
                                load_dir, 'ckpts',
                                f'image_cond_ema{ema_rate}_step{step:07d}.pt')
                            ema_ckpt = self._fill_denoiser_proj_linear_from_image_cond(
                                ema_ckpt, model.state_dict(), ic_ema_path)
                        ema_ckpts[name] = ema_ckpt
                self._state_dicts_to_master_params(self.ema_params[i], ema_ckpts)
                del ema_ckpts

        try:
            self.optimizer.load_state_dict(misc_ckpt['optimizer'])
            _shape_ok = True
            for group in self.optimizer.param_groups:
                for p in group['params']:
                    state = self.optimizer.state.get(p)
                    if state is not None:
                        for sv in state.values():
                            if isinstance(sv, torch.Tensor) and sv.shape != () and sv.shape != p.shape:
                                _shape_ok = False
                                break
                    if not _shape_ok:
                        break
                if not _shape_ok:
                    break
            if not _shape_ok:
                if self.image_attn_mode == SPATIAL_CONTROL_MODE:
                    raise RuntimeError(
                        "Spatial-control resume requires an exact optimizer state"
                    )
                if self.is_master:
                    print(f'\n  Warning: optimizer state shape mismatch (likely NAF upgrade). '
                          f'Optimizer will start fresh.')
                self.optimizer.state.clear()
        except (ValueError, RuntimeError) as e:
            if self.image_attn_mode == SPATIAL_CONTROL_MODE:
                raise RuntimeError(
                    f"Spatial-control optimizer resume failed: {e}"
                ) from e
            if self.is_master:
                print(f'\n  Warning: could not load optimizer state ({e}). '
                      f'Optimizer will start fresh.')
        self.step = misc_ckpt['step']
        if load_sampler_state:
            self.data_sampler.load_state_dict(misc_ckpt['data_sampler'])
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            self.scaler.load_state_dict(misc_ckpt['scaler'])
        elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
            self.log_scale = misc_ckpt['log_scale']
        if self.lr_scheduler_config is not None:
            self.lr_scheduler.load_state_dict(misc_ckpt['lr_scheduler'])
        if self.elastic_controller_config is not None:
            self.elastic_controller.load_state_dict(misc_ckpt['elastic_controller'])
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            self.grad_clip.load_state_dict(misc_ckpt['grad_clip'])
        del misc_ckpt
        report_extension_resume = getattr(
            self, '_report_dataset_extension_resume_complete', None
        )
        if callable(report_extension_resume):
            report_extension_resume()

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print(' Done.')

        if self.world_size > 1:
            self.check_ddp()

    def _loud_spatial_migration_failure(
        self,
        *,
        checkpoint_path,
        projection_policy,
        error,
    ):
        """Make a rejected opt-in topology change impossible to overlook."""
        if not self.is_master:
            return
        border = "!" * 96
        print(
            "\n\033[91m"
            f"{border}\n"
            "CHECKPOINT TOPOLOGY MIGRATION REJECTED — NO WEIGHTS WERE LOADED\n"
            f"source: {checkpoint_path}\n"
            f"policy: {json.dumps(projection_policy.to_dict(), sort_keys=True)}\n"
            f"reason: {error}\n"
            f"{border}"
            "\033[0m\n"
        )

    def _publish_spatial_migration_report(
        self,
        *,
        report,
        checkpoint_path,
        projection_policy,
    ):
        """Publish one immutable rank-zero warm-start audit beside the run."""
        from ....inference.atomic_io import atomic_write_bytes_noreplace
        from ....inference.checkpoint import sha256_file

        source = Path(checkpoint_path).expanduser().resolve(strict=True)
        source_identity = None
        training_identity = getattr(
            self, "_spatial_training_start_identity", None
        )
        if isinstance(training_identity, Mapping):
            lineage = training_identity.get("training_lineage")
            if isinstance(lineage, Mapping):
                for row in lineage.get("parent_artifacts", []):
                    if (
                        isinstance(row, Mapping)
                        and row.get("path") == str(source)
                    ):
                        source_identity = {
                            "path": str(source),
                            "size_bytes": int(row["size_bytes"]),
                            "sha256": str(row["sha256"]),
                        }
                        break
        if source_identity is None:
            source_identity = {
                "path": str(source),
                "size_bytes": int(source.stat().st_size),
                "sha256": sha256_file(source),
            }

        payload = dict(report)
        payload.update(
            {
                "source_checkpoint": source_identity,
                "finetune_policy": projection_policy.to_dict(),
                "load_semantics": "model_only_warm_start",
                "optimizer_state_imported": False,
                "training_step_imported": False,
            }
        )
        launch_binding = getattr(
            self, "occluded_amodal_launch_binding", None
        )
        if launch_binding is not None:
            payload["occluded_amodal_launch_binding"] = copy.deepcopy(
                launch_binding
            )
            source_topology = getattr(
                self,
                "_occluded_amodal_source_checkpoint_topology",
                None,
            )
            if source_topology is None:
                raise RuntimeError(
                    "occluded-amodal checkpoint topology was not verified "
                    "from the normally loaded state"
                )
            payload["occluded_amodal_source_checkpoint_topology"] = (
                copy.deepcopy(source_topology)
            )
        encoded = (
            json.dumps(
                payload,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        destination = Path(self.output_dir) / "checkpoint_migration_report.json"
        atomic_write_bytes_noreplace(destination, encoded)
        border = "=" * 96
        print(
            "\n\033[92m"
            f"{border}\n"
            "CHECKPOINT LOAD SUCCESS — MODEL-ONLY WARM START\n"
            f"source: {payload['source_checkpoint']['path']}\n"
            f"sha256: {payload['source_checkpoint']['sha256']}\n"
            f"migration: {payload['mode']}\n"
            f"initialized target-only keys: {payload['initialized_key_count']} "
            f"({payload['transformer_block_count']} blocks)\n"
            "optimizer/sampler/scheduler/step state: NOT LOADED\n"
            f"audit: {destination.resolve()}\n"
            f"{border}"
            "\033[0m\n"
        )
        return str(destination.resolve())

    def _finetune_spatial_control(self, finetune_ckpt, projection_policy):
        if 'denoiser' not in finetune_ckpt:
            raise RuntimeError("Spatial-control finetune requires a denoiser checkpoint")

        legacy_projection_source = None
        if projection_policy.mode == 'legacy_proj_to_spatial':
            image_cond_path = finetune_ckpt.get('image_cond')
            if image_cond_path is not None:
                legacy_projection_source = _load_finetune_state_dict_dist(
                    image_cond_path,
                    device=self.device,
                )

        model_ckpts = {}
        topology_migration_report = {}
        for name, model in self.models.items():
            model_state_dict = model.state_dict()
            if name not in finetune_ckpt:
                if name == 'denoiser':
                    raise RuntimeError("Spatial-control finetune is missing denoiser")
                model_ckpts[name] = model_state_dict
                continue
            loaded = _load_finetune_state_dict_dist(
                finetune_ckpt[name],
                device=self.device,
            )
            if (
                name == "denoiser"
                and getattr(self, "occluded_amodal_launch_binding", None)
                is not None
            ):
                from ....utils.occluded_amodal_training_provenance import (
                    validate_occluded_amodal_checkpoint_topology,
                )

                self._occluded_amodal_source_checkpoint_topology = (
                    validate_occluded_amodal_checkpoint_topology(
                        self.occluded_amodal_launch_binding,
                        loaded,
                    )
                )
            loaded = self._remap_checkpoint_keys(loaded, model_state_dict)
            if name == 'denoiser':
                try:
                    loaded = prepare_spatial_finetune_state_dict(
                        loaded,
                        model_state_dict,
                        projection_policy=projection_policy,
                        target_image_attn_mode=self.image_attn_mode,
                        legacy_projection_source=legacy_projection_source,
                        migration_report=topology_migration_report,
                    )
                except (RuntimeError, ValueError) as exc:
                    if projection_policy.topology_migration_mode != 'none':
                        self._loud_spatial_migration_failure(
                            checkpoint_path=finetune_ckpt['denoiser'],
                            projection_policy=projection_policy,
                            error=exc,
                        )
                    raise
            else:
                validate_strict_state_dict(
                    loaded, model_state_dict, label=f'{name} finetune'
                )
            model.load_state_dict(loaded, strict=True)
            model_ckpts[name] = loaded

        if (
            topology_migration_report
            and getattr(self, "occluded_amodal_launch_binding", None)
            is not None
        ):
            from ....utils.occluded_amodal_training_provenance import (
                validate_occluded_amodal_launch_binding_current,
            )

            run_rank_zero_call(
                lambda: validate_occluded_amodal_launch_binding_current(
                    self.occluded_amodal_launch_binding
                ),
                context="occluded-amodal checkpoint post-load validation",
            )

        if topology_migration_report:
            run_rank_zero_call(
                lambda: self._publish_spatial_migration_report(
                    report=topology_migration_report,
                    checkpoint_path=finetune_ckpt['denoiser'],
                    projection_policy=projection_policy,
                ),
                context='spatial occupancy warm-start report publication',
            )

        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        if self.is_master:
            for index, _ in enumerate(self.ema_rate):
                self._state_dicts_to_master_params(self.ema_params[index], model_ckpts)
        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print('Done.')
        if self.world_size > 1:
            self.check_ddp()

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        """Override to tolerate DINOv3 backbone keys missing from image_cond checkpoint."""
        projection_policy = (
            self.projection_finetune_policy
            if projection_policy is None
            else projection_policy
        )
        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            return self._finetune_spatial_control(
                finetune_ckpt, projection_policy
            )

        ALLOWED_MISSING_KEYS = {'rope_phases'}

        if self.is_master:
            print('\nFinetuning from:')
            for name, path in finetune_ckpt.items():
                print(f'  - {name}: {path}')

        model_ckpts = {}
        for name, model in self.models.items():
            model_state_dict = model.state_dict()
            if name in finetune_ckpt:
                model_ckpt = _load_finetune_state_dict_dist(
                    finetune_ckpt[name],
                    device=self.device,
                )

                model_ckpt = self._remap_checkpoint_keys(model_ckpt, model_state_dict)

                for k, v in model_ckpt.items():
                    if k not in model_state_dict:
                        if self.is_master:
                            print(f'Warning: {k} not found in model_state_dict, skipped.')
                        model_ckpt[k] = None
                    elif model_ckpt[k].shape != model_state_dict[k].shape:
                        if '.cross_attn.proj_linear.weight' in k and len(model_ckpt[k].shape) == 2:
                            old_shape = model_ckpt[k].shape
                            new_shape = model_state_dict[k].shape
                            if new_shape[0] == old_shape[0] and new_shape[1] > old_shape[1]:
                                if self.is_master:
                                    print(f'Info: Zero-padding proj_linear weight {k}: {old_shape} -> {new_shape}')
                                new_w = torch.zeros(new_shape, dtype=model_ckpt[k].dtype)
                                new_w[:, :old_shape[1]] = model_ckpt[k]
                                model_ckpt[k] = new_w
                            else:
                                if self.is_master:
                                    print(f'Warning: {k} shape mismatch, {old_shape} vs {new_shape}, skipped.')
                                model_ckpt[k] = model_state_dict[k]
                        else:
                            if self.is_master:
                                print(f'Warning: {k} shape mismatch, {model_ckpt[k].shape} vs {model_state_dict[k].shape}, skipped.')
                            model_ckpt[k] = model_state_dict[k]
                model_ckpt = {k: v for k, v in model_ckpt.items() if v is not None}

                missing_keys = set(model_state_dict.keys()) - set(model_ckpt.keys())

                if name == 'denoiser':
                    ic_path = finetune_ckpt.get('image_cond')
                    proj_linear_missing = {k for k in missing_keys if '.cross_attn.proj_linear.' in k}
                    if proj_linear_missing:
                        model_ckpt = self._fill_denoiser_proj_linear_from_image_cond(
                            model_ckpt, model_state_dict, ic_path)
                        missing_keys = set(model_state_dict.keys()) - set(model_ckpt.keys())

                allowed = set(ALLOWED_MISSING_KEYS)
                if name == 'image_cond':
                    backbone_missing = {k for k in missing_keys
                                        if k.startswith(self._IMAGE_COND_BACKBONE_PREFIX)}
                    allowed |= backbone_missing
                    if backbone_missing and self.is_master:
                        print(f'Info: image_cond: {len(backbone_missing)} DINOv3 backbone keys '
                              f'not in ckpt (expected, using pretrained weights)')
                    proj_linear_missing = {k for k in missing_keys if k.startswith('proj_linear.')}
                    allowed |= proj_linear_missing

                unexpected_missing = missing_keys - allowed
                if unexpected_missing and self.is_master:
                    print(f'Error: Missing keys in checkpoint: {unexpected_missing}')
                    raise RuntimeError(f'Missing keys in checkpoint: {unexpected_missing}')
                if missing_keys & ALLOWED_MISSING_KEYS and self.is_master:
                    print(f'Info: Using model initialized values for: {missing_keys & ALLOWED_MISSING_KEYS}')

                for k in missing_keys:
                    model_ckpt[k] = model_state_dict[k]

                model_ckpts[name] = model_ckpt
                model.load_state_dict(model_ckpt)
            else:
                if self.is_master:
                    print(f'Warning: {name} not found in finetune_ckpt, skipped.')
                model_ckpts[name] = model_state_dict

        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        if self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                self._state_dicts_to_master_params(self.ema_params[i], model_ckpts)
        del model_ckpts

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print('Done.')

        if self.world_size > 1:
            self.check_ddp()

    def encode_image_proj(
        self,
        image: torch.Tensor,
        camera_angle_x: Optional[torch.Tensor] = None,
        distance: Optional[torch.Tensor] = None,
        mesh_scale: Optional[torch.Tensor] = None,
        transform_matrix: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        depth: Optional[torch.Tensor] = None,
        preoccupied_mask: Optional[torch.Tensor] = None,
        preoccupied_surface_normal: Optional[torch.Tensor] = None,
        scene_image: Optional[torch.Tensor] = None,
        scene_feature_queries_ndc: Optional[torch.Tensor] = None,
        scene_depth_queries_ndc: Optional[torch.Tensor] = None,
        scene_grid_camera_depth: Optional[torch.Tensor] = None,
        scene_grid_ray_forward_cosine: Optional[torch.Tensor] = None,
        scene_in_camera_mask: Optional[torch.Tensor] = None,
        scene_cell_size_camera_metric: Optional[torch.Tensor] = None,
        scene_roi_start_ijk: Optional[torch.Tensor] = None,
        scene_grid_resolution: Optional[int] = None,
        scene_target_support_mask: Optional[torch.Tensor] = None,
        scene_depth_estimator_valid_mask: Optional[torch.Tensor] = None,
        scene_roi_center: Optional[torch.Tensor] = None,
        scene_roi_side: Optional[torch.Tensor] = None,
        scene_z_start_camera: Optional[torch.Tensor] = None,
        scene_local_to_world: Optional[torch.Tensor] = None,
        scene_crop_box: Optional[torch.Tensor] = None,
        scene_a_crop: Optional[torch.Tensor] = None,
        scene_k_crop_audit: Optional[torch.Tensor] = None,
        scene_roi_support_category_counts: Optional[torch.Tensor] = None,
        cached_scene_patch_q: Optional[torch.Tensor] = None,
        cached_scene_patch_scale: Optional[torch.Tensor] = None,
        cached_sampled_depth: Optional[torch.Tensor] = None,
        cached_depth_delta_cells: Optional[torch.Tensor] = None,
        cached_depth_support_mask: Optional[torch.Tensor] = None,
        runtime_visible_depth_support_mask: Optional[torch.Tensor] = None,
        crop_patch_valid_ratio: Optional[torch.Tensor] = None,
        scene_patch_valid_ratio: Optional[torch.Tensor] = None,
        pair_key=None,
        occlusion_mixing_stats: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Encode the image with view-aligned projection.

        Supports 'proj' (DINOv3), 'gated_proj' (DINOv3 + VAE), and the
        spatial-control route. The latter carries the binary complete-context
        shell and its canonical xyz surface-normal field as separate tensors.
        """
        if self.image_cond_model is None:
            self._init_image_cond_model()

        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            if coords is not None:
                raise ValueError(
                    "spatial_control Phase 1 supports dense SS tokens only; coords is unsupported"
                )
            is_cached_dino = bool(
                getattr(self.image_cond_model, "sidecar_conditioning", False)
            )
            cached_depth_tuple = (
                cached_sampled_depth,
                cached_depth_delta_cells,
                cached_depth_support_mask,
            )
            has_cached_depth = any(
                value is not None for value in cached_depth_tuple
            )
            if has_cached_depth and not all(
                value is not None for value in cached_depth_tuple
            ):
                raise ValueError(
                    "cached depth evidence must be supplied as one complete tuple"
                )
            if depth is None and not is_cached_dino and not has_cached_depth:
                raise ValueError("spatial_control requires planar depth [B, 1, H, W]")
            if depth is not None and not isinstance(depth, torch.Tensor):
                raise TypeError("spatial_control depth must be a torch.Tensor")
            is_scene_roi = bool(
                getattr(self.image_cond_model, "scene_roi_conditioning", False)
            )
            is_adaptive_scene = bool(
                getattr(self.image_cond_model, "adaptive_scene_conditioning", False)
            )
            is_occluded_amodal = bool(
                getattr(
                    self.image_cond_model,
                    "occluded_amodal_conditioning",
                    False,
                )
            )
            if is_occluded_amodal:
                required_occluded = {
                    "scene_image": scene_image,
                    "scene_feature_queries_ndc": scene_feature_queries_ndc,
                    "scene_in_camera_mask": scene_in_camera_mask,
                    "crop_patch_valid_ratio": crop_patch_valid_ratio,
                    "scene_patch_valid_ratio": scene_patch_valid_ratio,
                }
                missing = [
                    name
                    for name, value in required_occluded.items()
                    if value is None
                ]
                if missing:
                    raise ValueError(
                        "occluded-amodal spatial control is missing: "
                        + ", ".join(missing)
                    )
                if not has_cached_depth and depth is None:
                    raise ValueError(
                        "occluded-amodal spatial control needs cached or planar depth"
                    )
                outputs = self.image_cond_model(
                    image,
                    scene_image=scene_image,
                    feature_queries_ndc=scene_feature_queries_ndc,
                    depth_queries_ndc=scene_depth_queries_ndc,
                    grid_camera_depth=scene_grid_camera_depth,
                    grid_ray_forward_cosine=scene_grid_ray_forward_cosine,
                    in_camera_mask=scene_in_camera_mask,
                    crop_patch_valid_ratio=crop_patch_valid_ratio,
                    scene_patch_valid_ratio=scene_patch_valid_ratio,
                    cell_size_camera_metric=scene_cell_size_camera_metric,
                    pair_key=pair_key,
                    return_geometry=True,
                )
            elif is_cached_dino:
                required_cached = {
                    "scene_feature_queries_ndc": scene_feature_queries_ndc,
                    "scene_in_camera_mask": scene_in_camera_mask,
                    "cached_scene_patch_q": cached_scene_patch_q,
                    "cached_scene_patch_scale": cached_scene_patch_scale,
                    "cached_sampled_depth": cached_sampled_depth,
                    "cached_depth_delta_cells": cached_depth_delta_cells,
                    "cached_depth_support_mask": cached_depth_support_mask,
                }
                missing = [
                    name for name, value in required_cached.items() if value is None
                ]
                if missing:
                    raise ValueError(
                        "cached dual-DINO spatial control is missing: "
                        + ", ".join(missing)
                    )
                outputs = self.image_cond_model(
                    image,
                    scene_patch_q=cached_scene_patch_q,
                    scene_patch_scale=cached_scene_patch_scale,
                    feature_queries_ndc=scene_feature_queries_ndc,
                    in_camera_mask=scene_in_camera_mask,
                    return_geometry=True,
                )
            elif is_scene_roi:
                required_scene_values = {
                    "scene_image": scene_image,
                    "scene_feature_queries_ndc": scene_feature_queries_ndc,
                    "scene_depth_queries_ndc": scene_depth_queries_ndc,
                    "scene_grid_camera_depth": scene_grid_camera_depth,
                    "scene_in_camera_mask": scene_in_camera_mask,
                    "scene_cell_size_camera_metric": (
                        scene_cell_size_camera_metric
                    ),
                    "scene_target_support_mask": scene_target_support_mask,
                    "scene_depth_estimator_valid_mask": (
                        scene_depth_estimator_valid_mask
                    ),
                }
                missing = [
                    name
                    for name, value in required_scene_values.items()
                    if value is None
                ]
                if missing:
                    raise ValueError(
                        "scene ROI spatial control is missing: "
                        + ", ".join(missing)
                    )
                assert scene_image is not None
                if is_adaptive_scene:
                    if scene_grid_ray_forward_cosine is None:
                        raise ValueError(
                            "adaptive scene spatial control is missing "
                            "scene_grid_ray_forward_cosine"
                        )
                    if scene_roi_start_ijk is not None or scene_grid_resolution is not None:
                        raise ValueError(
                            "adaptive scene metadata cannot mix fixed-R128 "
                            "roi_start/scene_grid_resolution"
                        )
                    adaptive_metadata = {
                        "scene_roi_center": scene_roi_center,
                        "scene_roi_side": scene_roi_side,
                        "scene_z_start_camera": scene_z_start_camera,
                        "scene_local_to_world": scene_local_to_world,
                        "scene_crop_box": scene_crop_box,
                        "scene_a_crop": scene_a_crop,
                        "scene_k_crop_audit": scene_k_crop_audit,
                        "scene_roi_support_category_counts": (
                            scene_roi_support_category_counts
                        ),
                    }
                    missing_adaptive = [
                        name
                        for name, value in adaptive_metadata.items()
                        if value is None
                    ]
                    if missing_adaptive:
                        raise ValueError(
                            "adaptive scene provenance is missing: "
                            + ", ".join(missing_adaptive)
                        )
                    batch_size = int(scene_image.shape[0])
                    token_count = self.image_cond_model.grid_resolution ** 3
                    adaptive_shapes = {
                        "scene_grid_ray_forward_cosine": (
                            scene_grid_ray_forward_cosine,
                            (batch_size, token_count),
                        ),
                        "scene_roi_center": (scene_roi_center, (batch_size, 3)),
                        "scene_roi_side": (scene_roi_side, (batch_size, 1)),
                        "scene_z_start_camera": (
                            scene_z_start_camera,
                            (batch_size, 1),
                        ),
                        "scene_local_to_world": (
                            scene_local_to_world,
                            (batch_size, 4, 4),
                        ),
                        "scene_crop_box": (scene_crop_box, (batch_size, 4)),
                        "scene_a_crop": (scene_a_crop, (batch_size, 3, 3)),
                        "scene_k_crop_audit": (
                            scene_k_crop_audit,
                            (batch_size, 3, 3),
                        ),
                        "scene_roi_support_category_counts": (
                            scene_roi_support_category_counts,
                            (batch_size, len(ROI_SUPPORT_CATEGORY_NAMES)),
                        ),
                    }
                    for name, (value, expected_shape) in adaptive_shapes.items():
                        if (
                            not isinstance(value, torch.Tensor)
                            or tuple(value.shape) != expected_shape
                        ):
                            raise ValueError(
                                f"{name} must have shape {expected_shape}"
                            )
                    if scene_roi_support_category_counts.dtype != torch.int64:
                        raise TypeError(
                            "scene_roi_support_category_counts must be int64"
                        )
                    for name, (value, _) in adaptive_shapes.items():
                        if name == "scene_roi_support_category_counts":
                            continue
                        if not torch.is_floating_point(value) or not bool(
                            torch.isfinite(value).all()
                        ):
                            raise ValueError(
                                f"{name} must be finite floating point"
                            )
                elif scene_grid_ray_forward_cosine is not None:
                    raise ValueError(
                        "fixed scene ROI cannot carry adaptive ray cosine"
                    )
                if not is_adaptive_scene:
                    configured_scene_resolution = int(
                        self.image_cond_model.scene_grid_resolution
                    )
                    if scene_grid_resolution is None:
                        raise ValueError(
                            "scene ROI requires scene_grid_resolution provenance"
                        )
                    provided_scene_resolution = torch.as_tensor(
                        scene_grid_resolution
                    )
                    if (
                        provided_scene_resolution.numel() == 0
                        or not bool(
                            (
                                provided_scene_resolution
                                == configured_scene_resolution
                            ).all()
                        )
                    ):
                        raise ValueError(
                            "scene ROI dataset/conditioner "
                            "scene_grid_resolution mismatch"
                        )
                if tuple(depth.shape[-2:]) != tuple(scene_image.shape[-2:]):
                    raise ValueError(
                        "scene ROI depth must match the original scene image"
                    )
                if (
                    not isinstance(scene_target_support_mask, torch.Tensor)
                    or tuple(scene_target_support_mask.shape)
                    != (scene_image.shape[0], self.image_cond_model.grid_resolution ** 3)
                    or scene_target_support_mask.dtype != torch.bool
                ):
                    raise ValueError(
                        "scene_target_support_mask must be bool [B,4096]"
                    )
                if (
                    not isinstance(scene_depth_estimator_valid_mask, torch.Tensor)
                    or tuple(scene_depth_estimator_valid_mask.shape)
                    != (scene_image.shape[0], *scene_image.shape[-2:])
                    or scene_depth_estimator_valid_mask.dtype != torch.bool
                ):
                    raise ValueError(
                        "scene_depth_estimator_valid_mask must be bool [B,H,W]"
                    )
                outputs = self.image_cond_model(
                    image,
                    scene_image=scene_image,
                    feature_queries_ndc=scene_feature_queries_ndc,
                    depth_queries_ndc=scene_depth_queries_ndc,
                    grid_camera_depth=scene_grid_camera_depth,
                    grid_ray_forward_cosine=scene_grid_ray_forward_cosine,
                    in_camera_mask=scene_in_camera_mask,
                    cell_size_camera_metric=scene_cell_size_camera_metric,
                    return_geometry=True,
                )
            else:
                if scene_image is not None:
                    raise ValueError(
                        "scene ROI tensors require DinoV3SceneRoiFeatureExtractor"
                    )
                if (
                    isinstance(image, torch.Tensor)
                    and tuple(depth.shape[-2:]) != tuple(image.shape[-2:])
                ):
                    raise ValueError(
                        "Spatial-control depth must use the condition image crop/resize"
                    )
                condition_size = getattr(self.image_cond_model, 'image_size', None)
                if condition_size is not None and tuple(depth.shape[-2:]) != (
                    int(condition_size), int(condition_size)
                ):
                    raise ValueError(
                        "Spatial-control depth resolution must match image_cond_model.image_size"
                    )
                outputs = self.image_cond_model(
                    image,
                    camera_angle_x=camera_angle_x,
                    distance=distance,
                    mesh_scale=mesh_scale,
                    transform_matrix=transform_matrix,
                    return_geometry=True,
                )
        else:
            outputs = self.image_cond_model(
                image,
                camera_angle_x=camera_angle_x,
                distance=distance,
                mesh_scale=mesh_scale,
                transform_matrix=transform_matrix,
            )

        is_gated = self.image_attn_mode == 'gated_proj'

        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            if is_occluded_amodal:
                (
                    cond_global,
                    cond_proj,
                    geometry,
                    global_image_valid_weight,
                    image_valid_weight,
                ) = outputs
            else:
                cond_global, cond_proj, geometry = outputs
                global_image_valid_weight = None
                image_valid_weight = None
            cond, uncond, field = _build_spatial_control_condition_with_field(
                cond_global,
                cond_proj,
                geometry,
                depth=depth,
                cached_sampled_depth=cached_sampled_depth,
                cached_depth_delta_cells=cached_depth_delta_cells,
                cached_depth_support_mask=cached_depth_support_mask,
                runtime_visible_depth_support_mask=(
                    runtime_visible_depth_support_mask
                ),
                preoccupied_mask=preoccupied_mask,
                preoccupied_surface_normal=preoccupied_surface_normal,
                global_image_valid_weight=global_image_valid_weight,
                image_valid_weight=image_valid_weight,
                config=self.spatial_control_spec,
            )
            if is_occluded_amodal:
                if (
                    not isinstance(occlusion_mixing_stats, torch.Tensor)
                    or tuple(occlusion_mixing_stats.shape)
                    != (cond_global.shape[0], 5)
                    or not torch.is_floating_point(occlusion_mixing_stats)
                    or not bool(torch.isfinite(occlusion_mixing_stats).all())
                    or not bool(
                        (
                            (occlusion_mixing_stats >= 0)
                            & (occlusion_mixing_stats <= 1)
                        ).all()
                    )
                ):
                    raise ValueError(
                        "occlusion_mixing_stats must be finite [B,5] fractions"
                    )
                names = (
                    "crop_ignore_pixel_fraction",
                    "scene_ignore_pixel_fraction",
                    "crop_patch_valid_mean",
                    "scene_patch_valid_mean",
                    "query_valid_mean",
                )
                self._occluded_amodal_last_stats = {
                    name: occlusion_mixing_stats[:, index]
                    .detach()
                    .float()
                    .mean()
                    for index, name in enumerate(names)
                }
                self._occluded_amodal_last_stats.update(
                    {
                        "dino_global_abs_mean": cond_global.detach()
                        .float()
                        .abs()
                        .mean(),
                        "dino_global_std": cond_global.detach().float().std(),
                        "dino_projected_abs_mean": cond_proj.detach()
                        .float()
                        .abs()
                        .mean(),
                        "dino_projected_std": cond_proj.detach().float().std(),
                        "dino_global_finite_fraction": torch.isfinite(
                            cond_global.detach()
                        )
                        .float()
                        .mean(),
                        "dino_projected_finite_fraction": torch.isfinite(
                            cond_proj.detach()
                        )
                        .float()
                        .mean(),
                    }
                )
                step_stats = getattr(
                    self, '_occluded_amodal_step_stats', None
                )
                if isinstance(step_stats, list):
                    step_stats.append(dict(self._occluded_amodal_last_stats))
            self.spatial_control_debug_sink.capture_condition(
                image=(
                    image
                    if (
                        isinstance(image, torch.Tensor)
                        and not is_cached_dino
                        and not is_occluded_amodal
                    )
                    else None
                ),
                projection_image=(
                    scene_image
                    if is_scene_roi and not is_occluded_amodal
                    else None
                ),
                target_support_mask=(
                    cached_depth_support_mask
                    if is_cached_dino
                    else (scene_target_support_mask if is_scene_roi else None)
                ),
                depth_estimator_valid_mask=(
                    scene_depth_estimator_valid_mask if is_scene_roi else None
                ),
                depth=depth,
                geometry=geometry,
                field=field,
                cond=cond,
                neg_cond=uncond,
                canonical_spec=self.conditioning_spec.to_dict(),
                camera_metadata=(
                    self._spatial_debug_camera_metadata(
                        camera_angle_x=camera_angle_x,
                        distance=distance,
                        mesh_scale=mesh_scale,
                        scene_roi_metadata=(
                            {
                                "scene_grid_resolution": scene_grid_resolution,
                                "roi_start_ijk": scene_roi_start_ijk,
                                "adaptive_scene": is_adaptive_scene,
                                "roi_center_scene": scene_roi_center,
                                "roi_side_scene": scene_roi_side,
                                "z_start_camera": scene_z_start_camera,
                                "support_category_counts": (
                                    scene_roi_support_category_counts
                                ),
                            }
                            if is_scene_roi
                            else None
                        ),
                    )
                    if self.spatial_control_debug_sink.enabled
                    else None
                ),
            )
            return cond, uncond

        if is_gated:
            cond_global, cond_proj_semantic, cond_proj_color = outputs
        else:
            cond_global, cond_proj = outputs

        if coords is not None:
            B = cond_global.shape[0]
            module = getattr(self, '_image_cond_module', self.image_cond_model)
            grid_res = module.grid_resolution
            batch_indices = coords[:, 0].long()
            x_coords = coords[:, 1].long()
            y_coords = coords[:, 2].long()
            z_coords = coords[:, 3].long()

            if is_gated:
                cond_proj_semantic = cond_proj_semantic.reshape(B, grid_res, grid_res, grid_res, -1)
                cond_proj_semantic = cond_proj_semantic[batch_indices, x_coords, y_coords, z_coords]
                cond_proj_color = cond_proj_color.reshape(B, grid_res, grid_res, grid_res, -1)
                cond_proj_color = cond_proj_color[batch_indices, x_coords, y_coords, z_coords]
            else:
                cond_proj = cond_proj.reshape(B, grid_res, grid_res, grid_res, -1)
                cond_proj = cond_proj[batch_indices, x_coords, y_coords, z_coords]

        if is_gated:
            cond = {
                'global': cond_global,
                'proj_semantic': cond_proj_semantic,
                'proj_color': cond_proj_color,
            }
            uncond = {
                'global': torch.zeros_like(cond_global),
                'proj_semantic': torch.zeros_like(cond_proj_semantic),
                'proj_color': torch.zeros_like(cond_proj_color),
            }
        else:
            cond = {'global': cond_global, 'proj': cond_proj}
            uncond = {'global': torch.zeros_like(cond_global), 'proj': torch.zeros_like(cond_proj)}

        return cond, uncond

    @torch.no_grad()
    def encode_image(self, image: Union[torch.Tensor, List[Image.Image]]) -> torch.Tensor:
        """
        Encode the image (standard mode without projection).
        """
        if self.image_cond_model is None:
            self._init_image_cond_model()

        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            raise ValueError(
                "spatial_control cannot encode without camera, planar depth, and control mask"
            )

        if self.image_attn_mode == 'proj':
            global_feat, proj_feat = self.image_cond_model(image)
            return {'global': global_feat, 'proj': proj_feat}
        else:
            features = self.image_cond_model(image)
            return features

    def _extract_camera_info(self, kwargs):
        """
        Extract camera info from kwargs.

        Supports two formats:
        1. ``camera_info`` mapping.
        2. Flat camera, depth, preoccupied-mask, and surface-normal fields.

        Returns:
            camera_info dict or None if not available
        """
        if 'camera_info' in kwargs:
            camera_info = dict(kwargs.pop('camera_info'))
            if 'distance' not in camera_info and 'camera_distance' in camera_info:
                camera_info['distance'] = camera_info['camera_distance']
            if 'scene_cond' in camera_info:
                if 'scene_image' in camera_info:
                    raise ValueError(
                        "camera_info cannot contain both scene_cond and scene_image"
                    )
                camera_info['scene_image'] = camera_info.pop('scene_cond')
            fixed_marker = camera_info.pop(
                'fixed_grid_occluded_amodal_input', None
            )
            runtime_gate = camera_info.get(
                'runtime_visible_depth_support_mask'
            )
            if fixed_marker is not None:
                marker = torch.as_tensor(fixed_marker)
                occluded_marker = torch.as_tensor(
                    camera_info.get('occluded_amodal_input', False)
                )
                if marker.dtype != torch.bool or not bool(marker.all()):
                    raise ValueError(
                        "fixed_grid_occluded_amodal_input must be all true bool"
                    )
                if (
                    occluded_marker.dtype != torch.bool
                    or not bool(occluded_marker.all())
                    or runtime_gate is None
                ):
                    raise ValueError(
                        "fixed-grid occluded input requires the occluded marker "
                        "and runtime visible-depth support"
                    )
            elif runtime_gate is not None:
                raise ValueError(
                    "runtime visible-depth support requires the fixed-grid marker"
                )
            return camera_info

        depth = kwargs.pop('depth', None)
        cached_dino_values = {
            'cached_scene_patch_q': kwargs.pop('cached_scene_patch_q', None),
            'cached_scene_patch_scale': kwargs.pop(
                'cached_scene_patch_scale', None
            ),
        }
        cached_depth_values = {
            'cached_sampled_depth': kwargs.pop('cached_sampled_depth', None),
            'cached_depth_delta_cells': kwargs.pop(
                'cached_depth_delta_cells', None
            ),
            'cached_depth_support_mask': kwargs.pop(
                'cached_depth_support_mask', None
            ),
        }
        runtime_depth_gate = kwargs.pop(
            'runtime_visible_depth_support_mask', None
        )
        has_cached_dino = any(
            value is not None for value in cached_dino_values.values()
        )
        has_cached_depth = any(
            value is not None for value in cached_depth_values.values()
        )
        missing_cached_depth = [
            name
            for name, value in cached_depth_values.items()
            if value is None
        ]
        if has_cached_depth and missing_cached_depth:
            raise ValueError(
                "incomplete cached depth evidence: "
                + ", ".join(missing_cached_depth)
            )
        occluded_marker = kwargs.pop('occluded_amodal_input', None)
        is_occluded_input = occluded_marker is not None
        fixed_grid_marker = kwargs.pop(
            'fixed_grid_occluded_amodal_input', None
        )
        is_fixed_grid_input = fixed_grid_marker is not None
        if is_fixed_grid_input:
            marker = torch.as_tensor(fixed_grid_marker)
            if marker.dtype != torch.bool or not bool(marker.all()):
                raise ValueError(
                    "fixed_grid_occluded_amodal_input must be all true bool"
                )
            if not is_occluded_input:
                raise ValueError(
                    "fixed-grid input requires occluded_amodal_input"
                )
            if runtime_depth_gate is None:
                raise ValueError(
                    "fixed-grid input requires runtime visible-depth support"
                )
        elif runtime_depth_gate is not None:
            raise ValueError(
                "runtime visible-depth support requires the fixed-grid marker"
            )
        if is_occluded_input:
            marker = torch.as_tensor(occluded_marker)
            if marker.dtype != torch.bool or not bool(marker.all()):
                raise ValueError("occluded_amodal_input must be all true bool")
            if has_cached_dino:
                raise ValueError(
                    "occluded-amodal online DINO cannot carry cached DINO maps"
                )
            scene_image = kwargs.pop('scene_cond', None)
            feature_queries = kwargs.pop('scene_feature_queries_ndc', None)
            in_camera = kwargs.pop('scene_in_camera_mask', None)
            patch_valid_ratio = kwargs.pop(
                'scene_patch_valid_ratio', None
            )
            crop_patch_valid_ratio = kwargs.pop(
                'crop_patch_valid_ratio', None
            )
            mixing_stats = kwargs.pop('occlusion_mixing_stats', None)
            pair_key = kwargs.pop('pair_key', None)
            missing = [
                name
                for name, value in {
                    'scene_cond': scene_image,
                    'scene_feature_queries_ndc': feature_queries,
                    'scene_in_camera_mask': in_camera,
                    'crop_patch_valid_ratio': crop_patch_valid_ratio,
                    'scene_patch_valid_ratio': patch_valid_ratio,
                    'occlusion_mixing_stats': mixing_stats,
                    'pair_key': pair_key,
                }.items()
                if value is None
            ]
            if not has_cached_depth:
                missing.append('cached depth evidence')
            if missing:
                raise ValueError(
                    "incomplete occluded-amodal camera info: "
                    + ", ".join(missing)
                )
            return {
                **cached_depth_values,
                'runtime_visible_depth_support_mask': runtime_depth_gate,
                'scene_image': scene_image,
                'scene_feature_queries_ndc': feature_queries,
                'scene_in_camera_mask': in_camera,
                'crop_patch_valid_ratio': crop_patch_valid_ratio,
                'scene_patch_valid_ratio': patch_valid_ratio,
                'occlusion_mixing_stats': mixing_stats,
                'pair_key': pair_key,
                'scene_local_to_world': kwargs.pop(
                    'scene_local_to_world', None
                ),
                'preoccupied_mask': kwargs.pop('preoccupied_mask', None),
                'preoccupied_surface_normal': kwargs.pop(
                    'preoccupied_surface_normal', None
                ),
                'depth': depth,
                'occluded_amodal': True,
            }
        if has_cached_dino:
            feature_queries = kwargs.pop('scene_feature_queries_ndc', None)
            in_camera = kwargs.pop('scene_in_camera_mask', None)
            missing = [
                name
                for name, value in cached_dino_values.items()
                if value is None
            ]
            if not has_cached_depth:
                missing.extend(cached_depth_values)
            if feature_queries is None:
                missing.append('scene_feature_queries_ndc')
            if in_camera is None:
                missing.append('scene_in_camera_mask')
            if missing:
                raise ValueError(
                    "incomplete cached dual-DINO camera info: "
                    + ", ".join(missing)
                )
            return {
                **cached_dino_values,
                **cached_depth_values,
                'scene_feature_queries_ndc': feature_queries,
                'scene_in_camera_mask': in_camera,
                'depth': depth,
                'preoccupied_mask': kwargs.pop('preoccupied_mask', None),
                'preoccupied_surface_normal': kwargs.pop(
                    'preoccupied_surface_normal', None
                ),
                'pair_key': kwargs.pop('pair_key', None),
                'cached_dual_dino': True,
            }
        scene_image = kwargs.pop('scene_cond', None)
        scene_values = {
            'scene_image': scene_image,
            'scene_feature_queries_ndc': kwargs.pop(
                'scene_feature_queries_ndc', None
            ),
            'scene_depth_queries_ndc': kwargs.pop(
                'scene_depth_queries_ndc', None
            ),
            'scene_grid_camera_depth': kwargs.pop(
                'scene_grid_camera_depth', None
            ),
            'scene_grid_ray_forward_cosine': kwargs.pop(
                'scene_grid_ray_forward_cosine', None
            ),
            'scene_in_camera_mask': kwargs.pop(
                'scene_in_camera_mask', None
            ),
            'scene_cell_size_camera_metric': kwargs.pop(
                'scene_cell_size_camera_metric', None
            ),
            'scene_roi_start_ijk': kwargs.pop('scene_roi_start_ijk', None),
            'scene_grid_resolution': kwargs.pop('scene_grid_resolution', None),
            'scene_target_support_mask': kwargs.pop(
                'scene_target_support_mask', None
            ),
            'scene_depth_estimator_valid_mask': kwargs.pop(
                'scene_depth_estimator_valid_mask', None
            ),
            'scene_roi_center': kwargs.pop('scene_roi_center', None),
            'scene_roi_side': kwargs.pop('scene_roi_side', None),
            'scene_z_start_camera': kwargs.pop('scene_z_start_camera', None),
            'scene_local_to_world': kwargs.pop('scene_local_to_world', None),
            'scene_crop_box': kwargs.pop('scene_crop_box', None),
            'scene_a_crop': kwargs.pop('scene_a_crop', None),
            'scene_k_crop_audit': kwargs.pop('scene_k_crop_audit', None),
            'scene_roi_support_category_counts': kwargs.pop(
                'scene_roi_support_category_counts', None
            ),
        }
        if any(value is not None for value in scene_values.values()):
            required = {
                key: value
                for key, value in scene_values.items()
                if key not in {
                    'scene_roi_start_ijk',
                    'scene_grid_resolution',
                    'scene_grid_ray_forward_cosine',
                    'scene_roi_center',
                    'scene_roi_side',
                    'scene_z_start_camera',
                    'scene_local_to_world',
                    'scene_crop_box',
                    'scene_a_crop',
                    'scene_k_crop_audit',
                    'scene_roi_support_category_counts',
                }
            }
            missing = [key for key, value in required.items() if value is None]
            if depth is None and not has_cached_depth:
                missing.append('depth')
            if missing:
                raise ValueError(
                    "incomplete scene ROI camera info: " + ", ".join(missing)
                )
            return {
                **scene_values,
                **cached_depth_values,
                'depth': depth,
                'preoccupied_mask': kwargs.pop('preoccupied_mask', None),
                'preoccupied_surface_normal': kwargs.pop(
                    'preoccupied_surface_normal', None
                ),
                'pair_key': kwargs.pop('pair_key', None),
                'scene_roi': True,
            }

        camera_angle_x = kwargs.pop('camera_angle_x', None)
        camera_distance = kwargs.pop('camera_distance', None)
        mesh_scale = kwargs.pop('mesh_scale', None)
        transform_matrix = kwargs.pop('transform_matrix', None)
        coords = kwargs.pop('coords', None)
        preoccupied_mask = kwargs.pop('preoccupied_mask', None)
        preoccupied_surface_normal = kwargs.pop(
            'preoccupied_surface_normal', None
        )

        if camera_angle_x is not None and camera_distance is not None and mesh_scale is not None:
            return {
                'camera_angle_x': camera_angle_x,
                'distance': camera_distance,
                'mesh_scale': mesh_scale,
                'transform_matrix': transform_matrix,
                'coords': coords,
                'depth': depth,
                'preoccupied_mask': preoccupied_mask,
                'preoccupied_surface_normal': preoccupied_surface_normal,
                **cached_depth_values,
                'pair_key': kwargs.pop('pair_key', None),
            }

        return None

    def get_cond(self, cond, **kwargs):
        """Get the conditioning data."""
        kwargs.pop('view_idx', None)

        if self.image_attn_mode in ('proj', 'gated_proj', SPATIAL_CONTROL_MODE):
            camera_info = self._extract_camera_info(kwargs)
            if camera_info is not None:
                coords = camera_info.get('coords')
                cond, neg_cond = self.encode_image_proj(
                    cond,
                    camera_angle_x=camera_info.get('camera_angle_x'),
                    distance=camera_info.get('distance'),
                    mesh_scale=camera_info.get('mesh_scale'),
                    transform_matrix=camera_info.get('transform_matrix'),
                    coords=coords,
                    depth=camera_info.get('depth'),
                    preoccupied_mask=camera_info.get('preoccupied_mask'),
                    preoccupied_surface_normal=camera_info.get(
                        'preoccupied_surface_normal'
                    ),
                    scene_image=camera_info.get('scene_image'),
                    scene_feature_queries_ndc=camera_info.get(
                        'scene_feature_queries_ndc'
                    ),
                    scene_depth_queries_ndc=camera_info.get(
                        'scene_depth_queries_ndc'
                    ),
                    scene_grid_camera_depth=camera_info.get(
                        'scene_grid_camera_depth'
                    ),
                    scene_grid_ray_forward_cosine=camera_info.get(
                        'scene_grid_ray_forward_cosine'
                    ),
                    scene_in_camera_mask=camera_info.get(
                        'scene_in_camera_mask'
                    ),
                    scene_cell_size_camera_metric=camera_info.get(
                        'scene_cell_size_camera_metric'
                    ),
                    scene_roi_start_ijk=camera_info.get(
                        'scene_roi_start_ijk'
                    ),
                    scene_grid_resolution=camera_info.get(
                        'scene_grid_resolution'
                    ),
                    scene_target_support_mask=camera_info.get(
                        'scene_target_support_mask'
                    ),
                    scene_depth_estimator_valid_mask=camera_info.get(
                        'scene_depth_estimator_valid_mask'
                    ),
                    scene_roi_center=camera_info.get('scene_roi_center'),
                    scene_roi_side=camera_info.get('scene_roi_side'),
                    scene_z_start_camera=camera_info.get(
                        'scene_z_start_camera'
                    ),
                    scene_local_to_world=camera_info.get(
                        'scene_local_to_world'
                    ),
                    scene_crop_box=camera_info.get('scene_crop_box'),
                    scene_a_crop=camera_info.get('scene_a_crop'),
                    scene_k_crop_audit=camera_info.get('scene_k_crop_audit'),
                    scene_roi_support_category_counts=camera_info.get(
                        'scene_roi_support_category_counts'
                    ),
                    cached_scene_patch_q=camera_info.get(
                        'cached_scene_patch_q'
                    ),
                    cached_scene_patch_scale=camera_info.get(
                        'cached_scene_patch_scale'
                    ),
                    cached_sampled_depth=camera_info.get(
                        'cached_sampled_depth'
                    ),
                    cached_depth_delta_cells=camera_info.get(
                        'cached_depth_delta_cells'
                    ),
                    cached_depth_support_mask=camera_info.get(
                        'cached_depth_support_mask'
                    ),
                    runtime_visible_depth_support_mask=camera_info.get(
                        'runtime_visible_depth_support_mask'
                    ),
                    crop_patch_valid_ratio=camera_info.get(
                        'crop_patch_valid_ratio'
                    ),
                    scene_patch_valid_ratio=camera_info.get(
                        'scene_patch_valid_ratio'
                    ),
                    pair_key=camera_info.get('pair_key'),
                    occlusion_mixing_stats=camera_info.get(
                        'occlusion_mixing_stats'
                    ),
                )

                if (
                    coords is not None
                    and hasattr(self, 'p_uncond')
                    and self.p_uncond > 0
                    and getattr(
                        getattr(self, 'conditionwise_cfg_spec', None),
                        'mode',
                        'image_only',
                    ) == 'image_only'
                ):
                    B = cond['global'].shape[0]
                    random_helper = getattr(
                        self, "_training_random_values", None
                    )
                    if callable(random_helper):
                        random_values = random_helper(
                            B, purpose="cfg_dropout"
                        )
                    else:
                        import numpy as np
                        random_values = np.random.rand(B)
                    mask = random_values < self.p_uncond

                    global_tensor = cond['global']
                    global_mask_shape = [B] + [1] * (global_tensor.ndim - 1)
                    global_mask = torch.tensor(mask, device=global_tensor.device).reshape(global_mask_shape)
                    cond['global'] = torch.where(global_mask, neg_cond['global'], cond['global'])

                    batch_indices = coords[:, 0].long()
                    for key in list(cond.keys()):
                        if key.startswith('proj'):
                            device = cond[key].device
                            sparse_mask = torch.tensor(mask, device=device)[batch_indices].reshape(-1, 1)
                            cond[key] = torch.where(sparse_mask, neg_cond[key], cond[key])

                    return cond
                else:
                    kwargs['neg_cond'] = neg_cond
            else:
                if self.image_attn_mode == SPATIAL_CONTROL_MODE:
                    raise ValueError(
                        "spatial_control requires camera_angle_x, camera_distance, "
                        "mesh_scale, planar depth, and occupancy control"
                    )
                cond = self.encode_image(cond)
                if isinstance(cond, dict) and 'global' in cond:
                    kwargs['neg_cond'] = {k: torch.zeros_like(v) for k, v in cond.items()}
                else:
                    kwargs['neg_cond'] = torch.zeros_like(cond)
        else:
            cond = self.encode_image(cond)
            kwargs['neg_cond'] = torch.zeros_like(cond)

        cond = super().get_cond(cond, **kwargs)
        return cond

    def get_inference_cond(self, cond, **kwargs):
        """Get the conditioning data for inference."""
        kwargs.pop('view_idx', None)

        if self.image_attn_mode in ('proj', 'gated_proj', SPATIAL_CONTROL_MODE):
            camera_info = self._extract_camera_info(kwargs)
            if camera_info is not None:
                cond, neg_cond = self.encode_image_proj(
                    cond,
                    camera_angle_x=camera_info.get('camera_angle_x'),
                    distance=camera_info.get('distance'),
                    mesh_scale=camera_info.get('mesh_scale'),
                    transform_matrix=camera_info.get('transform_matrix'),
                    coords=camera_info.get('coords'),
                    depth=camera_info.get('depth'),
                    preoccupied_mask=camera_info.get('preoccupied_mask'),
                    preoccupied_surface_normal=camera_info.get(
                        'preoccupied_surface_normal'
                    ),
                    scene_image=camera_info.get('scene_image'),
                    scene_feature_queries_ndc=camera_info.get(
                        'scene_feature_queries_ndc'
                    ),
                    scene_depth_queries_ndc=camera_info.get(
                        'scene_depth_queries_ndc'
                    ),
                    scene_grid_camera_depth=camera_info.get(
                        'scene_grid_camera_depth'
                    ),
                    scene_grid_ray_forward_cosine=camera_info.get(
                        'scene_grid_ray_forward_cosine'
                    ),
                    scene_in_camera_mask=camera_info.get(
                        'scene_in_camera_mask'
                    ),
                    scene_cell_size_camera_metric=camera_info.get(
                        'scene_cell_size_camera_metric'
                    ),
                    scene_roi_start_ijk=camera_info.get(
                        'scene_roi_start_ijk'
                    ),
                    scene_grid_resolution=camera_info.get(
                        'scene_grid_resolution'
                    ),
                    scene_target_support_mask=camera_info.get(
                        'scene_target_support_mask'
                    ),
                    scene_depth_estimator_valid_mask=camera_info.get(
                        'scene_depth_estimator_valid_mask'
                    ),
                    scene_roi_center=camera_info.get('scene_roi_center'),
                    scene_roi_side=camera_info.get('scene_roi_side'),
                    scene_z_start_camera=camera_info.get(
                        'scene_z_start_camera'
                    ),
                    scene_local_to_world=camera_info.get(
                        'scene_local_to_world'
                    ),
                    scene_crop_box=camera_info.get('scene_crop_box'),
                    scene_a_crop=camera_info.get('scene_a_crop'),
                    scene_k_crop_audit=camera_info.get('scene_k_crop_audit'),
                    scene_roi_support_category_counts=camera_info.get(
                        'scene_roi_support_category_counts'
                    ),
                    cached_scene_patch_q=camera_info.get(
                        'cached_scene_patch_q'
                    ),
                    cached_scene_patch_scale=camera_info.get(
                        'cached_scene_patch_scale'
                    ),
                    cached_sampled_depth=camera_info.get(
                        'cached_sampled_depth'
                    ),
                    cached_depth_delta_cells=camera_info.get(
                        'cached_depth_delta_cells'
                    ),
                    cached_depth_support_mask=camera_info.get(
                        'cached_depth_support_mask'
                    ),
                    runtime_visible_depth_support_mask=camera_info.get(
                        'runtime_visible_depth_support_mask'
                    ),
                    crop_patch_valid_ratio=camera_info.get(
                        'crop_patch_valid_ratio'
                    ),
                    scene_patch_valid_ratio=camera_info.get(
                        'scene_patch_valid_ratio'
                    ),
                    pair_key=camera_info.get('pair_key'),
                    occlusion_mixing_stats=camera_info.get(
                        'occlusion_mixing_stats'
                    ),
                )
                kwargs['neg_cond'] = neg_cond
            else:
                if self.image_attn_mode == SPATIAL_CONTROL_MODE:
                    raise ValueError(
                        "spatial_control inference requires camera and control tensors"
                    )
                cond = self.encode_image(cond)
                if isinstance(cond, dict) and 'global' in cond:
                    kwargs['neg_cond'] = {k: torch.zeros_like(v) for k, v in cond.items()}
                else:
                    kwargs['neg_cond'] = torch.zeros_like(cond)
        else:
            cond = self.encode_image(cond)
            kwargs['neg_cond'] = torch.zeros_like(cond)

        cond = super().get_inference_cond(cond, **kwargs)
        return cond

    def vis_cond(self, cond, **kwargs):
        """Visualize the conditioning data."""
        return {'image': {'value': cond, 'type': 'image'}}

    @torch.no_grad()
    def visualize_projection_test(
        self,
        cond: torch.Tensor,
        save_dir: str,
        prefix: str = "proj_vis",
        **kwargs
    ) -> Optional[List[Image.Image]]:
        """
        Visualize projection points on the condition images.

        This should be called once before training starts to verify the projection is correct.

        Args:
            cond: Condition image tensor [B, C, H, W], in [0, 1] range
            save_dir: Directory to save visualizations
            prefix: Prefix for saved files
            **kwargs: Should contain camera_angle_x, camera_distance, mesh_scale, transform_matrix

        Returns:
            List of PIL Images with projected points overlaid, or None if not in proj mode
        """
        if self.image_attn_mode == SPATIAL_CONTROL_MODE:
            camera_info = self._extract_camera_info(kwargs)
            if camera_info is None:
                raise ValueError("Spatial visualization requires camera/control info")
            if not self.request_spatial_control_debug_export(
                {"visualization_prefix": prefix, "requested_save_dir": save_dir}
            ):
                raise ValueError(
                    "Enable spatial_control_debug before requesting visualization"
                )
            self.encode_image_proj(
                cond,
                camera_angle_x=camera_info.get('camera_angle_x'),
                distance=camera_info.get('distance'),
                mesh_scale=camera_info.get('mesh_scale'),
                transform_matrix=camera_info.get('transform_matrix'),
                depth=camera_info.get('depth'),
                preoccupied_mask=camera_info.get('preoccupied_mask'),
                preoccupied_surface_normal=camera_info.get(
                    'preoccupied_surface_normal'
                ),
                scene_image=camera_info.get('scene_image'),
                scene_feature_queries_ndc=camera_info.get(
                    'scene_feature_queries_ndc'
                ),
                scene_depth_queries_ndc=camera_info.get(
                    'scene_depth_queries_ndc'
                ),
                scene_grid_camera_depth=camera_info.get(
                    'scene_grid_camera_depth'
                ),
                scene_grid_ray_forward_cosine=camera_info.get(
                    'scene_grid_ray_forward_cosine'
                ),
                scene_in_camera_mask=camera_info.get('scene_in_camera_mask'),
                scene_cell_size_camera_metric=camera_info.get(
                    'scene_cell_size_camera_metric'
                ),
                scene_roi_start_ijk=camera_info.get('scene_roi_start_ijk'),
                scene_grid_resolution=camera_info.get('scene_grid_resolution'),
                scene_target_support_mask=camera_info.get(
                    'scene_target_support_mask'
                ),
                scene_depth_estimator_valid_mask=camera_info.get(
                    'scene_depth_estimator_valid_mask'
                ),
                scene_roi_center=camera_info.get('scene_roi_center'),
                scene_roi_side=camera_info.get('scene_roi_side'),
                scene_z_start_camera=camera_info.get('scene_z_start_camera'),
                scene_local_to_world=camera_info.get('scene_local_to_world'),
                scene_crop_box=camera_info.get('scene_crop_box'),
                scene_a_crop=camera_info.get('scene_a_crop'),
                scene_k_crop_audit=camera_info.get('scene_k_crop_audit'),
                scene_roi_support_category_counts=camera_info.get(
                    'scene_roi_support_category_counts'
                ),
                cached_sampled_depth=camera_info.get(
                    'cached_sampled_depth'
                ),
                cached_depth_delta_cells=camera_info.get(
                    'cached_depth_delta_cells'
                ),
                cached_depth_support_mask=camera_info.get(
                    'cached_depth_support_mask'
                ),
                runtime_visible_depth_support_mask=camera_info.get(
                    'runtime_visible_depth_support_mask'
                ),
                crop_patch_valid_ratio=camera_info.get(
                    'crop_patch_valid_ratio'
                ),
                scene_patch_valid_ratio=camera_info.get(
                    'scene_patch_valid_ratio'
                ),
                pair_key=camera_info.get('pair_key'),
                occlusion_mixing_stats=camera_info.get(
                    'occlusion_mixing_stats'
                ),
            )
            return None
        if self.image_attn_mode != 'proj':
            return None

        if self.image_cond_model is None:
            self._init_image_cond_model()

        module = getattr(self, '_image_cond_module', self.image_cond_model)

        if not hasattr(module, 'visualize_projection'):
            print("Warning: image_cond_model does not support visualize_projection")
            return None

        camera_info = self._extract_camera_info(kwargs)
        if camera_info is None:
            print("Warning: No camera info available for projection visualization")
            return None

        return module.visualize_projection(
            image=cond,
            camera_angle_x=camera_info.get('camera_angle_x'),
            distance=camera_info.get('distance'),
            mesh_scale=camera_info.get('mesh_scale'),
            transform_matrix=camera_info.get('transform_matrix'),
            save_dir=save_dir,
            prefix=prefix,
        )
