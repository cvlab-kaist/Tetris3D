from typing import *
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import convert_module_to, manual_cast, str_to_dtype
from ..modules.transformer import AbsolutePositionEmbedder, ModulatedTransformerCrossBlock
from ..modules.attention import RotaryPositionEmbedder
from ..modules.spatial_control import SPATIAL_CONDITION_KEYS, SpatialControlSpec


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: a 1-D Tensor of N indices, one per batch element.
                These may be fractional.
            dim: the dimension of the output.
            max_period: controls the minimum frequency of the embeddings.

        Returns:
            an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class SparseStructureFlowModel(nn.Module):
    """
    Sparse Structure Flow Model for 3D generation.

    Supports conditioning modes:
    - "cross": Standard cross-attention with image features
    - "proj": View-aligned projection attention with camera-aware features
    - "spatial_control": Depth/ray dense-grid control with optional full-mesh
      preoccupied surface flags and canonical surface normals
    """
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        pe_mode: Literal["ape", "rope"] = "ape",
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        dtype: str = 'float32',
        use_checkpoint: bool = False,
        share_mod: bool = False,
        initialization: str = 'vanilla',
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        image_attn_mode: Literal["cross", "proj", "gated_proj", "spatial_control"] = "cross",
        proj_in_channels: Optional[int] = None,
        vae_in_channels: Optional[int] = None,
        spatial_control: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.pe_mode = pe_mode
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.initialization = initialization
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.image_attn_mode = image_attn_mode
        self.proj_in_channels = proj_in_channels
        self.vae_in_channels = vae_in_channels
        if image_attn_mode == "spatial_control":
            if spatial_control is None:
                raise ValueError("spatial_control config is required for spatial_control mode")
            self.spatial_control_spec = SpatialControlSpec.from_mapping(spatial_control)
        else:
            if spatial_control is not None:
                raise ValueError(
                    "spatial_control config is only valid with image_attn_mode='spatial_control'"
                )
            self.spatial_control_spec = None
        self.dtype = str_to_dtype(dtype)

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            pos_embedder = AbsolutePositionEmbedder(model_channels, 3)
            coords = torch.meshgrid(*[torch.arange(res, device=self.device) for res in [resolution] * 3], indexing='ij')
            coords = torch.stack(coords, dim=-1).reshape(-1, 3)
            pos_emb = pos_embedder(coords)
            self.register_buffer("pos_emb", pos_emb)
        elif pe_mode == "rope":
            pos_embedder = RotaryPositionEmbedder(self.model_channels // self.num_heads, 3)
            coords = torch.meshgrid(*[torch.arange(res, device=self.device) for res in [resolution] * 3], indexing='ij')
            coords = torch.stack(coords, dim=-1).reshape(-1, 3)
            rope_phases = pos_embedder(coords)
            self.register_buffer("rope_phases", rope_phases)

        if pe_mode != "rope":
            self.rope_phases = None

        self.input_layer = nn.Linear(in_channels, model_channels)

        if image_attn_mode == "spatial_control":
            print(f"============Configuration of spatial control==============")
            for k, v in self.spatial_control_spec.to_dict().items():
                print(f"{k}: {v}")
            print(f"===========================================================")
        else:
            print("No spatial control applied! Training vanilla Pixal3D model.")

        self.blocks = nn.ModuleList([
            ModulatedTransformerCrossBlock(
                model_channels,
                cond_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                rope_freq=rope_freq,
                share_mod=share_mod,
                qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
                image_attn_mode=image_attn_mode,
                proj_in_channels=proj_in_channels,
                vae_in_channels=vae_in_channels,
                spatial_control=(
                    self.spatial_control_spec.to_dict()
                    if self.spatial_control_spec is not None
                    else None
                ),
            )
            for _ in range(num_blocks)
        ])

        self.out_layer = nn.Linear(model_channels, out_channels)

        self.initialize_weights()
        self.convert_to(self.dtype)

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to(self, dtype: torch.dtype) -> None:
        """
        Convert the torso of the model to the specified dtype.
        """
        self.dtype = dtype
        self.blocks.apply(partial(convert_module_to, dtype=dtype))

    def initialize_weights(self) -> None:
        if self.initialization == 'vanilla':
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)

            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

            if self.share_mod:
                nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
            else:
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

        elif self.initialization == 'scaled':
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, std=np.sqrt(2.0 / (5.0 * self.model_channels)))
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)

            def _scaled_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, std=1.0 / np.sqrt(5 * self.num_blocks * self.model_channels))
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            for block in self.blocks:
                block.self_attn.to_out.apply(_scaled_init)
                if self.image_attn_mode in ("proj", "gated_proj", "spatial_control"):
                    block.cross_attn.cross_attn_block.to_out.apply(_scaled_init)
                else:
                    block.cross_attn.to_out.apply(_scaled_init)
                block.mlp.mlp[2].apply(_scaled_init)

            nn.init.normal_(self.input_layer.weight, std=1.0 / np.sqrt(self.in_channels))
            nn.init.zeros_(self.input_layer.bias)

            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

            if self.share_mod:
                nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
            else:
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

    def set_spatial_control_debug_sink(self, sink) -> None:
        """Attach one opt-in debug sink to every spatial-control block."""
        if self.image_attn_mode != "spatial_control":
            raise ValueError("A spatial-control debug sink requires spatial_control mode")
        num_blocks = len(self.blocks)
        for block_index, block in enumerate(self.blocks):
            block.cross_attn.set_debug_sink(
                sink,
                block_index=block_index,
                num_blocks=num_blocks,
            )

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [B, C, D, H, W]
            t: Timestep tensor [B]
            cond: Conditioning tensor. For "cross" mode: [B, N, D].
                  For "proj" mode: dict {'global': global_cond, 'proj': proj_cond}
                  or tuple of (global_cond, proj_cond)
                  For "spatial_control": ordered six-key control dict

        Returns:
            Output tensor [B, C, D, H, W]
        """
        assert [*x.shape] == [x.shape[0], self.in_channels, *[self.resolution] * 3], \
                f"Input shape mismatch, got {x.shape}, expected {[x.shape[0], self.in_channels, *[self.resolution] * 3]}"

        h = x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous()

        h = self.input_layer(h)
        if self.pe_mode == "ape":
            h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        h = manual_cast(h, self.dtype)

        if self.image_attn_mode == 'proj':
            if isinstance(cond, dict):
                global_cond = cond['global']
                proj_cond = cond['proj']
            else:
                global_cond, proj_cond = cond
            global_cond = manual_cast(global_cond, self.dtype)
            proj_cond = manual_cast(proj_cond, self.dtype)
            cond = (global_cond, proj_cond)
        elif self.image_attn_mode == 'gated_proj':
            global_cond = manual_cast(cond['global'], self.dtype)
            proj_semantic = manual_cast(cond['proj_semantic'], self.dtype)
            proj_color = manual_cast(cond['proj_color'], self.dtype)
            cond = {'global': global_cond, 'proj_semantic': proj_semantic, 'proj_color': proj_color}
        elif self.image_attn_mode == 'spatial_control':
            expected_condition_keys = self.spatial_control_spec.condition_keys
            if (
                not isinstance(cond, dict)
                or tuple(cond.keys()) != expected_condition_keys
            ):
                raise ValueError(
                    "spatial_control condition keys must be exactly "
                    f"{expected_condition_keys}"
                )
            global_cond = cond['global'].to(device=h.device)
            proj_cond = cond['proj'].to(device=h.device)
            global_cond = manual_cast(global_cond, self.dtype)
            proj_cond = manual_cast(proj_cond, self.dtype)
            global_image_valid_weight = (
                cond['global_image_valid_weight'].to(device=h.device)
                if 'global_image_valid_weight' in cond
                else None
            )

            depth_valid_mask = cond['depth_valid_mask'].to(device=h.device)
            ray_valid_mask = cond['ray_valid_mask'].to(device=h.device)

            preoccupied_mask = cond['preoccupied_mask'].to(device=h.device)
            occupied_embedding_valid_mask = (
                cond['occupied_embedding_valid_mask'].to(device=h.device)
                if 'occupied_embedding_valid_mask' in cond
                else None
            )
            preoccupied_surface_normal = cond[
                'preoccupied_surface_normal'
            ].to(device=h.device)
            occupied_normal_valid_mask = (
                cond['occupied_normal_valid_mask'].to(device=h.device)
                if 'occupied_normal_valid_mask' in cond
                else None
            )
            image_valid_weight = (
                cond['image_valid_weight'].to(device=h.device)
                if 'image_valid_weight' in cond
                else None
            )

            if (
                depth_valid_mask.dtype != torch.bool
                or ray_valid_mask.dtype != torch.bool
                or preoccupied_mask.dtype != torch.bool
                or (
                    occupied_embedding_valid_mask is not None
                    and occupied_embedding_valid_mask.dtype != torch.bool
                )
                or (
                    occupied_normal_valid_mask is not None
                    and occupied_normal_valid_mask.dtype != torch.bool
                )
                or (
                    image_valid_weight is not None
                    and not torch.is_floating_point(image_valid_weight)
                )
                or (
                    global_image_valid_weight is not None
                    and not torch.is_floating_point(
                        global_image_valid_weight
                    )
                )
            ):
                raise TypeError(
                    "spatial-control masks must be bool and global/local "
                    "image validity must be floating point"
                )
            if not torch.is_floating_point(preoccupied_surface_normal):
                raise TypeError(
                    "preoccupied_surface_normal must be floating point"
                )

            preoccupied_surface_normal = manual_cast(
                preoccupied_surface_normal, self.dtype
            )

            cond = {
                'global': global_cond,
            }
            if global_image_valid_weight is not None:
                cond['global_image_valid_weight'] = manual_cast(
                    global_image_valid_weight, self.dtype
                )
            cond.update({
                'proj': proj_cond,
                'depth_valid_mask': depth_valid_mask,
                'ray_valid_mask': ray_valid_mask,
                'preoccupied_mask': preoccupied_mask,
            })
            if occupied_embedding_valid_mask is not None:
                cond['occupied_embedding_valid_mask'] = (
                    occupied_embedding_valid_mask
                )
            cond['preoccupied_surface_normal'] = preoccupied_surface_normal
            if occupied_normal_valid_mask is not None:
                cond['occupied_normal_valid_mask'] = occupied_normal_valid_mask
            if image_valid_weight is not None:
                cond['image_valid_weight'] = manual_cast(
                    image_valid_weight, self.dtype
                )
            if tuple(cond) != expected_condition_keys:
                raise RuntimeError(
                    "spatial-control condition ABI drifted during model casting"
                )
        else:
            cond = manual_cast(cond, self.dtype)

        for block in self.blocks:
            h = block(h, t_emb, cond, self.rope_phases)
        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)

        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution] * 3).contiguous()

        return h
