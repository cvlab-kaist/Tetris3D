"""Dense SS attention wrapper for depth/ray/occupancy feature injection."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..spatial_control.config import (
    ALL_DUAL_MASKED_SPATIAL_CONDITION_KEYS,
    ALL_MASKED_SPATIAL_CONDITION_KEYS,
    ALL_SPATIAL_CONDITION_KEYS,
    DUAL_MASKED_SPATIAL_CONDITION_KEYS,
    MASKED_SPATIAL_CONDITION_KEYS,
    MASKED_SPATIAL_CONDITION_KEYS_V2,
    SPATIAL_CONDITION_KEYS,
)
from ..conditionwise_cfg import CFG_ALL_CONDITIONS, normalize_cfg_mode


class ResidualProjectionAdapter(nn.Module):
    """Fixed-width MLP branch with stable checkpoint names."""

    def __init__(self, in_channels: int, model_channels: int):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, model_channels, bias=True)
        self.activation = nn.SiLU()
        self.out_proj = nn.Linear(model_channels, model_channels, bias=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.activation(self.in_proj(value)))


class SpatialControlProjectAttention(nn.Module):
    """Fuse global attention with additive depth, ray, and occupied fields.

    The mapper remains fixed to `proj_linear(x) + adapter_gate * adapter(x)`.
    Rayfill/depth-mode controls only select where mapped projection or learned
    embeddings enter; they do not introduce another image mapper.
    """

    def __init__(
        self,
        cross_attn_block: nn.Module,
        channels: int,
        proj_in_channels: int,
        *,
        use_occupancy: bool,
        depth_feature_mode: str = "dino",
        use_rayfill: bool = False,
        use_depth: bool = True,
        occlusion_null_capability: str = "none",
        occlusion_feature_mode: str = "off",
        block_index: int = 0,
        num_blocks: int = 1,
        cfg_conditioning_mode: str = "image_only",
    ):
        super().__init__()

        if not isinstance(use_occupancy, bool):
            raise ValueError("use_occupancy must be a bool")
        if (
            not isinstance(depth_feature_mode, str)
            or depth_feature_mode not in {"dino", "embedding"}
        ):
            raise ValueError("depth_feature_mode must be 'dino' or 'embedding'")
        if not isinstance(use_rayfill, bool):
            raise ValueError("use_rayfill must be a bool")
        if not isinstance(use_depth, bool):
            raise ValueError("use_depth must be a bool")
        if use_depth and depth_feature_mode == "dino" and use_rayfill:
            raise ValueError(
                "DINO depth and rayfill cannot be enabled together"
            )
        if occlusion_null_capability not in {
            "none",
            "masked_null_mix_v2",
            "masked_null_mix_v3",
        }:
            raise ValueError(
                "occlusion_null_capability must be none, "
                "masked_null_mix_v2, or masked_null_mix_v3"
            )
        if occlusion_feature_mode not in {"off", "masked_null_mix"}:
            raise ValueError(
                "occlusion_feature_mode must be 'off' or 'masked_null_mix'"
            )
        if (
            occlusion_feature_mode == "masked_null_mix"
            and occlusion_null_capability
            not in {"masked_null_mix_v2", "masked_null_mix_v3"}
        ):
            raise ValueError(
                "soft masked-null mixing requires its v2 checkpoint capability"
            )
        if occlusion_feature_mode == "masked_null_mix" and not use_rayfill:
            raise ValueError("soft masked-null mixing requires rayfill")

        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(proj_in_channels, channels, bias=True)

        self.adapter = ResidualProjectionAdapter(proj_in_channels, channels)
        self.adapter_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

        self.use_occupancy = use_occupancy
        self.depth_feature_mode = depth_feature_mode
        self.use_rayfill = use_rayfill
        self.use_depth = use_depth
        self.occlusion_null_capability = occlusion_null_capability
        self.occlusion_feature_mode = occlusion_feature_mode
        self.cfg_conditioning_mode = normalize_cfg_mode(cfg_conditioning_mode)
        if (
            self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
            and occlusion_null_capability == "masked_null_mix_v3"
        ):
            self.condition_keys = ALL_DUAL_MASKED_SPATIAL_CONDITION_KEYS
        elif (
            self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
            and occlusion_null_capability == "masked_null_mix_v2"
        ):
            self.condition_keys = ALL_MASKED_SPATIAL_CONDITION_KEYS
        elif self.cfg_conditioning_mode == CFG_ALL_CONDITIONS:
            self.condition_keys = ALL_SPATIAL_CONDITION_KEYS
        elif occlusion_null_capability == "masked_null_mix_v3":
            self.condition_keys = DUAL_MASKED_SPATIAL_CONDITION_KEYS
        elif occlusion_null_capability == "masked_null_mix_v2":
            self.condition_keys = MASKED_SPATIAL_CONDITION_KEYS_V2
        else:
            self.condition_keys = SPATIAL_CONDITION_KEYS

        self.block_index = int(block_index)
        self.num_blocks = int(num_blocks)

        with torch.random.fork_rng(devices=[]):
            if use_depth and depth_feature_mode == "embedding":
                self.depth_embedding = nn.Parameter(
                    torch.randn(channels, dtype=torch.float32)
                    / channels ** 0.5
                )
                self.depth_gate = nn.Parameter(
                    torch.zeros((), dtype=torch.float32)
                )
            else:
                self.register_parameter("depth_embedding", None)
                self.register_parameter("depth_gate", None)

            if use_occupancy:
                self.occupied_embedding = nn.Parameter(
                    torch.randn(channels, dtype=torch.float32) / channels ** 0.5
                )
                self.occupied_gate = nn.Parameter(
                    torch.zeros((), dtype=torch.float32)
                )
                self.occupied_normal_proj = nn.Linear(
                    3, channels, bias=False, dtype=torch.float32
                )
                self.occupied_normal_gate = nn.Parameter(
                    torch.zeros((), dtype=torch.float32)
                )
            else:
                self.register_parameter("occupied_embedding", None)
                self.register_parameter("occupied_gate", None)
                self.occupied_normal_proj = None
                self.register_parameter("occupied_normal_gate", None)
        if occlusion_null_capability in {
            "masked_null_mix_v2",
            "masked_null_mix_v3",
        }:
            self.occlusion_null_embedding = nn.Parameter(
                torch.zeros(proj_in_channels, dtype=torch.float32)
            )
        else:
            self.register_parameter("occlusion_null_embedding", None)
        self._debug_sink = None
        self._inference_occupied_embedding_enabled = True
        self.occlusion_null_runtime_enabled = True

    def set_inference_condition_flags(self, *, occupied: bool) -> None:
        """Enable/disable only the occupied-embedding inference contribution."""
        if not isinstance(occupied, bool):
            raise TypeError("occupied inference flag must be bool")
        if occupied and not self.use_occupancy:
            raise ValueError(
                "cannot enable occupied inference on an occupancy-free topology"
            )
        self._inference_occupied_embedding_enabled = occupied

    def set_debug_sink(
        self,
        sink,
        *,
        block_index: int | None = None,
        num_blocks: int | None = None,
    ) -> None:
        """Attach an opt-in sink and, when supplied, its parent block location."""
        if (block_index is None) != (num_blocks is None):
            raise ValueError("block_index and num_blocks must be supplied together")
        if block_index is not None:
            if (
                not isinstance(block_index, int)
                or isinstance(block_index, bool)
                or not isinstance(num_blocks, int)
                or isinstance(num_blocks, bool)
                or num_blocks <= 0
                or not 0 <= block_index < num_blocks
            ):
                raise ValueError(
                    "debug block metadata requires 0 <= block_index < num_blocks"
                )
            self.block_index = block_index
            self.num_blocks = num_blocks
        self._debug_sink = sink

    def _validate_context(
        self,
        x: torch.Tensor,
        context: Dict[str, torch.Tensor],
    ) -> None:
        if not isinstance(context, dict):
            raise TypeError("spatial_control context must be an ordered dict")
        if tuple(context.keys()) != self.condition_keys:
            raise ValueError(
                "spatial_control context keys must be exactly "
                f"{self.condition_keys}; got {tuple(context.keys())}"
            )
        if x.ndim != 3:
            raise ValueError("attention input must have shape [B, N, C]")
        batch_size, token_count = x.shape[:2]
        global_context = context["global"]
        global_image_valid_weight = context.get("global_image_valid_weight")
        proj_context = context["proj"]
        depth_mask = context["depth_valid_mask"]
        ray_mask = context["ray_valid_mask"]
        occupied_mask = context["preoccupied_mask"]
        occupied_embedding_mask = context.get("occupied_embedding_valid_mask")
        occupied_normal = context["preoccupied_surface_normal"]
        occupied_normal_mask = context.get("occupied_normal_valid_mask")
        image_valid_weight = context.get("image_valid_weight")
        if global_context.ndim != 3 or global_context.shape[0] != batch_size:
            raise ValueError("global must have shape [B, M, C_global]")
        if global_image_valid_weight is not None and (
            global_image_valid_weight.shape
            != (*global_context.shape[:2], 1)
        ):
            raise ValueError(
                "global_image_valid_weight must have shape [B, M, 1]"
            )
        if proj_context.shape[:2] != (batch_size, token_count):
            raise ValueError("proj must have shape [B, N, C_proj]")
        expected_mask_shape = (batch_size, token_count, 1)
        if depth_mask.shape != expected_mask_shape:
            raise ValueError("depth_valid_mask must have shape [B, N, 1]")
        if ray_mask.shape != expected_mask_shape:
            raise ValueError("ray_valid_mask must have shape [B, N, 1]")
        if occupied_mask.shape != expected_mask_shape:
            raise ValueError("preoccupied_mask must have shape [B, N, 1]")
        if occupied_normal.shape != (batch_size, token_count, 3):
            raise ValueError(
                "preoccupied_surface_normal must have shape [B, N, 3]"
            )
        if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS:
            if (
                occupied_embedding_mask is None
                or occupied_embedding_mask.shape != expected_mask_shape
                or occupied_normal_mask is None
                or occupied_normal_mask.shape != expected_mask_shape
            ):
                raise ValueError(
                    "all-condition occupied branch masks must have shape [B,N,1]"
                )
        if image_valid_weight is not None and image_valid_weight.shape != (
            batch_size,
            token_count,
            1,
        ):
            raise ValueError("image_valid_weight must have shape [B, N, 1]")
        if (
            depth_mask.dtype != torch.bool
            or ray_mask.dtype != torch.bool
            or occupied_mask.dtype != torch.bool
            or (
                occupied_embedding_mask is not None
                and occupied_embedding_mask.dtype != torch.bool
            )
            or (
                occupied_normal_mask is not None
                and occupied_normal_mask.dtype != torch.bool
            )
            or (
                image_valid_weight is not None
                and not torch.is_floating_point(image_valid_weight)
            )
            or (
                global_image_valid_weight is not None
                and not torch.is_floating_point(global_image_valid_weight)
            )
        ):
            raise TypeError(
                "spatial-control masks must remain bool and image validity "
                "must remain floating point"
            )
        if not torch.is_floating_point(occupied_normal):
            raise TypeError("preoccupied_surface_normal must remain floating point")
        for name, tensor in context.items():
            if tensor.device != x.device:
                raise ValueError(f"{name} must be on the attention input device")
        if occupied_embedding_mask is not None and bool(
            (occupied_embedding_mask & ~occupied_mask).any()
        ):
            raise ValueError("occupied embedding mask must be a raw-support subset")
        if occupied_normal_mask is not None and bool(
            (occupied_normal_mask & ~occupied_mask).any()
        ):
            raise ValueError("occupied normal mask must be a raw-support subset")

    def forward(
        self,
        x: torch.Tensor,
        context: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        self._validate_context(x, context)
        proj_context = context["proj"]
        if self.occlusion_null_capability in {
            "masked_null_mix_v2",
            "masked_null_mix_v3",
        }:
            null_feature = self.occlusion_null_embedding.to(
                device=proj_context.device,
                dtype=proj_context.dtype,
            ).reshape(1, 1, -1)
            if not self.occlusion_null_runtime_enabled:
                null_feature = null_feature * 0.0
        else:
            null_feature = None

        global_context = context["global"]
        if self.occlusion_null_capability == "masked_null_mix_v3":
            global_valid_weight = context["global_image_valid_weight"].to(
                dtype=global_context.dtype
            )
            mixed_global_context = global_context + (
                1.0 - global_valid_weight
            ) * null_feature
            effective_global_context = torch.where(
                global_valid_weight == 1,
                global_context,
                mixed_global_context,
            )
        else:
            effective_global_context = global_context
        global_out = self.cross_attn_block(x, effective_global_context)

        if self.occlusion_null_capability in {
            "masked_null_mix_v2",
            "masked_null_mix_v3",
        }:
            valid_weight = context["image_valid_weight"].to(
                dtype=proj_context.dtype
            )
            mixed_proj_context = (
                proj_context + (1.0 - valid_weight) * null_feature
            )
            effective_proj_context = torch.where(
                valid_weight == 1,
                proj_context,
                mixed_proj_context,
            )
        else:
            effective_proj_context = proj_context
        base = self.proj_linear(effective_proj_context)
        adapter = self.adapter(effective_proj_context)
        gate = self.adapter_gate.to(device=base.device, dtype=base.dtype)
        gated_adapter = gate * adapter
        mapped = base + gated_adapter

        ray_component = mapped * context["ray_valid_mask"].to(mapped.dtype)
        if not self.use_depth:
            depth_component = torch.zeros_like(mapped)
            depth_basis_component = None
            depth_gate = None
            image_component = ray_component
            local = ray_component
        elif self.depth_feature_mode == "dino":
            depth_component = mapped * context["depth_valid_mask"].to(mapped.dtype)
            depth_basis_component = None
            depth_gate = None
            image_component = depth_component
            local = depth_component
        else:
            depth_embedding = self.depth_embedding.to(
                device=mapped.device, dtype=mapped.dtype
            )
            depth_basis_component = (
                depth_embedding.reshape(1, 1, -1)
                * context["depth_valid_mask"].to(mapped.dtype)
            )
            depth_gate = self.depth_gate.to(
                device=mapped.device, dtype=mapped.dtype
            )
            depth_component = depth_gate * depth_basis_component
            image_component = ray_component
            local = ray_component + depth_component

        if self.use_occupancy:
            occupied = self.occupied_embedding.to(
                device=mapped.device, dtype=mapped.dtype
            )
            occupied_basis_component = (
                occupied.reshape(1, 1, -1)
                * context.get(
                    "occupied_embedding_valid_mask",
                    context["preoccupied_mask"],
                ).to(mapped.dtype)
            )
            occupied_gate = self.occupied_gate.to(
                device=mapped.device, dtype=mapped.dtype
            )
            if not self._inference_occupied_embedding_enabled:
                occupied_gate = torch.zeros_like(occupied_gate)
            occupied_component = occupied_gate * occupied_basis_component
            normal_weight = self.occupied_normal_proj.weight
            occupied_normal_basis_component = self.occupied_normal_proj(
                context["preoccupied_surface_normal"].to(
                    device=normal_weight.device,
                    dtype=normal_weight.dtype,
                )
            ).to(mapped.dtype)
            occupied_normal_basis_component = (
                occupied_normal_basis_component
                * context.get(
                    "occupied_normal_valid_mask",
                    context["preoccupied_mask"],
                ).to(mapped.dtype)
            )
            occupied_normal_gate = self.occupied_normal_gate.to(
                device=mapped.device, dtype=mapped.dtype
            )
            occupied_normal_component = (
                occupied_normal_gate * occupied_normal_basis_component
            )
        else:
            occupied_basis_component = None
            occupied_gate = None
            occupied_component = None
            occupied_normal_basis_component = None
            occupied_normal_gate = None
            occupied_normal_component = None
        if occupied_component is not None:
            local = local + occupied_component + occupied_normal_component

        if self._debug_sink is not None and self._debug_sink.should_capture_block(
            self.block_index, self.num_blocks
        ):
            debug_occupied_basis = (
                occupied_basis_component
                if occupied_basis_component is not None
                else torch.zeros_like(image_component)
            )
            debug_occupied = (
                occupied_component
                if occupied_component is not None
                else torch.zeros_like(image_component)
            )
            debug_occupied_gate = (
                occupied_gate.reshape(1, 1, 1).expand(
                    mapped.shape[0], mapped.shape[1], 1
                )
                if occupied_gate is not None
                else mapped.new_zeros(mapped.shape[0], mapped.shape[1], 1)
            )
            debug_occupied_normal_basis = (
                occupied_normal_basis_component
                if occupied_normal_basis_component is not None
                else torch.zeros_like(image_component)
            )
            debug_occupied_normal = (
                occupied_normal_component
                if occupied_normal_component is not None
                else torch.zeros_like(image_component)
            )
            debug_occupied_normal_gate = (
                occupied_normal_gate.reshape(1, 1, 1).expand(
                    mapped.shape[0], mapped.shape[1], 1
                )
                if occupied_normal_gate is not None
                else mapped.new_zeros(mapped.shape[0], mapped.shape[1], 1)
            )
            debug_depth_basis = (
                depth_basis_component
                if depth_basis_component is not None
                else torch.zeros_like(image_component)
            )
            debug_depth_gate = (
                depth_gate.reshape(1, 1, 1).expand(
                    mapped.shape[0], mapped.shape[1], 1
                )
                if depth_gate is not None
                else mapped.new_zeros(mapped.shape[0], mapped.shape[1], 1)
            )
            self._debug_sink.capture_block(
                block_index=self.block_index,
                num_blocks=self.num_blocks,
                tensors={
                    "global": global_context,
                    "effective_global": effective_global_context,
                    "global_out": global_out,
                    "global_image_valid_weight": (
                        context["global_image_valid_weight"]
                        if self.occlusion_null_capability
                        == "masked_null_mix_v3"
                        else global_context.new_ones(
                            (*global_context.shape[:2], 1)
                        )
                    ),
                    "proj": proj_context,
                    "effective_proj": effective_proj_context,
                    "image_valid_weight": (
                        context["image_valid_weight"]
                        if self.occlusion_null_capability
                        in {"masked_null_mix_v2", "masked_null_mix_v3"}
                        else proj_context.new_ones(
                            (*proj_context.shape[:2], 1)
                        )
                    ),
                    "base_projection": base,
                    "adapter": adapter,
                    "gated_adapter": gated_adapter,
                    "ray_component": ray_component,
                    "depth_basis_component": debug_depth_basis,
                    "depth_gate_field": debug_depth_gate,
                    "depth_component": depth_component,
                    "image_component": image_component,
                    "occupied_basis_component": debug_occupied_basis,
                    "occupied_gate_field": debug_occupied_gate,
                    "occupied_component": debug_occupied,
                    "occupied_normal_basis_component": (
                        debug_occupied_normal_basis
                    ),
                    "occupied_normal_gate_field": debug_occupied_normal_gate,
                    "occupied_normal_component": debug_occupied_normal,
                    "local_injection": local,
                },
            )
        return global_out + local
