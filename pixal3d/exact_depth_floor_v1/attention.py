"""Process-local residual branches for exact depth and physical relation."""

from __future__ import annotations

import types
from typing import Mapping

import torch
import torch.nn as nn

from ..modules.attention.spatial_control_proj_attention import (
    SpatialControlProjectAttention,
)
from .config import ExactDepthFloorSpec


EXACT_DEPTH_FLOOR_KEYS = (
    "surface_offset_cells",
    "ray_direction_local",
    "floor_surface_mask",
    "physical_attribute_ids",
    "physical_attribute_valid_mask",
    "physical_relation_cfg_mask",
)


def exact_condition_keys(base_keys: tuple[str, ...]) -> tuple[str, ...]:
    """Append successor fields while preserving every legacy key position."""
    return (*base_keys, *EXACT_DEPTH_FLOOR_KEYS)


def exact_state_key_prefixes(num_blocks: int) -> tuple[str, ...]:
    """Return the only learned state prefixes introduced by this successor."""
    suffixes = (
        "continuous_depth_mlp.",
        "continuous_depth_gate",
        "physical_attribute_embedding.",
        "physical_attribute_gate",
    )
    return tuple(
        f"blocks.{block}.cross_attn.{suffix}"
        for block in range(num_blocks)
        for suffix in suffixes
    )


def _validate_successor_context(
    module: SpatialControlProjectAttention,
    x: torch.Tensor,
    context: Mapping[str, torch.Tensor],
) -> None:
    expected = module._exact_depth_floor_condition_keys
    if not isinstance(context, dict) or tuple(context) != expected:
        raise ValueError(
            f"exact-depth/floor context keys must be exactly {expected}; "
            f"got {tuple(context) if isinstance(context, dict) else type(context)}"
        )
    batch_size, token_count = x.shape[:2]
    vector_shape = (batch_size, token_count, 3)
    mask_shape = (batch_size, token_count, 1)
    for name in ("surface_offset_cells", "ray_direction_local"):
        value = context[name]
        if value.shape != vector_shape or not torch.is_floating_point(value):
            raise ValueError(f"{name} must be floating {vector_shape}")
    for name in (
        "floor_surface_mask",
        "physical_attribute_valid_mask",
        "physical_relation_cfg_mask",
    ):
        value = context[name]
        if value.shape != mask_shape or value.dtype != torch.bool:
            raise ValueError(f"{name} must be bool {mask_shape}")
    ids = context["physical_attribute_ids"]
    if ids.shape != (batch_size, token_count) or ids.dtype != torch.int64:
        raise ValueError("physical_attribute_ids must be int64 [B,N]")
    for name in EXACT_DEPTH_FLOOR_KEYS:
        if context[name].device != x.device:
            raise ValueError(f"{name} must share the attention input device")


def _successor_forward(
    module: SpatialControlProjectAttention,
    x: torch.Tensor,
    context: dict[str, torch.Tensor],
) -> torch.Tensor:
    _validate_successor_context(module, x, context)
    base_context = {key: context[key] for key in module.condition_keys}
    base_output = SpatialControlProjectAttention.forward(module, x, base_context)
    mapped_dtype = base_output.dtype
    depth_valid = context["depth_valid_mask"].to(mapped_dtype)

    geometry_input = torch.cat(
        (context["surface_offset_cells"], context["ray_direction_local"]), dim=-1
    )
    geometry_weight = module.continuous_depth_mlp[0].weight
    continuous_raw = module.continuous_depth_mlp(
        geometry_input.to(
            device=geometry_weight.device,
            dtype=geometry_weight.dtype,
        )
    ).to(mapped_dtype)
    if module._exact_use_continuous_depth:
        continuous_basis = continuous_raw
        continuous_basis = continuous_basis * depth_valid
    else:
        continuous_basis = continuous_raw * 0.0
    continuous_gate = module.continuous_depth_gate.to(
        device=base_output.device, dtype=mapped_dtype
    )
    continuous_component = continuous_gate * continuous_basis

    relation_ids = context["physical_attribute_ids"].to(
        device=module.physical_attribute_embedding.weight.device
    )
    relation_basis = module.physical_attribute_embedding(relation_ids).to(mapped_dtype)
    relation_mask = (
        context["physical_attribute_valid_mask"]
        & context["physical_relation_cfg_mask"]
    ).to(mapped_dtype)
    relation_basis = relation_basis * relation_mask
    relation_gate = module.physical_attribute_gate.to(
        device=base_output.device, dtype=mapped_dtype
    )
    relation_component = relation_gate * relation_basis
    output = base_output + continuous_component + relation_component

    if module._exact_depth_floor_debug_enabled:
        module._exact_depth_floor_last_debug = {
            "base_output": base_output.detach().float().cpu(),
            "continuous_depth_basis": continuous_basis.detach().float().cpu(),
            "continuous_depth_gate": continuous_gate.detach().float().cpu(),
            "continuous_depth_component": continuous_component.detach().float().cpu(),
            "physical_relation_basis": relation_basis.detach().float().cpu(),
            "physical_attribute_gate": relation_gate.detach().float().cpu(),
            "physical_relation_component": relation_component.detach().float().cpu(),
            "post_successor_output": output.detach().float().cpu(),
            "post_cfg_depth_valid_mask": context["depth_valid_mask"].detach().cpu(),
            "post_cfg_physical_relation_mask": relation_mask.detach().bool().cpu(),
        }
    return output


def install_exact_depth_floor_attention(
    module: SpatialControlProjectAttention,
    *,
    channels: int,
    block_index: int,
    spec: ExactDepthFloorSpec,
) -> None:
    """Install fixed successor topology without changing legacy module files."""
    if not isinstance(module, SpatialControlProjectAttention):
        raise TypeError("exact-depth/floor requires SpatialControlProjectAttention")
    if hasattr(module, "continuous_depth_mlp"):
        raise RuntimeError("exact-depth/floor attention is already installed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed((int(spec.initialization_seed) + int(block_index)) % 2**63)
        module.continuous_depth_mlp = nn.Sequential(
            nn.Linear(6, channels, bias=True, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True, dtype=torch.float32),
        )
        module.physical_attribute_embedding = nn.Embedding(
            spec.physical_relation_vocab_size,
            channels,
            dtype=torch.float32,
        )
    module.continuous_depth_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
    module.physical_attribute_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
    module._exact_depth_floor_condition_keys = exact_condition_keys(
        tuple(module.condition_keys)
    )
    module._exact_use_continuous_depth = bool(spec.use_continuous_depth)
    module._exact_depth_floor_debug_enabled = False
    module._exact_depth_floor_last_debug = None
    module.forward = types.MethodType(_successor_forward, module)


__all__ = [
    "EXACT_DEPTH_FLOOR_KEYS",
    "exact_condition_keys",
    "exact_state_key_prefixes",
    "install_exact_depth_floor_attention",
]
