"""Typed zero-gated R16 nearest-surface residual for every SS block."""

from __future__ import annotations

import math
import types
from typing import Mapping

import torch
import torch.nn as nn

from ..modules.attention.spatial_control_proj_attention import (
    SpatialControlProjectAttention,
)
from ..exact_depth_floor_v1.attention import _successor_forward
from ..ss_inner_shell_v1.attention import _inner_shell_forward
from .config import SSNearestSurfaceFieldSpec, UNIT_VECTOR_PROXIMITY_POLICY
from .geometry import (
    SURFACE_CFG_KEEP_KEY,
    SURFACE_DIRECTION_KEY,
    SURFACE_NORMAL_KEY,
    SURFACE_USDF_KEY,
)


def nearest_surface_condition_keys(
    inner_keys: tuple[str, ...]
) -> tuple[str, ...]:
    return (
        *inner_keys,
        SURFACE_USDF_KEY,
        SURFACE_DIRECTION_KEY,
        SURFACE_NORMAL_KEY,
        SURFACE_CFG_KEEP_KEY,
    )


def nearest_surface_state_keys(num_blocks: int) -> tuple[str, ...]:
    values: list[str] = []
    for block in range(num_blocks):
        prefix = f"blocks.{block}.cross_attn."
        values.extend(
            (
                prefix + "nearest_surface_distance_embedding",
                prefix + "nearest_surface_direction_proj.weight",
                prefix + "nearest_surface_normal_proj.weight",
                prefix + "nearest_surface_fusion.0.weight",
                prefix + "nearest_surface_fusion.2.weight",
                prefix + "nearest_surface_gate",
            )
        )
    return tuple(values)


class _PayloadPreservingResidual(torch.autograd.Function):
    """Copy predecessor bytes for exact no-op rows but retain gradients."""

    @staticmethod
    def forward(
        ctx,
        predecessor: torch.Tensor,
        residual: torch.Tensor,
        preserve: torch.Tensor,
    ) -> torch.Tensor:
        del ctx
        if predecessor.shape != residual.shape or predecessor.dtype != residual.dtype:
            raise ValueError("nearest-surface residual shape/dtype differs")
        if preserve.dtype != torch.bool or preserve.device != predecessor.device:
            raise ValueError("nearest-surface preserve selector must be bool")
        return torch.where(preserve, predecessor, predecessor + residual)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        del ctx
        return grad_output, grad_output, None


def _nearest_surface_forward(
    module: SpatialControlProjectAttention,
    x: torch.Tensor,
    context: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    expected = module._nearest_surface_condition_keys
    if not isinstance(context, dict) or tuple(context) != expected:
        raise ValueError(
            f"nearest-surface context keys must be exactly {expected}"
        )
    batch_size, token_count = x.shape[:2]
    usdf = context[SURFACE_USDF_KEY]
    direction = context[SURFACE_DIRECTION_KEY]
    normal = context[SURFACE_NORMAL_KEY]
    keep = context[SURFACE_CFG_KEEP_KEY]
    if (
        usdf.shape != (batch_size, token_count, 1)
        or direction.shape != (batch_size, token_count, 3)
        or normal.shape != (batch_size, token_count, 3)
        or keep.shape != (batch_size, 1, 1)
        or not torch.is_floating_point(usdf)
        or not torch.is_floating_point(direction)
        or not torch.is_floating_point(normal)
        or keep.dtype != torch.bool
        or any(
            context[key].device != x.device
            for key in (
                SURFACE_USDF_KEY,
                SURFACE_DIRECTION_KEY,
                SURFACE_NORMAL_KEY,
                SURFACE_CFG_KEEP_KEY,
            )
        )
    ):
        raise ValueError("nearest-surface condition tensor contract differs")
    if not bool(torch.isfinite(usdf).all()):
        raise ValueError("nearest-surface uSDF contains NaN/Inf")
    if bool(((usdf < 0.0) | (usdf > 1.0)).any()):
        raise ValueError("nearest-surface uSDF lies outside [0,1]")
    if not bool(torch.isfinite(direction).all()) or not bool(
        torch.isfinite(normal).all()
    ):
        raise ValueError("nearest-surface vectors contain NaN/Inf")

    predecessor_keys = module._nearest_surface_predecessor_condition_keys
    predecessor_context = {key: context[key] for key in predecessor_keys}
    if module._nearest_surface_predecessor == "inner_shell":
        predecessor = _inner_shell_forward(module, x, predecessor_context)
    elif module._nearest_surface_predecessor == "exact_depth_floor":
        predecessor = _successor_forward(module, x, predecessor_context)
    else:
        raise RuntimeError("nearest-surface predecessor is unsupported")
    weight = module.nearest_surface_direction_proj.weight
    dtype = weight.dtype
    device = weight.device
    usdf_value = usdf.to(device=device, dtype=dtype)
    direction_value = direction.to(device=device, dtype=dtype)
    normal_value = normal.to(device=device, dtype=dtype)
    active = (
        (usdf_value > 0.0)
        | (direction_value.abs().amax(dim=-1, keepdim=True) > 0.0)
        | (normal_value.abs().amax(dim=-1, keepdim=True) > 0.0)
    )
    proximity = torch.where(
        active,
        1.0 - usdf_value,
        torch.zeros_like(usdf_value),
    )
    distance_policy = module._nearest_surface_field_spec.distance_policy
    if distance_policy == "truncated_unsigned_distance_over_tau_v1":
        distance_signal = usdf_value
        direction_signal = direction_value
        normal_signal = normal_value
    elif distance_policy == (
        "truncated_unsigned_proximity_one_minus_distance_over_tau_v1"
    ):
        distance_signal = proximity
        direction_signal = direction_value * proximity
        normal_signal = normal_value * proximity
    elif distance_policy == UNIT_VECTOR_PROXIMITY_POLICY:
        distance_signal = proximity
        direction_signal = direction_value
        normal_signal = normal_value
    else:
        raise RuntimeError("nearest-surface distance policy is unsupported")
    distance_component = (
        distance_signal
        * module.nearest_surface_distance_embedding.reshape(1, 1, -1)
    )
    direction_component = module.nearest_surface_direction_proj(direction_signal)
    normal_component = module.nearest_surface_normal_proj(normal_signal)
    typed = torch.cat(
        (distance_component, direction_component, normal_component), dim=-1
    )
    raw_basis = module.nearest_surface_fusion(typed).to(predecessor.dtype)
    effective_keep = keep
    if not module._nearest_surface_runtime_enabled:
        effective_keep = torch.zeros_like(keep)
    basis = raw_basis * effective_keep.to(raw_basis.dtype)
    gate = module.nearest_surface_gate.to(
        device=predecessor.device, dtype=predecessor.dtype
    )
    residual = gate * basis
    preserve = (~effective_keep) | (module.nearest_surface_gate == 0).reshape(
        1, 1, 1
    )
    output = _PayloadPreservingResidual.apply(
        predecessor, residual, preserve
    )
    if module._nearest_surface_debug_enabled:
        module._nearest_surface_last_debug = {
            "predecessor_output": predecessor.detach().float().cpu(),
            "surface_usdf": usdf.detach().float().cpu(),
            "surface_direction": direction.detach().float().cpu(),
            "surface_normal": normal.detach().float().cpu(),
            "surface_cfg_keep": effective_keep.detach().bool().cpu(),
            "surface_active_mask": active.detach().bool().cpu(),
            "surface_proximity": proximity.detach().float().cpu(),
            "distance_signal": distance_signal.detach().float().cpu(),
            "direction_signal": direction_signal.detach().float().cpu(),
            "normal_signal": normal_signal.detach().float().cpu(),
            "distance_component": distance_component.detach().float().cpu(),
            "direction_component": direction_component.detach().float().cpu(),
            "normal_component": normal_component.detach().float().cpu(),
            "typed_input": typed.detach().float().cpu(),
            "raw_basis": raw_basis.detach().float().cpu(),
            "nearest_surface_gate": module.nearest_surface_gate.detach()
            .float()
            .cpu(),
            "injected_component": residual.detach().float().cpu(),
            "post_nearest_surface_output": output.detach().float().cpu(),
        }
    return output


def install_nearest_surface_attention(
    module: SpatialControlProjectAttention,
    *,
    channels: int,
    block_index: int,
    spec: SSNearestSurfaceFieldSpec,
    predecessor: str = "inner_shell",
) -> None:
    """Install one fixed-topology typed branch after a declared predecessor."""
    if not isinstance(module, SpatialControlProjectAttention):
        raise TypeError("nearest surface requires SpatialControlProjectAttention")
    if predecessor == "inner_shell":
        predecessor_keys = getattr(module, "_inner_shell_condition_keys", None)
    elif predecessor == "exact_depth_floor":
        predecessor_keys = getattr(
            module, "_exact_depth_floor_condition_keys", None
        )
    else:
        raise ValueError("unsupported nearest-surface predecessor")
    if not isinstance(predecessor_keys, tuple):
        raise RuntimeError(
            f"nearest surface requires its {predecessor} predecessor"
        )
    if hasattr(module, "nearest_surface_gate"):
        raise RuntimeError("nearest-surface attention is already installed")
    hidden = int(spec.field_hidden_channels)
    component = hidden // 4
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            (int(spec.initialization_seed) + int(block_index)) % 2**63
        )
        module.nearest_surface_distance_embedding = nn.Parameter(
            torch.empty(component, dtype=torch.float32)
        )
        module.nearest_surface_direction_proj = nn.Linear(
            3, component, bias=False, dtype=torch.float32
        )
        module.nearest_surface_normal_proj = nn.Linear(
            3, component, bias=False, dtype=torch.float32
        )
        module.nearest_surface_fusion = nn.Sequential(
            nn.Linear(component * 3, hidden, bias=False, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(hidden, channels, bias=False, dtype=torch.float32),
        )

        def initialize(parameter: torch.Tensor, std: float) -> None:
            with torch.no_grad():
                parameter.copy_(
                    torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=torch.float32,
                    )
                    * std
                )

        initialize(
            module.nearest_surface_distance_embedding,
            1.0 / math.sqrt(component),
        )
        initialize(
            module.nearest_surface_direction_proj.weight,
            1.0 / math.sqrt(3.0),
        )
        initialize(
            module.nearest_surface_normal_proj.weight,
            1.0 / math.sqrt(3.0),
        )
        initialize(
            module.nearest_surface_fusion[0].weight,
            1.0 / math.sqrt(component * 3),
        )
        initialize(
            module.nearest_surface_fusion[2].weight,
            1.0 / math.sqrt(hidden),
        )
    module.nearest_surface_gate = nn.Parameter(
        torch.zeros((), dtype=torch.float32)
    )
    module._nearest_surface_condition_keys = nearest_surface_condition_keys(
        predecessor_keys
    )
    module._nearest_surface_predecessor = predecessor
    module._nearest_surface_predecessor_condition_keys = predecessor_keys
    module._nearest_surface_field_spec = spec
    module._nearest_surface_runtime_enabled = bool(
        spec.use_nearest_surface_field
    )
    module._nearest_surface_debug_enabled = False
    module._nearest_surface_last_debug = None
    module.forward = types.MethodType(_nearest_surface_forward, module)


__all__ = [
    "install_nearest_surface_attention",
    "nearest_surface_condition_keys",
    "nearest_surface_state_keys",
]
