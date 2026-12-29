"""Block-local zero-gated residual for the verified SS inner shell."""

from __future__ import annotations

import types
from typing import Mapping

import torch
import torch.nn as nn

from ..exact_depth_floor_v1.attention import (
    _successor_forward as _exact_depth_floor_forward,
)
from ..modules.attention.spatial_control_proj_attention import (
    SpatialControlProjectAttention,
)
from .config import SSInnerShellSpec


INNER_SHELL_KEY = "preoccupied_inner_shell_mask"


def inner_shell_condition_keys(
    exact_keys: tuple[str, ...]
) -> tuple[str, ...]:
    return (*exact_keys, INNER_SHELL_KEY)


def inner_shell_state_keys(num_blocks: int) -> tuple[str, ...]:
    values = []
    for block in range(num_blocks):
        prefix = f"blocks.{block}.cross_attn."
        values.extend(
            (prefix + "inner_shell_embedding", prefix + "inner_shell_gate")
        )
    return tuple(values)


def _inner_shell_forward(
    module: SpatialControlProjectAttention,
    x: torch.Tensor,
    context: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    expected = module._inner_shell_condition_keys
    if not isinstance(context, dict) or tuple(context) != expected:
        raise ValueError(
            f"inner-shell context keys must be exactly {expected}"
        )
    mask = context[INNER_SHELL_KEY]
    expected_shape = (x.shape[0], x.shape[1], 1)
    if (
        mask.dtype != torch.bool
        or mask.shape != expected_shape
        or mask.device != x.device
    ):
        raise ValueError(
            f"{INNER_SHELL_KEY} must be bool {expected_shape} on input device"
        )
    exact_context = {
        key: context[key] for key in module._exact_depth_floor_condition_keys
    }
    predecessor = _exact_depth_floor_forward(module, x, exact_context)
    embedding = module.inner_shell_embedding.to(
        device=predecessor.device, dtype=predecessor.dtype
    )
    basis = embedding.reshape(1, 1, -1) * mask.to(predecessor.dtype)
    gate = module.inner_shell_gate.to(
        device=predecessor.device, dtype=predecessor.dtype
    )
    if not module._inner_shell_runtime_enabled:
        gate = torch.zeros_like(gate)
    component = gate * basis
    output = predecessor + component
    if module._inner_shell_debug_enabled:
        module._inner_shell_last_debug = {
            "predecessor_output": predecessor.detach().float().cpu(),
            "post_cfg_inner_shell_mask": mask.detach().bool().cpu(),
            "inner_shell_basis": basis.detach().float().cpu(),
            "inner_shell_gate": gate.detach().float().cpu(),
            "inner_shell_component": component.detach().float().cpu(),
            "post_inner_shell_output": output.detach().float().cpu(),
        }
    return output


def install_inner_shell_attention(
    module: SpatialControlProjectAttention,
    *,
    channels: int,
    block_index: int,
    spec: SSInnerShellSpec,
) -> None:
    """Install only the two new learned tensors on an exact-floor block."""
    if not isinstance(module, SpatialControlProjectAttention):
        raise TypeError("inner shell requires SpatialControlProjectAttention")
    if not hasattr(module, "_exact_depth_floor_condition_keys"):
        raise RuntimeError("inner shell requires exact-depth/floor predecessor")
    if hasattr(module, "inner_shell_embedding"):
        raise RuntimeError("inner-shell attention is already installed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(
            (int(spec.initialization_seed) + int(block_index)) % 2**63
        )
        module.inner_shell_embedding = nn.Parameter(
            torch.randn(channels, dtype=torch.float32)
        )
    module.inner_shell_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
    module._inner_shell_condition_keys = inner_shell_condition_keys(
        tuple(module._exact_depth_floor_condition_keys)
    )
    module._inner_shell_runtime_enabled = True
    module._inner_shell_debug_enabled = False
    module._inner_shell_last_debug = None
    module.forward = types.MethodType(_inner_shell_forward, module)


__all__ = [
    "INNER_SHELL_KEY",
    "inner_shell_condition_keys",
    "inner_shell_state_keys",
    "install_inner_shell_attention",
]
