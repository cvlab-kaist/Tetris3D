"""Block-local zero-gated continuous clearance residual."""

from __future__ import annotations

import types
from typing import Mapping

import torch
import torch.nn as nn

from ..modules.attention.spatial_control_proj_attention import (
    SpatialControlProjectAttention,
)
from ..ss_inner_shell_v1.attention import (
    _inner_shell_forward,
)
from .config import SSClearanceMaterialSpec
from .geometry import CLEARANCE_KEYS


CLEARANCE_VALID_KEY = CLEARANCE_KEYS[0]
CLEARANCE_OFFSET_KEY = CLEARANCE_KEYS[1]
CLEARANCE_SIGNED_KEY = CLEARANCE_KEYS[2]


def clearance_condition_keys(
    inner_keys: tuple[str, ...]
) -> tuple[str, ...]:
    """Append V2 fields after the complete V1 ABI."""
    return (*inner_keys, *CLEARANCE_KEYS)


def clearance_state_keys(num_blocks: int) -> tuple[str, ...]:
    values: list[str] = []
    for block in range(num_blocks):
        prefix = f"blocks.{block}.cross_attn."
        values.extend(
            (
                prefix + "clearance_mlp.0.weight",
                prefix + "clearance_mlp.0.bias",
                prefix + "clearance_mlp.2.weight",
                prefix + "clearance_mlp.2.bias",
                prefix + "clearance_gate",
            )
        )
    return tuple(values)


def _clearance_forward(
    module: SpatialControlProjectAttention,
    x: torch.Tensor,
    context: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    expected = module._clearance_condition_keys
    if not isinstance(context, dict) or tuple(context) != expected:
        raise ValueError(
            f"clearance context keys must be exactly {expected}"
        )
    batch_size, token_count = x.shape[:2]
    valid = context[CLEARANCE_VALID_KEY]
    offset = context[CLEARANCE_OFFSET_KEY]
    signed = context[CLEARANCE_SIGNED_KEY]
    if (
        valid.dtype != torch.bool
        or valid.shape != (batch_size, token_count, 1)
        or offset.shape != (batch_size, token_count, 3)
        or signed.shape != (batch_size, token_count, 1)
        or not torch.is_floating_point(offset)
        or not torch.is_floating_point(signed)
        or any(context[key].device != x.device for key in CLEARANCE_KEYS)
    ):
        raise ValueError("clearance condition tensor contract differs")
    inner_context = {
        key: context[key] for key in module._inner_shell_condition_keys
    }
    predecessor = _inner_shell_forward(module, x, inner_context)
    weight = module.clearance_mlp[0].weight
    geometry = torch.cat((offset, signed), dim=-1).to(
        device=weight.device, dtype=weight.dtype
    )
    raw = module.clearance_mlp(geometry).to(predecessor.dtype)
    if module._clearance_runtime_enabled:
        basis = raw * valid.to(raw.dtype)
    else:
        basis = raw * 0.0
    gate = module.clearance_gate.to(
        device=predecessor.device, dtype=predecessor.dtype
    )
    component = gate * basis
    output = predecessor + component
    if module._clearance_debug_enabled:
        module._clearance_last_debug = {
            "predecessor_output": predecessor.detach().float().cpu(),
            "post_cfg_clearance_valid_mask": valid.detach().bool().cpu(),
            "clearance_input": geometry.detach().float().cpu(),
            "clearance_basis": basis.detach().float().cpu(),
            "clearance_gate": gate.detach().float().cpu(),
            "clearance_component": component.detach().float().cpu(),
            "post_clearance_output": output.detach().float().cpu(),
        }
    return output


def install_clearance_attention(
    module: SpatialControlProjectAttention,
    *,
    channels: int,
    block_index: int,
    spec: SSClearanceMaterialSpec,
) -> None:
    """Install the only learned V2 condition branch on a V1 block."""
    if not isinstance(module, SpatialControlProjectAttention):
        raise TypeError("clearance requires SpatialControlProjectAttention")
    if not hasattr(module, "_inner_shell_condition_keys"):
        raise RuntimeError("clearance requires the SS inner-shell predecessor")
    if hasattr(module, "clearance_mlp"):
        raise RuntimeError("clearance attention is already installed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(
            (int(spec.initialization_seed) + int(block_index)) % 2**63
        )
        module.clearance_mlp = nn.Sequential(
            nn.Linear(4, channels, bias=True, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True, dtype=torch.float32),
        )
    module.clearance_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
    module._clearance_condition_keys = clearance_condition_keys(
        tuple(module._inner_shell_condition_keys)
    )
    module._clearance_runtime_enabled = bool(spec.use_clearance_condition)
    module._clearance_debug_enabled = False
    module._clearance_last_debug = None
    module.forward = types.MethodType(_clearance_forward, module)


__all__ = [
    "CLEARANCE_OFFSET_KEY",
    "CLEARANCE_SIGNED_KEY",
    "CLEARANCE_VALID_KEY",
    "clearance_condition_keys",
    "clearance_state_keys",
    "install_clearance_attention",
]
