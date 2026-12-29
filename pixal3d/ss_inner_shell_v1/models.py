"""Exact-depth/floor SS denoiser extended by one inner-shell branch."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import torch

from ..exact_depth_floor_v1.models import (
    ExactDepthFloorSparseStructureFlowModel,
)
from .attention import (
    INNER_SHELL_KEY,
    inner_shell_condition_keys,
    inner_shell_state_keys,
    install_inner_shell_attention,
)
from .config import SSInnerShellSpec


def _digest(spec: SSInnerShellSpec) -> bytes:
    payload = json.dumps(
        spec.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


class SSInnerShellExactDepthFloorSparseStructureFlowModel(
    ExactDepthFloorSparseStructureFlowModel
):
    """Isolated successor whose zero gate is predecessor-output exact."""

    def __init__(self, *args, ss_inner_shell=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.ss_inner_shell_spec = SSInnerShellSpec.from_mapping(ss_inner_shell)
        if not self.spatial_control_spec.use_occupancy:
            raise ValueError("SS inner shell requires occupancy topology")
        if (
            self.ss_inner_shell_spec.use_floor_inner_shell
            and not self.exact_depth_floor_spec.use_floor
        ):
            raise ValueError("floor inner shell requires floor conditioning")
        self.register_buffer(
            "ss_inner_shell_contract_digest",
            torch.tensor(list(_digest(self.ss_inner_shell_spec)), dtype=torch.uint8),
            persistent=True,
        )
        for block_index, block in enumerate(self.blocks):
            install_inner_shell_attention(
                block.cross_attn,
                channels=int(self.model_channels),
                block_index=block_index,
                spec=self.ss_inner_shell_spec,
            )
        self.inner_shell_condition_keys = inner_shell_condition_keys(
            self.exact_depth_floor_condition_keys
        )
        self.additional_successor_state_keys = (
            *inner_shell_state_keys(int(self.num_blocks)),
            "ss_inner_shell_contract_digest",
        )

    def _normalize_condition(
        self,
        cond: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(cond, dict) or tuple(cond) != self.inner_shell_condition_keys:
            raise ValueError(
                "inner-shell condition keys must be exactly "
                f"{self.inner_shell_condition_keys}"
            )
        exact = {
            key: cond[key] for key in self.exact_depth_floor_condition_keys
        }
        normalized = super()._normalize_condition(exact, device=device)
        mask = cond[INNER_SHELL_KEY].to(device=device)
        expected = (normalized["global"].shape[0], self.resolution**3, 1)
        if mask.dtype != torch.bool or mask.shape != expected:
            raise ValueError(f"{INNER_SHELL_KEY} must be bool {expected}")
        normalized[INNER_SHELL_KEY] = mask
        return normalized

    def set_inner_shell_runtime_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("inner-shell runtime flag must be bool")
        for block in self.blocks:
            block.cross_attn._inner_shell_runtime_enabled = enabled

    def set_inner_shell_debug(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("inner-shell debug flag must be bool")
        for block in self.blocks:
            block.cross_attn._inner_shell_debug_enabled = enabled
            if not enabled:
                block.cross_attn._inner_shell_last_debug = None

    def inner_shell_gate_values(self) -> dict[int, torch.Tensor]:
        return {
            index: block.cross_attn.inner_shell_gate.detach().float()
            for index, block in enumerate(self.blocks)
        }


__all__ = ["SSInnerShellExactDepthFloorSparseStructureFlowModel"]
