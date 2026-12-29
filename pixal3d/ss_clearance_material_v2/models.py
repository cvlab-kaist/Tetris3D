"""SS inner-shell denoiser extended by continuous clearance."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import torch

from ..ss_inner_shell_v1.models import (
    SSInnerShellExactDepthFloorSparseStructureFlowModel,
)
from .attention import (
    CLEARANCE_OFFSET_KEY,
    CLEARANCE_SIGNED_KEY,
    CLEARANCE_VALID_KEY,
    clearance_condition_keys,
    clearance_state_keys,
    install_clearance_attention,
)
from .config import SSClearanceMaterialSpec


def _digest(spec: SSClearanceMaterialSpec) -> bytes:
    payload = json.dumps(
        spec.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


class SSClearanceMaterialSparseStructureFlowModel(
    SSInnerShellExactDepthFloorSparseStructureFlowModel
):
    """Isolated V2 topology whose zero gate is V1-output bitwise exact."""

    def __init__(self, *args, ss_clearance_material=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.ss_clearance_material_spec = SSClearanceMaterialSpec.from_mapping(
            ss_clearance_material
        )
        self.register_buffer(
            "ss_clearance_material_contract_digest",
            torch.tensor(
                list(_digest(self.ss_clearance_material_spec)),
                dtype=torch.uint8,
            ),
            persistent=True,
        )
        for block_index, block in enumerate(self.blocks):
            install_clearance_attention(
                block.cross_attn,
                channels=int(self.model_channels),
                block_index=block_index,
                spec=self.ss_clearance_material_spec,
            )
        self.clearance_condition_keys = clearance_condition_keys(
            self.inner_shell_condition_keys
        )
        self.additional_successor_state_keys = (
            *clearance_state_keys(int(self.num_blocks)),
            "ss_clearance_material_contract_digest",
        )

    def _normalize_condition(
        self,
        cond: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(cond, dict) or tuple(cond) != self.clearance_condition_keys:
            raise ValueError(
                "clearance condition keys must be exactly "
                f"{self.clearance_condition_keys}"
            )
        inner = {key: cond[key] for key in self.inner_shell_condition_keys}
        normalized = super()._normalize_condition(inner, device=device)
        batch_size = normalized["global"].shape[0]
        tokens = self.resolution**3
        valid = cond[CLEARANCE_VALID_KEY].to(device=device)
        offset = cond[CLEARANCE_OFFSET_KEY].to(device=device)
        signed = cond[CLEARANCE_SIGNED_KEY].to(device=device)
        if valid.dtype != torch.bool or valid.shape != (batch_size, tokens, 1):
            raise ValueError("clearance valid mask must be bool [B,N,1]")
        if (
            offset.shape != (batch_size, tokens, 3)
            or signed.shape != (batch_size, tokens, 1)
            or not torch.is_floating_point(offset)
            or not torch.is_floating_point(signed)
        ):
            raise ValueError("clearance offset/signed tensor shape differs")
        normalized[CLEARANCE_VALID_KEY] = valid
        normalized[CLEARANCE_OFFSET_KEY] = offset
        normalized[CLEARANCE_SIGNED_KEY] = signed
        return normalized

    def set_clearance_runtime_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("clearance runtime flag must be bool")
        for block in self.blocks:
            block.cross_attn._clearance_runtime_enabled = enabled

    def set_clearance_debug(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("clearance debug flag must be bool")
        for block in self.blocks:
            block.cross_attn._clearance_debug_enabled = enabled
            if not enabled:
                block.cross_attn._clearance_last_debug = None

    def clearance_gate_values(self) -> dict[int, torch.Tensor]:
        return {
            index: block.cross_attn.clearance_gate.detach().float()
            for index, block in enumerate(self.blocks)
        }


__all__ = ["SSClearanceMaterialSparseStructureFlowModel"]
