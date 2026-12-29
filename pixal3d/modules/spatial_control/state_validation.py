"""Fail-closed state-dict inspection shared by training and inference."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import torch


def state_schema(
    state: Mapping[str, torch.Tensor],
) -> list[dict[str, object]]:
    """Return a stable key/shape/dtype schema without reading tensor payloads."""
    rows: list[dict[str, object]] = []
    for key in sorted(state):
        value = state[key]
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("state dict must map string keys to tensors")
        rows.append(
            {
                "key": key,
                "shape": list(value.shape),
                "dtype": str(value.dtype).removeprefix("torch."),
            }
        )
    return rows


def state_schema_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash the canonical ordered key/shape/dtype schema."""
    payload = json.dumps(
        state_schema(state),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_strict_state_dict(
    checkpoint: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    """Require exact keys, shapes, and dtypes before mutating a module."""
    missing = set(target_state) - set(checkpoint)
    unexpected = set(checkpoint) - set(target_state)
    if missing or unexpected:
        raise RuntimeError(
            f"{label} state mismatch: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    non_tensors = sorted(
        key
        for key in target_state
        if not isinstance(checkpoint[key], torch.Tensor)
        or not isinstance(target_state[key], torch.Tensor)
    )
    if non_tensors:
        raise RuntimeError(f"{label} contains non-tensor state: {non_tensors}")
    mismatched_shapes = {
        key: (tuple(checkpoint[key].shape), tuple(target_state[key].shape))
        for key in target_state
        if checkpoint[key].shape != target_state[key].shape
    }
    if mismatched_shapes:
        raise RuntimeError(f"{label} shape mismatch: {mismatched_shapes}")
    mismatched_dtypes = {
        key: (str(checkpoint[key].dtype), str(target_state[key].dtype))
        for key in target_state
        if checkpoint[key].dtype != target_state[key].dtype
    }
    if mismatched_dtypes:
        raise RuntimeError(f"{label} dtype mismatch: {mismatched_dtypes}")


__all__ = [
    "state_schema",
    "state_schema_sha256",
    "validate_strict_state_dict",
]
