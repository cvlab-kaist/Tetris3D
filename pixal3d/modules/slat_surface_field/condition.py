"""Fail-closed validation for model-facing sparse surface conditions."""

from __future__ import annotations

from typing import Any

import torch

from ..sparse import SparseTensor
from .contract import SURFACE_FIELD_WIDTH, SurfaceFieldSpec


class SLatSurfaceFieldConditionError(ValueError):
    """Raised before the first transformer block when sparse rows are unsafe."""


def _layout_from_coords(coords: torch.Tensor, batch_size: int) -> list[slice]:
    if coords.numel() == 0:
        return [slice(0, 0) for _ in range(batch_size)]
    counts = torch.bincount(coords[:, 0].to(torch.int64), minlength=batch_size)
    offsets = torch.cumsum(counts, dim=0).cpu().tolist()
    starts = [0] + offsets[:-1]
    return [slice(int(start), int(stop)) for start, stop in zip(starts, offsets)]


def _validate_sparse_tensor(
    value: Any,
    *,
    name: str,
    feature_width: int | None,
    runtime_grid_resolution: int,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
    expected_batch_size: int,
) -> None:
    if not isinstance(value, SparseTensor):
        raise SLatSurfaceFieldConditionError(f"{name} must be a SparseTensor")
    coords = value.coords
    feats = value.feats
    if coords.dtype != torch.int32 or coords.ndim != 2 or coords.shape[1] != 4:
        raise SLatSurfaceFieldConditionError(
            f"{name}.coords must be contiguous torch.int32 [T,4]"
        )
    if not coords.is_contiguous():
        raise SLatSurfaceFieldConditionError(f"{name}.coords must be contiguous")
    if feats.ndim != 2 or feats.shape[0] != coords.shape[0]:
        raise SLatSurfaceFieldConditionError(f"{name} feature rows do not match coords")
    if feature_width is not None and feats.shape[1] != feature_width:
        raise SLatSurfaceFieldConditionError(
            f"{name} feature width must be {feature_width}; got {feats.shape[1]}"
        )
    if value.device != expected_device or coords.device != expected_device:
        raise SLatSurfaceFieldConditionError(f"{name} is on the wrong device")
    if feats.dtype != expected_dtype:
        raise SLatSurfaceFieldConditionError(
            f"{name}.feats must already use {expected_dtype}; model-side cast is forbidden"
        )
    if not bool(torch.isfinite(feats).all()):
        raise SLatSurfaceFieldConditionError(f"{name}.feats contains NaN or Inf")
    if coords.shape[0] == 0:
        raise SLatSurfaceFieldConditionError(f"{name} cannot be empty")
    batch = coords[:, 0]
    xyz = coords[:, 1:]
    if bool((batch < 0).any()) or bool((batch >= expected_batch_size).any()):
        raise SLatSurfaceFieldConditionError(f"{name} has invalid batch indices")
    if bool((xyz < 0).any()) or bool((xyz >= runtime_grid_resolution).any()):
        raise SLatSurfaceFieldConditionError(f"{name} has coords outside runtime R")
    counts = torch.bincount(batch.to(torch.int64), minlength=expected_batch_size)
    if bool((counts == 0).any()):
        raise SLatSurfaceFieldConditionError(f"{name} batch indices must be contiguous")
    expected_batch = torch.repeat_interleave(
        torch.arange(expected_batch_size, device=coords.device, dtype=torch.int32),
        counts,
    )
    if not torch.equal(batch, expected_batch):
        raise SLatSurfaceFieldConditionError(
            f"{name} rows must be contiguous within each batch"
        )
    if torch.unique(coords, dim=0).shape[0] != coords.shape[0]:
        raise SLatSurfaceFieldConditionError(f"{name} contains duplicate coords")
    expected_layout = _layout_from_coords(coords, expected_batch_size)
    actual_layout = value.layout
    if len(actual_layout) != len(expected_layout) or any(
        (left.start, left.stop) != (right.start, right.stop)
        for left, right in zip(actual_layout, expected_layout)
    ):
        raise SLatSurfaceFieldConditionError(f"{name} layout cache is stale")
    expected_seqlen = torch.tensor(
        [part.stop - part.start for part in expected_layout],
        device=coords.device,
        dtype=torch.long,
    )
    if not torch.equal(value.seqlen, expected_seqlen):
        raise SLatSurfaceFieldConditionError(f"{name} seqlen cache is stale")


def validate_surface_field_condition(
    x: SparseTensor,
    proj: SparseTensor,
    surface_field: SparseTensor,
    interaction_type_ids: torch.Tensor,
    *,
    runtime_grid_resolution: int,
    spec: SurfaceFieldSpec,
    nominal_grid_resolution: int,
    pe_mode: str,
    condition_dtype: torch.dtype | None = None,
) -> None:
    """Validate x/proj/field exactly once immediately before block iteration."""
    runtime = spec.validate_runtime_resolution(
        runtime_grid_resolution,
        nominal_grid_resolution=nominal_grid_resolution,
        pe_mode=pe_mode,
    )
    if not isinstance(x, SparseTensor):
        raise SLatSurfaceFieldConditionError("x must be a SparseTensor")
    batch_size = int(x.shape[0])
    _validate_sparse_tensor(
        x,
        name="x",
        feature_width=None,
        runtime_grid_resolution=runtime,
        expected_device=x.device,
        expected_dtype=x.dtype,
        expected_batch_size=batch_size,
    )
    expected_condition_dtype = (
        x.dtype if condition_dtype is None else condition_dtype
    )
    _validate_sparse_tensor(
        proj,
        name="proj",
        feature_width=None,
        runtime_grid_resolution=runtime,
        expected_device=x.device,
        expected_dtype=expected_condition_dtype,
        expected_batch_size=batch_size,
    )
    _validate_sparse_tensor(
        surface_field,
        name="surface_field",
        feature_width=SURFACE_FIELD_WIDTH,
        runtime_grid_resolution=runtime,
        expected_device=x.device,
        expected_dtype=expected_condition_dtype,
        expected_batch_size=batch_size,
    )
    if not torch.equal(x.coords, proj.coords):
        raise SLatSurfaceFieldConditionError("x/proj coords differ")
    if not torch.equal(x.coords, surface_field.coords):
        raise SLatSurfaceFieldConditionError("x/surface_field coords differ")
    if (
        not isinstance(interaction_type_ids, torch.Tensor)
        or interaction_type_ids.dtype != torch.int64
        or interaction_type_ids.ndim != 1
        or interaction_type_ids.shape[0] != x.coords.shape[0]
        or interaction_type_ids.device != x.device
        or not interaction_type_ids.is_contiguous()
    ):
        raise SLatSurfaceFieldConditionError(
            "interaction_type_ids must be row-aligned contiguous int64 [T]"
        )


__all__ = [
    "SLatSurfaceFieldConditionError",
    "validate_surface_field_condition",
]
