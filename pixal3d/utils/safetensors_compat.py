"""Strict compatibility loader for released checkpoints with a C64 rope buffer."""

from __future__ import annotations

import json
import math
import os
import struct
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping

import torch


SAFETENSORS_C64_ROPE_COMPAT_VERSION = "safetensors-c64-rope-compat-v1"
_OMITTABLE_NONSTANDARD = {"rope_phases": "C64"}
_TORCH_DTYPES: Mapping[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
_ITEM_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "C64": 8,
}


class SafetensorsCompatibilityError(RuntimeError):
    """Raised when a rejected header is not the exact released C64-rope case."""


@dataclass(frozen=True)
class _TensorEntry:
    name: str
    dtype_name: str
    shape: tuple[int, ...]
    start: int
    end: int


def _decode_header(header_bytes: bytes) -> Mapping[str, object]:
    try:
        header = json.loads(header_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsCompatibilityError("invalid safetensors JSON header") from exc
    if not isinstance(header, Mapping):
        raise SafetensorsCompatibilityError("safetensors header must be a mapping")
    return header


def _validate_entries(
    header: Mapping[str, object],
    *,
    data_size: int,
) -> tuple[list[_TensorEntry], tuple[str, ...]]:
    entries: list[_TensorEntry] = []
    omitted: list[str] = []
    for name, raw in header.items():
        if name == "__metadata__":
            if not isinstance(raw, Mapping):
                raise SafetensorsCompatibilityError("invalid safetensors metadata")
            continue
        if not isinstance(name, str) or not name:
            raise SafetensorsCompatibilityError("tensor name must be non-empty")
        if not isinstance(raw, Mapping) or set(raw) != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise SafetensorsCompatibilityError(f"invalid tensor entry: {name}")
        dtype_name = raw["dtype"]
        shape_raw = raw["shape"]
        offsets = raw["data_offsets"]
        if not isinstance(dtype_name, str) or dtype_name not in _ITEM_SIZES:
            raise SafetensorsCompatibilityError(
                f"unsupported safetensors dtype {dtype_name!r}: {name}"
            )
        if not isinstance(shape_raw, list) or any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 0
            for dimension in shape_raw
        ):
            raise SafetensorsCompatibilityError(f"invalid tensor shape: {name}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or offset < 0
                for offset in offsets
            )
        ):
            raise SafetensorsCompatibilityError(f"invalid tensor offsets: {name}")
        start, end = offsets
        expected_bytes = math.prod(shape_raw) * _ITEM_SIZES[dtype_name]
        if end < start or end - start != expected_bytes or end > data_size:
            raise SafetensorsCompatibilityError(
                f"tensor byte range/shape mismatch: {name}"
            )
        entry = _TensorEntry(name, dtype_name, tuple(shape_raw), start, end)
        entries.append(entry)
        if dtype_name not in _TORCH_DTYPES:
            if _OMITTABLE_NONSTANDARD.get(name) != dtype_name:
                raise SafetensorsCompatibilityError(
                    f"non-standard tensor is not the approved rope buffer: {name}/{dtype_name}"
                )
            omitted.append(name)

    ordered = sorted(entries, key=lambda entry: (entry.start, entry.end, entry.name))
    previous_end = 0
    for entry in ordered:
        if entry.start < previous_end:
            raise SafetensorsCompatibilityError(
                f"overlapping tensor byte range: {entry.name}"
            )
        previous_end = entry.end
    if ordered and ordered[-1].end != data_size:
        raise SafetensorsCompatibilityError(
            "safetensors data region has trailing/unreferenced bytes"
        )
    if tuple(sorted(omitted)) != ("rope_phases",):
        raise SafetensorsCompatibilityError(
            "compatibility fallback requires exactly C64 rope_phases"
        )
    return entries, tuple(sorted(omitted))


def _read_header_from_file(handle: BinaryIO, file_size: int) -> tuple[int, Mapping[str, object]]:
    prefix = handle.read(8)
    if len(prefix) != 8:
        raise SafetensorsCompatibilityError("truncated safetensors length prefix")
    header_length = struct.unpack("<Q", prefix)[0]
    if header_length <= 0 or header_length > file_size - 8:
        raise SafetensorsCompatibilityError("invalid safetensors header length")
    header_bytes = handle.read(header_length)
    if len(header_bytes) != header_length:
        raise SafetensorsCompatibilityError("truncated safetensors header")
    return 8 + header_length, _decode_header(header_bytes)


def _warn_omitted(path_label: str) -> None:
    warnings.warn(
        "NON-STANDARD RELEASED CHECKPOINT: omitted C64 `rope_phases` while "
        f"loading {path_label}; the target model's deterministic rope buffer is "
        "retained. Any other non-standard tensor remains a hard error.",
        RuntimeWarning,
        stacklevel=3,
    )


def load_file_compatible(
    path: str | os.PathLike[str],
    *,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load a standard file normally, or the exact C64-rope release strictly."""
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    resolved = Path(path).expanduser().resolve()
    try:
        return dict(load_file(resolved, device=str(device)))
    except SafetensorError as original_error:
        file_size = resolved.stat().st_size
        with resolved.open("rb") as handle:
            data_start, header = _read_header_from_file(handle, file_size)
            entries, _ = _validate_entries(
                header, data_size=file_size - data_start
            )
            _warn_omitted(str(resolved))
            result: dict[str, torch.Tensor] = {}
            for entry in entries:
                if entry.dtype_name not in _TORCH_DTYPES:
                    continue
                handle.seek(data_start + entry.start)
                payload = bytearray(handle.read(entry.end - entry.start))
                if len(payload) != entry.end - entry.start:
                    raise SafetensorsCompatibilityError(
                        f"truncated tensor payload: {entry.name}"
                    ) from original_error
                tensor = torch.frombuffer(
                    payload,
                    dtype=_TORCH_DTYPES[entry.dtype_name],
                ).reshape(entry.shape)
                result[entry.name] = tensor.to(device=device, copy=True)
        return result


def load_bytes_compatible(
    payload: bytes,
    *,
    device: str | torch.device = "cpu",
    label: str = "distributed safetensors payload",
) -> dict[str, torch.Tensor]:
    """Bytes equivalent used only when distributed read/broadcast is active."""
    from safetensors import SafetensorError
    from safetensors.torch import load

    try:
        state = load(payload)
        return {key: value.to(device=device) for key, value in state.items()}
    except SafetensorError as original_error:
        if len(payload) < 8:
            raise SafetensorsCompatibilityError("truncated safetensors payload") from original_error
        header_length = struct.unpack("<Q", payload[:8])[0]
        data_start = 8 + header_length
        if header_length <= 0 or data_start > len(payload):
            raise SafetensorsCompatibilityError("invalid safetensors header length") from original_error
        header = _decode_header(payload[8:data_start])
        entries, _ = _validate_entries(
            header, data_size=len(payload) - data_start
        )
        _warn_omitted(label)
        result: dict[str, torch.Tensor] = {}
        view = memoryview(payload)
        for entry in entries:
            if entry.dtype_name not in _TORCH_DTYPES:
                continue
            tensor = torch.frombuffer(
                view[data_start + entry.start : data_start + entry.end],
                dtype=_TORCH_DTYPES[entry.dtype_name],
            ).reshape(entry.shape)
            result[entry.name] = tensor.to(device=device, copy=True)
        return result


__all__ = [
    "SAFETENSORS_C64_ROPE_COMPAT_VERSION",
    "SafetensorsCompatibilityError",
    "load_bytes_compatible",
    "load_file_compatible",
]
