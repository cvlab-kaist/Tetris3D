"""Order-, worker-, and rank-independent random primitives."""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Iterable


RNG_DOMAIN = b"PIXAL3D-AMODAL-ROBUSTNESS-V1\0"


def _part_bytes(value: object) -> bytes:
    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, str):
        payload = value.encode("utf-8")
    elif isinstance(value, int) and not isinstance(value, bool):
        payload = str(value).encode("ascii")
    else:
        raise TypeError(f"unsupported stateless RNG component: {type(value)!r}")
    return struct.pack(">Q", len(payload)) + payload


def digest(seed: int, purpose: str, *parts: object) -> bytes:
    """Hash one canonical RNG address without touching process-global state."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("seed must be uint64")
    if not isinstance(purpose, str) or not purpose:
        raise ValueError("purpose must be non-empty text")
    h = hashlib.sha256(RNG_DOMAIN)
    h.update(struct.pack(">Q", seed))
    h.update(_part_bytes(purpose))
    for part in parts:
        h.update(_part_bytes(part))
    return h.digest()


def uniform01(seed: int, purpose: str, *parts: object) -> float:
    """Return a deterministic float in the open interval (0,1)."""
    value = int.from_bytes(digest(seed, purpose, *parts)[:8], "big")
    return (value + 0.5) / float(2**64)


def normal01(seed: int, purpose: str, *parts: object) -> float:
    """Deterministic standard normal using a stable Box-Muller address pair."""
    u1 = uniform01(seed, purpose + "/u1", *parts)
    u2 = uniform01(seed, purpose + "/u2", *parts)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def categorical(seed: int, purpose: str, size: int, *parts: object) -> int:
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("categorical size must be positive")
    return int.from_bytes(digest(seed, purpose, *parts)[:8], "big") % size


def permutation(seed: int, purpose: str, values: Iterable[int], *parts: object) -> list[int]:
    """Stable hash-sort permutation for small candidate sets."""
    return sorted(
        (int(value) for value in values),
        key=lambda value: digest(seed, purpose, *parts, value),
    )


__all__ = ["categorical", "digest", "normal01", "permutation", "uniform01"]
