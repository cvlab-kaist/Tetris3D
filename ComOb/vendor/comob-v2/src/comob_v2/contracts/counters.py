"""Frozen counter layouts and target-scale size arithmetic."""

from __future__ import annotations

from math import comb
import struct

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.hashing import H, U64, digest_seed

EMPTY_U32 = 0xFFFFFFFF
CHECKPOINT_MAGIC = b"COMOBV2COUNTv1\x00\x00"


def next_power_of_two(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContractError("next_power_of_two input must be positive")
    return 1 << (value - 1).bit_length()


def pair_capacity(asset_count: int, state_scenes: int) -> int:
    _validate_bounds(asset_count, state_scenes)
    pairs = min(10 * state_scenes, asset_count * (asset_count - 1) // 2)
    return next_power_of_two(max(1, 2 * pairs))


def set_capacity(asset_count: int, state_scenes: int) -> int:
    _validate_bounds(asset_count, state_scenes)
    possible = sum(comb(asset_count, arity) for arity in range(2, 6) if asset_count >= arity)
    sets = min(state_scenes, possible)
    return next_power_of_two(max(1, 2 * sets))


def _validate_bounds(asset_count: int, state_scenes: int) -> None:
    if isinstance(asset_count, bool) or not isinstance(asset_count, int) or not 0 <= asset_count <= 2**32 - 2:
        raise ContractError("asset count outside approved uint32 range")
    if isinstance(state_scenes, bool) or not isinstance(state_scenes, int) or state_scenes < 0:
        raise ContractError("state scene count must be nonnegative")


def state_bytes(asset_count: int, state_scenes: int) -> int:
    return 16 * 9 * asset_count + 16 * pair_capacity(asset_count, state_scenes) + 32 * set_capacity(asset_count, state_scenes)


def pair_slot(a: int, b: int, capacity: int) -> int:
    if not 0 <= a < b <= 2**32 - 2 or capacity < 1 or capacity & (capacity - 1):
        raise ContractError("invalid pair key or capacity")
    return digest_seed(H("pair-counter-slot-v1", U64(a), U64(b))) & (capacity - 1)


def set_slot(ordinals: tuple[int, ...], capacity: int) -> int:
    if not 2 <= len(ordinals) <= 5 or tuple(sorted(ordinals)) != ordinals or len(set(ordinals)) != len(ordinals):
        raise ContractError("set key must contain 2--5 strictly increasing ordinals")
    if any(not 0 <= value <= 2**32 - 2 for value in ordinals) or capacity < 1 or capacity & (capacity - 1):
        raise ContractError("invalid set key or capacity")
    padded = (*ordinals, *(EMPTY_U32 for _ in range(5 - len(ordinals))))
    return digest_seed(
        H("set-counter-slot-v1", U64(len(ordinals)), *(U64(value) for value in padded))
    ) & (capacity - 1)


def encode_pair_record(a: int | None, b: int | None, count: int = 0) -> bytes:
    if a is None or b is None:
        if a is not None or b is not None or count != 0:
            raise ContractError("invalid empty pair record")
        return struct.pack("<IIQ", EMPTY_U32, EMPTY_U32, 0)
    if not 0 <= a < b <= 2**32 - 2 or not 0 <= count <= 2**64 - 1:
        raise ContractError("invalid pair record")
    return struct.pack("<IIQ", a, b, count)


def encode_set_record(ordinals: tuple[int, ...] | None, count: int = 0) -> bytes:
    if ordinals is None:
        if count != 0:
            raise ContractError("empty set record must have zero count")
        return struct.pack("<IIIIIIQ", 0, *(EMPTY_U32 for _ in range(5)), 0)
    if not 2 <= len(ordinals) <= 5 or tuple(sorted(ordinals)) != ordinals or len(set(ordinals)) != len(ordinals):
        raise ContractError("invalid set record key")
    if any(not 0 <= value <= 2**32 - 2 for value in ordinals) or not 0 <= count <= 2**64 - 1:
        raise ContractError("invalid set record")
    padded = (*ordinals, *(EMPTY_U32 for _ in range(5 - len(ordinals))))
    return struct.pack("<IIIIIIQ", len(ordinals), *padded, count)


def checkpoint_header(
    *,
    asset_count: int,
    state_scenes: int,
    pair_slots: int,
    set_slots: int,
    semantic_config_digest: bytes,
    catalog_digest: bytes,
    run_contract_digest: bytes,
) -> bytes:
    _validate_bounds(asset_count, state_scenes)
    if pair_slots != pair_capacity(asset_count, state_scenes) or set_slots != set_capacity(asset_count, state_scenes):
        raise ContractError("checkpoint capacities do not match frozen formulas")
    for digest in (semantic_config_digest, catalog_digest, run_contract_digest):
        if not isinstance(digest, bytes) or len(digest) != 32:
            raise ContractError("checkpoint digests must contain 32 bytes")
    header = bytearray(4096)
    header[0:16] = CHECKPOINT_MAGIC
    struct.pack_into("<IIQIIQQ", header, 16, 1, asset_count, state_scenes, 8, 0, pair_slots, set_slots)
    header[56:88] = semantic_config_digest
    header[88:120] = catalog_digest
    header[120:152] = run_contract_digest
    return bytes(header)

