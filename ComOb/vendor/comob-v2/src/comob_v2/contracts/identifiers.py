"""Content-addressed descriptor identifiers frozen by the approved contracts."""

from __future__ import annotations

import hashlib
import struct
from typing import Iterable

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


def _digest32(value: bytes, label: str) -> bytes:
    if not isinstance(value, bytes) or len(value) != 32:
        raise ContractError(f"{label} must contain exactly 32 bytes")
    return value


def patch_digest(asset_id: str, asset_contract_digest: bytes, face_ids: Iterable[int]) -> bytes:
    faces = tuple(face_ids)
    if not faces or tuple(sorted(faces)) != faces or len(set(faces)) != len(faces):
        raise ContractError("patch face IDs must be nonempty, unique, and ascending")
    if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2**64 - 1 for value in faces):
        raise ContractError("patch face ID is outside uint64")
    packed = b"".join(struct.pack(">Q", value) for value in faces)
    return H(
        "patch-id-v1",
        Text(asset_id),
        Bytes(_digest32(asset_contract_digest, "asset contract digest")),
        U64(len(faces)),
        Bytes(packed),
    )


def stable_pose_digest(asset_id: str, patch: bytes) -> bytes:
    return H("stable-pose-id-v1", Text(asset_id), Bytes(_digest32(patch, "patch digest")))


def cavity_digest(
    asset_id: str,
    stable_pose: bytes,
    coarse_component_rank: int,
    coarse_bitmap_digest: bytes,
    fine_bitmap_digest: bytes,
) -> bytes:
    return H(
        "cavity-id-v1",
        Text(asset_id),
        Bytes(_digest32(stable_pose, "stable-pose digest")),
        U64(coarse_component_rank),
        Bytes(_digest32(coarse_bitmap_digest, "coarse bitmap digest")),
        Bytes(_digest32(fine_bitmap_digest, "fine bitmap digest")),
    )


def descriptor_ids(
    asset_id: str,
    asset_contract_digest: bytes,
    face_ids: Iterable[int],
    coarse_component_rank: int,
    coarse_bitmap_bytes: bytes,
    fine_bitmap_bytes: bytes,
) -> tuple[str, str, str]:
    patch = patch_digest(asset_id, asset_contract_digest, face_ids)
    stable = stable_pose_digest(asset_id, patch)
    cavity = cavity_digest(
        asset_id,
        stable,
        coarse_component_rank,
        hashlib.sha256(coarse_bitmap_bytes).digest(),
        hashlib.sha256(fine_bitmap_bytes).digest(),
    )
    return "p_" + patch.hex(), "sp_" + stable.hex(), "c_" + cavity.hex()


def assignment_tie_digest(
    active_run_seed: int,
    category: str,
    balance_role: str,
    slot_index: int,
    proposal_ordinal: int,
    asset_id: str,
) -> bytes:
    return H(
        "assignment-tie-v1",
        U64(active_run_seed),
        Text(category),
        Text(balance_role),
        U64(slot_index),
        U64(proposal_ordinal),
        Text(asset_id),
    )
