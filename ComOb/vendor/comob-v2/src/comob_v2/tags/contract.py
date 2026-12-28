"""Frozen tag-contract loader and witness framing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Iterable

from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


TAG_CONTRACT_SHA256 = "08f48117d566fff39c5cb13974a15584bfb7a85a58ecbe669490fbf8bb28de3e"
TAG_CONTRACT_BYTES = 21_636
TAG_ORDER = (
    "ground_candidate",
    "support_provider",
    "support_receiver",
    "lateral_contact",
    "lean_subject",
    "cavity_container",
    "bounded_payload",
    "pile_member",
)
FALSE_REASONS = (
    "descriptor_unresolved",
    "no_stable_pose",
    "no_upward_patch",
    "no_bottom_support_witness",
    "no_horizontal_patch",
    "pca_not_elongated",
    "no_cavity",
    "invalid_bounds",
    "nonpositive_material_volume",
    "physical_area_too_small",
    "mass_inertia_invalid",
    "global_proxy_invalid",
    "cavity_proxy_invalid",
)


@dataclass(frozen=True, slots=True)
class TagContract:
    record: dict[str, Any]
    sha256: str

    @property
    def scale_bins(self) -> tuple[tuple[int, int], ...]:
        return tuple((item["num"], item["den"]) for item in self.record["constants"]["scale_bins_m"])


def load_tag_contract(path: str | Path) -> TagContract:
    data = read_regular_nofollow(path, max_bytes=1 << 20)
    if len(data) != TAG_CONTRACT_BYTES or not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise IntegrityError("tag contract byte framing differs from approval")
    if hashlib.sha256(data).hexdigest() != TAG_CONTRACT_SHA256:
        raise IntegrityError("tag contract SHA-256 differs from approval")
    value = strict_loads(data[:-1], require_canonical=True)
    if not isinstance(value, dict):
        raise ContractError("tag contract must be a JSON object")
    if value.get("schema") != "tag-contract-v1" or value.get("contract_id") != "tag-contract-v1":
        raise IntegrityError("tag contract identity differs from approval")
    if tuple(value.get("tag_order", ())) != TAG_ORDER:
        raise IntegrityError("tag order differs from approval")
    if tuple(value.get("false_reason_precedence", ())) != FALSE_REASONS:
        raise IntegrityError("tag false-reason order differs from approval")
    if set(value.get("tags", {})) != set(TAG_ORDER):
        raise IntegrityError("tag definition set differs from approval")
    return TagContract(value, TAG_CONTRACT_SHA256)


def _ordered_witnesses(witnesses: Iterable[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    rows = tuple(witnesses)
    for row in rows:
        if not row or any(not isinstance(value, str) or not value for value in row):
            raise ContractError("tag witness values must be nonempty typed IDs")
        for value in row:
            value.encode("utf-8", "strict")
    ordered = tuple(sorted(set(rows), key=lambda row: tuple(value.encode("utf-8") for value in row)))
    if len(ordered) != len(rows):
        raise ContractError("tag witness set contains a duplicate")
    return ordered


def witness_tuple_digest(tag: str, fields: tuple[str, ...], witness: tuple[str, ...]) -> bytes:
    if tag not in TAG_ORDER or len(fields) != len(witness) or not fields:
        raise ContractError("tag witness tuple does not match its declaration")
    framed = []
    for field, value in zip(fields, witness, strict=True):
        framed.extend((Text(field), Text(value)))
    return H("tag-witness-tuple-v1", Text(tag), U64(len(fields)), *framed)


def witness_set_digest(
    asset_id: str,
    tag: str,
    fields: tuple[str, ...],
    witnesses: Iterable[tuple[str, ...]],
    *,
    layer: str,
    purpose: str,
    scale_bin_index: int | None = None,
) -> str:
    ordered = _ordered_witnesses(witnesses)
    tuple_bytes = b"".join(witness_tuple_digest(tag, fields, row) for row in ordered)
    if purpose not in {"passing", "comparison"}:
        raise ContractError("unknown tag witness-set purpose")
    if layer == "asset" and scale_bin_index is None:
        digest = H(
            "tag-passing-witness-set-v1",
            Text("tag-contract-v1"),
            Text(asset_id),
            Text("asset"),
            Text(tag),
            Text(purpose),
            U64(len(ordered)),
            Bytes(tuple_bytes),
        )
    elif layer == "asset_scale" and isinstance(scale_bin_index, int) and not isinstance(scale_bin_index, bool):
        digest = H(
            "tag-passing-witness-set-v1",
            Text("tag-contract-v1"),
            Text(asset_id),
            Text("asset_scale"),
            Text(tag),
            U64(scale_bin_index),
            Text(purpose),
            U64(len(ordered)),
            Bytes(tuple_bytes),
        )
    else:
        raise ContractError("tag witness-set layer/index mismatch")
    return digest.hex()


def decision_bytes(record: dict[str, Any]) -> bytes:
    return canonical_dumps(record)
