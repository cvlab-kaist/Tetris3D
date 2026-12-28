"""Resolved authorities for balance eligibility and storage reservation gates.

The gate result is deliberately not allowed to choose either authority.  The
pre-outcome projection definition pins the complete catalog table, and each
subject manifest pins the reservation evidence used for its storage result.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import hashlib
import struct
from typing import Any, Final

from comob_v2.contracts.errors import ContractError, IntegrityError


SOURCE_ORDER: Final[tuple[str, ...]] = (
    "3D_FRONT", "HSSD", "OBJAVERSE_GITHUB", "OBJAVERSE_SKETCHFAB"
)
POPULATION_SCOPES: Final[tuple[str, ...]] = (
    "global",
    "leaning:reference",
    "leaning:subject",
    "stacking:base",
    "stacking:upper",
    "containing:container",
    "containing:payload",
    "touching:member",
    "piled:member",
)

ELIGIBILITY_MAGIC: Final[bytes] = b"COMOBV2ELIGV1".ljust(16, b"\0")
ELIGIBILITY_VERSION: Final[int] = 1
_ELIGIBILITY_HEADER = struct.Struct(">II32s32s")
_ELIGIBILITY_ROW = struct.Struct(">B4HB")
_ALL_SCOPE_BITS = (1 << len(POPULATION_SCOPES)) - 1
_U32_MAX = (1 << 32) - 1
EVALUATION_ORDER: Final[tuple[tuple[str, int], ...]] = (
    ("measured", 1_000),
    ("measured", 5_000),
    ("projected", 100_000),
    ("projected", 1_000_000),
)


@dataclass(frozen=True, slots=True)
class EligibilityAuthority:
    catalog_hash: str
    source_snapshot_hash: str
    catalog_asset_count: int
    entries_by_evaluation: Mapping[
        tuple[str, int], Mapping[str, tuple[tuple[int, int], ...]]
    ]


@dataclass(frozen=True, slots=True)
class StorageMetrics:
    projected_output_bytes: int
    output_cap_bytes: int
    observed_free_bytes: int
    required_free_bytes: int
    status: str


def _hash_bytes(value: str, label: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise ContractError(f"{label} must be a SHA-256 hex digest")
    try:
        parsed = bytes.fromhex(value)
    except ValueError as exc:
        raise ContractError(f"{label} must be a SHA-256 hex digest") from exc
    if len(parsed) != 32:
        raise ContractError(f"{label} must be a SHA-256 hex digest")
    return parsed


def eligibility_authority_sha256(data: bytes) -> str:
    if not isinstance(data, bytes):
        raise ContractError("eligibility authority must be bytes")
    return hashlib.sha256(data).hexdigest()


def encode_eligibility_authority(
    *,
    catalog_hash: str,
    source_snapshot_hash: str,
    catalog_asset_count: int,
    source_for_asset: Callable[[int], str],
    eligible_scopes_for_asset: Callable[[int, str, int], Iterable[str]],
) -> bytes:
    """Encode every catalog ordinal's source and complete nine-scope mask.

    Ordinals are implicit and exhaustive from zero through ``count - 1``;
    consequently there is no byte representation that can silently omit a
    zero-use eligible asset.
    """

    if not 1 <= catalog_asset_count <= _U32_MAX - 1:
        raise ContractError("eligibility catalog count is outside uint32 authority")
    output = bytearray(ELIGIBILITY_MAGIC)
    output.extend(
        _ELIGIBILITY_HEADER.pack(
            ELIGIBILITY_VERSION,
            catalog_asset_count,
            _hash_bytes(catalog_hash, "catalog hash"),
            _hash_bytes(source_snapshot_hash, "source snapshot hash"),
        )
    )
    for ordinal in range(catalog_asset_count):
        try:
            source_code = SOURCE_ORDER.index(source_for_asset(ordinal))
        except ValueError as exc:
            raise ContractError("eligibility authority uses an unknown source") from exc
        masks: list[int] = []
        for phase, target in EVALUATION_ORDER:
            scopes = tuple(eligible_scopes_for_asset(ordinal, phase, target))
            if len(scopes) != len(set(scopes)):
                raise ContractError("eligibility authority repeats a population scope")
            try:
                mask = sum(1 << POPULATION_SCOPES.index(scope) for scope in scopes)
            except ValueError as exc:
                raise ContractError("eligibility authority uses an unknown population scope") from exc
            role_eligible = bool(mask & ~1)
            global_eligible = bool(mask & 1)
            if role_eligible != global_eligible:
                raise ContractError("global eligibility must equal the union of role eligibility")
            masks.append(mask)
        output.extend(_ELIGIBILITY_ROW.pack(source_code, *masks, 0))
    return bytes(output)


def validate_eligibility_authority(
    data: bytes,
    *,
    expected_sha256: str,
    expected_catalog_hash: str,
    expected_source_snapshot_hash: str,
    expected_catalog_asset_count: int,
) -> EligibilityAuthority:
    actual = eligibility_authority_sha256(data)
    if actual != expected_sha256:
        raise IntegrityError("resolved eligibility authority bytes do not match their SHA-256")
    header_size = len(ELIGIBILITY_MAGIC) + _ELIGIBILITY_HEADER.size
    expected_size = header_size + expected_catalog_asset_count * _ELIGIBILITY_ROW.size
    if len(data) != expected_size:
        raise IntegrityError("eligibility authority does not exhaust the catalog ordinals")
    if data[: len(ELIGIBILITY_MAGIC)] != ELIGIBILITY_MAGIC:
        raise IntegrityError("eligibility authority magic mismatch")
    version, count, catalog, source_snapshot = _ELIGIBILITY_HEADER.unpack_from(
        data, len(ELIGIBILITY_MAGIC)
    )
    if version != ELIGIBILITY_VERSION:
        raise IntegrityError("eligibility authority version mismatch")
    if (
        count,
        catalog.hex(),
        source_snapshot.hex(),
    ) != (
        expected_catalog_asset_count,
        expected_catalog_hash,
        expected_source_snapshot_hash,
    ):
        raise IntegrityError("eligibility authority prerequisite binding mismatch")

    entries: dict[tuple[str, int], dict[str, list[tuple[int, int]]]] = {
        evaluation: {scope: [] for scope in POPULATION_SCOPES}
        for evaluation in EVALUATION_ORDER
    }
    offset = header_size
    for ordinal in range(count):
        source_code, *mask_values, reserved = _ELIGIBILITY_ROW.unpack_from(data, offset)
        offset += _ELIGIBILITY_ROW.size
        if (
            reserved != 0
            or source_code >= len(SOURCE_ORDER)
            or any(mask & ~_ALL_SCOPE_BITS for mask in mask_values)
        ):
            raise IntegrityError("eligibility authority row is noncanonical")
        for evaluation, mask in zip(EVALUATION_ORDER, mask_values, strict=True):
            if bool(mask & ~1) != bool(mask & 1):
                raise IntegrityError("global eligibility differs from the role-union authority")
            for scope_index, scope in enumerate(POPULATION_SCOPES):
                if mask & (1 << scope_index):
                    entries[evaluation][scope].append((ordinal, source_code))
    return EligibilityAuthority(
        catalog_hash=catalog.hex(),
        source_snapshot_hash=source_snapshot.hex(),
        catalog_asset_count=count,
        entries_by_evaluation={
            evaluation: {scope: tuple(rows) for scope, rows in scoped.items()}
            for evaluation, scoped in entries.items()
        },
    )


def derive_storage_metrics(
    evidence: Mapping[str, Any],
    *,
    required_free_floor_bytes: int,
    cache_output_cap_bytes: int,
) -> StorageMetrics:
    """Derive the report's four capacity operands from reservation evidence."""

    for field in ("reservation_allocation_sha256", "filesystem_observation_sha256"):
        value = evidence[field]
        if value == "0" * 64:
            raise IntegrityError(f"storage evidence has unresolved {field}")
    if evidence["minimum_free_floor_bytes"] != required_free_floor_bytes:
        raise IntegrityError("storage evidence changes the frozen free-space floor")
    if evidence["cache_output_cap_bytes"] != cache_output_cap_bytes:
        raise IntegrityError("storage evidence changes the frozen cache cap")
    if evidence["cache_projected_bytes"] > cache_output_cap_bytes:
        storage_pass = False
    else:
        storage_pass = True
    projected = (
        evidence["retained_canonical_bytes"]
        + evidence["projected_remaining_retained_bytes"]
    )
    output_cap = (
        evidence["retained_canonical_bytes"]
        + evidence["allocated_reserve_remaining_bytes"]
    )
    required_free = evidence["epoch_peak_bytes"] + required_free_floor_bytes
    storage_pass = storage_pass and projected <= output_cap
    storage_pass = storage_pass and evidence["observed_free_bytes"] >= required_free
    return StorageMetrics(
        projected_output_bytes=projected,
        output_cap_bytes=output_cap,
        observed_free_bytes=evidence["observed_free_bytes"],
        required_free_bytes=required_free,
        status="PASS" if storage_pass else "FAIL",
    )
