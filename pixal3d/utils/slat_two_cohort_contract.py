"""Contracts for the Shape-SLat complete/partial two-cohort stream."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from .slat_occluded_amodal_contract import (
    ControlledImagePair,
    SLatOccludedAmodalContractError,
    VariantRoles,
    canonical_json_bytes,
    canonical_sha256,
    make_pair_key,
    split_pair_key,
    validate_join_row_record as validate_v1_join_row_record,
)


AUDIT_ROOT_SCHEMA = "pixal3d_slat_two_cohort_complete_audit_v1"
AUDIT_ACCEPTED_SCHEMA = "pixal3d_slat_two_cohort_complete_evidence_row_v1"
AUDIT_REJECTED_SCHEMA = "pixal3d_slat_two_cohort_rejection_row_v1"
AUDIT_REJECTION_EVIDENCE_SCHEMA = (
    "pixal3d_slat_two_cohort_rejection_evidence_v1"
)
AUDIT_REJECTION_OBSERVED_SCHEMA = (
    "pixal3d_slat_two_cohort_rejection_observed_v1"
)
JOIN_ROW_SCHEMA = "pixal3d_slat_occluded_amodal_join_row_v2"
JOIN_ROOT_SCHEMA = "pixal3d_slat_occluded_amodal_join_receipt_v2"
SCHEDULE_SCHEMA = "pixal3d_slat_two_cohort_schedule_v1"
DATASET_IDENTITY_SCHEMA = "pixal3d_slat_two_cohort_dataset_identity_v1"
SAMPLER_IDENTITY_SCHEMA = "pixal3d_slat_two_cohort_sampler_identity_v1"
EPOCH_RECEIPT_SCHEMA = "pixal3d_slat_two_cohort_sampler_epoch_receipt_v1"
CURSOR_RECEIPT_SCHEMA = "pixal3d_slat_two_cohort_sampler_cursor_receipt_v1"
CANONICAL_ENCODING = "utf8-sort-keys-compact-one-terminal-lf-v1"

VARIANT_BLOCK = (
    "complete",
    "complete",
    "complete",
    "partial",
    "partial",
    "partial",
    "partial",
    "partial",
    "partial",
    "partial",
)
SAMPLE_SEPARATOR = "\x1e"
OCCURRENCE_SEPARATOR = "\x1d"
OCCURRENCE_WIDTH = 4
SAMPLER_SEED = 20260815

COMPLETE_ORDER_DOMAIN = bytes.fromhex(
    "504958414c33442d534c41542d54574f2d434f484f52542d504f4f4c2d4f52444552007631004300"
)
PARTIAL_ORDER_DOMAIN = bytes.fromhex(
    "504958414c33442d534c41542d54574f2d434f484f52542d504f4f4c2d4f52444552007631005000"
)
COMPLETE_OFFSET_DOMAIN = bytes.fromhex(
    "504958414c33442d534c41542d54574f2d434f484f52542d45504f43482d4f4646534554007631004300"
)
PARTIAL_OFFSET_DOMAIN = bytes.fromhex(
    "504958414c33442d534c41542d54574f2d434f484f52542d45504f43482d4f4646534554007631005000"
)

_V1_FROZEN_SOURCE_DIGESTS = {
    "eligibility_receipt": (
        "88f0e3758e3f8c8044d1e62d72f5efbb7eee9a1840ad1e4e0f367a8fc6447471"
    ),
    "latent_snapshot": (
        "b3c04420d3b533ad5b637a068af19db874d1be9ced96ec3978e5483ce76c2a05"
    ),
    "surface_index": (
        "3bf5023c190f62d4d32e4a4d24e695bc551525eec7d0abc48e02a276fa44a7b0"
    ),
    "geometry_manifest": (
        "3539162a5f868cdb6a0c50448f004d73c2b5be756431669905047dbde8715c1e"
    ),
}


class SLatTwoCohortContractError(SLatOccludedAmodalContractError):
    pass


def _require_int(value: Any, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SLatTwoCohortContractError(f"{label} must be an integer >= {minimum}")
    return value


def _require_digest(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise SLatTwoCohortContractError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise SLatTwoCohortContractError(f"{label} is not SHA-256") from exc
    if value != value.lower():
        raise SLatTwoCohortContractError(f"{label} is not lowercase SHA-256")
    return value


def _key_bytes(pair_key: str) -> bytes:
    scene_id, target_id, view_index = split_pair_key(pair_key)
    if make_pair_key(scene_id, target_id, view_index) != pair_key:
        raise SLatTwoCohortContractError("pair key is not canonical")
    return pair_key.encode("utf-8")


def pool_order_score(pair_key: str, *, variant: str) -> bytes:
    key = _key_bytes(pair_key)
    domain = {
        "complete": COMPLETE_ORDER_DOMAIN,
        "partial": PARTIAL_ORDER_DOMAIN,
    }.get(variant)
    if domain is None:
        raise SLatTwoCohortContractError("unknown pool variant")
    return hashlib.sha256(domain + struct.pack(">I", len(key)) + key).digest()


def ordered_pool_indices(
    pair_keys: Sequence[str], *, variant: str, members: Sequence[bool] | None = None
) -> tuple[int, ...]:
    if members is not None and len(members) != len(pair_keys):
        raise SLatTwoCohortContractError("partial membership length differs")
    selected = (
        range(len(pair_keys))
        if members is None
        else (index for index, keep in enumerate(members) if bool(keep))
    )
    return tuple(
        sorted(
            selected,
            key=lambda index: (
                pool_order_score(pair_keys[index], variant=variant),
                _key_bytes(pair_keys[index]),
            ),
        )
    )


def ordered_key_lf_sha256(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(_key_bytes(value))
        digest.update(b"\n")
    return digest.hexdigest()


def pool_order_sha256(
    pair_keys: Sequence[str], indices: Sequence[int], *, variant: str
) -> str:
    digest = hashlib.sha256()
    for index in indices:
        key = _key_bytes(pair_keys[index])
        digest.update(pool_order_score(pair_keys[index], variant=variant))
        digest.update(struct.pack(">I", len(key)))
        digest.update(key)
    return digest.hexdigest()


def physical_load_sha256(loads: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for load in loads:
        digest.update(struct.pack(">Q", _require_int(load, label="token load", minimum=1)))
    return digest.hexdigest()


def _epoch_offset(epoch: int, *, variant: str, pool_size: int) -> int:
    _require_int(epoch, label="epoch")
    _require_int(pool_size, label="pool size", minimum=1)
    domain = {
        "complete": COMPLETE_OFFSET_DOMAIN,
        "partial": PARTIAL_OFFSET_DOMAIN,
    }.get(variant)
    if domain is None:
        raise SLatTwoCohortContractError("unknown offset variant")
    prefix = hashlib.sha256(domain + struct.pack(">Q", epoch)).digest()[:8]
    return int.from_bytes(prefix, byteorder="big", signed=False) % pool_size


@dataclass(frozen=True)
class LogicalAddress:
    """One deterministic logical slot resolved into a physical join row."""

    epoch: int
    logical_index: int
    variant: str
    ordinal: int
    pool_position: int
    physical_index: int
    occurrence: int


class TwoCohortSchedule:

    def __init__(
        self,
        pair_keys: Sequence[str],
        partial_membership: Sequence[bool],
        physical_loads: Sequence[int],
        *,
        seed: int = SAMPLER_SEED,
    ) -> None:
        self.pair_keys = tuple(str(value) for value in pair_keys)
        self.partial_membership = tuple(bool(value) for value in partial_membership)
        self.physical_loads = tuple(int(value) for value in physical_loads)
        if not self.pair_keys or len(self.partial_membership) != len(self.pair_keys):
            raise SLatTwoCohortContractError("complete/partial pool shape differs")
        if len(self.physical_loads) != len(self.pair_keys):
            raise SLatTwoCohortContractError("physical load inventory differs")
        if tuple(sorted(self.pair_keys, key=lambda value: value.encode("utf-8"))) != (
            self.pair_keys
        ) or len(set(self.pair_keys)) != len(self.pair_keys):
            raise SLatTwoCohortContractError(
                "complete rows must be unique UTF-8 ascending"
            )
        for key in self.pair_keys:
            _key_bytes(key)
        if any(value <= 0 for value in self.physical_loads):
            raise SLatTwoCohortContractError("token loads must be positive")
        self.complete_order = ordered_pool_indices(
            self.pair_keys, variant="complete"
        )
        self.partial_order = ordered_pool_indices(
            self.pair_keys,
            variant="partial",
            members=self.partial_membership,
        )
        self.Nc = len(self.complete_order)
        self.Np = len(self.partial_order)
        if not 0 < self.Np <= self.Nc:
            raise SLatTwoCohortContractError("pool cardinalities differ")
        minimum_b = (self.Nc + 2) // 3
        self.B = ((minimum_b + 7) // 8) * 8
        self.L = 10 * self.B
        self.Sc = 3 * self.B
        self.Sp = 7 * self.B
        self.seed = _require_int(seed, label="sampler seed")
        if self.L % 16 or 7 * self.Sc != 3 * self.Sp:
            raise AssertionError("3:7 schedule arithmetic drifted")
        max_occurrence = max(
            (self.Sc - 1 + self.Nc - 1) // self.Nc,
            (self.Sp - 1 + self.Np - 1) // self.Np,
        )
        if max_occurrence >= 10 ** OCCURRENCE_WIDTH:
            raise SLatTwoCohortContractError("sample occurrence width overflow")
        self.record = self._build_record()

    def _build_record(self) -> dict[str, Any]:
        complete_keys = [self.pair_keys[index] for index in self.complete_order]
        partial_keys = [self.pair_keys[index] for index in self.partial_order]
        body = {
            "schema_version": SCHEDULE_SCHEMA,
            "Nc": self.Nc,
            "Np": self.Np,
            "B": self.B,
            "L": self.L,
            "Sc": self.Sc,
            "Sp": self.Sp,
            "variant_block": list(VARIANT_BLOCK),
            "complete_key_lf_sha256": ordered_key_lf_sha256(complete_keys),
            "partial_key_lf_sha256": ordered_key_lf_sha256(partial_keys),
            "complete_order_sha256": pool_order_sha256(
                self.pair_keys, self.complete_order, variant="complete"
            ),
            "partial_order_sha256": pool_order_sha256(
                self.pair_keys, self.partial_order, variant="partial"
            ),
            "complete_order_domain_hex": COMPLETE_ORDER_DOMAIN.hex(),
            "partial_order_domain_hex": PARTIAL_ORDER_DOMAIN.hex(),
            "complete_offset_domain_hex": COMPLETE_OFFSET_DOMAIN.hex(),
            "partial_offset_domain_hex": PARTIAL_OFFSET_DOMAIN.hex(),
            "pool_score_preimage": (
                "domain_bytes || uint32_be(len(pair_key_utf8)) || pair_key_utf8"
            ),
            "pool_order_tiebreak": "(score_raw32,pair_key_utf8) ascending",
            "logical_index_formula": (
                "block,intra=divmod(i,10); complete iff intra<3; "
                "ordinal=3*block+intra else 7*block+intra-3"
            ),
            "pair_lookup_formula": (
                "pool_position=(ordinal+offset)%N; "
                "physical_row_index=pool_order[pool_position]"
            ),
            "offset_formula": (
                "uint64_be_prefix(SHA256(offset_domain_bytes || "
                "uint64_be(epoch)),8) % N"
            ),
            "token_load_formula": (
                "int(join_rows[physical_row_index].latent.coords_shape[0])"
            ),
            "ordered_physical_token_load_u64be_sha256": physical_load_sha256(
                self.physical_loads
            ),
            "sample_key_separator_hex": "1e",
            "occurrence_separator_hex": "1d",
            "occurrence_width": OCCURRENCE_WIDTH,
            "permutation_algorithm": (
                "torch-cpu-generator-randperm-seed-plus-epoch-v1"
            ),
            "sampler_seed": self.seed,
            "quota_item_order": "(-token_load,global_chunk_position) ascending",
            "quota_destination_order": (
                "(current_assigned_load,rank_index) ascending"
            ),
            "quota_capacity_rule": "assigned_count[rank] < local_batch_size",
            "quota_emission_order": "per-rank assignment iteration order",
        }
        return {**body, "identity_sha256": canonical_sha256(body)}

    @property
    def identity_sha256(self) -> str:
        return str(self.record["identity_sha256"])

    def __len__(self) -> int:
        return self.L

    def variant_at(self, logical_index: int) -> str:
        index = _require_int(logical_index, label="logical index")
        if index >= self.L:
            raise IndexError(index)
        return VARIANT_BLOCK[index % 10]

    def address_at(self, logical_index: int, epoch: int) -> LogicalAddress:
        index = _require_int(logical_index, label="logical index")
        selected_epoch = _require_int(epoch, label="epoch")
        if index >= self.L:
            raise IndexError(index)
        block, intra = divmod(index, 10)
        if intra < 3:
            variant = "complete"
            ordinal = 3 * block + intra
            order = self.complete_order
        else:
            variant = "partial"
            ordinal = 7 * block + intra - 3
            order = self.partial_order
        offset = _epoch_offset(selected_epoch, variant=variant, pool_size=len(order))
        unwrapped = ordinal + offset
        position = unwrapped % len(order)
        return LogicalAddress(
            epoch=selected_epoch,
            logical_index=index,
            variant=variant,
            ordinal=ordinal,
            pool_position=position,
            physical_index=order[position],
            occurrence=unwrapped // len(order),
        )

    def make_sample_key(self, logical_index: int, epoch: int) -> str:
        address = self.address_at(logical_index, epoch)
        return (
            self.pair_keys[address.physical_index]
            + SAMPLE_SEPARATOR
            + address.variant
            + OCCURRENCE_SEPARATOR
            + f"{address.occurrence:0{OCCURRENCE_WIDTH}d}"
        )

    def token_load_at(self, logical_index: int, epoch: int) -> int:
        return self.physical_loads[self.address_at(logical_index, epoch).physical_index]

    def offset_at(self, epoch: int, *, variant: str) -> int:
        size = self.Nc if variant == "complete" else self.Np
        return _epoch_offset(epoch, variant=variant, pool_size=size)


def validate_schedule_record(
    value: Mapping[str, Any],
    *,
    pair_keys: Sequence[str],
    partial_membership: Sequence[bool],
    physical_loads: Sequence[int],
) -> TwoCohortSchedule:
    schedule = TwoCohortSchedule(
        pair_keys,
        partial_membership,
        physical_loads,
        seed=int(value.get("sampler_seed", -1)),
    )
    if dict(value) != schedule.record:
        raise SLatTwoCohortContractError("schedule record differs")
    return schedule


def derive_common_variant_roles(
    owner: np.ndarray,
    target_alpha8: np.ndarray,
    *,
    target_instance_id: int,
    declared_instance_ids: Sequence[int],
) -> VariantRoles:
    """Build roles for common-valid rows without applying the partial gate."""
    owner_value = np.asarray(owner)
    alpha = np.asarray(target_alpha8)
    if owner_value.ndim != 2 or not np.issubdtype(owner_value.dtype, np.integer):
        raise SLatTwoCohortContractError("owner must be integer [H,W]")
    if alpha.dtype != np.uint8 or alpha.shape != owner_value.shape:
        raise SLatTwoCohortContractError("target alpha must be uint8 owner-sized")
    if isinstance(target_instance_id, bool) or int(target_instance_id) <= 0:
        raise SLatTwoCohortContractError("target instance ID must be positive")
    declared = {int(value) for value in declared_instance_ids}
    if 0 in declared or int(target_instance_id) not in declared:
        raise SLatTwoCohortContractError("declared instance inventory differs")
    observed = {int(value) for value in np.unique(owner_value)}
    if not observed.issubset({0, *declared}):
        raise SLatTwoCohortContractError("owner contains undeclared labels")
    visible = np.ascontiguousarray(owner_value == int(target_instance_id))
    amodal = np.ascontiguousarray(alpha > np.uint8(127))
    if not bool(amodal.any()):
        raise SLatTwoCohortContractError("amodal support must be non-empty")
    if bool((visible & ~amodal).any()):
        raise SLatTwoCohortContractError("visible support is outside amodal")
    revealed = np.ascontiguousarray(amodal & ~visible)
    background = np.ascontiguousarray(owner_value == 0)
    partial_ignore = np.ascontiguousarray(~(visible | background))
    complete_background = background & ~amodal
    complete_ignore = np.ascontiguousarray(~(amodal | complete_background))
    return VariantRoles(
        visible=visible,
        amodal=amodal,
        revealed=revealed,
        partial_ignore=partial_ignore,
        complete_ignore=complete_ignore,
        background=background,
    )


def build_common_controlled_image_pair(
    scene_rgb8: np.ndarray,
    target_rgb8: np.ndarray,
    target_alpha8: np.ndarray,
    owner: np.ndarray,
    *,
    target_instance_id: int,
    declared_instance_ids: Sequence[int],
) -> ControlledImagePair:
    """Create black-background complete/partial RGB for every common-valid row."""
    scene = np.asarray(scene_rgb8)
    target = np.asarray(target_rgb8)
    alpha = np.asarray(target_alpha8)
    if (
        scene.dtype != np.uint8
        or target.dtype != np.uint8
        or scene.ndim != 3
        or scene.shape[-1] != 3
        or target.shape != scene.shape
        or alpha.shape != scene.shape[:2]
    ):
        raise SLatTwoCohortContractError(
            "scene/target/alpha must be aligned uint8 RGB/RGBA planes"
        )
    roles = derive_common_variant_roles(
        owner,
        alpha,
        target_instance_id=target_instance_id,
        declared_instance_ids=declared_instance_ids,
    )
    partial = np.zeros_like(scene, dtype=np.uint8)
    partial[roles.visible] = scene[roles.visible]
    aeff = np.where(roles.amodal, alpha, np.uint8(0)).astype(np.uint32)
    reveal_rgb = (
        (aeff[..., None] * target.astype(np.uint32) + np.uint32(127))
        // np.uint32(255)
    ).astype(np.uint8)
    complete = partial.copy()
    complete[roles.revealed] = reveal_rgb[roles.revealed]
    return ControlledImagePair(
        partial_rgb8=np.ascontiguousarray(partial),
        complete_rgb8=np.ascontiguousarray(complete),
        roles=roles,
    )


def partial_status(
    *, visible_pixels: int, amodal_pixels: int, known_occluder_pixels: int
) -> str:
    """Return the frozen first-failure partial status for a common-valid pair."""
    visible = _require_int(visible_pixels, label="visible pixels")
    amodal = _require_int(amodal_pixels, label="amodal pixels", minimum=1)
    known = _require_int(known_occluder_pixels, label="known occluder pixels")
    if visible < 64:
        return "insufficient_visible"
    if 10 * visible < amodal:
        return "below_minimum_visible_fraction"
    if visible >= amodal:
        return "no_strict_occlusion"
    if known < 64:
        return "insufficient_known_occluder_pixels"
    if 100 * known < amodal:
        return "below_known_occluder_fraction"
    return "partial_eligible"


def validate_join_row_record(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate v2 eligibility while reusing the frozen nested v1 ABI checks."""
    expected_top = {
        "schema_version", "pair_key", "scene_id", "room_id", "target_id",
        "view_index", "target_instance_id", "latent", "surface", "geometry",
        "camera", "image_sources", "eligibility", "source_artifact_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected_top:
        raise SLatTwoCohortContractError("v2 join row top-level fields differ")
    if value.get("schema_version") != JOIN_ROW_SCHEMA:
        raise SLatTwoCohortContractError("v2 join row schema differs")
    eligibility = value.get("eligibility")
    expected_eligibility = {
        "base_index", "complete_eligible", "partial_eligible", "common_status",
        "partial_status", "visible_pixels", "amodal_pixels",
        "known_occluder_pixels", "audit_row_sha256", "legacy_science_row_sha256",
    }
    if not isinstance(eligibility, Mapping) or set(eligibility) != expected_eligibility:
        raise SLatTwoCohortContractError("v2 eligibility fields differ")
    base_index = _require_int(eligibility["base_index"], label="base index")
    visible = _require_int(eligibility["visible_pixels"], label="visible pixels")
    amodal = _require_int(
        eligibility["amodal_pixels"], label="amodal pixels", minimum=1
    )
    known = _require_int(
        eligibility["known_occluder_pixels"], label="known occluder pixels"
    )
    if visible > amodal:
        raise SLatTwoCohortContractError("visible count exceeds amodal count")
    expected_status = partial_status(
        visible_pixels=visible,
        amodal_pixels=amodal,
        known_occluder_pixels=known,
    )
    partial_eligible = eligibility["partial_eligible"]
    if (
        eligibility["complete_eligible"] is not True
        or not isinstance(partial_eligible, bool)
        or eligibility["common_status"] != "complete_eligible"
        or partial_eligible != (expected_status == "partial_eligible")
        or eligibility["partial_status"] != expected_status
    ):
        raise SLatTwoCohortContractError("v2 eligibility values differ")
    _require_digest(eligibility["audit_row_sha256"], label="accepted audit row")
    legacy = eligibility["legacy_science_row_sha256"]
    if legacy is not None:
        _require_digest(legacy, label="legacy science row")
    if bool(eligibility["partial_eligible"]) != (legacy is not None):
        raise SLatTwoCohortContractError("partial membership/legacy proof differs")

    artifacts = value.get("source_artifact_sha256")
    artifact_keys = {
        "complete_audit", "legacy_science_receipt", "base_manifest",
        "base_records", "latent_snapshot", "surface_index", "geometry_manifest",
    }
    if not isinstance(artifacts, Mapping) or set(artifacts) != artifact_keys:
        raise SLatTwoCohortContractError("v2 row source artifact fields differ")
    for label, digest in artifacts.items():
        _require_digest(digest, label=f"v2 row source {label}")

    projected = dict(value)
    projected["schema_version"] = "pixal3d_slat_occluded_amodal_join_row_v1"
    projected["eligibility"] = {
        "visible_pixels": 64,
        "amodal_pixels": 640,
        "known_occluder_pixels": known,
        "status": "selected-visible-ge-10pct-v1",
        "base_index": base_index,
        "receipt_row_sha256": eligibility["audit_row_sha256"],
    }
    projected["source_artifact_sha256"] = dict(_V1_FROZEN_SOURCE_DIGESTS)
    try:
        validate_v1_join_row_record(projected)
    except Exception as exc:
        raise SLatTwoCohortContractError("v2 nested row ABI differs") from exc
    return dict(value)


def validate_join_root_record(
    value: Mapping[str, Any],
    *,
    pair_keys: Sequence[str],
    partial_membership: Sequence[bool],
    physical_loads: Sequence[int],
) -> dict[str, Any]:
    expected = {
        "schema_version", "status", "canonical_encoding", "row_schema_version",
        "rows_file", "row_count", "ordered_row_sha256",
        "ordered_pair_key_lf_sha256", "counts", "source_roots",
        "source_artifacts", "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256",
        "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256", "publication_protocol",
        "complete_audit_file", "pool_counts",
        "ordered_complete_key_lf_sha256", "ordered_partial_key_lf_sha256",
        "partial_membership_raw_sha256",
        "ordered_physical_token_load_u64be_sha256", "schedule",
        "identity_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise SLatTwoCohortContractError("v2 join root fields differ")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if (
        value.get("schema_version") != JOIN_ROOT_SCHEMA
        or value.get("status") != "complete"
        or value.get("canonical_encoding") != CANONICAL_ENCODING
        or value.get("row_schema_version") != JOIN_ROW_SCHEMA
        or value.get("publication_protocol")
        != "same-fs-fsync-audit-and-rows-root-last-renameat2-noreplace-parent-fsync-v2"
        or claimed != canonical_sha256(body)
    ):
        raise SLatTwoCohortContractError("v2 join root identity/literals differ")
    if len(pair_keys) != len(partial_membership) or len(pair_keys) != len(physical_loads):
        raise SLatTwoCohortContractError("v2 join root pool arrays differ")
    if int(value["row_count"]) != len(pair_keys):
        raise SLatTwoCohortContractError("v2 join row count differs")
    complete_lf = ordered_key_lf_sha256(pair_keys)
    partial_keys = [
        key for key, member in zip(pair_keys, partial_membership) if bool(member)
    ]
    membership_digest = hashlib.sha256(
        bytes(1 if bool(value) else 0 for value in partial_membership)
    ).hexdigest()
    if (
        value["ordered_pair_key_lf_sha256"] != complete_lf
        or value["ordered_complete_key_lf_sha256"] != complete_lf
        or value["ordered_partial_key_lf_sha256"]
        != ordered_key_lf_sha256(partial_keys)
        or value["partial_membership_raw_sha256"] != membership_digest
        or value["ordered_physical_token_load_u64be_sha256"]
        != physical_load_sha256(physical_loads)
    ):
        raise SLatTwoCohortContractError("v2 join ordered digest differs")
    schedule = validate_schedule_record(
        value["schedule"],
        pair_keys=pair_keys,
        partial_membership=partial_membership,
        physical_loads=physical_loads,
    )
    pools = value["pool_counts"]
    if not isinstance(pools, Mapping) or set(pools) != {
        "candidate", "rejected", "complete", "partial"
    } or (
        int(pools["complete"]) != schedule.Nc
        or int(pools["partial"]) != schedule.Np
        or int(pools["candidate"]) != int(pools["complete"]) + int(pools["rejected"])
    ):
        raise SLatTwoCohortContractError("v2 join pool counts differ")
    for label in (
        "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256",
        "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256",
        "ordered_row_sha256",
    ):
        _require_digest(value[label], label=f"v2 root {label}")
    return dict(value)


__all__ = [
    "AUDIT_ACCEPTED_SCHEMA", "AUDIT_REJECTED_SCHEMA",
    "AUDIT_REJECTION_EVIDENCE_SCHEMA", "AUDIT_REJECTION_OBSERVED_SCHEMA",
    "AUDIT_ROOT_SCHEMA", "CANONICAL_ENCODING", "CURSOR_RECEIPT_SCHEMA",
    "DATASET_IDENTITY_SCHEMA", "EPOCH_RECEIPT_SCHEMA", "JOIN_ROOT_SCHEMA",
    "JOIN_ROW_SCHEMA", "LogicalAddress", "SAMPLER_IDENTITY_SCHEMA",
    "SAMPLER_SEED", "SCHEDULE_SCHEMA", "SLatTwoCohortContractError",
    "TwoCohortSchedule", "VARIANT_BLOCK", "build_common_controlled_image_pair",
    "derive_common_variant_roles", "ordered_key_lf_sha256",
    "partial_status", "pool_order_score", "validate_join_root_record",
    "validate_join_row_record", "validate_schedule_record",
]
