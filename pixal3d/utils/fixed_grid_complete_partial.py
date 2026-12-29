"""Canonical contracts for exact complete/partial fixed-R16 training."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch


RECEIPT_SCHEMA = "fixed-grid-complete-partial-filter-receipt-v2"
FILTER_IDENTITY_SCHEMA = "fixed-grid-complete-partial-filter-identity-v2"
RAW_EVIDENCE_SCHEMA = "fixed-grid-complete-partial-raw-evidence-v2"
ALL_RECORD_ROW_SCHEMA = "fixed-grid-complete-partial-all-record-row-v1"
SCENE_VIEW_ROW_SCHEMA = "fixed-grid-complete-partial-scene-view-row-v1"
SCIENCE_PAIR_ROW_SCHEMA = "fixed-grid-complete-partial-science-pair-row-v1"
DROPPED_ROW_SCHEMA = "fixed-grid-complete-partial-dropped-row-v1"
SELECTED_INDEX_ROW_SCHEMA = "fixed-grid-complete-partial-selected-index-row-v1"
SELECTED_KEY_ROW_SCHEMA = "fixed-grid-complete-partial-selected-key-row-v1"
LOGICAL_ROW_SCHEMA = "fixed-grid-complete-partial-logical-row-v1"
OCCLUDER_IDS_ROW_SCHEMA = "fixed-grid-complete-partial-occluder-ids-row-v1"
CONDITION_LATENT_ROW_SCHEMA = (
    "fixed-grid-complete-partial-condition-latent-row-v1"
)
INPUT_MIX_SCHEMA = "fixed-grid-complete-partial-input-mix-v1"
SAMPLER_EPOCH_SCHEMA = "fixed-grid-complete-partial-sampler-epoch-v1"
CONSUMPTION_SCHEMA = "fixed-grid-complete-partial-consumption-v1"
NEXT_SAMPLE_ROW_SCHEMA = "fixed-grid-complete-partial-next-sample-row-v1"
RESUME_SCHEMA = "fixed-grid-complete-partial-resume-v1"
DATASET_NAME = "fixed-grid-complete-partial-5050"

VARIANT_ORDER = ("complete", "partial")
SAMPLE_KEY_SEPARATOR = "\x1e"
SAMPLE_OCCURRENCE_SEPARATOR = "\x1d"
ALIGNMENT_DOMAIN = b"PIXAL3D-COMPLETE-PARTIAL-PAIR-ALIGN\0v1\0"
STATUS_KEYS = (
    "invalid_scene_view",
    "invalid_pair",
    "empty_amodal",
    "insufficient_visible",
    "visible_outside_amodal",
    "below_minimum_visible_fraction",
    "no_strict_occlusion",
    "insufficient_known_occluder_pixels",
    "below_known_occluder_fraction",
    "alignment_drop",
    "selected",
)


class FixedGridCompletePartialError(ValueError):
    """Stable failure for the paired complete/partial byte contract."""


def canonical_json_line(value: Mapping[str, Any]) -> bytes:
    """Encode one mapping using the R5 canonical JSON-line ABI."""
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) for key in value
    ):
        raise FixedGridCompletePartialError(
            "canonical JSON requires a string-keyed mapping"
        )
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def canonical_sha256(value: Mapping[str, Any]) -> str:
    """Hash one canonical JSON line."""
    return hashlib.sha256(canonical_json_line(value)).hexdigest()


def ordered_rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Hash an already ordered sequence of canonical rows."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json_line(row))
    return digest.hexdigest()


INPUT_MIX_CONTRACT: dict[str, Any] = {
    "schema_version": INPUT_MIX_SCHEMA,
    "mode": "paired-complete-partial-exact-1to1-v1",
    "variant_order": ["complete", "partial"],
    "logical_samples_per_pair": 2,
    "logical_index_mapping": (
        "pair_index=floor(logical_index/2);"
        "variant=variant_order[logical_index%2]"
    ),
    "sample_key_separator_hex": "1e",
    "source_image_dtype": "uint8",
    "source_image_channel_order": "RGB",
    "alpha_dtype": "uint8",
    "alpha_comparison": "gt",
    "alpha_threshold": 127,
    "target_rgb_encoding": "srgb_uint8",
    "target_alpha_association": "straight_unassociated",
    "linear_light_conversion": False,
    "composite_accumulator_dtype": "uint32",
    "composite_formula": (
        "floor((Aeff*target+(255-Aeff)*scene+127)/255)"
    ),
    "composite_rounding": "integer_half_up_v1",
    "complete_role_algebra": "T=M;I=O&~M;BG=B&~M",
    "complete_role_priority": ["target", "ignore", "background"],
    "complete_operation_order": [
        "raw_composite",
        "neutralize_ignore",
        "bilinear_warp",
        "reneutralize_warped_ignore_support",
    ],
    "ignore_neutral_rgb": [124, 116, 104],
    "warp_interpolation": "bilinear_align_corners_false_zero_padding",
    "warp_ignore_policy": "positive_bilinear_support_then_neutralize",
    "min_visible_pixels": 64,
    "min_visible_fraction_numerator": 1,
    "min_visible_fraction_denominator": 10,
    "require_visible_subset_amodal": True,
    "require_strict_occlusion": True,
    "known_occluder_definition": (
        "amodal_and_declared_non_target_owner_v1"
    ),
    "min_known_occluder_pixels": 64,
    "min_known_occluder_fraction_numerator": 1,
    "min_known_occluder_fraction_denominator": 100,
    "partial_amodal_rgb_allowed": False,
    "mask_augmentation_scope": "partial_only",
    "mask_augmentation_default_enabled": False,
    "complete_augmentation_policy": "always_empty",
    "depth_support_policy": "physical_scene_target_visible_only_v1",
}
INPUT_MIX_CONTRACT_SHA256 = (
    "8175ba2399e07e8e5bc7da812d44549a3e5dee6857d4a357627bb3506ce7fcb3"
)

SAMPLER_EPOCH_CONTRACT: dict[str, Any] = {
    "schema_version": SAMPLER_EPOCH_SCHEMA,
    "sampler_class": "ResumableSampler",
    "sampler_resume_contract_version": "pixal3d-resumable-sampler-v2",
    "shuffle": True,
    "seed": 0,
    "sampler_drop_last": False,
    "world_size": 4,
    "local_batch_size": 4,
    "batch_split": 1,
    "global_batch_size": 16,
    "dataloader_drop_last": True,
    "pair_alignment_modulus": 8,
    "alignment_hash": "sha256",
    "alignment_hash_domain_hex": ALIGNMENT_DOMAIN.hex(),
    "alignment_key_length_framing": "uint32_big_endian_utf8_byte_length",
    "alignment_total_order": [
        "score_raw32_lexicographic_ascending",
        "pair_key_utf8_lexicographic_ascending",
        "base_index_integer_ascending",
    ],
    "alignment_drop_side": "largest",
    "logical_index_mapping": (
        "pair_index=floor(logical_index/2);"
        "variant=variant_order[logical_index%2]"
    ),
    "variant_order": ["complete", "partial"],
}
SAMPLER_EPOCH_CONTRACT_SHA256 = (
    "cc8aedaa2867ba9d1d961d0741d73bfac929607fa9a864bd57784884e547c2f9"
)

if canonical_sha256(INPUT_MIX_CONTRACT) != INPUT_MIX_CONTRACT_SHA256:
    raise RuntimeError("complete/partial input-mix constant drifted")
if canonical_sha256(SAMPLER_EPOCH_CONTRACT) != SAMPLER_EPOCH_CONTRACT_SHA256:
    raise RuntimeError("complete/partial sampler constant drifted")


def input_mix_contract() -> dict[str, Any]:
    """Return a defensive copy of the exact appearance-mixture contract."""
    return copy.deepcopy(INPUT_MIX_CONTRACT)


def sampler_epoch_contract() -> dict[str, Any]:
    """Return a defensive copy of the fixed world4 sampler contract."""
    return copy.deepcopy(SAMPLER_EPOCH_CONTRACT)


def _pair_key_bytes(pair_key: str) -> bytes:
    if not isinstance(pair_key, str) or not pair_key:
        raise FixedGridCompletePartialError("pair_key must be non-empty")
    if SAMPLE_KEY_SEPARATOR in pair_key:
        raise FixedGridCompletePartialError("pair_key contains reserved U+001E")
    try:
        payload = pair_key.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise FixedGridCompletePartialError("pair_key is not UTF-8") from exc
    if len(payload) >= 2 ** 32:
        raise FixedGridCompletePartialError("pair_key is too long")
    return payload


def alignment_score(pair_key: str) -> bytes:
    """Return the raw deterministic 32-byte pair-alignment score."""
    payload = _pair_key_bytes(pair_key)
    return hashlib.sha256(
        ALIGNMENT_DOMAIN + struct.pack(">I", len(payload)) + payload
    ).digest()


def alignment_sort_key(
    *, pair_key: str, base_index: int
) -> tuple[bytes, bytes, int]:
    """Return the total-order key used for largest-side alignment drop."""
    if isinstance(base_index, bool) or not isinstance(base_index, int):
        raise FixedGridCompletePartialError("base_index must be integer")
    return alignment_score(pair_key), _pair_key_bytes(pair_key), base_index


def sample_key(
    pair_key: str,
    variant: str,
    occurrence: int | None = None,
) -> str:
    """Build one variant/occurrence-suffixed logical sample key."""
    _pair_key_bytes(pair_key)
    if variant not in VARIANT_ORDER:
        raise FixedGridCompletePartialError(f"invalid variant: {variant!r}")
    value = pair_key + SAMPLE_KEY_SEPARATOR + variant
    if occurrence is not None:
        if (
            isinstance(occurrence, bool)
            or not isinstance(occurrence, int)
            or occurrence < 0
        ):
            raise FixedGridCompletePartialError(
                "sample occurrence must be a nonnegative integer"
            )
        value += SAMPLE_OCCURRENCE_SEPARATOR + f"{occurrence:04d}"
    return value


def logical_variant(
    logical_index: int,
    complete_weight: int = 1,
    partial_weight: int = 1,
) -> str:
    """Map an integer logical index to its paired appearance variant."""
    if (
        isinstance(logical_index, bool)
        or not isinstance(logical_index, int)
        or logical_index < 0
    ):
        raise FixedGridCompletePartialError(
            "logical_index must be nonnegative integer"
        )
    if (
        isinstance(complete_weight, bool)
        or not isinstance(complete_weight, int)
        or complete_weight <= 0
    ):
        raise FixedGridCompletePartialError("complete_weight must be positive")
    if (
        isinstance(partial_weight, bool)
        or not isinstance(partial_weight, int)
        or partial_weight < 0
    ):
        raise FixedGridCompletePartialError(
            "partial_weight must be non-negative"
        )
    offset = logical_index % (complete_weight + partial_weight)
    return "complete" if offset < complete_weight else "partial"


def logical_variant_occurrence(
    logical_index: int,
    complete_weight: int,
    partial_weight: int,
) -> int:
    """Return the zero-based occurrence within one weighted pair period."""
    variant = logical_variant(logical_index, complete_weight, partial_weight)
    offset = logical_index % (complete_weight + partial_weight)
    return offset if variant == "complete" else offset - complete_weight


def composite_complete_rgb(
    scene_rgb8: np.ndarray,
    target_rgb8: np.ndarray,
    alpha8: np.ndarray,
) -> np.ndarray:
    scene = np.asarray(scene_rgb8)
    target = np.asarray(target_rgb8)
    alpha = np.asarray(alpha8)
    if (
        scene.dtype != np.uint8
        or target.dtype != np.uint8
        or alpha.dtype != np.uint8
        or scene.ndim != 3
        or scene.shape[-1] != 3
        or target.shape != scene.shape
        or alpha.shape != scene.shape[:2]
    ):
        raise FixedGridCompletePartialError(
            "complete composite requires uint8 RGB/RGB/alpha on one lattice"
        )
    effective = np.where(alpha > 127, alpha, 0).astype(np.uint32)
    numerator = (
        effective[..., None] * target.astype(np.uint32)
        + (255 - effective[..., None]) * scene.astype(np.uint32)
    )
    result = ((numerator + 127) // 255).astype(np.uint8)
    if not np.array_equal(result[alpha <= 127], scene[alpha <= 127]):
        raise RuntimeError("sub-threshold target RGB leaked into composite")
    return np.ascontiguousarray(result)


def science_gate_status(
    *,
    amodal_pixels: int,
    visible_pixels: int,
    visible_outside_amodal_pixels: int,
    known_occluder_pixels: int,
) -> str:
    amodal = _strict_state_int(amodal_pixels, "amodal_pixels")
    visible = _strict_state_int(visible_pixels, "visible_pixels")
    outside = _strict_state_int(
        visible_outside_amodal_pixels,
        "visible_outside_amodal_pixels",
    )
    occluder = _strict_state_int(
        known_occluder_pixels, "known_occluder_pixels"
    )
    if amodal == 0:
        return "empty_amodal"
    if visible < 64:
        return "insufficient_visible"
    if outside:
        return "visible_outside_amodal"
    if 10 * visible < amodal:
        return "below_minimum_visible_fraction"
    if visible >= amodal:
        return "no_strict_occlusion"
    if occluder < 64:
        return "insufficient_known_occluder_pixels"
    if 100 * occluder < amodal:
        return "below_known_occluder_fraction"
    return "selected"


def _strict_state_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FixedGridCompletePartialError(
            f"{name} must be an integer >= {minimum}"
        )
    return value


def build_consumption_receipt(
    *,
    dataset_length: int,
    pair_count: int,
    sample_key_at: Callable[[int], str],
    variant_at: Callable[[int], str],
    sampler_epoch: int,
    idx_per_rank: int,
    world_size: int = 4,
    local_batch_size: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Reconstruct global consumption and the next interleaved global batch.

    No rank-local mutable variant counter is trusted.  This uses the same CPU
    ``torch.randperm`` plan as :class:`ResumableSampler` and therefore works at
    an epoch tail before ``cycle()`` advances the sampler epoch.
    """
    length = _strict_state_int(dataset_length, "dataset_length", minimum=1)
    pairs = _strict_state_int(pair_count, "pair_count", minimum=1)
    epoch = _strict_state_int(sampler_epoch, "sampler_epoch")
    index = _strict_state_int(idx_per_rank, "idx_per_rank")
    replicas = _strict_state_int(world_size, "world_size", minimum=1)
    local_batch = _strict_state_int(
        local_batch_size, "local_batch_size", minimum=1
    )
    launch_seed = _strict_state_int(seed, "seed")
    if length % pairs or pairs % 8 or length % replicas:
        raise FixedGridCompletePartialError(
            "consumption dataset must be whole-period, P%8=0, and world-divisible"
        )
    epoch_complete = sum(
        variant_at(logical_index) == "complete"
        for logical_index in range(length)
    )
    epoch_partial = length - epoch_complete
    if epoch_complete == 0:
        raise FixedGridCompletePartialError(
            "each logical epoch must contain the complete appearance variant"
        )
    if (replicas, local_batch, launch_seed) != (4, 4, 0):
        raise FixedGridCompletePartialError(
            "production consumption contract is fixed to world4/local4/seed0"
        )
    num_samples = length // replicas
    if index > num_samples:
        raise FixedGridCompletePartialError("idx_per_rank exceeds rank epoch")
    global_cursor = index * replicas

    def epoch_order(value: int) -> list[int]:
        generator = torch.Generator()
        generator.manual_seed(launch_seed + value)
        return torch.randperm(length, generator=generator).tolist()

    order = epoch_order(epoch)
    consumed = order[:global_cursor]
    current_complete = sum(
        variant_at(logical_index) == "complete"
        for logical_index in consumed
    )
    current_partial = len(consumed) - current_complete
    if global_cursor == length:
        next_epoch = epoch + 1
        next_cursor = 0
    else:
        next_epoch = epoch
        next_cursor = global_cursor
    next_count = replicas * local_batch
    next_indices = epoch_order(next_epoch)[
        next_cursor : next_cursor + next_count
    ]
    if len(next_indices) != next_count:
        raise FixedGridCompletePartialError(
            "next global batch crosses an unnormalized epoch tail"
        )
    next_rows = []
    next_keys = []
    for global_position, logical_index in enumerate(next_indices):
        key = sample_key_at(logical_index)
        expected_variant = variant_at(logical_index)
        variant_suffix = key.rsplit(SAMPLE_KEY_SEPARATOR, 1)[-1]
        observed_variant = variant_suffix.split(
            SAMPLE_OCCURRENCE_SEPARATOR, 1
        )[0]
        if observed_variant != expected_variant:
            raise FixedGridCompletePartialError(
                "dataset sample-key/variant mapping drifted"
            )
        rank = global_position % replicas
        local_offset = global_position // replicas
        next_keys.append(key)
        next_rows.append(
            {
                "schema_version": NEXT_SAMPLE_ROW_SCHEMA,
                "global_position": global_position,
                "rank": rank,
                "local_offset": local_offset,
                "logical_index": logical_index,
                "sample_key": key,
            }
        )
    next_digest = ordered_rows_sha256(next_rows)
    receipt = {
        "schema_version": CONSUMPTION_SCHEMA,
        "sampler_epoch": epoch,
        "idx_per_rank": index,
        "world_size": replicas,
        "global_cursor": global_cursor,
        "dataset_length": length,
        "completed_epoch_complete_count": epoch * epoch_complete,
        "completed_epoch_partial_count": epoch * epoch_partial,
        "current_epoch_complete_count": current_complete,
        "current_epoch_partial_count": current_partial,
        "global_complete_count": epoch * epoch_complete + current_complete,
        "global_partial_count": epoch * epoch_partial + current_partial,
        "next_epoch": next_epoch,
        "next_global_cursor": next_cursor,
        "next_global_batch_order": "local_offset_major_then_rank_v1",
        "next_global_batch_ordered_sample_keys": next_keys,
        "next_global_batch_ordered_sample_key_sha256": next_digest,
    }
    validate_consumption_receipt(
        receipt,
        dataset_length=length,
        pair_count=pairs,
        sample_key_at=sample_key_at,
        variant_at=variant_at,
    )
    return receipt


CONSUMPTION_KEYS = {
    "schema_version",
    "sampler_epoch",
    "idx_per_rank",
    "world_size",
    "global_cursor",
    "dataset_length",
    "completed_epoch_complete_count",
    "completed_epoch_partial_count",
    "current_epoch_complete_count",
    "current_epoch_partial_count",
    "global_complete_count",
    "global_partial_count",
    "next_epoch",
    "next_global_cursor",
    "next_global_batch_order",
    "next_global_batch_ordered_sample_keys",
    "next_global_batch_ordered_sample_key_sha256",
}


def validate_consumption_receipt(
    receipt: Mapping[str, Any],
    *,
    dataset_length: int,
    pair_count: int,
    sample_key_at: Callable[[int], str],
    variant_at: Callable[[int], str],
) -> None:
    """Reject any saved global-consumption object not independently derivable."""
    if not isinstance(receipt, Mapping) or set(receipt) != CONSUMPTION_KEYS:
        raise FixedGridCompletePartialError(
            "consumption receipt exact-key mismatch"
        )
    if receipt.get("schema_version") != CONSUMPTION_SCHEMA:
        raise FixedGridCompletePartialError("consumption schema mismatch")
    epoch = _strict_state_int(receipt["sampler_epoch"], "sampler_epoch")
    idx = _strict_state_int(receipt["idx_per_rank"], "idx_per_rank")
    expected = _build_consumption_unchecked(
        dataset_length=dataset_length,
        pair_count=pair_count,
        sample_key_at=sample_key_at,
        variant_at=variant_at,
        sampler_epoch=epoch,
        idx_per_rank=idx,
    )
    if dict(receipt) != expected:
        raise FixedGridCompletePartialError(
            "consumption receipt differs from sealed global sampler plan"
        )


def _build_consumption_unchecked(
    *,
    dataset_length: int,
    pair_count: int,
    sample_key_at: Callable[[int], str],
    variant_at: Callable[[int], str],
    sampler_epoch: int,
    idx_per_rank: int,
) -> dict[str, Any]:
    length = int(dataset_length)
    pairs = int(pair_count)
    epoch = int(sampler_epoch)
    idx = int(idx_per_rank)

    def order(value: int) -> list[int]:
        generator = torch.Generator().manual_seed(value)
        return torch.randperm(length, generator=generator).tolist()

    cursor = idx * 4
    epoch_complete = sum(
        variant_at(value) == "complete" for value in range(length)
    )
    epoch_partial = length - epoch_complete
    consumed = order(epoch)[:cursor]
    complete = sum(variant_at(value) == "complete" for value in consumed)
    partial = len(consumed) - complete
    next_epoch, next_cursor = (
        (epoch + 1, 0) if cursor == length else (epoch, cursor)
    )
    indices = order(next_epoch)[next_cursor : next_cursor + 16]
    rows = []
    keys = []
    for position, logical_index in enumerate(indices):
        key = sample_key_at(logical_index)
        keys.append(key)
        rows.append(
            {
                "schema_version": NEXT_SAMPLE_ROW_SCHEMA,
                "global_position": position,
                "rank": position % 4,
                "local_offset": position // 4,
                "logical_index": logical_index,
                "sample_key": key,
            }
        )
    return {
        "schema_version": CONSUMPTION_SCHEMA,
        "sampler_epoch": epoch,
        "idx_per_rank": idx,
        "world_size": 4,
        "global_cursor": cursor,
        "dataset_length": length,
        "completed_epoch_complete_count": epoch * epoch_complete,
        "completed_epoch_partial_count": epoch * epoch_partial,
        "current_epoch_complete_count": complete,
        "current_epoch_partial_count": partial,
        "global_complete_count": epoch * epoch_complete + complete,
        "global_partial_count": epoch * epoch_partial + partial,
        "next_epoch": next_epoch,
        "next_global_cursor": next_cursor,
        "next_global_batch_order": "local_offset_major_then_rank_v1",
        "next_global_batch_ordered_sample_keys": keys,
        "next_global_batch_ordered_sample_key_sha256": ordered_rows_sha256(rows),
    }


__all__ = [
    "ALIGNMENT_DOMAIN",
    "ALL_RECORD_ROW_SCHEMA",
    "CONDITION_LATENT_ROW_SCHEMA",
    "CONSUMPTION_KEYS",
    "CONSUMPTION_SCHEMA",
    "DATASET_NAME",
    "DROPPED_ROW_SCHEMA",
    "FILTER_IDENTITY_SCHEMA",
    "FixedGridCompletePartialError",
    "INPUT_MIX_CONTRACT_SHA256",
    "LOGICAL_ROW_SCHEMA",
    "NEXT_SAMPLE_ROW_SCHEMA",
    "OCCLUDER_IDS_ROW_SCHEMA",
    "RAW_EVIDENCE_SCHEMA",
    "RECEIPT_SCHEMA",
    "RESUME_SCHEMA",
    "SAMPLE_KEY_SEPARATOR",
    "SAMPLE_OCCURRENCE_SEPARATOR",
    "SAMPLER_EPOCH_CONTRACT_SHA256",
    "SCENE_VIEW_ROW_SCHEMA",
    "SCIENCE_PAIR_ROW_SCHEMA",
    "SELECTED_INDEX_ROW_SCHEMA",
    "SELECTED_KEY_ROW_SCHEMA",
    "STATUS_KEYS",
    "VARIANT_ORDER",
    "alignment_score",
    "alignment_sort_key",
    "build_consumption_receipt",
    "canonical_json_line",
    "canonical_sha256",
    "composite_complete_rgb",
    "input_mix_contract",
    "logical_variant",
    "logical_variant_occurrence",
    "ordered_rows_sha256",
    "sample_key",
    "sampler_epoch_contract",
    "science_gate_status",
    "validate_consumption_receipt",
]
