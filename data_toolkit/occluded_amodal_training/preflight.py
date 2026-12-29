"""Deterministic alpha-independent hard preflight for full materialization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from pixal3d.utils.occluded_amodal_conditioning import (
    make_pair_key,
    preflight_score,
)

from .materialize import (
    CONSUMED_SOURCE_ROW_KEYS,
    REQUEST_KEYS,
    consumed_source_inventory_sha256,
    pair_rejection_code,
)


PREFLIGHT_SCHEMA = "occluded-amodal-primary-preflight-v1"
PREFLIGHT_SAMPLE_SIZE = 1000
MINIMUM_ACCEPTANCE = 0.95


class OccludedAmodalPreflightError(RuntimeError):
    """Hard gate failure carrying its complete deterministic receipt."""

    def __init__(self, message: str, receipt: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.receipt = dict(receipt)


@dataclass(frozen=True)
class PreflightEvaluation:
    """Accepted pair evidence returned by the geometry/R64 evaluator."""

    r64_surface_voxel_count: int
    r64_coordinate_min: int
    r64_coordinate_max: int
    consumed_source_inventory_sha256: str
    consumed_source_inventory: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        normalized_inventory = tuple(
            dict(row) for row in self.consumed_source_inventory
        )
        if (
            isinstance(self.r64_surface_voxel_count, bool)
            or not isinstance(self.r64_surface_voxel_count, int)
            or self.r64_surface_voxel_count <= 0
            or isinstance(self.r64_coordinate_min, bool)
            or not isinstance(self.r64_coordinate_min, int)
            or isinstance(self.r64_coordinate_max, bool)
            or not isinstance(self.r64_coordinate_max, int)
            or not isinstance(self.consumed_source_inventory_sha256, str)
            or len(self.consumed_source_inventory_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.consumed_source_inventory_sha256
            )
            or not normalized_inventory
            or any(
                tuple(sorted(row)) != CONSUMED_SOURCE_ROW_KEYS
                for row in normalized_inventory
            )
            or consumed_source_inventory_sha256(normalized_inventory)
            != self.consumed_source_inventory_sha256
        ):
            raise ValueError("preflight R64 evidence is invalid")


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def deterministic_preflight_population(
    requests: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and order the primary population by score then pair bytes."""
    population = []
    seen = set()
    for request in requests:
        if not isinstance(request, Mapping) or tuple(sorted(request)) != REQUEST_KEYS:
            raise OccludedAmodalPreflightError(
                "preflight request schema mismatch",
                {"schema_version": PREFLIGHT_SCHEMA, "complete": False},
            )
        row = dict(request)
        pair_key = make_pair_key(
            row["scene_id"], row["object_id"], row["view_index"]
        )
        if pair_key in seen:
            raise OccludedAmodalPreflightError(
                "preflight population contains duplicate pair keys",
                {"schema_version": PREFLIGHT_SCHEMA, "complete": False},
            )
        seen.add(pair_key)
        population.append(
            {
                "pair_key": pair_key,
                "score_hex": preflight_score(pair_key).hex(),
                "request": row,
            }
        )
    population.sort(
        key=lambda row: (
            bytes.fromhex(row["score_hex"]),
            row["pair_key"].encode("utf-8"),
        )
    )
    return population


def run_deterministic_primary_preflight(
    requests: Iterable[Mapping[str, Any]],
    *,
    evaluate_pair: Callable[[Mapping[str, Any]], PreflightEvaluation],
    full_corpus: bool,
) -> dict[str, Any]:
    """Evaluate the deterministic first 1,000 and enforce the full hard gate."""
    if not isinstance(full_corpus, bool):
        raise TypeError("full_corpus must be a bool")
    population = deterministic_preflight_population(requests)
    if full_corpus and len(population) < PREFLIGHT_SAMPLE_SIZE:
        receipt = {
            "schema_version": PREFLIGHT_SCHEMA,
            "complete": False,
            "scope": "full_corpus",
            "population_count": len(population),
            "required_population_count": PREFLIGHT_SAMPLE_SIZE,
            "failure_code": "population_below_1000",
        }
        raise OccludedAmodalPreflightError(
            "full-corpus population contains fewer than 1,000 pairs", receipt
        )
    selected = population[:PREFLIGHT_SAMPLE_SIZE]
    rows = []
    accepted = 0
    boundary_contact = 0
    for item in selected:
        try:
            result = evaluate_pair(item["request"])
            if not isinstance(result, PreflightEvaluation):
                raise TypeError(
                    "preflight evaluator must return PreflightEvaluation"
                )
            if result.r64_coordinate_min <= 0 or result.r64_coordinate_max >= 63:
                boundary_contact += 1
                rows.append(
                    {
                        "pair_key": item["pair_key"],
                        "score_hex": item["score_hex"],
                        "status": "rejected",
                        "reason_code": "r64_boundary_contact",
                        "consumed_source_inventory_sha256": (
                            result.consumed_source_inventory_sha256
                        ),
                        "consumed_source_inventory": [
                            dict(row)
                            for row in result.consumed_source_inventory
                        ],
                    }
                )
                continue
            accepted += 1
            rows.append(
                {
                    "pair_key": item["pair_key"],
                    "score_hex": item["score_hex"],
                    "status": "accepted",
                    "r64_surface_voxel_count": result.r64_surface_voxel_count,
                    "r64_coordinate_min": result.r64_coordinate_min,
                    "r64_coordinate_max": result.r64_coordinate_max,
                    "consumed_source_inventory_sha256": (
                        result.consumed_source_inventory_sha256
                    ),
                    "consumed_source_inventory": [
                        dict(row) for row in result.consumed_source_inventory
                    ],
                }
            )
        except Exception as exc:
            reason_code = pair_rejection_code(exc)
            if reason_code is None:
                raise
            source_sha256 = getattr(
                exc, "consumed_source_inventory_sha256", None
            )
            source_inventory = getattr(
                exc, "consumed_source_inventory", None
            )
            if (
                not isinstance(source_sha256, str)
                or len(source_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in source_sha256
                )
                or not isinstance(source_inventory, tuple)
                or not source_inventory
                or consumed_source_inventory_sha256(source_inventory)
                != source_sha256
            ):
                raise OccludedAmodalPreflightError(
                    "allowlisted preflight rejection omitted source identity",
                    {
                        "schema_version": PREFLIGHT_SCHEMA,
                        "complete": False,
                        "pair_key": item["pair_key"],
                    },
                ) from exc
            boundary_contact += int(reason_code == "r64_boundary_contact")
            rows.append(
                {
                    "pair_key": item["pair_key"],
                    "score_hex": item["score_hex"],
                    "status": "rejected",
                    "reason_code": reason_code,
                    "consumed_source_inventory_sha256": source_sha256,
                    "consumed_source_inventory": [
                        dict(row) for row in source_inventory
                    ],
                }
            )
    selected_count = len(selected)
    fraction = accepted / selected_count if selected_count else 0.0
    ordered_key_digest = hashlib.sha256(
        b"".join(row["pair_key"].encode("utf-8") + b"\n" for row in rows)
    ).hexdigest()
    receipt = {
        "schema_version": PREFLIGHT_SCHEMA,
        "complete": True,
        "scope": "full_corpus" if full_corpus else "pilot",
        "population_count": len(population),
        "selection_policy": "sha256-score-then-pair-key-first-1000-v1",
        "selected_count": selected_count,
        "accepted_count": accepted,
        "rejected_count": selected_count - accepted,
        "acceptance_fraction": fraction,
        "minimum_acceptance_fraction": MINIMUM_ACCEPTANCE,
        "r64_boundary_contact_count": boundary_contact,
        "ordered_selected_pair_key_sha256": ordered_key_digest,
        "rows": rows,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        _canonical_json(receipt)
    ).hexdigest()
    if full_corpus and boundary_contact:
        raise OccludedAmodalPreflightError(
            "full-corpus preflight observed R64 boundary contact", receipt
        )
    if full_corpus and fraction < MINIMUM_ACCEPTANCE:
        raise OccludedAmodalPreflightError(
            "full-corpus preflight acceptance is below 95 percent", receipt
        )
    return receipt


def validate_preflight_materialization_join(
    receipt: Mapping[str, Any],
    dispositions: Iterable[Mapping[str, Any]],
) -> None:
    """Bind every selected preflight outcome to the actual pair disposition."""
    rows = receipt.get("rows") if isinstance(receipt, Mapping) else None
    if not isinstance(rows, list):
        raise OccludedAmodalPreflightError(
            "preflight receipt rows are missing",
            {"schema_version": PREFLIGHT_SCHEMA, "complete": False},
        )
    disposition_rows = [dict(row) for row in dispositions]
    by_key = {row.get("pair_key"): row for row in disposition_rows}
    if len(by_key) != len(disposition_rows):
        raise OccludedAmodalPreflightError(
            "materialization dispositions contain duplicate pair keys",
            dict(receipt),
        )
    for row in rows:
        pair_key = row.get("pair_key") if isinstance(row, Mapping) else None
        actual = by_key.get(pair_key)
        if actual is None or actual.get("status") != row.get("status"):
            raise OccludedAmodalPreflightError(
                f"preflight/materialization status mismatch: {pair_key}",
                dict(receipt),
            )
        if row.get("status") == "rejected" and actual.get(
            "reason_code"
        ) != row.get("reason_code"):
            raise OccludedAmodalPreflightError(
                f"preflight/materialization reason mismatch: {pair_key}",
                dict(receipt),
            )
        expected_source = row.get("consumed_source_inventory_sha256")
        expected_inventory = row.get("consumed_source_inventory")
        if (
            not isinstance(expected_source, str)
            or len(expected_source) != 64
            or any(
                character not in "0123456789abcdef"
                for character in expected_source
            )
            or not isinstance(expected_inventory, list)
            or not expected_inventory
            or consumed_source_inventory_sha256(expected_inventory)
            != expected_source
        ):
            raise OccludedAmodalPreflightError(
                f"preflight source identity is missing: {pair_key}",
                dict(receipt),
            )
        actual_source = (
            actual.get("receipt", {}).get(
                "consumed_source_inventory_sha256"
            )
            if actual.get("status") == "accepted"
            else actual.get("consumed_source_inventory_sha256")
        )
        actual_inventory = (
            actual.get("receipt", {}).get("consumed_source_inventory")
            if actual.get("status") == "accepted"
            else actual.get("consumed_source_inventory")
        )
        if (
            not isinstance(actual_source, str)
            or actual_source != expected_source
            or actual_inventory != expected_inventory
        ):
            raise OccludedAmodalPreflightError(
                f"preflight/materialization source mismatch: {pair_key}",
                dict(receipt),
            )


__all__ = [
    "MINIMUM_ACCEPTANCE",
    "OccludedAmodalPreflightError",
    "PREFLIGHT_SAMPLE_SIZE",
    "PREFLIGHT_SCHEMA",
    "PreflightEvaluation",
    "deterministic_preflight_population",
    "run_deterministic_primary_preflight",
    "validate_preflight_materialization_join",
]
