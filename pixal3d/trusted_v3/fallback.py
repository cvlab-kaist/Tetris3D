"""Deterministic same-cohort fallback and collision-free sample identities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

from .contract import (
    BEHAVIOR,
    DOMAINS,
    TrustedV3ContractError,
    canonical_line,
    domain_digest,
    lp_utf8,
    pair_key_bytes,
    raw_digest,
    self_digest,
    u8,
    u32,
    u64,
)


COHORT_CODE = {"complete": 1, "partial": 2}
VARIANT_CODE = {"complete": 1, "partial": 2}
MAX_REPLACEMENTS = 16


@dataclass(frozen=True)
class RequestedSlot:

    epoch: int
    global_logical_index: int
    pair_key: str
    cohort: str
    variant: str
    occurrence: int
    token_load: int

    def __post_init__(self) -> None:
        pair_key_bytes(self.pair_key)
        if self.cohort not in COHORT_CODE or self.variant not in VARIANT_CODE:
            raise TrustedV3ContractError("unknown fallback cohort/variant")
        if (self.cohort, self.variant) not in {
            ("complete", "complete"),
            ("partial", "partial"),
        }:
            raise TrustedV3ContractError("cross-cohort fallback is forbidden")
        for label, value in (
            ("epoch", self.epoch),
            ("global_logical_index", self.global_logical_index),
            ("occurrence", self.occurrence),
        ):
            if isinstance(value, bool) or int(value) < 0:
                raise TrustedV3ContractError(f"{label} must be nonnegative")
        if isinstance(self.token_load, bool) or int(self.token_load) <= 0:
            raise TrustedV3ContractError("requested token load must be positive")

    @property
    def request_digest(self) -> str:
        return domain_digest(
            "request",
            u64(self.epoch),
            u64(self.global_logical_index),
            lp_utf8(self.pair_key),
            u8(VARIANT_CODE[self.variant]),
            u32(self.occurrence),
        )

    @property
    def requested_sample_key(self) -> str:
        return "v3r-" + self.request_digest


def attempt_identity(request_digest: str, retry_ordinal: int, pair_key: str) -> str:
    return domain_digest(
        "attempt",
        raw_digest(request_digest, label="request digest"),
        u32(retry_ordinal),
        lp_utf8(pair_key),
    )


def resolved_identity(request_digest: str, attempt_sha256: str) -> str:
    return domain_digest(
        "resolved",
        raw_digest(request_digest, label="request digest"),
        raw_digest(attempt_sha256, label="attempt digest"),
    )


def augmentation_seed(resolved_digest: str, purpose: str) -> int:
    digest = hashlib.sha256(
        DOMAINS["augmentation"]
        + raw_digest(resolved_digest, label="resolved digest")
        + lp_utf8(purpose)
    ).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


@dataclass(frozen=True)
class PoolRow:
    physical_ordinal: int
    pair_key: str
    token_load: int

    def __post_init__(self) -> None:
        pair_key_bytes(self.pair_key)
        if self.physical_ordinal < 0 or self.token_load <= 0:
            raise TrustedV3ContractError("invalid fallback pool row")


class FallbackResolver:

    def __init__(
        self,
        *,
        trusted_index_identity_sha256: str,
        complete_rows: Sequence[PoolRow],
        partial_rows: Sequence[PoolRow],
    ) -> None:
        self.index_identity = raw_digest(
            trusted_index_identity_sha256, label="trusted index identity"
        )
        self._pools = {
            ("complete", "complete"): tuple(
                sorted(complete_rows, key=lambda row: pair_key_bytes(row.pair_key))
            ),
            ("partial", "partial"): tuple(
                sorted(partial_rows, key=lambda row: pair_key_bytes(row.pair_key))
            ),
        }
        for key, rows in self._pools.items():
            if len({row.pair_key for row in rows}) != len(rows):
                raise TrustedV3ContractError(f"fallback pool has duplicate rows: {key}")

    def _tail(self, request: RequestedSlot) -> bytes:
        return (
            self.index_identity
            + u64(request.epoch)
            + u64(request.global_logical_index)
            + u8(COHORT_CODE[request.cohort])
            + u8(VARIANT_CODE[request.variant])
        )

    def traversal(self, request: RequestedSlot) -> tuple[PoolRow, ...]:
        pool = self._pools[(request.cohort, request.variant)]
        size = len(pool)
        eligible_count = sum(
            row.pair_key != request.pair_key
            and row.token_load <= request.token_load
            for row in pool
        )
        if size < 2 or eligible_count < 1:
            raise TrustedV3ContractError("fallback pool has no eligible alternative")
        tail = self._tail(request)
        start = int.from_bytes(
            hashlib.sha256(DOMAINS["fallback_start"] + tail).digest(), "big"
        ) % size
        stride = None
        for counter in range(2**32):
            candidate = 1 + (
                int.from_bytes(
                    hashlib.sha256(
                        DOMAINS["fallback_stride"] + tail + u32(counter)
                    ).digest(),
                    "big",
                )
                % (size - 1)
            )
            if math.gcd(candidate, size) == 1:
                stride = candidate
                break
        if stride is None:  # pragma: no cover - mathematically unreachable.
            raise TrustedV3ContractError("could not find coprime fallback stride")
        result: list[PoolRow] = []
        seen = {request.pair_key}
        for k in range(size):
            row = pool[(start + k * stride) % size]
            if row.pair_key in seen or row.token_load > request.token_load:
                continue
            seen.add(row.pair_key)
            result.append(row)
            if len(result) == MAX_REPLACEMENTS:
                break
        if not result:
            raise TrustedV3ContractError("fallback traversal found no eligible row")
        return tuple(result)

    @staticmethod
    def attempt(
        request: RequestedSlot,
        row: PoolRow,
        *,
        retry_ordinal: int,
        outcome: str,
        reason_code: str | None = None,
        stage: str | None = None,
    ) -> dict[str, Any]:
        if not 0 <= retry_ordinal <= MAX_REPLACEMENTS:
            raise TrustedV3ContractError("retry ordinal is out of range")
        digest = attempt_identity(
            request.request_digest, retry_ordinal, row.pair_key
        )
        return {
            "retry_ordinal": retry_ordinal,
            "attempt_pair_key": row.pair_key,
            "attempt_sample_key": "v3a-" + digest,
            "physical_ordinal": row.physical_ordinal,
            "token_load": row.token_load,
            "outcome": outcome,
            "attempt_sha256": digest,
            "reason_code": reason_code,
            "stage": stage,
        }


def validate_fallback_event(value: Mapping[str, Any]) -> None:
    request = RequestedSlot(
        epoch=int(value["epoch"]),
        global_logical_index=int(value["global_logical_index"]),
        pair_key=str(value["requested_pair_key"]),
        cohort=str(value["cohort"]),
        variant=str(value["variant"]),
        occurrence=0,
        token_load=int(value["requested_token_load"]),
    )
    request_digest = str(value["request_digest"])
    if value["requested_sample_key"] != "v3r-" + request_digest:
        raise TrustedV3ContractError("requested sample key differs")
    attempts = list(value["attempts"])
    recoverable_tuples = {
        (row["reason_code"], row["stage"])
        for row in BEHAVIOR["probe_tuple_table_r5"]
    }
    for index, attempt in enumerate(attempts):
        if int(attempt["retry_ordinal"]) != index:
            raise TrustedV3ContractError("fallback retry ordinals are not contiguous")
        expected = attempt_identity(
            request_digest, index, str(attempt["attempt_pair_key"])
        )
        if (
            attempt["attempt_sha256"] != expected
            or attempt["attempt_sample_key"] != "v3a-" + expected
            or int(attempt["token_load"]) > int(value["requested_token_load"])
        ):
            raise TrustedV3ContractError("fallback attempt identity differs")
        if attempt["outcome"] == "recoverable_failed" and (
            attempt["reason_code"], attempt["stage"]
        ) not in recoverable_tuples:
            raise TrustedV3ContractError(
                "recoverable fallback reason/stage tuple differs"
            )
    if attempts and attempts[0]["attempt_pair_key"] != value["requested_pair_key"]:
        raise TrustedV3ContractError("attempt zero is not the requested pair")
    if attempts and int(attempts[0]["token_load"]) != int(
        value["requested_token_load"]
    ):
        raise TrustedV3ContractError("requested attempt token load differs")
    if len({row["attempt_pair_key"] for row in attempts}) != len(attempts):
        raise TrustedV3ContractError("fallback attempts repeat a pair")
    if len({int(row["physical_ordinal"]) for row in attempts}) != len(attempts):
        raise TrustedV3ContractError("fallback attempts repeat a physical row")

    terminal = value["terminal_outcome"]
    outcomes = [row["outcome"] for row in attempts]
    if terminal == "fetch-timeout":
        valid = not attempts and int(value["retry_count"]) == 0
    elif terminal == "requested-resolved":
        valid = outcomes == ["resolved"] and int(value["retry_count"]) == 0
    elif terminal == "fallback-resolved":
        valid = (
            2 <= len(attempts) <= 17
            and outcomes[-1] == "resolved"
            and all(outcome == "recoverable_failed" for outcome in outcomes[:-1])
            and int(value["retry_count"]) == len(attempts) - 1
        )
    elif terminal == "fatal-exhausted":
        valid = (
            len(attempts) == 17
            and all(outcome == "recoverable_failed" for outcome in outcomes)
            and int(value["retry_count"]) == 16
        )
    elif terminal == "fatal-direct":
        valid = (
            bool(attempts)
            and outcomes[-1] == "fatal_failed"
            and all(outcome == "recoverable_failed" for outcome in outcomes[:-1])
            and int(value["retry_count"]) == len(attempts) - 1
        )
    else:
        valid = False
    if not valid:
        raise TrustedV3ContractError("fallback terminal/outcome chain differs")

    resolved = terminal in {"requested-resolved", "fallback-resolved"}
    resolved_fields = (
        value["resolved_pair_key"],
        value["resolved_sample_key"],
        value["resolved_token_load"],
    )
    if resolved:
        final = attempts[-1]
        expected_digest = resolved_identity(request_digest, final["attempt_sha256"])
        if (
            value["resolved_pair_key"] != final["attempt_pair_key"]
            or value["resolved_sample_key"] != "v3s-" + expected_digest
            or int(value["resolved_token_load"]) != int(final["token_load"])
            or int(value["resolved_token_load"]) > int(value["requested_token_load"])
        ):
            raise TrustedV3ContractError("resolved fallback identity/load differs")
    elif any(field is not None for field in resolved_fields):
        raise TrustedV3ContractError("fatal fallback event has resolved fields")
    if bool(value["fallback_applied"]) != (terminal == "fallback-resolved"):
        raise TrustedV3ContractError("fallback_applied flag differs")
    if value["event_sha256"] != self_digest("event", value, "event_sha256"):
        raise TrustedV3ContractError("fallback event self hash differs")


__all__ = [
    "COHORT_CODE",
    "FallbackResolver",
    "MAX_REPLACEMENTS",
    "PoolRow",
    "RequestedSlot",
    "VARIANT_CODE",
    "attempt_identity",
    "augmentation_seed",
    "resolved_identity",
    "validate_fallback_event",
]
