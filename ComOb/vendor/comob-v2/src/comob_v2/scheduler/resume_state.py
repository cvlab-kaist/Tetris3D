"""Acyclic embedded resume-state core and pointer verification."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Final

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H
from comob_v2.contracts.schemas import validate_record

STATE_CORE_CAP: Final[int] = 4 << 10
EMPTY_SENTINEL: Final[str] = H("empty-resume-sentinel-v1").hex()


def state_digest(core: Mapping[str, Any]) -> str:
    validate_record(core, expected_schema="resume-state-core-v1")
    payload = canonical_dumps(dict(core))
    if len(payload) > STATE_CORE_CAP:
        raise ContractError("resume state core exceeds 4 KiB")
    return H("resume-state-core-v1", Bytes(payload)).hex()


def genesis_state(*, authorization_hash: str, envelope_hash: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": "resume-state-core-v1",
        "ordinal": 0,
        "authorization_hash": authorization_hash,
        "envelope_hash": envelope_hash,
        "previous_state_hash": EMPTY_SENTINEL,
        "previous_commit_hash": EMPTY_SENTINEL,
        "epoch_manifest_hash": EMPTY_SENTINEL,
        "canonical_data_prefix_hash": EMPTY_SENTINEL,
        "checkpoint_hash": EMPTY_SENTINEL,
        "five_category_counts": [0, 0, 0, 0, 0],
        "usage_root": EMPTY_SENTINEL,
        "tail_root": EMPTY_SENTINEL,
        "shard_root": EMPTY_SENTINEL,
    }
    state_digest(result)
    return result


def next_state(
    previous: Mapping[str, Any],
    *,
    previous_commit_hash: str,
    epoch_manifest_hash: str,
    canonical_data_prefix_hash: str,
    checkpoint_hash: str,
    five_category_counts: list[int],
    usage_root: str,
    tail_root: str,
    shard_root: str,
) -> dict[str, Any]:
    prior_digest = state_digest(previous)
    if previous["ordinal"] == 0 and previous_commit_hash != EMPTY_SENTINEL:
        raise ContractError("the first epoch must name the no-genesis-commit sentinel")
    if previous["ordinal"] > 0 and previous_commit_hash == EMPTY_SENTINEL:
        raise ContractError("a later epoch must name its previous state-bearing commit")
    if len(five_category_counts) != 5 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in five_category_counts
    ):
        raise ContractError("state category counts must be five nonnegative integers")
    result = {
        "schema": "resume-state-core-v1",
        "ordinal": previous["ordinal"] + 1,
        "authorization_hash": previous["authorization_hash"],
        "envelope_hash": previous["envelope_hash"],
        "previous_state_hash": prior_digest,
        "previous_commit_hash": previous_commit_hash,
        "epoch_manifest_hash": epoch_manifest_hash,
        "canonical_data_prefix_hash": canonical_data_prefix_hash,
        "checkpoint_hash": checkpoint_hash,
        "five_category_counts": list(five_category_counts),
        "usage_root": usage_root,
        "tail_root": tail_root,
        "shard_root": shard_root,
    }
    state_digest(result)
    return result


def commit_digest(commit_without_digest: Mapping[str, Any]) -> str:
    forbidden = {"commit_digest", "pointer_hash"} & set(commit_without_digest)
    if forbidden:
        raise ContractError("commit digest input contains a self/back reference")
    required = {"resume_state_core", "resume_state_digest", "epoch_manifest_hash", "previous_commit_hash"}
    if set(commit_without_digest) != required:
        raise ContractError("commit has an unknown or missing field")
    core = commit_without_digest["resume_state_core"]
    if core.get("ordinal") == 0:
        raise ContractError("S_0 is embedded in the genesis pointer; no genesis commit exists")
    if commit_without_digest["resume_state_digest"] != state_digest(core):
        raise IntegrityError("commit embeds a mismatched resume state")
    if commit_without_digest["epoch_manifest_hash"] != core["epoch_manifest_hash"]:
        raise IntegrityError("commit/state epoch manifest mismatch")
    if commit_without_digest["previous_commit_hash"] != core["previous_commit_hash"]:
        raise IntegrityError("commit/state previous commit mismatch")
    return H("epoch-commit-v1", Bytes(canonical_dumps(dict(commit_without_digest)))).hex()


def build_commit(core: Mapping[str, Any]) -> dict[str, Any]:
    if core.get("ordinal") == 0:
        raise ContractError("S_0 cannot be published as a commit")
    body = {
        "resume_state_core": deepcopy(dict(core)),
        "resume_state_digest": state_digest(core),
        "epoch_manifest_hash": core["epoch_manifest_hash"],
        "previous_commit_hash": core["previous_commit_hash"],
    }
    return {**body, "commit_digest": commit_digest(body)}


def _pointer_visibility(core: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ordinal": core["ordinal"],
        "authorization_hash": core["authorization_hash"],
        "envelope_hash": core["envelope_hash"],
        "resume_state_digest": state_digest(core),
        "five_category_counts": list(core["five_category_counts"]),
        "usage_root": core["usage_root"],
        "tail_root": core["tail_root"],
        "shard_root": core["shard_root"],
        "checkpoint_hash": core["checkpoint_hash"],
    }


def _with_pointer_hash(body: Mapping[str, Any]) -> dict[str, Any]:
    if "pointer_hash" in body:
        raise ContractError("pointer hash input contains a self reference")
    result = dict(body)
    result["pointer_hash"] = H("progress-pointer-v1", Bytes(canonical_dumps(result))).hex()
    validate_record(result, expected_schema="progress-pointer-v1")
    return result


def build_genesis_pointer(core: Mapping[str, Any]) -> dict[str, Any]:
    expected_core = genesis_state(
        authorization_hash=core.get("authorization_hash"),
        envelope_hash=core.get("envelope_hash"),
    )
    if canonical_dumps(dict(core)) != canonical_dumps(expected_core):
        raise IntegrityError("genesis pointer must embed the exact deterministic S_0 core")
    body = {
        "schema": "progress-pointer-v1",
        "pointer_kind": "genesis",
        "commit_digest": EMPTY_SENTINEL,
        "resume_state_core": deepcopy(dict(core)),
        **_pointer_visibility(core),
    }
    return _with_pointer_hash(body)


def build_epoch_pointer(commit: Mapping[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in commit.items() if key != "commit_digest"}
    expected_commit = commit_digest(body)
    if commit.get("commit_digest") != expected_commit:
        raise IntegrityError("pointer input commit digest mismatch")
    core = commit["resume_state_core"]
    pointer = {
        "schema": "progress-pointer-v1",
        "pointer_kind": "epoch",
        "commit_digest": expected_commit,
        **_pointer_visibility(core),
    }
    return _with_pointer_hash(pointer)


def build_pointer(commit: Mapping[str, Any]) -> dict[str, Any]:
    """Compatibility name for the epoch-only pointer constructor."""

    return build_epoch_pointer(commit)


def verify_pointer(pointer: Mapping[str, Any], commit: Mapping[str, Any] | None = None) -> None:
    validate_record(pointer, expected_schema="progress-pointer-v1")
    if pointer["pointer_kind"] == "genesis":
        if commit is not None:
            raise IntegrityError("genesis pointer cannot select a commit")
        expected = build_genesis_pointer(pointer["resume_state_core"])
    else:
        if commit is None:
            raise IntegrityError("epoch pointer requires its selected state-bearing commit")
        expected = build_epoch_pointer(commit)
    if canonical_dumps(dict(pointer)) != canonical_dumps(expected):
        raise IntegrityError("pointer visibility fields do not match the selected state")


def verify_transition(previous: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    state_digest(previous)
    state_digest(current)
    if current["ordinal"] != previous["ordinal"] + 1:
        raise IntegrityError("resume state ordinal is not monotonic")
    if current["previous_state_hash"] != state_digest(previous):
        raise IntegrityError("resume state previous-state link mismatch")
    if current["authorization_hash"] != previous["authorization_hash"] or current["envelope_hash"] != previous["envelope_hash"]:
        raise IntegrityError("resume transition changes static semantic authority")
    if previous["ordinal"] == 0 and current["previous_commit_hash"] != EMPTY_SENTINEL:
        raise IntegrityError("S_1 must link the no-genesis-commit sentinel")
    if previous["ordinal"] > 0 and current["previous_commit_hash"] == EMPTY_SENTINEL:
        raise IntegrityError("later state omits its previous commit link")
    if any(new < old for old, new in zip(previous["five_category_counts"], current["five_category_counts"], strict=True)):
        raise IntegrityError("resume category counts rolled back")


def recover_pointer_chain(
    pointer: Mapping[str, Any],
    commits_by_digest: Mapping[str, Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Recover only the pointer-selected S_0..S_n chain, ignoring newer orphans."""

    validate_record(pointer, expected_schema="progress-pointer-v1")
    if pointer["pointer_kind"] == "genesis":
        verify_pointer(pointer)
        return (deepcopy(dict(pointer["resume_state_core"])),)
    try:
        current_commit = commits_by_digest[pointer["commit_digest"]]
    except KeyError as exc:
        raise IntegrityError("pointer-selected commit is absent") from exc
    verify_pointer(pointer, current_commit)
    current = current_commit["resume_state_core"]
    descending: list[Mapping[str, Any]] = [deepcopy(dict(current))]
    while current["ordinal"] > 1:
        linked_digest = current["previous_commit_hash"]
        try:
            previous_commit = commits_by_digest[linked_digest]
        except KeyError as exc:
            raise IntegrityError("state chain previous commit is absent") from exc
        body = {key: value for key, value in previous_commit.items() if key != "commit_digest"}
        recomputed_digest = commit_digest(body)
        if previous_commit.get("commit_digest") != recomputed_digest or recomputed_digest != linked_digest:
            raise IntegrityError("state chain commit lookup key/link/stored/recomputed digest mismatch")
        previous = previous_commit["resume_state_core"]
        verify_transition(previous, current)
        descending.append(deepcopy(dict(previous)))
        current = previous
    genesis = genesis_state(
        authorization_hash=current["authorization_hash"],
        envelope_hash=current["envelope_hash"],
    )
    verify_transition(genesis, current)
    descending.append(genesis)
    return tuple(reversed(descending))
