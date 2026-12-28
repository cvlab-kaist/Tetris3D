"""Strict configuration resolution and semantic/operational separation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable, Mapping

from comob_v2.contracts.canonical_json import canonical_hash
from comob_v2.contracts.errors import ContractError

SEMANTIC_FIELDS = frozenset(
    {
        "authority_hashes",
        "source_snapshot_hash",
        "catalog_hash",
        "cache_hash",
        "environment_lock_hash",
        "target_count",
        "target_digest",
        "target_seed",
        "category_quotas",
        "interaction_hash",
        "geometry_hash",
        "balance_policy_hash",
        "proposal_policy_hash",
        "semantic_run_id",
        "required_exception_keys",
    }
)
OPERATIONAL_FIELDS = frozenset(
    {
        "semantic_envelope_hash",
        "semantic_authorization_hash",
        "code_hash",
        "environment_lock_hash",
        "cache_hash",
        "parent_dev",
        "parent_ino",
        "root_leaf",
        "root_dev",
        "root_ino",
        "worker_count",
        "affinity",
        "queue_caps",
        "lru_caps",
        "watchdogs",
        "native_thread_env",
        "telemetry_path",
        "host_snapshot_hash",
        "boot_id",
        "pid_start_identity",
        "attempt_id",
        "generation_id",
        "attached_pointer_state_hash",
    }
)


def resolve_strict_config(
    defaults: Mapping[str, Any],
    override: Mapping[str, Any],
    *,
    allowed: Iterable[str],
    required: Iterable[str] = (),
) -> dict[str, Any]:
    allowed_set = frozenset(allowed)
    required_set = frozenset(required)
    unknown = (set(defaults) | set(override)) - allowed_set
    if unknown:
        raise ContractError(f"unknown configuration keys: {sorted(unknown)!r}")
    result = deepcopy(dict(defaults))
    result.update(deepcopy(dict(override)))
    missing = required_set - set(result)
    if missing:
        raise ContractError(f"missing configuration keys: {sorted(missing)!r}")
    if any(value is None for value in result.values()):
        raise ContractError("inapplicable fields must be absent, never null")
    return result


def verify_semantic_fields(record: Mapping[str, Any]) -> None:
    misplaced = set(record) & (OPERATIONAL_FIELDS - {"environment_lock_hash", "cache_hash"})
    unknown = set(record) - SEMANTIC_FIELDS - {"schema"}
    if misplaced or unknown:
        raise ContractError(f"operational or unknown field in semantic config: {sorted(misplaced | unknown)!r}")


def verify_operational_fields(record: Mapping[str, Any]) -> None:
    unknown = set(record) - OPERATIONAL_FIELDS - {"schema"}
    if unknown:
        raise ContractError(f"semantic or unknown field in operational config: {sorted(unknown)!r}")


def config_hash(record: Mapping[str, Any]) -> str:
    return canonical_hash(dict(record))

