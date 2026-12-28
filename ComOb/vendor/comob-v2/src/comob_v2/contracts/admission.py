"""Typed, fail-closed semantic authorization and operational admission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import stat
from typing import Any, Final

from comob_v2.contracts.canonical_json import canonical_dumps, canonical_hash
from comob_v2.contracts.authority import evidence_digest_map, verify_pinned_documents
from comob_v2.contracts.contract_data import contract_file_hashes
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.config import verify_operational_fields, verify_semantic_fields
from comob_v2.contracts.errors import AdmissionError, ContractError
from comob_v2.contracts.hashing import Bytes, H, Text
from comob_v2.contracts.schemas import validate_record

HASH_BYTES = 32
SEMANTIC_CONFIG_CAP: Final[int] = 1 << 20
AUTHORIZATION_SECTION_CAP: Final[int] = 512 << 10
OPERATIONAL_ADMISSION_CAP: Final[int] = 1 << 20
MAX_EXCEPTIONS: Final[int] = 16
MAX_DECISION_BYTES: Final[int] = 16 << 10
MAX_RULE_ID_BYTES: Final[int] = 128
MAX_DIFF_SCOPE_BYTES: Final[int] = 8 << 10
CATEGORY_ORDER: Final[tuple[str, ...]] = (
    "leaning",
    "stacking",
    "containing",
    "touching",
    "piled",
)
TARGET_SEMANTICS: Final[dict[int, tuple[str, str, int, int]]] = {
    100_000: (
        "production-100k-v1",
        "66dcf6973b8bd137bf4b3423cdfdfd9359d3a27e579dd847e918e99edcc3a7a2",
        7412070216144507191,
        20_000,
    ),
    1_000_000: (
        "production-1m-v1",
        "bd969fbe8bbf49843c811476237fa2798ef14269353d313661c10b1c4bde2222",
        13661282160412150148,
        200_000,
    ),
}

ADMISSION_TYPES: Final[frozenset[str]] = frozenset(
    {
        "development-scope-v1",
        "full-cache-v1",
        "slice-f-v1",
        "production-100k-v1",
        "production-1m-v1",
    }
)
PRODUCTION_TYPES: Final[frozenset[str]] = frozenset(
    {"production-100k-v1", "production-1m-v1"}
)
SLICE_A_REQUIRED_EVIDENCE: Final[frozenset[str]] = frozenset(
    {
        "1013575af71e934c6cd14113bde7d5feb4c2f55f1e55c2a51ab8b6f3247cce99",
        "da29af302d9326455209347a07771b48d7d7dfaabafa274c8524c2dd6971682e",
        "0ddeb960ed0b5b9075162961564c00606a64cd0b83cb25f247d31577413040ab",
    }
)
ZERO_DIGEST: Final[str] = "0" * 64
SLICE_REVIEW_SCOPES: Final[dict[str, str]] = {
    "slice_a": "SLICE_A_IMPLEMENTATION",
    "slice_b": "SLICE_B_IMPLEMENTATION",
    "slice_c": "SLICE_C_IMPLEMENTATION",
    "slice_d": "SLICE_D_IMPLEMENTATION",
    "slice_e": "SLICE_E_IMPLEMENTATION",
}


def _digest_bytes(value: str, label: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise AdmissionError(f"{label} must be a lowercase SHA-256 hex digest")
    try:
        result = bytes.fromhex(value)
    except ValueError as exc:
        raise AdmissionError(f"{label} is not hexadecimal") from exc
    if result.hex() != value or len(result) != HASH_BYTES:
        raise AdmissionError(f"{label} is not canonical lowercase SHA-256")
    return result


def semantic_identity(base_without_id: Mapping[str, Any]) -> str:
    verify_semantic_fields(base_without_id)
    if "semantic_run_id" in base_without_id:
        raise AdmissionError("semantic identity core must exclude semantic_run_id")
    digest = H("semantic-run-id-v1", Bytes(canonical_dumps(dict(base_without_id))))
    return "run_" + digest.hex()


def with_semantic_run_id(base_without_id: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(base_without_id))
    result["semantic_run_id"] = semantic_identity(result)
    return result


def base_hash(base: Mapping[str, Any]) -> str:
    verify_semantic_fields(base)
    validate_record(base, expected_schema="base-semantic-config-v1")
    core = dict(base)
    stored_id = core.pop("semantic_run_id")
    if stored_id != semantic_identity(core):
        raise AdmissionError("semantic_run_id does not match its relocatable identity core")
    return H("base-semantic-config-v1", Bytes(canonical_dumps(dict(base)))).hex()


def _bounded_canonical(value: Any, cap: int, label: str) -> bytes:
    data = canonical_dumps(value)
    if len(data) > cap:
        raise AdmissionError(f"{label} exceeds {cap} canonical bytes")
    return data


def exception_hash(exception: Mapping[str, Any], expected_base_hash: str) -> str:
    validate_record(exception, expected_schema="semantic-exception-v1")
    if exception["base_hash"] != expected_base_hash:
        raise AdmissionError("exception is bound to another base")
    rule = exception["rule_id"].encode("ascii", "strict")
    if len(rule) > MAX_RULE_ID_BYTES:
        raise AdmissionError("exception rule ID exceeds its byte cap")
    decision = exception["verbatim_user_decision"].encode("utf-8")
    if len(decision) > MAX_DECISION_BYTES:
        raise AdmissionError("verbatim user decision exceeds its byte cap")
    old_bytes = _bounded_canonical(exception["old_value"], MAX_DIFF_SCOPE_BYTES, "old value")
    new_bytes = _bounded_canonical(exception["proposed_value"], MAX_DIFF_SCOPE_BYTES, "proposed value")
    scope_bytes = _bounded_canonical(exception["semantic_scope"], MAX_DIFF_SCOPE_BYTES, "semantic scope")
    return H(
        "semantic-exception-v1",
        Bytes(_digest_bytes(expected_base_hash, "base_hash")),
        Text(exception["rule_id"]),
        Bytes(old_bytes),
        Bytes(new_bytes),
        Bytes(scope_bytes),
        Text(exception["verbatim_user_decision"]),
    ).hex()


def _load_exact_typed_evidence(
    authorization: Mapping[str, Any],
    evidence_records: Mapping[str, Mapping[str, Any]] | None,
    *,
    expected_schema: str,
) -> Mapping[str, Any]:
    hashes = list(authorization["semantic_review_evidence_hashes"])
    if evidence_records is None:
        raise AdmissionError(f"{authorization['admission_type']} requires complete typed evidence bytes")
    if set(evidence_records) != set(hashes) or len(hashes) != 1:
        raise AdmissionError(f"{authorization['admission_type']} requires its exact singleton evidence set")
    evidence_hash = hashes[0]
    record = evidence_records[evidence_hash]
    validate_record(record, expected_schema=expected_schema)
    if canonical_hash(dict(record)) != evidence_hash:
        raise AdmissionError("typed semantic evidence hash does not match its canonical bytes")
    return record


def _require_resolved_digest(value: str, label: str) -> None:
    digest = _digest_bytes(value, label)
    if not any(digest):
        raise AdmissionError(f"{label} is an unresolved zero digest")


def _load_predecessor_record(
    predecessor_records: Mapping[str, Mapping[str, Any]] | None,
    digest: str,
    *,
    expected_schema: str,
    label: str,
) -> Mapping[str, Any]:
    _require_resolved_digest(digest, label)
    if predecessor_records is None:
        raise AdmissionError(f"{label} requires its canonical predecessor bytes")
    try:
        record = predecessor_records[digest]
    except KeyError as exc:
        raise AdmissionError(f"{label} canonical predecessor bytes are unresolved") from exc
    validate_record(record, expected_schema=expected_schema)
    if canonical_hash(dict(record)) != digest:
        raise AdmissionError(f"{label} lookup key/hash/canonical bytes mismatch")
    return record


def _verify_review_pair(
    base: Mapping[str, Any],
    pair: Mapping[str, Any],
    predecessor_records: Mapping[str, Mapping[str, Any]] | None,
    *,
    expected_scope: str,
    expected_subject_hash: str | None = None,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    manifest_hash = pair["manifest_hash"]
    decision_hash = pair["decision_hash"]
    manifest = _load_predecessor_record(
        predecessor_records,
        manifest_hash,
        expected_schema="scope-review-manifest-v1",
        label=f"{expected_scope} review manifest",
    )
    decision = _load_predecessor_record(
        predecessor_records,
        decision_hash,
        expected_schema="scope-review-decision-v1",
        label=f"{expected_scope} review decision",
    )
    if manifest["review_scope"] != expected_scope or decision["review_scope"] != expected_scope:
        raise AdmissionError(f"review pair scope mismatch for {expected_scope}")
    if manifest["status"] != "PASS" or decision["status"] != "APPROVED":
        raise AdmissionError(f"review pair is not passing and approved for {expected_scope}")
    if decision["reviewed_manifest_hash"] != manifest_hash:
        raise AdmissionError(f"review decision does not bind its manifest for {expected_scope}")
    if decision["reviewed_subject_hash"] != manifest["subject_hash"]:
        raise AdmissionError(f"review decision/manifest subject mismatch for {expected_scope}")
    if expected_subject_hash is not None and manifest["subject_hash"] != expected_subject_hash:
        raise AdmissionError(f"review pair binds the wrong subject for {expected_scope}")
    _require_resolved_digest(manifest["subject_hash"], f"{expected_scope} reviewed subject")
    if manifest["environment_lock_hash"] != base["environment_lock_hash"]:
        raise AdmissionError(f"review manifest environment mismatch for {expected_scope}")
    if manifest["authority_hashes"] != base["authority_hashes"]:
        raise AdmissionError(f"review manifest authority mismatch for {expected_scope}")
    _require_resolved_digest(manifest["environment_lock_hash"], f"{expected_scope} environment lock")
    for authority_name, authority_digest in manifest["authority_hashes"].items():
        _require_resolved_digest(authority_digest, f"{expected_scope} authority {authority_name}")
    if decision["reviewed_environment_lock_hash"] != manifest["environment_lock_hash"]:
        raise AdmissionError(f"review decision environment binding mismatch for {expected_scope}")
    expected_authority_hash = canonical_hash(dict(manifest["authority_hashes"]))
    if decision["reviewed_authority_hash"] != expected_authority_hash:
        raise AdmissionError(f"review decision authority binding mismatch for {expected_scope}")
    return manifest, decision


def _verify_full_cache_evidence(
    base: Mapping[str, Any],
    record: Mapping[str, Any],
    predecessor_records: Mapping[str, Mapping[str, Any]] | None,
) -> None:
    required = ("source_snapshot_hash", "catalog_hash", "environment_lock_hash", "authority_hashes")
    if any(key not in base for key in required):
        raise AdmissionError("full-cache base lacks source/catalog/environment/authority binding")
    for key in required:
        if record[key] != base[key]:
            raise AdmissionError(f"full-cache evidence/base mismatch: {key}")
    for key in ("source_snapshot_hash", "catalog_hash", "environment_lock_hash"):
        _require_resolved_digest(record[key], f"full-cache {key}")
    for authority_name, authority_digest in record["authority_hashes"].items():
        _require_resolved_digest(authority_digest, f"full-cache authority {authority_name}")

    review_pair = record["slice_c_sample_review"]
    referenced = {
        review_pair["manifest_hash"],
        review_pair["decision_hash"],
        record["sample_bundle_hash"],
        record["resource_projection_hash"],
        record["storage_projection_hash"],
        record["cache_config_hash"],
    }
    if predecessor_records is None or set(predecessor_records) != referenced:
        raise AdmissionError("full-cache admission requires the exact canonical predecessor record set")

    sample = _load_predecessor_record(
        predecessor_records,
        record["sample_bundle_hash"],
        expected_schema="cache-sample-bundle-v1",
        label="Slice C sample bundle",
    )
    config = _load_predecessor_record(
        predecessor_records,
        record["cache_config_hash"],
        expected_schema="cache-config-v1",
        label="full-cache config",
    )
    resource = _load_predecessor_record(
        predecessor_records,
        record["resource_projection_hash"],
        expected_schema="cache-resource-projection-v1",
        label="fresh resource projection",
    )
    storage = _load_predecessor_record(
        predecessor_records,
        record["storage_projection_hash"],
        expected_schema="cache-storage-projection-v1",
        label="fresh storage projection",
    )
    for artifact_name, artifact in (
        ("sample bundle", sample),
        ("cache config", config),
        ("resource projection", resource),
        ("storage projection", storage),
    ):
        for key in required:
            if artifact[key] != base[key]:
                raise AdmissionError(f"{artifact_name}/base mismatch: {key}")
    if sample["accepted_count"] + sample["rejected_count"] != sample["record_count"]:
        raise AdmissionError("Slice C sample bundle counts are incomplete")
    _require_resolved_digest(sample["records_hash"], "Slice C sample records hash")
    for projection_name, projection in (("resource", resource), ("storage", storage)):
        if projection["sample_bundle_hash"] != record["sample_bundle_hash"]:
            raise AdmissionError(f"fresh {projection_name} projection does not bind the sample bundle")
        if projection["cache_config_hash"] != record["cache_config_hash"]:
            raise AdmissionError(f"fresh {projection_name} projection does not bind the cache config")
    if resource["projected_peak_memory_bytes"] > config["memory_budget_bytes"]:
        raise AdmissionError("resource projection exceeds the bound cache memory budget")
    if storage["projected_final_cache_bytes"] > config["max_cache_bytes"]:
        raise AdmissionError("storage projection exceeds the 250 GiB cache limit")
    if storage["observed_free_bytes"] < config["required_free_bytes"]:
        raise AdmissionError("storage projection does not retain the required 100 GiB free space")
    _verify_review_pair(
        base,
        review_pair,
        predecessor_records,
        expected_scope="SLICE_C_SAMPLE",
        expected_subject_hash=record["sample_bundle_hash"],
    )


def _verify_slice_f_evidence(
    base: Mapping[str, Any],
    record: Mapping[str, Any],
    predecessor_records: Mapping[str, Mapping[str, Any]] | None,
) -> None:
    required = (
        "source_snapshot_hash",
        "catalog_hash",
        "environment_lock_hash",
        "cache_hash",
        "authority_hashes",
    )
    if any(key not in base for key in required):
        raise AdmissionError("Slice F base lacks source/catalog/cache/environment/authority binding")
    for key in required:
        if record[key] != base[key]:
            raise AdmissionError(f"Slice F evidence/base mismatch: {key}")

    pairs = [*record["approved_slice_reviews"].values(), record["full_cache_review"]]
    referenced = {digest for pair in pairs for digest in pair.values()}
    if predecessor_records is None or set(predecessor_records) != referenced:
        raise AdmissionError("Slice F admission requires the exact A-E/full-cache review record set")
    for slice_name, expected_scope in SLICE_REVIEW_SCOPES.items():
        _verify_review_pair(
            base,
            record["approved_slice_reviews"][slice_name],
            predecessor_records,
            expected_scope=expected_scope,
        )
    _verify_review_pair(
        base,
        record["full_cache_review"],
        predecessor_records,
        expected_scope="FULL_CACHE",
        expected_subject_hash=record["cache_hash"],
    )
    digest_fields = (
        "code_tree_hash",
        "source_snapshot_hash",
        "catalog_hash",
        "environment_lock_hash",
        "cache_hash",
        "inventory_hash",
        "balance_definition_hash",
        "benchmark_evidence_scope_hash",
    )
    for key in digest_fields:
        _require_resolved_digest(record[key], f"Slice F {key}")
    for index, digest in enumerate(record["pilot_semantic_config_hashes"]):
        _require_resolved_digest(digest, f"Slice F pilot semantic config {index}")


def _verify_target_semantics(
    base: Mapping[str, Any],
    exceptions: Sequence[Mapping[str, Any]],
    admission_type: str,
) -> int:
    matching = [target for target, values in TARGET_SEMANTICS.items() if values[0] == admission_type]
    if len(matching) != 1:
        raise AdmissionError("production admission has no frozen target semantics")
    target = matching[0]
    _, digest, seed, quota = TARGET_SEMANTICS[target]
    required = {"target_count", "target_digest", "target_seed", "category_quotas"}
    if not required.issubset(base):
        raise AdmissionError("production base lacks complete target semantics")
    if (base["target_count"], base["target_digest"], base["target_seed"]) != (target, digest, seed):
        raise AdmissionError("production target count/digest/seed is not the approved target")
    quotas = base["category_quotas"]
    if set(quotas) != set(CATEGORY_ORDER) or sum(quotas.values()) != target:
        raise AdmissionError("production quotas must cover the exact target across five categories")
    default_quotas = {category: quota for category in CATEGORY_ORDER}
    if quotas != default_quotas:
        raise AdmissionError(
            "non-default production quotas are unsupported until projections and Slice F review are regenerated"
        )
    return target


def _verify_production_review(
    authorization: Mapping[str, Any],
    base: Mapping[str, Any],
    slice_f_evidence: Mapping[str, Any],
    *,
    slice_f_manifest: Mapping[str, Any] | None,
    slice_f_decision: Mapping[str, Any] | None,
    projection_result: Mapping[str, Any] | None,
) -> None:
    if slice_f_manifest is None or slice_f_decision is None or projection_result is None:
        raise AdmissionError("production requires complete Slice F manifest, decision, and projection result")
    validate_record(slice_f_manifest, expected_schema="slice-f-review-manifest-v1")
    validate_record(slice_f_decision, expected_schema="slice-f-review-decision-v1")
    validate_record(projection_result, expected_schema="balance-projection-result-v1")

    manifest_hash = canonical_hash(dict(slice_f_manifest))
    decision_hash = canonical_hash(dict(slice_f_decision))
    result_hash = canonical_hash(dict(projection_result))
    evidence_hash = canonical_hash(dict(slice_f_evidence))
    if manifest_hash != authorization["slice_f_evidence_hash"]:
        raise AdmissionError("Slice F review manifest hash mismatch")
    if decision_hash != authorization["slice_f_approved_decision_hash"]:
        raise AdmissionError("Slice F approval decision hash mismatch")
    if slice_f_decision["status"] != "APPROVED":
        raise AdmissionError("production requires an explicit APPROVED Slice F decision")
    if authorization["admission_type"] not in slice_f_decision["approved_admission_types"]:
        raise AdmissionError("Slice F decision approves another target scope")
    expected_decision_bindings = {
        "reviewed_manifest_hash": manifest_hash,
        "reviewed_slice_f_evidence_hash": evidence_hash,
        "reviewed_projection_result_hash": result_hash,
    }
    for key, value in expected_decision_bindings.items():
        if slice_f_decision[key] != value:
            raise AdmissionError(f"Slice F decision binding mismatch: {key}")
    if list(slice_f_manifest["semantic_review_evidence_hashes"]) != list(
        authorization["semantic_review_evidence_hashes"]
    ):
        raise AdmissionError("Slice F manifest does not bind the authorization evidence set")
    if slice_f_manifest["slice_f_evidence_hash"] != evidence_hash:
        raise AdmissionError("Slice F manifest does not bind the typed Slice F evidence")
    manifest_evidence_fields = (
        "code_tree_hash",
        "environment_lock_hash",
        "cache_hash",
        "inventory_hash",
        "balance_definition_hash",
    )
    for key in manifest_evidence_fields:
        if slice_f_manifest[key] != slice_f_evidence[key]:
            raise AdmissionError(f"Slice F manifest/evidence mismatch: {key}")
    if slice_f_manifest["projection_result_hash"] != result_hash or projection_result["status"] != "PASS":
        raise AdmissionError("production requires the exact passing balance projection result")
    if slice_f_manifest["environment_lock_hash"] != base["environment_lock_hash"]:
        raise AdmissionError("Slice F manifest environment differs from production base")
    if slice_f_manifest["cache_hash"] != base["cache_hash"]:
        raise AdmissionError("Slice F manifest cache differs from production base")
    reviewed_target = slice_f_manifest["target_semantics"][str(base["target_count"])]
    bound_target = {
        "target_count": base["target_count"],
        "target_digest": base["target_digest"],
        "target_seed": base["target_seed"],
        "category_quotas": base["category_quotas"],
    }
    if canonical_dumps(reviewed_target) != canonical_dumps(bound_target):
        raise AdmissionError("Slice F reviewed target semantics differ from the production base")


def authorization_hash(
    authorization: Mapping[str, Any],
    *,
    expected_base_hash: str,
    ordered_exception_hashes: Sequence[str],
    complete_base: Mapping[str, Any] | None = None,
    complete_exceptions: Sequence[Mapping[str, Any]] = (),
    evidence_records: Mapping[str, Mapping[str, Any]] | None = None,
    predecessor_records: Mapping[str, Mapping[str, Any]] | None = None,
    slice_f_manifest: Mapping[str, Any] | None = None,
    slice_f_decision: Mapping[str, Any] | None = None,
    projection_result: Mapping[str, Any] | None = None,
) -> str:
    validate_record(authorization, expected_schema="semantic-authorization-v1")
    admission_type = authorization["admission_type"]
    if admission_type not in ADMISSION_TYPES:
        raise AdmissionError("unknown semantic admission type")
    if authorization["base_hash"] != expected_base_hash:
        raise AdmissionError("authorization is bound to another base")
    if list(authorization["ordered_exception_hashes"]) != list(ordered_exception_hashes):
        raise AdmissionError("authorization exception ordering/hash mismatch")
    if len(ordered_exception_hashes) > MAX_EXCEPTIONS or len(set(ordered_exception_hashes)) != len(ordered_exception_hashes):
        raise AdmissionError("exception list is over-cap or contains duplicates")
    evidence_hashes = list(authorization["semantic_review_evidence_hashes"])
    if evidence_hashes != sorted(evidence_hashes):
        raise AdmissionError("semantic review evidence hashes must use canonical digest order")
    if complete_exceptions:
        recomputed = [exception_hash(item, expected_base_hash) for item in complete_exceptions]
        if recomputed != list(ordered_exception_hashes):
            raise AdmissionError("complete exception bytes do not match authorization hashes")
    if admission_type == "development-scope-v1":
        evidence = frozenset(authorization["semantic_review_evidence_hashes"])
        if not SLICE_A_REQUIRED_EVIDENCE.issubset(evidence):
            raise AdmissionError("development scope lacks approved Round 5/root-plan predecessors")
    if admission_type != "development-scope-v1":
        if complete_base is None:
            raise AdmissionError("higher-scope admission requires the complete semantic base")
        if base_hash(complete_base) != expected_base_hash:
            raise AdmissionError("higher-scope complete base does not match base_hash")
    if admission_type == "full-cache-v1":
        evidence = _load_exact_typed_evidence(
            authorization, evidence_records, expected_schema="full-cache-evidence-v1"
        )
        _verify_full_cache_evidence(complete_base, evidence, predecessor_records)
    if admission_type in {"slice-f-v1", *PRODUCTION_TYPES}:
        evidence = _load_exact_typed_evidence(
            authorization, evidence_records, expected_schema="slice-f-evidence-v1"
        )
        _verify_slice_f_evidence(complete_base, evidence, predecessor_records)
    if admission_type in PRODUCTION_TYPES:
        _verify_target_semantics(complete_base, complete_exceptions, admission_type)
        _verify_production_review(
            authorization,
            complete_base,
            evidence,
            slice_f_manifest=slice_f_manifest,
            slice_f_decision=slice_f_decision,
            projection_result=projection_result,
        )
        if not authorization["verbatim_target_launch"]:
            raise AdmissionError("production requires the target-specific verbatim user launch")
    payload = canonical_dumps(dict(authorization))
    return H("semantic-authorization-v1", Bytes(payload)).hex()


def build_envelope(
    base: Mapping[str, Any],
    exceptions: Sequence[Mapping[str, Any]],
    authorization: Mapping[str, Any],
    *,
    evidence_records: Mapping[str, Mapping[str, Any]] | None = None,
    predecessor_records: Mapping[str, Mapping[str, Any]] | None = None,
    slice_f_manifest: Mapping[str, Any] | None = None,
    slice_f_decision: Mapping[str, Any] | None = None,
    projection_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if len(exceptions) > MAX_EXCEPTIONS:
        raise AdmissionError("too many semantic exceptions")
    b_hash = base_hash(base)
    x_hashes = [exception_hash(item, b_hash) for item in exceptions]
    if list(authorization.get("ordered_exception_hashes", ())) != x_hashes:
        raise AdmissionError("authorization does not bind complete ordered exceptions")
    a_hash = authorization_hash(
        authorization,
        expected_base_hash=b_hash,
        ordered_exception_hashes=x_hashes,
        complete_base=base,
        complete_exceptions=exceptions,
        evidence_records=evidence_records,
        predecessor_records=predecessor_records,
        slice_f_manifest=slice_f_manifest,
        slice_f_decision=slice_f_decision,
        projection_result=projection_result,
    )
    required = set(base["required_exception_keys"])
    supplied = {item["rule_id"] for item in exceptions}
    if len(supplied) != len(exceptions):
        raise AdmissionError("duplicate semantic exception rule IDs are forbidden")
    if required != supplied:
        raise AdmissionError("required semantic exception keys do not match supplied records")
    authorization_section = {
        "complete_ordered_exceptions": list(exceptions),
        "ordered_exception_hashes": x_hashes,
        "complete_authorization": dict(authorization),
        "authorization_hash": a_hash,
    }
    _bounded_canonical(authorization_section, AUTHORIZATION_SECTION_CAP, "authorization section")
    core: dict[str, Any] = {
        "schema": "semantic-envelope-v1",
        "complete_base": dict(base),
        "base_hash": b_hash,
        **authorization_section,
    }
    e_hash = H("semantic-envelope-v1", Bytes(canonical_dumps(core))).hex()
    result = {**core, "envelope_hash": e_hash}
    validate_record(result, expected_schema="semantic-envelope-v1")
    _bounded_canonical(result, SEMANTIC_CONFIG_CAP, "semantic envelope")
    return result


def verify_envelope(
    envelope: Mapping[str, Any],
    *,
    evidence_records: Mapping[str, Mapping[str, Any]] | None = None,
    predecessor_records: Mapping[str, Mapping[str, Any]] | None = None,
    slice_f_manifest: Mapping[str, Any] | None = None,
    slice_f_decision: Mapping[str, Any] | None = None,
    projection_result: Mapping[str, Any] | None = None,
) -> str:
    validate_record(envelope, expected_schema="semantic-envelope-v1")
    rebuilt = build_envelope(
        envelope["complete_base"],
        envelope["complete_ordered_exceptions"],
        envelope["complete_authorization"],
        evidence_records=evidence_records,
        predecessor_records=predecessor_records,
        slice_f_manifest=slice_f_manifest,
        slice_f_decision=slice_f_decision,
        projection_result=projection_result,
    )
    if canonical_dumps(rebuilt) != canonical_dumps(dict(envelope)):
        raise AdmissionError("semantic envelope DAG/hash mismatch")
    return rebuilt["envelope_hash"]


def verify_development_scope(root: str | Path, envelope: Mapping[str, Any]) -> str:
    """Bind the Slice A development envelope to current approved repository bytes."""

    repository = Path(root).absolute()
    verify_pinned_documents(repository)
    digest = verify_envelope(envelope)
    verify_operation_scope(envelope, "audit-run")
    base = envelope["complete_base"]
    if base["authority_hashes"] != evidence_digest_map():
        raise AdmissionError("development base does not bind the complete pinned authority map")
    hashes = contract_file_hashes(repository)
    expected_contracts = {
        "interaction_hash": hashes["interaction-contract-v1.json"],
        "geometry_hash": hashes["geometry-contract-v1.json"],
        "balance_policy_hash": hashes["balance-policy-v1.json"],
        "proposal_policy_hash": hashes["run-contract-v1.json"],
    }
    for key, expected in expected_contracts.items():
        if base[key] != expected:
            raise AdmissionError(f"development base contract mismatch: {key}")
    lock = repository / "locks" / "conda-linux-64.explicit.txt"
    lock_hash = hashlib.sha256(read_regular_nofollow(lock, max_bytes=1 << 20)).hexdigest()
    if base["environment_lock_hash"] != lock_hash:
        raise AdmissionError("development base environment lock mismatch")
    return digest


def required_admission_type(operation: str, *, target: int | None = None, scope: str | None = None) -> str:
    if operation in {"catalog-snapshot", "cache-audit", "audit-run", "smoke-materialize"}:
        return "development-scope-v1"
    if operation == "cache-build" and scope == "sample":
        return "development-scope-v1"
    if operation in {"cache-build", "cache-resume"} and scope == "full":
        return "full-cache-v1"
    if operation in {"benchmark", "pilot-generate", "pilot-resume", "pilot-materialize"}:
        return "slice-f-v1"
    if operation in {"generate", "resume"} and target == 100_000:
        return "production-100k-v1"
    if operation in {"generate", "resume"} and target == 1_000_000:
        return "production-1m-v1"
    raise AdmissionError("operation/target/scope has no approved admission mapping")


def verify_operation_scope(
    envelope: Mapping[str, Any], operation: str, *, target: int | None = None, scope: str | None = None
) -> None:
    expected = required_admission_type(operation, target=target, scope=scope)
    actual = envelope["complete_authorization"]["admission_type"]
    if actual != expected:
        raise AdmissionError(f"operation requires {expected}, got {actual}")
    base_target = envelope["complete_base"].get("target_count")
    if target is not None and base_target != target:
        raise AdmissionError("authorization target does not match command target")


def operational_hash(record: Mapping[str, Any]) -> str:
    verify_operational_fields(record)
    validate_record(record, expected_schema="operational-admission-v1")
    payload = _bounded_canonical(record, OPERATIONAL_ADMISSION_CAP, "operational admission")
    return H("operational-admission-v1", Bytes(payload)).hex()


def verify_operational_admission(
    record: Mapping[str, Any],
    *,
    envelope_hash: str,
    authorization_hash_value: str,
    environment_lock_hash: str,
    cache_hash: str,
    run_root: str | Path,
) -> str:
    digest = operational_hash(record)
    expected = {
        "semantic_envelope_hash": envelope_hash,
        "semantic_authorization_hash": authorization_hash_value,
        "environment_lock_hash": environment_lock_hash,
        "cache_hash": cache_hash,
    }
    for key, value in expected.items():
        if record[key] != value:
            raise AdmissionError(f"operational admission {key} mismatch")
    root = Path(run_root).absolute()
    parent = root.parent
    try:
        parent_info = os.stat(parent, follow_symlinks=False)
        root_info = os.stat(root, follow_symlinks=False)
    except OSError as exc:
        raise AdmissionError("operational target root/parent is not available") from exc
    if not stat.S_ISDIR(parent_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise AdmissionError("operational target must be a no-follow directory")
    physical = {
        "parent_dev": parent_info.st_dev,
        "parent_ino": parent_info.st_ino,
        "root_leaf": root.name,
        "root_dev": root_info.st_dev,
        "root_ino": root_info.st_ino,
    }
    for key, value in physical.items():
        if record[key] != value:
            raise AdmissionError(f"operational admission physical binding mismatch: {key}")
    if len(record["affinity"]) < record["worker_count"]:
        raise AdmissionError("operational affinity does not cover all workers")
    if any(value != "1" for value in record["native_thread_env"].values()):
        raise AdmissionError("native thread settings must all equal one")
    return digest
