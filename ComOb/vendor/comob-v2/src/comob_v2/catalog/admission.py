"""Typed semantic/operational/execution authority for the one C1 schema probe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from comob_v2.catalog.confined_fs import configured_counter_shape
from comob_v2.catalog.models import (
    BLUEPRINT_DECISION_SHA256,
    C1_CODE_SCOPE_PATHS,
    DEFAULT_CAPS,
    LOGICAL_ROOT_ORDER,
    SLICE_B_R3_DECISION_SHA256,
    ProbeCaps,
    code_scope_hash,
    digest_bytes,
    load_source_policy,
    manifest_locator_digest,
    source_policy_hash,
    source_root_map_digest,
    typed_record_hash,
)
from comob_v2.contracts.admission import (
    SLICE_A_REQUIRED_EVIDENCE,
    operational_hash,
    verify_development_scope,
    verify_operation_scope,
)
from comob_v2.contracts.canonical_json import canonical_dumps, canonical_hash
from comob_v2.contracts.errors import AdmissionError, ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.schemas import validate_record


def source_probe_scope_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-scope-v1")
    return typed_record_hash("source-probe-scope-v1", record)


def source_probe_operational_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-operational-v1")
    return typed_record_hash("source-probe-operational-v1", record)


def execution_subject_hash(record: Mapping[str, Any]) -> str:
    core = dict(record)
    core.pop("subject_hash", None)
    return H("source-probe-execution-subject-v1", Bytes(canonical_dumps(core))).hex()


def source_probe_execution_manifest_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-execution-manifest-v1")
    expected = execution_subject_hash(record)
    if record["subject_hash"] != expected:
        raise IntegrityError("source probe execution subject hash mismatch")
    return typed_record_hash("source-probe-execution-manifest-v1", record)


def source_probe_execution_decision_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-execution-decision-v1")
    return typed_record_hash("source-probe-execution-decision-v1", record)


def source_probe_claim_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-claim-v1")
    return typed_record_hash("source-probe-claim-v1", record)


def source_probe_report_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-report-v1")
    return typed_record_hash("source-probe-report-v1", record)


def source_probe_ready_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-probe-ready-v1")
    return typed_record_hash("source-probe-ready-v1", record)


def control_instruction_entry_digest(entry: Mapping[str, Any]) -> bytes:
    required = {"path", "st_dev", "st_ino", "st_size", "sha256"}
    if set(entry) != required:
        raise ContractError("control-instruction entry fields are not closed")
    return H(
        "source-control-instruction-entry-v1",
        Bytes(str(entry["path"]).encode("utf-8", "strict")),
        U64(_u64(entry["st_dev"], "control st_dev")),
        U64(_u64(entry["st_ino"], "control st_ino")),
        U64(_u64(entry["st_size"], "control st_size")),
        Bytes(digest_bytes(entry["sha256"], "control sha256")),
    )


def control_instruction_set_hash(entries: Sequence[Mapping[str, Any]]) -> str:
    ordered = tuple(sorted(entries, key=lambda item: str(item["path"]).encode("utf-8")))
    paths = tuple(str(item["path"]).encode("utf-8") for item in ordered)
    if len(set(paths)) != len(paths):
        raise ContractError("duplicate control-instruction path")
    return H(
        "source-control-instruction-set-v1",
        U64(len(ordered)),
        Bytes(b"".join(control_instruction_entry_digest(item) for item in ordered)),
    ).hex()


def output_binding_hash(path: str, st_dev: int, st_ino: int) -> str:
    return H(
        "source-probe-output-binding-v1",
        Bytes(path.encode("utf-8", "strict")),
        U64(_u64(st_dev, "output st_dev")),
        U64(_u64(st_ino, "output st_ino")),
        Bytes(b"c1-schema-probe-v1"),
    ).hex()


def attempt_binding_hash(
    attempt_id: str,
    host_snapshot_hash: str,
    boot_id: str,
    pid_start_identity: str,
    generation_id: int,
) -> str:
    return H(
        "source-probe-attempt-binding-v1",
        Text(attempt_id),
        Text(host_snapshot_hash),
        Text(boot_id),
        Text(pid_start_identity),
        U64(_u64(generation_id, "probe generation")),
    ).hex()


def _u64(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= (1 << 64) - 1:
        raise ContractError(f"{label} must be uint64")
    return value


def _verify_review_pair(
    manifest: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    expected_subject: str,
    environment_lock_hash: str,
    authority_hashes: Mapping[str, str],
) -> tuple[str, str]:
    validate_record(manifest, expected_schema="scope-review-manifest-v1")
    validate_record(decision, expected_schema="scope-review-decision-v1")
    manifest_hash = canonical_hash(dict(manifest))
    decision_hash = canonical_hash(dict(decision))
    if manifest["review_scope"] != "SLICE_C_IMPLEMENTATION" or decision["review_scope"] != "SLICE_C_IMPLEMENTATION":
        raise AdmissionError("C1 implementation review pair has the wrong scope")
    if manifest["status"] != "PASS" or decision["status"] != "APPROVED":
        raise AdmissionError("C1 implementation review pair is not approved")
    if manifest["subject_hash"] != expected_subject:
        raise AdmissionError("C1 implementation review binds another code scope")
    if manifest["environment_lock_hash"] != environment_lock_hash:
        raise AdmissionError("C1 implementation review environment mismatch")
    if manifest["authority_hashes"] != dict(authority_hashes):
        raise AdmissionError("C1 implementation review authority mismatch")
    if decision["reviewed_manifest_hash"] != manifest_hash:
        raise AdmissionError("C1 implementation decision does not bind its manifest")
    if decision["reviewed_subject_hash"] != expected_subject:
        raise AdmissionError("C1 implementation decision subject mismatch")
    if decision["reviewed_environment_lock_hash"] != environment_lock_hash:
        raise AdmissionError("C1 implementation decision environment mismatch")
    if decision["reviewed_authority_hash"] != canonical_hash(dict(authority_hashes)):
        raise AdmissionError("C1 implementation decision authority mismatch")
    return manifest_hash, decision_hash


@dataclass(frozen=True, slots=True)
class ProbeAuthority:
    semantic_envelope_hash: str
    semantic_authorization_hash: str
    source_probe_scope_hash: str
    base_operational_hash: str
    probe_operational_hash: str
    execution_manifest_hash: str
    execution_decision_hash: str
    execution_subject_hash: str
    source_policy_hash: str
    manifest_sha256: str
    manifest_size: int
    source_root_map_hash: str
    manifest_locator_hash: str
    control_instruction_set_hash: str
    output_binding_hash: str
    attempt_binding_hash: str
    code_hash: str
    environment_lock_hash: str
    caps_hash: str
    expected_configured_open_calls: int
    expected_configured_object_count: int
    attempt_id: str

    def claim_record(self) -> dict[str, Any]:
        return {
            "schema": "source-probe-claim-v1",
            "status": "CLAIMED",
            "execution_manifest_hash": self.execution_manifest_hash,
            "execution_decision_hash": self.execution_decision_hash,
            "execution_subject_hash": self.execution_subject_hash,
            "semantic_envelope_hash": self.semantic_envelope_hash,
            "semantic_authorization_hash": self.semantic_authorization_hash,
            "source_probe_scope_hash": self.source_probe_scope_hash,
            "base_operational_hash": self.base_operational_hash,
            "probe_operational_hash": self.probe_operational_hash,
            "source_policy_hash": self.source_policy_hash,
            "source_root_map_hash": self.source_root_map_hash,
            "manifest_locator_hash": self.manifest_locator_hash,
            "control_instruction_set_hash": self.control_instruction_set_hash,
            "output_binding_hash": self.output_binding_hash,
            "attempt_binding_hash": self.attempt_binding_hash,
            "code_hash": self.code_hash,
            "environment_lock_hash": self.environment_lock_hash,
            "caps_hash": self.caps_hash,
            "attempt_id": self.attempt_id,
        }

    def ready_bindings(self) -> dict[str, str]:
        claim = self.claim_record()
        return {
            "claim_hash": source_probe_claim_hash(claim),
            "execution_manifest_hash": self.execution_manifest_hash,
            "execution_decision_hash": self.execution_decision_hash,
            "execution_subject_hash": self.execution_subject_hash,
            "semantic_envelope_hash": self.semantic_envelope_hash,
            "semantic_authorization_hash": self.semantic_authorization_hash,
            "source_probe_scope_hash": self.source_probe_scope_hash,
            "base_operational_hash": self.base_operational_hash,
            "probe_operational_hash": self.probe_operational_hash,
            "source_policy_hash": self.source_policy_hash,
            "source_root_map_hash": self.source_root_map_hash,
            "manifest_locator_hash": self.manifest_locator_hash,
            "control_instruction_set_hash": self.control_instruction_set_hash,
            "output_binding_hash": self.output_binding_hash,
            "attempt_binding_hash": self.attempt_binding_hash,
            "code_hash": self.code_hash,
            "environment_lock_hash": self.environment_lock_hash,
            "caps_hash": self.caps_hash,
            "attempt_id": self.attempt_id,
        }


def verify_probe_authority(
    *,
    repository_root: str,
    semantic_envelope: Mapping[str, Any],
    source_policy: Mapping[str, Any],
    source_root_map: Mapping[str, Any],
    probe_scope: Mapping[str, Any],
    implementation_manifest: Mapping[str, Any],
    implementation_decision: Mapping[str, Any],
    base_operational: Mapping[str, Any],
    probe_operational: Mapping[str, Any],
    execution_manifest: Mapping[str, Any],
    execution_decision: Mapping[str, Any],
    expected_execution_decision_sha256: str,
    control_instruction_paths: Sequence[str] = (),
    caps: ProbeCaps = DEFAULT_CAPS,
) -> ProbeAuthority:
    # Pure canonical/typed checks precede every physical target/source check.
    envelope_hash = verify_development_scope(repository_root, semantic_envelope)
    verify_operation_scope(semantic_envelope, "catalog-snapshot")
    base = semantic_envelope["complete_base"]
    authorization = semantic_envelope["complete_authorization"]
    code_hash = probe_scope.get("code_hash")
    if not isinstance(code_hash, str):
        raise AdmissionError("probe scope has no code hash")
    actual_code_hash = code_scope_hash(repository_root, C1_CODE_SCOPE_PATHS)
    if code_hash != actual_code_hash:
        raise AdmissionError("probe scope code hash differs from the current C1 code scope")
    impl_manifest_hash, impl_decision_hash = _verify_review_pair(
        implementation_manifest,
        implementation_decision,
        expected_subject=code_hash,
        environment_lock_hash=base["environment_lock_hash"],
        authority_hashes=base["authority_hashes"],
    )
    policy_hash = source_policy_hash(source_policy)
    pinned_policy = load_source_policy(
        Path(repository_root) / "configs/sources/source-policy-v1.json"
    )
    if canonical_dumps(dict(source_policy)) != canonical_dumps(pinned_policy):
        raise AdmissionError("source policy differs from the reviewed repository policy")
    scope_hash = source_probe_scope_hash(probe_scope)
    if probe_scope["implementation_manifest_hash"] != impl_manifest_hash or probe_scope["implementation_decision_hash"] != impl_decision_hash:
        raise AdmissionError("probe scope implementation review binding mismatch")
    if probe_scope["environment_lock_hash"] != base["environment_lock_hash"]:
        raise AdmissionError("probe scope environment mismatch")
    if probe_scope["source_policy_hash"] != policy_hash:
        raise AdmissionError("probe scope policy mismatch")
    if tuple(probe_scope["logical_source_order"]) != LOGICAL_ROOT_ORDER or probe_scope["caps"] != caps.record():
        raise AdmissionError("probe scope logical roots/caps mismatch")
    if tuple(source_policy["logical_source_order"]) != LOGICAL_ROOT_ORDER:
        raise AdmissionError("source policy logical root order mismatch")
    required_evidence = set(SLICE_A_REQUIRED_EVIDENCE) | {
        SLICE_B_R3_DECISION_SHA256,
        BLUEPRINT_DECISION_SHA256,
        impl_manifest_hash,
        impl_decision_hash,
        scope_hash,
    }
    actual_evidence = set(authorization["semantic_review_evidence_hashes"])
    if actual_evidence != required_evidence:
        raise AdmissionError("development scope lacks the exact C1 evidence set")

    base_op_hash = operational_hash(base_operational)
    if base_operational["semantic_envelope_hash"] != envelope_hash or base_operational["semantic_authorization_hash"] != semantic_envelope["authorization_hash"]:
        raise AdmissionError("base operational record binds another semantic authority")
    if base_operational["code_hash"] != code_hash or base_operational["environment_lock_hash"] != base["environment_lock_hash"]:
        raise AdmissionError("base operational code/environment mismatch")
    if base_operational["worker_count"] != 1:
        raise AdmissionError("schema probe base operational worker_count must be one")

    root_map_hash = source_root_map_digest(source_root_map).hex()
    manifest_hash = manifest_locator_digest(source_root_map["manifest"]).hex()
    if len(control_instruction_paths) > 64:
        raise AdmissionError("source control instruction count cap exceeded")
    control_path_bytes = tuple(path.encode("utf-8", "strict") for path in control_instruction_paths)
    if len(set(control_path_bytes)) != len(control_path_bytes):
        raise AdmissionError("duplicate source control instruction path")
    expected_configured_opens, expected_configured_objects = configured_counter_shape(
        (
            *tuple(control_instruction_paths),
            *(entry["path"] for entry in source_root_map["roots"]),
            source_root_map["manifest"]["path"],
        ),
        caps,
    )
    if source_root_map["manifest"]["st_size"] != source_policy["manifest_size"]:
        raise AdmissionError("root-map manifest size differs from source policy")
    if source_root_map["manifest"]["sha256"] != source_policy["manifest_sha256"]:
        raise AdmissionError("root-map manifest digest differs from source policy")
    probe_op_hash = source_probe_operational_hash(probe_operational)
    expected_probe_values = {
        "source_probe_scope_hash": scope_hash,
        "base_operational_hash": base_op_hash,
        "source_root_map_hash": root_map_hash,
        "manifest_locator_hash": manifest_hash,
        "caps_hash": caps.digest(),
        "attempt_id": base_operational["attempt_id"],
    }
    for key, expected in expected_probe_values.items():
        if probe_operational[key] != expected:
            raise AdmissionError(f"probe operational binding mismatch: {key}")
    expected_attempt_binding = attempt_binding_hash(
        base_operational["attempt_id"],
        base_operational["host_snapshot_hash"],
        base_operational["boot_id"],
        base_operational["pid_start_identity"],
        base_operational["generation_id"],
    )
    if probe_operational["attempt_binding_hash"] != expected_attempt_binding:
        raise AdmissionError("probe operational attempt binding mismatch")

    manifest_digest = source_probe_execution_manifest_hash(execution_manifest)
    subject_digest = execution_manifest["subject_hash"]
    execution_expected = {
        "blueprint_decision_hash": BLUEPRINT_DECISION_SHA256,
        "implementation_manifest_hash": impl_manifest_hash,
        "implementation_decision_hash": impl_decision_hash,
        "semantic_envelope_hash": envelope_hash,
        "semantic_authorization_hash": semantic_envelope["authorization_hash"],
        "source_probe_scope_hash": scope_hash,
        "base_operational_hash": base_op_hash,
        "probe_operational_hash": probe_op_hash,
        "source_policy_hash": policy_hash,
        "source_root_map_hash": root_map_hash,
        "manifest_locator_hash": manifest_hash,
        "control_instruction_set_hash": probe_operational["control_instruction_set_hash"],
        "output_binding_hash": probe_operational["output_binding_hash"],
        "attempt_binding_hash": probe_operational["attempt_binding_hash"],
        "code_hash": code_hash,
        "environment_lock_hash": base["environment_lock_hash"],
        "caps_hash": caps.digest(),
        "attempt_id": base_operational["attempt_id"],
    }
    for key, expected in execution_expected.items():
        if execution_manifest[key] != expected:
            raise AdmissionError(f"execution manifest binding mismatch: {key}")

    decision_digest = source_probe_execution_decision_hash(execution_decision)
    if decision_digest != expected_execution_decision_sha256:
        raise AdmissionError("execution decision differs from external expected digest")
    if execution_decision["reviewed_manifest_hash"] != manifest_digest or execution_decision["reviewed_subject_hash"] != subject_digest:
        raise AdmissionError("execution decision does not bind exact manifest/subject")

    return ProbeAuthority(
        semantic_envelope_hash=envelope_hash,
        semantic_authorization_hash=semantic_envelope["authorization_hash"],
        source_probe_scope_hash=scope_hash,
        base_operational_hash=base_op_hash,
        probe_operational_hash=probe_op_hash,
        execution_manifest_hash=manifest_digest,
        execution_decision_hash=decision_digest,
        execution_subject_hash=subject_digest,
        source_policy_hash=policy_hash,
        manifest_sha256=source_policy["manifest_sha256"],
        manifest_size=source_policy["manifest_size"],
        source_root_map_hash=root_map_hash,
        manifest_locator_hash=manifest_hash,
        control_instruction_set_hash=probe_operational["control_instruction_set_hash"],
        output_binding_hash=probe_operational["output_binding_hash"],
        attempt_binding_hash=probe_operational["attempt_binding_hash"],
        code_hash=code_hash,
        environment_lock_hash=base["environment_lock_hash"],
        caps_hash=caps.digest(),
        expected_configured_open_calls=expected_configured_opens,
        expected_configured_object_count=expected_configured_objects,
        attempt_id=base_operational["attempt_id"],
    )
