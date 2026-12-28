"""Append-only in-memory contract for balance projection publication order."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from typing import Any, Final

from comob_v2.audit.gate_authority import (
    StorageMetrics,
    derive_storage_metrics,
    eligibility_authority_sha256,
)
from comob_v2.audit.gate_raw import (
    POPULATION_SCOPES,
    RawGateMetrics,
    RawPopulation,
    validate_gate_raw_evidence,
)
from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.balance_policy import (
    evaluate_duplicate_gates,
    source_balance_pass,
)
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.schemas import validate_record

PROJECTION_ORDER: Final[tuple[tuple[int, str], ...]] = (
    (100_000, "a"),
    (100_000, "b"),
    (1_000_000, "a"),
    (1_000_000, "b"),
)
REQUIRED_POPULATION_SCOPES: Final[tuple[str, ...]] = POPULATION_SCOPES


def record_hash(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_dumps(dict(record))).hexdigest()


def terminal_status_vectors_hash(vectors: Mapping[str, Any]) -> str:
    return H("pilot-terminal-status-vectors-v1", Bytes(canonical_dumps(dict(vectors)))).hex()


def gate_evaluation_root(
    evaluation: Mapping[str, Any], *, target: int, phase: str
) -> str:
    """Bind a typed gate evaluation to its scale and measured/projected phase."""

    body = dict(evaluation)
    if "evidence_root" not in body:
        raise ContractError("gate evaluation has no evidence_root field")
    body.pop("evidence_root")
    return H(
        "balance-gate-evaluation-v1",
        Text(phase),
        U64(target),
        Bytes(canonical_dumps(body)),
    ).hex()


def _project_terminal_vector(vector: list[Mapping[str, Any]], quota: int, cap: int) -> tuple[int, int]:
    valid_positions = [index for index, item in enumerate(vector) if item["kind"] == "valid_candidate"]
    if not valid_positions:
        return 0, cap
    valid_per_cycle = len(valid_positions)
    completed_cycles, remaining = divmod(quota - 1, valid_per_cycle)
    proposals_to_fill = completed_cycles * len(vector) + valid_positions[remaining] + 1
    if proposals_to_fill <= cap:
        return quota, proposals_to_fill
    cap_cycles, cap_remainder = divmod(cap, len(vector))
    accepted = cap_cycles * valid_per_cycle + sum(position < cap_remainder for position in valid_positions)
    return accepted, cap


def _require_nonzero_hash(value: str, label: str) -> None:
    if value == "0" * 64:
        raise IntegrityError(f"{label} is an unresolved zero digest")


def _validate_population_row(row: Mapping[str, Any], raw: RawPopulation) -> bool:
    expected = {
        "eligible": raw.eligible,
        "slots": raw.slots,
        "unique_used": raw.unique_used,
        "reuse_ratio": raw.reuse_ratio,
        "p99_reuse": raw.p99_reuse,
        "maximum_reuse": raw.maximum_reuse,
        "gini": {"num": raw.gini.numerator, "den": raw.gini.denominator},
        "counts_root": raw.counts_root,
        "status": "PASS" if raw.passed else "FAIL",
    }
    for key, value in expected.items():
        if row[key] != value:
            raise IntegrityError(f"population aggregate is not derived from raw count bytes: {key}")
    return raw.passed


def _validate_arity_counts(
    arity_counts: Mapping[str, Mapping[str, int]],
    category_counts: Mapping[str, int],
) -> None:
    allowed = {
        "leaning": {"2"},
        "stacking": {"2", "3", "4", "5"},
        "containing": {"2", "3", "4", "5"},
        "touching": {"2"},
        "piled": {"3", "4", "5"},
    }
    for category, rows in arity_counts.items():
        if sum(rows.values()) != category_counts[category]:
            raise IntegrityError("manifest arity rows do not sum to category counts")
        if any(value and arity not in allowed[category] for arity, value in rows.items()):
            raise IntegrityError("manifest has an impossible category/arity count")


def _resolve_record(
    digest: str,
    records: Mapping[str, Mapping[str, Any]] | None,
    *,
    schema: str,
) -> Mapping[str, Any]:
    _require_nonzero_hash(digest, f"{schema} digest")
    if records is None or digest not in records:
        raise IntegrityError(f"unresolved canonical evidence record: {schema}")
    record = records[digest]
    validate_record(record, expected_schema=schema)
    if record_hash(record) != digest:
        raise IntegrityError(f"canonical evidence lookup/hash alias: {schema}")
    return record


def _resolve_context_record(
    key: tuple[Any, ...],
    expected_digest: str,
    records: Mapping[tuple[Any, ...], Mapping[str, Any]] | None,
    *,
    schema: str,
) -> Mapping[str, Any]:
    _require_nonzero_hash(expected_digest, f"{schema} digest")
    if records is None or key not in records:
        raise IntegrityError(f"unresolved contextual authority record: {schema}")
    record = records[key]
    validate_record(record, expected_schema=schema)
    if record_hash(record) != expected_digest:
        raise IntegrityError(f"subject-selected {schema} differs from resolver result")
    return record


def _validate_gate_evaluation(
    evaluation: Mapping[str, Any],
    *,
    target: int,
    required_scopes: list[str],
    required_sources: list[str],
    raw_metrics: RawGateMetrics,
    storage_record: Mapping[str, Any],
    derived_storage: StorageMetrics,
) -> bool:
    _require_nonzero_hash(evaluation["evidence_root"], "balance gate evidence root")
    population_rows = evaluation["population_rows"]
    if [row["scope_id"] for row in population_rows] != required_scopes:
        raise IntegrityError("balance gate population rows do not exactly cover definition scopes")
    population_by_scope = {row["scope_id"]: row for row in population_rows}
    passed_rows = [
        _validate_population_row(row, raw_metrics.populations[row["scope_id"]])
        for row in population_rows
    ]

    expected_source_keys = [
        (scope_id, source_id)
        for scope_id in required_scopes
        for source_id in required_sources
    ]
    source_rows = evaluation["source_rows"]
    if [(row["scope_id"], row["source_id"]) for row in source_rows] != expected_source_keys:
        raise IntegrityError("source gate rows do not exactly cover definition scope/source pairs")
    for scope_id in required_scopes:
        population = population_by_scope[scope_id]
        raw_population = raw_metrics.populations[scope_id]
        scoped_rows = [row for row in source_rows if row["scope_id"] == scope_id]
        if sum(row["source_eligible"] for row in scoped_rows) != population["eligible"]:
            raise IntegrityError("source eligible counts do not partition their population")
        if sum(row["source_slots"] for row in scoped_rows) != population["slots"]:
            raise IntegrityError("source slot counts do not partition their population")
        for source_index, row in enumerate(scoped_rows):
            if row["eligible"] != population["eligible"] or row["slots"] != population["slots"]:
                raise IntegrityError("source gate row does not bind its population totals")
            expected_raw = {
                "source_eligible": raw_population.source_eligible[source_index],
                "source_slots": raw_population.source_slots[source_index],
                "counts_root": raw_population.source_roots[source_index],
            }
            for key, value in expected_raw.items():
                if row[key] != value:
                    raise IntegrityError(f"source aggregate is not derived from raw count bytes: {key}")
            if row["slots"] == 0:
                passed, interval = False, (0, 0)
            else:
                passed, interval = source_balance_pass(
                    eligible=row["eligible"],
                    source_eligible=row["source_eligible"],
                    slots=row["slots"],
                    source_slots=row["source_slots"],
                )
            if list(interval) != row["certified_interval"]:
                raise IntegrityError("source gate certified interval is not the exact policy interval")
            if row["status"] != ("PASS" if passed else "FAIL"):
                raise IntegrityError("source gate status does not match its exact counts")
            passed_rows.append(passed)

    duplicate = evaluation["duplicate_metrics"]
    raw_duplicate = raw_metrics.duplicates
    duplicate_expected = {
        "target_scenes": raw_duplicate.target_scenes,
        "unique_unordered_sets": raw_duplicate.unique_unordered_sets,
        "pair_occurrences": raw_duplicate.pair_occurrences,
        "unique_pair_keys": raw_duplicate.unique_pair_keys,
        "maximum_pair_multiplicity": raw_duplicate.maximum_pair_multiplicity,
        "identical_full_recipe_duplicates": raw_duplicate.identical_full_recipe_duplicates,
        "set_keys_root": raw_duplicate.set_keys_root,
        "pair_keys_root": raw_duplicate.pair_keys_root,
        "recipe_keys_root": raw_duplicate.recipe_keys_root,
    }
    for key, value in duplicate_expected.items():
        if duplicate[key] != value:
            raise IntegrityError(f"duplicate aggregate is not derived from raw scene bytes: {key}")
    if raw_duplicate.target_scenes == 0:
        duplicates_pass = False
    else:
        duplicate_results = evaluate_duplicate_gates(
            target_scenes=raw_duplicate.target_scenes,
            unique_unordered_sets=raw_duplicate.unique_unordered_sets,
            pair_occurrences=raw_duplicate.pair_occurrences,
            unique_pair_keys=raw_duplicate.unique_pair_keys,
            observed_max_pair_multiplicity=raw_duplicate.maximum_pair_multiplicity,
            identical_full_recipe_duplicates=raw_duplicate.identical_full_recipe_duplicates,
        )
        duplicates_pass = all(duplicate_results.values())
    if duplicate["status"] != ("PASS" if duplicates_pass else "FAIL"):
        raise IntegrityError("duplicate gate status does not match exact duplicate counts")
    passed_rows.append(duplicates_pass)

    storage = evaluation["storage_metrics"]
    derived_values = {
        "projected_output_bytes": derived_storage.projected_output_bytes,
        "output_cap_bytes": derived_storage.output_cap_bytes,
        "observed_free_bytes": derived_storage.observed_free_bytes,
        "required_free_bytes": derived_storage.required_free_bytes,
        "status": derived_storage.status,
    }
    if any(storage_record[key] != value for key, value in derived_values.items()):
        raise IntegrityError("storage projection is not derived from reservation operands")
    storage_expected = {
        **derived_values,
        "storage_evidence_hash": storage_record["storage_evidence_hash"],
    }
    if any(storage[key] != value for key, value in storage_expected.items()):
        raise IntegrityError("storage aggregate does not equal its resolved projection record")
    _require_nonzero_hash(storage["storage_evidence_hash"], "storage gate evidence hash")
    storage_pass = derived_storage.status == "PASS"
    passed_rows.append(storage_pass)
    return all(passed_rows)


def _validate_gate_evidence(
    evidence: Mapping[str, Any],
    definition: Mapping[str, Any],
    pilot_binding: Mapping[str, Any],
    projections: list[Mapping[str, Any]],
    evidence_records: Mapping[str, Mapping[str, Any]] | None,
    evidence_blobs: Mapping[str, bytes] | None,
    eligibility_authorities: Mapping[tuple[str, str, int], bytes] | None,
    scene_authorities: Mapping[tuple[Any, ...], Mapping[str, Any]] | None,
    storage_authorities: Mapping[tuple[Any, ...], Mapping[str, Any]] | None,
) -> bool:
    required_scopes = list(definition["required_population_scope_ids"])
    required_sources = list(definition["required_source_ids"])
    passed: list[bool] = []
    definition_hash = record_hash(definition)
    eligibility_hash = definition["eligibility_authority_sha256"]
    _require_nonzero_hash(eligibility_hash, "eligibility authority SHA-256")
    eligibility_key = (
        definition["cache_hash"],
        definition["source_snapshot_hash"],
        definition["catalog_asset_count"],
    )
    if eligibility_authorities is None or eligibility_key not in eligibility_authorities:
        raise IntegrityError("unresolved contextual catalog eligibility authority")
    eligibility_data = eligibility_authorities[eligibility_key]
    if eligibility_authority_sha256(eligibility_data) != eligibility_hash:
        raise IntegrityError(
            "definition-selected eligibility authority differs from the catalog resolver"
        )
    evaluations = (
        ("measured_1000", "measured", 1_000, pilot_binding["measured_1k_manifest_hash"], None),
        ("measured_5000", "measured", 5_000, pilot_binding["measured_5k_manifest_hash"], None),
        ("projected_100000", "projected", 100_000, record_hash(projections[0]), projections[0]),
        ("projected_1000000", "projected", 1_000_000, record_hash(projections[2]), projections[2]),
    )
    for key, phase, target, expected_subject_hash, projected_subject in evaluations:
        evaluation = evidence[key]
        _require_nonzero_hash(evaluation["evidence_root"], "balance gate evidence root")
        expected_root = gate_evaluation_root(evaluation, target=target, phase=phase)
        if evaluation["evidence_root"] != expected_root:
            raise IntegrityError("gate evaluation root does not bind its typed rows/scale/phase")
        if evaluation["subject_manifest_hash"] != expected_subject_hash:
            raise IntegrityError("gate evaluation does not bind its exact measured/projected manifest")
        if projected_subject is None:
            subject = _resolve_record(
                expected_subject_hash,
                evidence_records,
                schema="balance-measured-manifest-v1",
            )
        else:
            subject = projected_subject
        if subject["definition_hash"] != definition_hash or subject["target"] != target:
            raise IntegrityError("gate subject manifest prerequisite mismatch")
        if subject["raw_gate_evidence_sha256"] != evaluation["raw_gate_evidence_sha256"]:
            raise IntegrityError("gate subject manifest does not bind the raw evidence bytes")
        _validate_arity_counts(subject["arity_counts"], subject["category_counts"])
        raw_hash = evaluation["raw_gate_evidence_sha256"]
        _require_nonzero_hash(raw_hash, "raw balance evidence SHA-256")
        if evidence_blobs is None or raw_hash not in evidence_blobs:
            raise IntegrityError("unresolved raw balance evidence bytes")
        raw_metrics = validate_gate_raw_evidence(
            evidence_blobs[raw_hash],
            expected_sha256=raw_hash,
            expected_phase=phase,
            expected_target=target,
            expected_definition_hash=definition_hash,
            expected_catalog_hash=definition["cache_hash"],
            expected_catalog_asset_count=definition["catalog_asset_count"],
            expected_eligibility_authority_hash=eligibility_hash,
            expected_source_snapshot_hash=definition["source_snapshot_hash"],
            eligibility_authority_data=eligibility_data,
        )
        if dict(raw_metrics.category_counts) != subject["category_counts"]:
            raise IntegrityError("raw category totals do not equal the subject manifest")
        if {name: dict(rows) for name, rows in raw_metrics.arity_counts.items()} != subject["arity_counts"]:
            raise IntegrityError("raw role/arity slots do not equal the subject manifest")
        if subject["accepted_scene_rows_root"] != raw_metrics.scene_rows_root:
            raise IntegrityError("subject scene-row root does not equal the resolved raw rows")
        expected_authority_kind = (
            "committed-tree-scan" if phase == "measured"
            else "deterministic-projection-scan"
        )
        expected_authority_subject = (
            subject["committed_tree_hash"] if phase == "measured"
            else subject["pilot_binding_hash"]
        )
        scene_authority = _resolve_context_record(
            (phase, target, expected_authority_subject),
            subject["scene_authority_hash"],
            scene_authorities,
            schema="balance-scene-authority-v1",
        )
        scene_binding = (
            scene_authority["definition_hash"], scene_authority["phase"],
            scene_authority["target"], scene_authority["authority_kind"],
            scene_authority["authority_subject_hash"],
            scene_authority["raw_gate_evidence_sha256"],
            scene_authority["accepted_scene_count"],
            scene_authority["accepted_scene_rows_root"],
        )
        if scene_binding != (
            definition_hash, phase, target, expected_authority_kind,
            expected_authority_subject, raw_hash,
            raw_metrics.duplicates.target_scenes, raw_metrics.scene_rows_root,
        ):
            raise IntegrityError("resolved scene authority does not bind the exact committed rows")

        storage_evidence_hash = subject["storage_evidence_hash"]
        storage_evidence = _resolve_context_record(
            (definition_hash, phase, target, raw_hash),
            storage_evidence_hash,
            storage_authorities,
            schema="balance-storage-evidence-v1",
        )
        if (
            storage_evidence["definition_hash"], storage_evidence["phase"],
            storage_evidence["target"], storage_evidence["raw_gate_evidence_sha256"],
        ) != (definition_hash, phase, target, raw_hash):
            raise IntegrityError("storage evidence is not definition/target/raw bound")
        derived_storage = derive_storage_metrics(
            storage_evidence,
            required_free_floor_bytes=definition["storage_free_floor_bytes"],
            cache_output_cap_bytes=definition["cache_output_cap_bytes"],
        )
        storage_hash = evaluation["storage_projection_hash"]
        storage_record = _resolve_record(
            storage_hash,
            evidence_records,
            schema="balance-storage-projection-v1",
        )
        storage_binding = (
            storage_record["definition_hash"], storage_record["phase"], storage_record["target"],
            storage_record["subject_manifest_hash"], storage_record["raw_gate_evidence_sha256"],
        )
        if storage_binding != (definition_hash, phase, target, expected_subject_hash, raw_hash):
            raise IntegrityError("storage projection is not target/subject/raw-evidence bound")
        if storage_record["storage_evidence_hash"] != storage_evidence_hash:
            raise IntegrityError("storage projection does not use the subject-pinned reservation")
        passed.append(
            _validate_gate_evaluation(
                evaluation,
                target=target,
                required_scopes=required_scopes,
                required_sources=required_sources,
                raw_metrics=raw_metrics,
                storage_record=storage_record,
                derived_storage=derived_storage,
            )
        )
    return all(passed)


@dataclass(slots=True)
class ProjectionPublicationChain:
    """Validates the only legal definition-to-result visibility sequence.

    Slice A freezes this interface.  Slice F supplies the durable publication
    adapter and scheduler dry-run implementation after their own review gates.
    """

    definition: dict[str, Any] | None = None
    pilot_binding: dict[str, Any] | None = None
    projections: list[dict[str, Any]] = field(default_factory=list)
    gate_report: dict[str, Any] | None = None
    result: dict[str, Any] | None = None

    def append(
        self,
        record: Mapping[str, Any],
        *,
        repeat_label: str | None = None,
        evidence_records: Mapping[str, Mapping[str, Any]] | None = None,
        evidence_blobs: Mapping[str, bytes] | None = None,
        eligibility_authorities: Mapping[tuple[str, str, int], bytes] | None = None,
        scene_authorities: Mapping[tuple[Any, ...], Mapping[str, Any]] | None = None,
        storage_authorities: Mapping[tuple[Any, ...], Mapping[str, Any]] | None = None,
    ) -> str:
        if self.result is not None:
            raise ContractError("result.json is final and the chain is closed")
        schema = record.get("schema")
        validate_record(record)
        copied = deepcopy(dict(record))
        digest = record_hash(copied)
        if self.definition is None:
            if repeat_label is not None:
                raise ContractError("repeat labels apply only to projection paths")
            if schema != "balance-projection-definition-v1":
                raise ContractError("projection definition must be published first")
            self.definition = copied
            return digest
        definition_hash = record_hash(self.definition)
        if self.pilot_binding is None:
            if repeat_label is not None:
                raise ContractError("repeat labels apply only to projection paths")
            if schema != "pilot-binding-v1" or record.get("definition_hash") != definition_hash:
                raise IntegrityError("pilot binding does not follow/bind the definition")
            if record["winner_first_evidence_manifest_hash"] == record["winner_repeat_evidence_manifest_hash"]:
                raise IntegrityError("pilot binding requires two independent winner evidence manifests")
            if record["terminal_status_vectors_hash"] != terminal_status_vectors_hash(
                record["terminal_status_vectors"]
            ):
                raise IntegrityError("pilot terminal-status vector hash mismatch")
            self.pilot_binding = copied
            return digest
        binding_hash = record_hash(self.pilot_binding)
        if len(self.projections) < 4:
            expected_target, expected_repeat = PROJECTION_ORDER[len(self.projections)]
            if schema != "projection-manifest-v1":
                raise ContractError("all four projection manifests precede the gate report")
            if (record.get("target"), repeat_label) != (expected_target, expected_repeat):
                raise ContractError("projection manifest order is not 100K/a,b then 1M/a,b")
            if record.get("definition_hash") != definition_hash or record.get("pilot_binding_hash") != binding_hash:
                raise IntegrityError("projection manifest prerequisite hash mismatch")
            suffix = "100k" if expected_target == 100_000 else "1m"
            expected_seed = self.definition[f"target_{suffix}_seed"]
            quotas = self.definition[f"category_quotas_{suffix}"]
            if record["active_run_seed"] != expected_seed:
                raise IntegrityError("projection active_run_seed is not the approved target seed")
            if any(record[field][category] != 0 for field in ("starting_category_counts", "starting_proposal_counts") for category in quotas):
                raise IntegrityError("projection must begin from zero category/proposal counters")
            caps = {category: self.definition["proposal_cap_multiplier"] * quota for category, quota in quotas.items()}
            if record["proposal_caps"] != caps:
                raise IntegrityError("projection proposal caps do not equal 20 * target category quota")
            if record["terminal_status_vectors_hash"] != self.pilot_binding["terminal_status_vectors_hash"]:
                raise IntegrityError("projection uses terminal vectors outside the pilot binding")
            expected_counts: dict[str, int] = {}
            expected_proposals: dict[str, int] = {}
            for category, quota in quotas.items():
                count, proposals = _project_terminal_vector(
                    self.pilot_binding["terminal_status_vectors"][category], quota, caps[category]
                )
                expected_counts[category] = count
                expected_proposals[category] = proposals
            if record["category_counts"] != expected_counts or record["proposal_counts"] != expected_proposals:
                raise IntegrityError("projection counts do not match the frozen cyclic terminal-status algorithm")
            expected_status = "PASS" if expected_counts == quotas else "CAPACITY_FAILURE"
            if record["status"] != expected_status:
                raise IntegrityError("projection status does not match deterministic quota completion")
            if expected_repeat == "b" and canonical_dumps(copied) != canonical_dumps(self.projections[-1]):
                raise IntegrityError("the two canonical projection manifest bytes for a target must be identical")
            self.projections.append(copied)
            return digest
        if repeat_label is not None:
            raise ContractError("repeat labels apply only to projection paths")
        projection_hashes = [record_hash(item) for item in self.projections]
        if self.gate_report is None:
            if schema != "projection-gate-report-v1":
                raise ContractError("gate report must follow exactly four projections")
            if record.get("ordered_projection_hashes") != projection_hashes:
                raise IntegrityError("gate report does not bind the ordered projections")
            if record.get("definition_hash") != definition_hash or record.get("pilot_binding_hash") != binding_hash:
                raise IntegrityError("gate report prerequisite hash mismatch")
            capacity_pass = all(item["status"] == "PASS" for item in self.projections)
            noncapacity_pass = _validate_gate_evidence(
                record["gate_evidence"],
                self.definition,
                self.pilot_binding,
                self.projections,
                evidence_records,
                evidence_blobs,
                eligibility_authorities,
                scene_authorities,
                storage_authorities,
            )
            derived_all_gates_pass = capacity_pass and noncapacity_pass
            if record.get("all_gates_pass") is not derived_all_gates_pass:
                raise IntegrityError("gate state does not equal the status derived from bound projections")
            self.gate_report = copied
            return digest
        if schema != "balance-projection-result-v1":
            raise ContractError("result.json must be the sole last completion record")
        expected = {
            "definition_hash": definition_hash,
            "pilot_binding_hash": binding_hash,
            "projection_100k_a_hash": projection_hashes[0],
            "projection_100k_b_hash": projection_hashes[1],
            "projection_1m_a_hash": projection_hashes[2],
            "projection_1m_b_hash": projection_hashes[3],
            "gate_report_hash": record_hash(self.gate_report),
        }
        for key, value in expected.items():
            if record.get(key) != value:
                raise IntegrityError(f"result prerequisite mismatch: {key}")
        if record.get("status") == "PASS" and not self.gate_report.get("all_gates_pass"):
            raise IntegrityError("PASS result cannot follow a failed gate report")
        self.result = copied
        return digest

    @property
    def complete(self) -> bool:
        return self.result is not None
