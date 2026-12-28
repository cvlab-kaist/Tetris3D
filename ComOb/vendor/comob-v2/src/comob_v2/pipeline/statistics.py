"""Fail-closed full-corpus tag snapshots, statistics, and reuse projections."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Iterable

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.pipeline.tagging import _implementation_sha256, _verify_run_identity
from comob_v2.pipeline.membership import (
    validate_production_membership_against_catalog,
)
from comob_v2.tags.contract import TAG_ORDER, load_tag_contract
from comob_v2.tags.general import (
    GENERAL_ROLE_CONTRACT_PATH,
    GRID_DENOMINATOR,
    general_envelope_id,
    load_general_role_contract,
)
from comob_v2.tags.projection import project_role_pools, verify_projection_golden
from comob_v2.tags.surface_cavity import (
    GRID_SIZE as SURFACE_CAVITY_GRID_SIZE,
    READINESS_FLOOR_DEPTH_FRACTION,
    READINESS_RADIUS_CAP,
    READINESS_RADIUS_FRACTION,
    READINESS_TOLERANCE,
    surface_cavity_contract_sha256,
)


GENERAL_TAG = "general_rigid"
SURFACE_CANDIDATE_TAG = "surface_cavity_candidate"
CAVITY_READY_TAG = "cavity_simulation_ready"
STAT_TAG_ORDER = (*TAG_ORDER, GENERAL_TAG, SURFACE_CANDIDATE_TAG, CAVITY_READY_TAG)
_GENERAL_ROLE_CONTRACT = load_general_role_contract()
CATEGORY_ROLES = {
    category: {
        role: {
            "all_of": tuple(expression["all_of"]),
            "any_of": tuple(expression["any_of"]),
        }
        for role, expression in roles.items()
    }
    for category, roles in _GENERAL_ROLE_CONTRACT["category_roles"].items()
}


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_object(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    if not payload.endswith(b"\n") or payload.endswith(b"\n\n"):
        raise ContractError(f"{path.name} must end in exactly one LF")
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{path.name} is not valid JSON") from exc
    if not isinstance(value, dict) or canonical_dumps(value) + b"\n" != payload:
        raise ContractError(f"{path.name} is not canonical JSON")
    return value


def _iter_canonical_jsonl(path: Path):
    with path.open("rb") as stream:
        for ordinal, line in enumerate(stream):
            if not line.endswith(b"\n") or line == b"\n":
                raise ContractError(f"{path.name} has invalid JSONL framing at {ordinal}")
            raw = line[:-1]
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ContractError(f"{path.name} has invalid JSON at {ordinal}") from exc
            if not isinstance(value, dict) or canonical_dumps(value) != raw:
                raise ContractError(f"{path.name} has noncanonical row {ordinal}")
            yield ordinal, line, value


def _percentage(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0


def _percentile(values: list[float], numerator: int, denominator: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (numerator * len(ordered) + denominator - 1) // denominator
    return ordered[max(0, rank - 1)]


def _load_catalog(
    *,
    source_snapshot_path: Path,
    front_groups_path: Path,
    catalog_summary_path: Path,
) -> tuple[
    tuple[str, ...],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    catalog = _canonical_object(catalog_summary_path)
    if catalog.get("schema") != "c3-tagging-catalog-summary-v1":
        raise ContractError("unexpected catalog summary schema")
    if _sha256_file(source_snapshot_path) != catalog.get("source_snapshot_sha256"):
        raise ContractError("source snapshot hash differs from catalog summary")
    if source_snapshot_path.stat().st_size != catalog.get("source_snapshot_bytes"):
        raise ContractError("source snapshot size differs from catalog summary")
    if _sha256_file(front_groups_path) != catalog.get("front_group_jsonl_sha256"):
        raise ContractError("front group hash differs from catalog summary")

    task_rows: dict[str, dict[str, Any]] = {}
    front_occurrence_counts: Counter[str] = Counter()
    front_category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    front_uuids: dict[str, set[str]] = defaultdict(set)
    front_group_houses: dict[str, set[str]] = defaultdict(set)
    front_group_rooms: dict[str, set[str]] = defaultdict(set)
    raw_partition_counts: Counter[str] = Counter()
    raw_kind_counts: Counter[str] = Counter()
    raw_category_counts: Counter[str] = Counter()
    trellis_route_suffix_counts: Counter[str] = Counter()
    trellis_partition_suffix_counts: dict[str, Counter[str]] = defaultdict(Counter)
    front_rooms: dict[str, tuple[str, str, int]] = {}
    front_houses: set[str] = set()
    prior_id: bytes | None = None
    raw_source_count = 0
    for _, _, row in _iter_canonical_jsonl(source_snapshot_path):
        if row.get("schema") != "c3-source-record-v1":
            raise ContractError("unexpected source snapshot row schema")
        source_id = row.get("source_record_id")
        if not isinstance(source_id, str):
            raise ContractError("source snapshot row lacks a source ID")
        encoded = source_id.encode("ascii")
        if prior_id is not None and encoded <= prior_id:
            raise ContractError("source snapshot IDs are duplicate or reordered")
        prior_id = encoded
        raw_source_count += 1
        partition = row["partition"]
        raw_partition_counts[partition] += 1
        raw_kind_counts[row["kind"]] += 1
        if row["kind"] == "trellis":
            route_suffix = row["route_suffix"]
            trellis_route_suffix_counts[route_suffix] += 1
            trellis_partition_suffix_counts[partition][route_suffix] += 1
            task_rows[source_id] = {
                "kind": "trellis",
                "partition": partition,
                "provenance": {
                    "declared_sha256": row["declared_sha256"],
                    "declared_size": row["declared_size"],
                    "manifest_ordinal": row["ordinal"],
                    "route_suffix": row["route_suffix"],
                },
            }
        elif row["kind"] == "front_occurrence":
            room_identity = (
                row["room_relative_path"],
                row["room_sha256"],
                row["room_size"],
            )
            previous_room = front_rooms.setdefault(row["room_id"], room_identity)
            if previous_room != room_identity:
                raise ContractError("3D-FRONT room ID has inconsistent immutable identity")
            front_houses.add(row["room_relative_path"].split("/", 1)[0])
            group_id = row["front_group_id"]
            front_occurrence_counts[group_id] += 1
            front_category_counts[group_id][row["category_hint"]] += 1
            front_uuids[group_id].add(row["uuid"])
            front_group_houses[group_id].add(
                row["room_relative_path"].split("/", 1)[0]
            )
            front_group_rooms[group_id].add(row["room_id"])
            raw_category_counts[row["category_hint"]] += 1
        else:
            raise ContractError("unknown source snapshot kind")

    front_group_count = 0
    for _, _, group in _iter_canonical_jsonl(front_groups_path):
        if group.get("schema") != "c3-front-tagging-group-v1":
            raise ContractError("unexpected front group schema")
        group_id = group["front_group_id"]
        if group_id in task_rows:
            raise ContractError("front group collides with another catalog item")
        if front_occurrence_counts[group_id] != group["multiplicity"]:
            raise ContractError("front group multiplicity differs from source snapshot")
        if dict(sorted(front_category_counts[group_id].items())) != group["category_counts"]:
            raise ContractError("front group category counts differ from source snapshot")
        if front_uuids[group_id] != {group["uuid"]}:
            raise ContractError("front group UUID differs from source snapshot")
        representative = group["representative"]
        task_rows[group_id] = {
            "catalog_accounting": {
                "house_ids": sorted(front_group_houses[group_id]),
                "room_ids": sorted(front_group_rooms[group_id]),
            },
            "kind": "front",
            "partition": "3D_FRONT",
            "provenance": {
                "category_counts": group["category_counts"],
                "front_group_id": group_id,
                "multiplicity": group["multiplicity"],
                "representative_source_record_id": representative["source_record_id"],
                "uuid": group["uuid"],
            },
        }
        front_group_count += 1
    if set(front_occurrence_counts) != {
        item_id for item_id, row in task_rows.items() if row["kind"] == "front"
    }:
        raise ContractError("source snapshot contains an unmaterialized front group")
    if sum(row["kind"] == "trellis" for row in task_rows.values()) != catalog["trellis_count"]:
        raise ContractError("Trellis catalog count mismatch")
    if front_group_count != catalog["front_group_count"]:
        raise ContractError("3D-FRONT catalog group count mismatch")
    if sum(front_occurrence_counts.values()) != catalog["front_occurrence_count"]:
        raise ContractError("3D-FRONT raw occurrence count mismatch")
    if raw_source_count != catalog["trellis_count"] + catalog["front_occurrence_count"]:
        raise ContractError("raw source snapshot population mismatch")
    if sum(trellis_route_suffix_counts.values()) != catalog["trellis_count"]:
        raise ContractError("Trellis suffix accounting does not cover its population")
    if len(front_rooms) != catalog.get("front_room_count"):
        raise ContractError("3D-FRONT room identity count differs from catalog summary")
    if dict(sorted(raw_category_counts.items())) != catalog.get("front_category_counts"):
        raise ContractError("3D-FRONT category accounting differs from catalog summary")
    front_uuid_count = len(set().union(*front_uuids.values())) if front_uuids else 0
    if front_uuid_count != front_group_count:
        raise ContractError("3D-FRONT UUID and congruence-group counts differ")
    expected_ids = tuple(sorted(task_rows, key=lambda value: value.encode("ascii")))
    catalog_evidence = {
        "front_category_occurrences": dict(sorted(raw_category_counts.items())),
        "front_congruence_admitted_group_count": front_group_count,
        "front_congruence_rejection_count": 0,
        "front_group_count": front_group_count,
        "front_house_count": len(front_houses),
        "front_occurrence_count": sum(front_occurrence_counts.values()),
        "front_room_count": len(front_rooms),
        "front_uuid_count": front_uuid_count,
        "raw_kind_counts": dict(sorted(raw_kind_counts.items())),
        "raw_partition_counts": dict(sorted(raw_partition_counts.items())),
        "raw_source_record_count": raw_source_count,
        "task_membership_count": len(expected_ids),
        "trellis_partition_route_suffix_counts": {
            partition: dict(sorted(counts.items()))
            for partition, counts in sorted(trellis_partition_suffix_counts.items())
        },
        "trellis_route_suffix_counts": dict(sorted(trellis_route_suffix_counts.items())),
    }
    return expected_ids, task_rows, catalog_evidence


def _catalog_evidence_for_membership(
    expected_ids: tuple[str, ...], task_rows: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Recompute exact raw-source accounting for an ordered task subset."""

    front_categories: Counter[str] = Counter()
    front_groups = 0
    front_houses: set[str] = set()
    front_rooms: set[str] = set()
    front_occurrences = 0
    raw_kinds: Counter[str] = Counter()
    raw_partitions: Counter[str] = Counter()
    suffixes: Counter[str] = Counter()
    partition_suffixes: dict[str, Counter[str]] = defaultdict(Counter)
    for item_id in expected_ids:
        row = task_rows[item_id]
        partition = row["partition"]
        provenance = row["provenance"]
        if row["kind"] == "trellis":
            raw_kinds["trellis"] += 1
            raw_partitions[partition] += 1
            suffix = provenance["route_suffix"]
            suffixes[suffix] += 1
            partition_suffixes[partition][suffix] += 1
            continue
        front_groups += 1
        multiplicity = provenance["multiplicity"]
        front_occurrences += multiplicity
        raw_kinds["front_occurrence"] += multiplicity
        raw_partitions["3D_FRONT"] += multiplicity
        front_categories.update(provenance["category_counts"])
        accounting = row["catalog_accounting"]
        front_houses.update(accounting["house_ids"])
        front_rooms.update(accounting["room_ids"])
    return {
        "front_category_occurrences": dict(sorted(front_categories.items())),
        "front_congruence_admitted_group_count": front_groups,
        "front_congruence_rejection_count": 0,
        "front_group_count": front_groups,
        "front_house_count": len(front_houses),
        "front_occurrence_count": front_occurrences,
        "front_room_count": len(front_rooms),
        "front_uuid_count": front_groups,
        "raw_kind_counts": dict(sorted(raw_kinds.items())),
        "raw_partition_counts": dict(sorted(raw_partitions.items())),
        "raw_source_record_count": sum(raw_kinds.values()),
        "task_membership_count": len(expected_ids),
        "trellis_partition_route_suffix_counts": {
            partition: dict(sorted(counts.items()))
            for partition, counts in sorted(partition_suffixes.items())
        },
        "trellis_route_suffix_counts": dict(sorted(suffixes.items())),
    }


def _load_and_join_results(
    *,
    tag_results_path: Path,
    expected_ids: tuple[str, ...],
    task_rows: dict[str, dict[str, Any]],
    shard_size: int,
) -> tuple[
    list[dict[str, Any]],
    dict[str, str],
    list[str],
    list[int],
    str,
]:
    records: list[dict[str, Any]] = []
    statuses: dict[str, str] = {}
    shard_hashers: list[Any] = []
    shard_bytes: list[int] = []
    result_digest = hashlib.sha256()
    seen_ids: list[str] = []
    for ordinal, line, row in _iter_canonical_jsonl(tag_results_path):
        if ordinal >= len(expected_ids) or row.get("item_id") != expected_ids[ordinal]:
            raise ContractError("tag results are truncated, duplicate, reordered, or foreign")
        item_id = expected_ids[ordinal]
        expected = task_rows[item_id]
        if row.get("schema") != "comob-v2-tag-item-v1":
            raise ContractError("unexpected tag result schema")
        if row.get("kind") != expected["kind"] or row.get("partition") != expected["partition"]:
            raise ContractError("tag result source identity mismatch")
        if row.get("provenance") != expected["provenance"]:
            raise ContractError("tag result provenance differs from catalog")
        if row.get("status") not in {"tagged", "rejected"}:
            raise ContractError("tag result has an unknown terminal status")
        if row["status"] == "tagged" and "asset_id" not in row:
            raise ContractError("tagged result lacks an asset ID")
        if row["status"] == "rejected" and not {"failure_code", "failure_stage"} <= set(row):
            raise ContractError("rejected result lacks terminal failure evidence")
        result_digest.update(line)
        shard_index = ordinal // shard_size
        while len(shard_hashers) <= shard_index:
            shard_hashers.append(hashlib.sha256())
            shard_bytes.append(0)
        shard_hashers[shard_index].update(line)
        shard_bytes[shard_index] += len(line)
        seen_ids.append(item_id)
        statuses[item_id] = row["status"]
        records.append(row)
    if tuple(seen_ids) != expected_ids:
        raise ContractError("tag results do not cover the exact catalog membership")
    return (
        records,
        statuses,
        [digest.hexdigest() for digest in shard_hashers],
        shard_bytes,
        result_digest.hexdigest(),
    )


def _bind_gltf_catalog_provenance(
    task_rows: dict[str, dict[str, Any]], run_identity: dict[str, Any]
) -> None:
    if "gltf_input_bindings" not in run_identity:
        return
    bindings = {
        row["item_id"]: row["binding"]
        for row in run_identity["gltf_input_bindings"]
    }
    expected = {
        item_id
        for item_id, row in task_rows.items()
        if row["kind"] == "trellis"
        and row["provenance"]["route_suffix"] == ".gltf"
    }
    if set(bindings) != expected:
        raise ContractError("run identity does not bind the exact textual GLTF population")
    for item_id, binding in bindings.items():
        task_rows[item_id]["provenance"]["gltf_input_binding"] = binding


def _validate_shards_and_telemetry(
    *,
    expected_ids: tuple[str, ...],
    statuses: dict[str, str],
    merged_shard_hashes: list[str],
    merged_shard_bytes: list[int],
    shard_size: int,
    task_timeout_seconds: float,
    run_identity_sha256: str,
    shard_root: Path,
    telemetry_root: Path,
    commit_root: Path,
    requires_general_evidence: bool,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    shard_count = (len(expected_ids) + shard_size - 1) // shard_size
    semantic_names = {f"shard-{index:05d}.jsonl" for index in range(shard_count)}
    commit_names = {f"shard-{index:05d}.json" for index in range(shard_count)}
    if {path.name for path in shard_root.glob("shard-*.jsonl")} != semantic_names:
        raise ContractError("semantic shard population is missing or foreign")
    if {path.name for path in telemetry_root.glob("shard-*.jsonl")} != semantic_names:
        raise ContractError("telemetry shard population is missing or foreign")
    if {path.name for path in commit_root.glob("shard-*.json")} != commit_names:
        raise ContractError("shard commit population is missing or foreign")

    elapsed_values: list[float] = []
    stage_values: dict[str, list[float]] = defaultdict(list)
    source_bytes = 0
    unavailable_source_bytes_attempts = 0
    unavailable_rss_attempts = 0
    measured_attempts = 0
    peak_rss = 0
    attempt_dispositions: Counter[str] = Counter()
    stage_status_counts: dict[str, Counter[str]] = defaultdict(Counter)
    cumulative_processing_seconds = 0.0
    shard_set_rows: list[dict[str, Any]] = []
    for shard_index in range(shard_count):
        start = shard_index * shard_size
        stop = min(len(expected_ids), start + shard_size)
        ids = expected_ids[start:stop]
        semantic_path = shard_root / f"shard-{shard_index:05d}.jsonl"
        telemetry_path = telemetry_root / f"shard-{shard_index:05d}.jsonl"
        commit_path = commit_root / f"shard-{shard_index:05d}.json"
        semantic_hash = _sha256_file(semantic_path)
        if semantic_hash != merged_shard_hashes[shard_index]:
            raise ContractError("semantic shard differs from merged tag results")
        if semantic_path.stat().st_size != merged_shard_bytes[shard_index]:
            raise ContractError("semantic shard byte count differs from merged results")
        telemetry_digest = hashlib.sha256()
        telemetry_ids: list[str] = []
        for _, line, row in _iter_canonical_jsonl(telemetry_path):
            telemetry_digest.update(line)
            if row.get("schema") != "comob-v2-tag-telemetry-v1":
                raise ContractError("unexpected telemetry schema")
            item_id = row.get("item_id")
            telemetry_ids.append(item_id)
            if item_id not in statuses or row.get("status") != statuses[item_id]:
                raise ContractError("telemetry status does not join to semantic result")
            attempts = row.get("attempts")
            if not isinstance(attempts, list) or row.get("attempt_count") != len(attempts) or not attempts:
                raise ContractError("telemetry attempt history is incomplete")
            attempt_total = 0.0
            for attempt_index, attempt in enumerate(attempts):
                disposition = attempt.get("disposition")
                duration = attempt.get("elapsed_seconds")
                if (
                    disposition not in {
                        "completed",
                        "native_worker_terminated",
                        "worker_timeout",
                    }
                    or isinstance(duration, bool)
                    or not isinstance(duration, (int, float))
                    or not math.isfinite(duration)
                    or duration < 0
                    or set(attempt) != {
                        "disposition",
                        "elapsed_seconds",
                        "maxrss_kib",
                        "source_bytes",
                    }
                ):
                    raise ContractError("telemetry attempt row is invalid")
                if disposition == "worker_timeout" and duration < task_timeout_seconds:
                    raise ContractError("timeout telemetry understates the configured boundary")
                if disposition == "completed" and attempt_index != len(attempts) - 1:
                    raise ContractError("completed telemetry attempt is not terminal")
                rss = attempt["maxrss_kib"]
                byte_count = attempt["source_bytes"]
                if disposition != "completed" and (rss is not None or byte_count is not None):
                    raise ContractError("terminated attempt fabricates resource measurements")
                if rss is None:
                    unavailable_rss_attempts += 1
                elif isinstance(rss, int) and not isinstance(rss, bool) and rss >= 0:
                    peak_rss = max(peak_rss, rss)
                else:
                    raise ContractError("attempt RSS is neither measured nor explicit null")
                if byte_count is None:
                    unavailable_source_bytes_attempts += 1
                elif isinstance(byte_count, int) and not isinstance(byte_count, bool) and byte_count >= 0:
                    source_bytes += byte_count
                else:
                    raise ContractError("attempt source bytes are neither measured nor explicit null")
                if rss is not None and byte_count is not None:
                    measured_attempts += 1
                attempt_dispositions[disposition] += 1
                attempt_total += float(duration)
            elapsed = row.get("elapsed_seconds")
            if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or not math.isclose(
                float(elapsed), attempt_total, rel_tol=0.0, abs_tol=1e-9
            ):
                raise ContractError("telemetry elapsed time differs from attempt history")
            elapsed_values.append(float(elapsed))
            completed_attempts = [
                attempt for attempt in attempts if attempt["disposition"] == "completed"
            ]
            if len(completed_attempts) > 1:
                raise ContractError("telemetry contains multiple completed attempts")
            terminal_attempt = completed_attempts[0] if completed_attempts else None
            expected_rss = terminal_attempt["maxrss_kib"] if terminal_attempt else None
            expected_bytes = terminal_attempt["source_bytes"] if terminal_attempt else None
            if row.get("maxrss_kib") != expected_rss or row.get("source_bytes") != expected_bytes:
                raise ContractError("terminal telemetry measurements differ from attempt history")
            timings = row.get("timings")
            if not isinstance(timings, dict):
                raise ContractError("telemetry stage timing map is invalid")
            if row["status"] == "tagged":
                if requires_general_evidence:
                    if not {"decode", "general_envelope"} <= set(timings):
                        raise ContractError(
                            "general-tagged telemetry lacks decode/envelope timing"
                        )
                elif set(timings) != {
                    "canonicalize",
                    "cavity",
                    "decode",
                    "descriptors",
                    "proxy",
                    "tags",
                }:
                    raise ContractError("tagged telemetry lacks the complete stage path")
            for stage, value in timings.items():
                if (
                    not isinstance(stage, str)
                    or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ContractError("telemetry stage timing is invalid")
                stage_values[stage].append(float(value))
                stage_status_counts[stage][row["status"]] += 1
        if tuple(telemetry_ids) != ids:
            raise ContractError("telemetry IDs are truncated, duplicate, reordered, or foreign")
        commit = _canonical_object(commit_path)
        processing_seconds = commit.get("processing_seconds")
        if not isinstance(processing_seconds, (int, float)) or isinstance(processing_seconds, bool) or processing_seconds < 0:
            raise ContractError("shard commit processing time is invalid")
        expected_commit = {
            "first_item_id": ids[0],
            "item_count": len(ids),
            "last_item_id": ids[-1],
            "processing_seconds": processing_seconds,
            "run_identity_sha256": run_identity_sha256,
            "schema": "comob-v2-tagging-shard-commit-v1",
            "semantic_sha256": semantic_hash,
            "shard_index": shard_index,
            "telemetry_sha256": telemetry_digest.hexdigest(),
        }
        if commit != expected_commit:
            raise ContractError("shard commit does not bind the exact semantic/telemetry pair")
        cumulative_processing_seconds += float(processing_seconds)
        shard_set_rows.append(
            {
                "commit_sha256": _sha256_file(commit_path),
                "semantic_sha256": semantic_hash,
                "shard_index": shard_index,
                "telemetry_sha256": telemetry_digest.hexdigest(),
                "processing_seconds": float(processing_seconds),
                "item_count": len(ids),
            }
        )
    return (
        {
            "attempt_disposition_counts": dict(sorted(attempt_dispositions.items())),
            "attempt_count": sum(attempt_dispositions.values()),
            "item_latency_p50_seconds": _percentile(elapsed_values, 1, 2),
            "item_latency_p95_seconds": _percentile(elapsed_values, 95, 100),
            "measured_attempt_count": measured_attempts,
            "peak_worker_rss_kib": peak_rss,
            "rss_unavailable_attempt_count": unavailable_rss_attempts,
            "source_bytes": source_bytes,
            "source_bytes_unavailable_attempt_count": unavailable_source_bytes_attempts,
            "stage_completion_status_counts": {
                stage: {
                    "rejected": counts["rejected"],
                    "tagged": counts["tagged"],
                    "total": sum(counts.values()),
                }
                for stage, counts in sorted(stage_status_counts.items())
            },
            "stage_p50_seconds": {
                stage: _percentile(values, 1, 2) for stage, values in sorted(stage_values.items())
            },
            "stage_p95_seconds": {
                stage: _percentile(values, 95, 100) for stage, values in sorted(stage_values.items())
            },
        },
        cumulative_processing_seconds,
        {
            "file_count_per_kind": shard_count,
            "rows": shard_set_rows,
            "schema": "comob-v2-tagging-shard-set-v1",
            "shard_set_sha256": hashlib.sha256(
                canonical_dumps(
                    {
                        "rows": shard_set_rows,
                        "schema": "comob-v2-tagging-shard-set-v1",
                    }
                )
            ).hexdigest(),
        },
    )


def _decision_map(
    decisions: Iterable[dict[str, Any]], *, asset_id: str, scale: int | None
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in decisions:
        if row.get("asset_id") != asset_id or row.get("tag") not in TAG_ORDER:
            raise ContractError("tag decision has a foreign asset or tag")
        if row.get("scale_bin_index") != scale:
            raise ContractError("tag decision is stored at the wrong level or scale")
        tag = row["tag"]
        if tag in result:
            raise ContractError("tag decision is duplicated")
        if row.get("eligible") not in {True, False}:
            raise ContractError("tag decision eligibility is not Boolean")
        result[tag] = row
    if set(result) != set(TAG_ORDER):
        raise ContractError("tag decision set is incomplete")
    return result


def _fraction_value(record: Any, label: str) -> Fraction:
    if not isinstance(record, dict) or set(record) != {"den", "num"}:
        raise ContractError(f"{label} is not a closed fraction record")
    numerator = record["num"]
    denominator = record["den"]
    if (
        isinstance(numerator, bool)
        or not isinstance(numerator, int)
        or isinstance(denominator, bool)
        or not isinstance(denominator, int)
        or denominator <= 0
    ):
        raise ContractError(f"{label} is not a valid fraction")
    value = Fraction(numerator, denominator)
    if value.numerator != numerator or value.denominator != denominator:
        raise ContractError(f"{label} fraction is not reduced")
    return value


def _validate_general_evidence(
    record: Any, *, asset_id: str
) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != {
        "asset_id",
        "density_kg_m3",
        "decoded_face_count",
        "decoded_vertex_count",
        "eligible",
        "envelope_id",
        "normalized_extent_xyz",
        "referenced_vertex_count",
        "retained_face_count",
        "scale_rows",
        "schema",
        "surface_equivalence_id",
        "surface_fingerprint_face_truncated",
        "surface_fingerprint_max_rows_per_channel",
        "surface_fingerprint_vertex_truncated",
        "tag",
    }:
        raise ContractError("general-rigid evidence schema is not closed")
    if (
        record["schema"] != "general-rigid-evidence-v1"
        or record["asset_id"] != asset_id
        or record["tag"] != GENERAL_TAG
        or record["eligible"] is not True
        or not isinstance(record["envelope_id"], str)
        or len(record["envelope_id"]) != 68
        or not record["envelope_id"].startswith("env_")
        or not isinstance(record["surface_equivalence_id"], str)
        or len(record["surface_equivalence_id"]) != 66
        or not record["surface_equivalence_id"].startswith("s_")
        or record["surface_fingerprint_max_rows_per_channel"] != 65_536
        or record["surface_fingerprint_face_truncated"]
        is not (record["retained_face_count"] > 65_536)
        or record["surface_fingerprint_vertex_truncated"]
        is not (record["referenced_vertex_count"] > 65_536)
    ):
        raise ContractError("general-rigid evidence identity is invalid")
    for field in (
        "decoded_face_count",
        "decoded_vertex_count",
        "referenced_vertex_count",
        "retained_face_count",
    ):
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ContractError("general-rigid source population is invalid")
    if (
        record["referenced_vertex_count"] > record["decoded_vertex_count"]
        or record["retained_face_count"] > record["decoded_face_count"]
    ):
        raise ContractError("general-rigid compact population exceeds decoded geometry")
    density = _fraction_value(record["density_kg_m3"], "general density")
    if density != Fraction(500, 1):
        raise ContractError("general-rigid density differs from its contract")
    extents_raw = record["normalized_extent_xyz"]
    if not isinstance(extents_raw, list) or len(extents_raw) != 3:
        raise ContractError("general-rigid envelope is not three-dimensional")
    extents = tuple(
        _fraction_value(value, "general normalized extent")
        for value in extents_raw
    )
    if min(extents) < Fraction(1, 1000) or max(extents) != 1:
        raise ContractError("general-rigid normalized envelope is out of bounds")
    span_fractions = tuple(value * GRID_DENOMINATOR for value in extents)
    if any(value.denominator != 1 for value in span_fractions):
        raise ContractError("general-rigid extent is off the normalized grid")
    spans = tuple(int(value) for value in span_fractions)
    if record["envelope_id"] != general_envelope_id(asset_id, spans):
        raise ContractError("general-rigid envelope identity differs from its extents")
    scale_bins = tuple(
        Fraction(value["num"], value["den"])
        for value in _GENERAL_ROLE_CONTRACT["scale_bins_m"]
    )
    scale_rows = record["scale_rows"]
    if not isinstance(scale_rows, list) or len(scale_rows) != len(scale_bins):
        raise ContractError("general-rigid scale evidence is incomplete")
    volume = extents[0] * extents[1] * extents[2]
    for index, (row, scale) in enumerate(zip(scale_rows, scale_bins, strict=True)):
        if not isinstance(row, dict) or set(row) != {
            "eligible",
            "inertia_diagonal_kg_m2",
            "mass_kg",
            "scale_bin_index",
        }:
            raise ContractError("general-rigid scale row schema is not closed")
        if row["eligible"] is not True or row["scale_bin_index"] != index:
            raise ContractError("general-rigid scale row is ineligible or reordered")
        mass = _fraction_value(row["mass_kg"], "general mass")
        dimensions = tuple(value * scale for value in extents)
        expected_mass = density * volume * scale**3
        expected_inertia = (
            mass * (dimensions[1] ** 2 + dimensions[2] ** 2) / 12,
            mass * (dimensions[0] ** 2 + dimensions[2] ** 2) / 12,
            mass * (dimensions[0] ** 2 + dimensions[1] ** 2) / 12,
        )
        inertia_raw = row["inertia_diagonal_kg_m2"]
        if not isinstance(inertia_raw, list) or len(inertia_raw) != 3:
            raise ContractError("general-rigid inertia is not three-dimensional")
        inertia = tuple(
            _fraction_value(value, "general inertia") for value in inertia_raw
        )
        if mass != expected_mass or inertia != expected_inertia or mass <= 0:
            raise ContractError("general-rigid mass/inertia differs from its contract")
    return record


def _validate_strict_evidence(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != {"asset_id", "failure", "status"}:
        raise ContractError("strict evidence schema is not closed")
    status = record["status"]
    failure = record["failure"]
    if status == "available":
        if (
            failure is not None
            or not isinstance(record["asset_id"], str)
            or not record["asset_id"].startswith("a_")
        ):
            raise ContractError("available strict evidence carries a failure")
    elif status == "unavailable":
        if (
            record["asset_id"] is not None
            or
            not isinstance(failure, dict)
            or set(failure) != {"code", "stage"}
            or not all(isinstance(failure[key], str) and failure[key] for key in failure)
        ):
            raise ContractError("unavailable strict evidence lacks one exact reason")
    else:
        raise ContractError("strict evidence has an unknown status")
    return record


def _valid_f64_bits(value: Any) -> bool:
    if (
        not isinstance(value, str)
        or len(value) != 16
        or value != value.lower()
        or any(character not in "0123456789abcdef" for character in value)
    ):
        return False
    return math.isfinite(struct.unpack(">d", bytes.fromhex(value))[0])


def _f64_from_bits(value: str) -> float:
    return struct.unpack(">d", bytes.fromhex(value))[0]


def _f64_bits(value: float) -> str:
    return struct.pack(">d", float(value)).hex()


def _validate_surface_cavity_evidence(
    record: Any,
    *,
    asset_id: str,
    general_rigid: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "asset_id",
        "candidate_count",
        "candidates",
        "detector_contract_sha256",
        "eligible",
        "face_selection_count",
        "face_selection_truncated",
        "quota_object_id",
        "readiness_proxy",
        "reason",
        "scale_rows",
        "schema",
        "surface_equivalence_id",
        "tag",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise ContractError("surface cavity evidence schema is not closed")
    surface_id = general_rigid["surface_equivalence_id"]
    if (
        record["schema"] != "surface-cavity-tag-v1"
        or record["tag"] != SURFACE_CANDIDATE_TAG
        or record["asset_id"] != asset_id
        or record["surface_equivalence_id"] != surface_id
        or record["quota_object_id"] != surface_id
        or record["detector_contract_sha256"] != surface_cavity_contract_sha256()
        or isinstance(record["face_selection_count"], bool)
        or not isinstance(record["face_selection_count"], int)
        or not 0 < record["face_selection_count"] <= 65_536
        or record["face_selection_truncated"]
        is not (general_rigid["retained_face_count"] > 65_536)
    ):
        raise ContractError("surface cavity evidence identity is invalid")
    candidates = record["candidates"]
    if (
        not isinstance(candidates, list)
        or record["candidate_count"] != len(candidates)
        or not 0 <= len(candidates) <= 4
        or record["eligible"] is not bool(candidates)
        or record["reason"] != (None if candidates else "no_upper_concavity")
    ):
        raise ContractError("surface cavity candidate population is invalid")
    candidate_ids: list[str] = []
    candidate_required = {
        "aperture_area_cells",
        "aperture_inradius_f64_be_bits",
        "asset_id",
        "candidate_id",
        "center_cell_xy",
        "depth_f64_be_bits",
        "floor_f64_be_bits",
        "floor_face_set_sha256",
        "frame",
        "opening_mask_hex",
        "rim_face_set_sha256",
        "schema",
        "spill_f64_be_bits",
        "surface_equivalence_id",
        "tag",
    }
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != candidate_required:
            raise ContractError("surface cavity candidate schema is not closed")
        candidate_id = candidate["candidate_id"]
        frame = candidate["frame"]
        center = candidate["center_cell_xy"]
        if (
            candidate["schema"] != "surface-cavity-candidate-v1"
            or candidate["tag"] != SURFACE_CANDIDATE_TAG
            or candidate["asset_id"] != asset_id
            or candidate["surface_equivalence_id"] != surface_id
            or not isinstance(candidate_id, str)
            or len(candidate_id) != 67
            or not candidate_id.startswith("sc_")
            or not isinstance(center, list)
            or len(center) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 64 for value in center)
            or isinstance(candidate["aperture_area_cells"], bool)
            or not isinstance(candidate["aperture_area_cells"], int)
            or candidate["aperture_area_cells"] <= 0
            or any(
                not _valid_f64_bits(candidate[field])
                for field in (
                    "aperture_inradius_f64_be_bits",
                    "depth_f64_be_bits",
                    "floor_f64_be_bits",
                    "spill_f64_be_bits",
                )
            )
            or not isinstance(candidate["opening_mask_hex"], str)
            or len(candidate["opening_mask_hex"]) != 1024
            or any(
                not isinstance(candidate[field], str)
                or len(candidate[field]) != 64
                for field in ("floor_face_set_sha256", "rim_face_set_sha256")
            )
            or not isinstance(frame, dict)
            or set(frame)
            != {
                "basis_f64_be_bits",
                "extent_f64_be_bits",
                "frame_id",
                "label",
                "minimum_f64_be_bits",
            }
            or not isinstance(frame["frame_id"], str)
            or len(frame["frame_id"]) != 68
            or not frame["frame_id"].startswith("scf_")
            or not isinstance(frame["basis_f64_be_bits"], list)
            or len(frame["basis_f64_be_bits"]) != 9
            or not isinstance(frame["minimum_f64_be_bits"], list)
            or len(frame["minimum_f64_be_bits"]) != 3
            or not _valid_f64_bits(frame["extent_f64_be_bits"])
            or any(
                not _valid_f64_bits(value)
                for value in frame["basis_f64_be_bits"] + frame["minimum_f64_be_bits"]
            )
        ):
            raise ContractError("surface cavity candidate identity is invalid")
        if (
            not isinstance(frame["label"], str)
            or not frame["label"]
            or any(character not in "0123456789abcdef" for character in candidate["opening_mask_hex"])
            or any(
                any(character not in "0123456789abcdef" for character in candidate[field])
                for field in ("floor_face_set_sha256", "rim_face_set_sha256")
            )
        ):
            raise ContractError("surface cavity candidate encoding is invalid")
        frame_identity = {
            "asset_id": asset_id,
            "basis": frame["basis_f64_be_bits"],
            "extent": frame["extent_f64_be_bits"],
            "label": frame["label"],
            "minimum": frame["minimum_f64_be_bits"],
            "schema": "surface-cavity-frame-v1",
        }
        expected_frame_id = "scf_" + hashlib.sha256(
            canonical_dumps(frame_identity)
        ).hexdigest()
        candidate_identity = {
            "aperture_area_cells": candidate["aperture_area_cells"],
            "aperture_inradius": candidate["aperture_inradius_f64_be_bits"],
            "asset_id": asset_id,
            "center_cell_xy": center,
            "depth": candidate["depth_f64_be_bits"],
            "floor": candidate["floor_f64_be_bits"],
            "floor_face_set_sha256": candidate["floor_face_set_sha256"],
            "frame_id": frame["frame_id"],
            "opening_mask_hex": candidate["opening_mask_hex"],
            "rim_face_set_sha256": candidate["rim_face_set_sha256"],
            "schema": "surface-cavity-candidate-id-v1",
            "spill": candidate["spill_f64_be_bits"],
            "surface_equivalence_id": surface_id,
        }
        expected_candidate_id = "sc_" + hashlib.sha256(
            canonical_dumps(candidate_identity)
        ).hexdigest()
        if frame["frame_id"] != expected_frame_id or candidate_id != expected_candidate_id:
            raise ContractError("surface cavity candidate carries a stale content ID")
        candidate_ids.append(candidate_id)
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ContractError("surface cavity candidates are duplicated")
    readiness_proxy = record["readiness_proxy"]
    if (
        not isinstance(readiness_proxy, dict)
        or set(readiness_proxy)
        != {"authority", "failure_reason", "part_count", "proxy_hash", "valid"}
        or readiness_proxy["authority"]
        not in {None, "strict_coacd_v1", "surface_coacd_v1"}
        or not isinstance(readiness_proxy["valid"], bool)
        or isinstance(readiness_proxy["part_count"], bool)
        or not isinstance(readiness_proxy["part_count"], int)
        or not 0 <= readiness_proxy["part_count"] <= 32
    ):
        raise ContractError("surface cavity readiness proxy schema is invalid")
    if readiness_proxy["authority"] is None:
        if readiness_proxy != {
            "authority": None,
            "failure_reason": None,
            "part_count": 0,
            "proxy_hash": None,
            "valid": False,
        }:
            raise ContractError("unattempted surface cavity proxy fabricates evidence")
    elif readiness_proxy["valid"]:
        if (
            readiness_proxy["failure_reason"] is not None
            or not 1 <= readiness_proxy["part_count"] <= 32
            or not isinstance(readiness_proxy["proxy_hash"], str)
            or len(readiness_proxy["proxy_hash"]) != 64
        ):
            raise ContractError("valid surface cavity proxy evidence is incomplete")
    elif (
        not isinstance(readiness_proxy["failure_reason"], str)
        or not readiness_proxy["failure_reason"]
        or readiness_proxy["part_count"] != 0
        or readiness_proxy["proxy_hash"] is not None
    ):
        raise ContractError("invalid surface cavity proxy lacks its failure evidence")
    scale_rows = record["scale_rows"]
    if not isinstance(scale_rows, list) or len(scale_rows) != 8:
        raise ContractError("surface cavity readiness rows are incomplete")
    candidate_set = set(candidate_ids)
    for scale, row in enumerate(scale_rows):
        if (
            not isinstance(row, dict)
            or set(row)
            != {
                "candidate_ids",
                "eligible",
                "proxy_hash",
                "reason",
                "scale_bin_index",
                "schema",
                "tag",
                "witnesses",
            }
            or row["schema"] != "surface-cavity-readiness-v1"
            or row["tag"] != CAVITY_READY_TAG
            or row["scale_bin_index"] != scale
            or not isinstance(row["candidate_ids"], list)
            or len(set(row["candidate_ids"])) != len(row["candidate_ids"])
            or not set(row["candidate_ids"]) <= candidate_set
            or row["candidate_ids"] != [
                candidate_id for candidate_id in candidate_ids if candidate_id in set(row["candidate_ids"])
            ]
            or row["eligible"] is not bool(row["candidate_ids"])
            or row["reason"]
            != (
                None
                if row["eligible"]
                else (
                    "no_candidate"
                    if not candidate_ids
                    else (
                        "proxy_not_attempted"
                        if readiness_proxy["authority"] is None
                        else (
                            "proxy_invalid"
                            if not readiness_proxy["valid"]
                            else "positive_clearance_blocked"
                        )
                    )
                )
            )
            or row["proxy_hash"] != readiness_proxy["proxy_hash"]
            or not isinstance(row["witnesses"], list)
            or (
                row["eligible"]
                and (
                    not isinstance(row["proxy_hash"], str)
                    or len(row["proxy_hash"]) != 64
                )
            )
            or (
                row["proxy_hash"] is not None
                and (
                    not isinstance(row["proxy_hash"], str)
                    or len(row["proxy_hash"]) != 64
                )
            )
        ):
            raise ContractError("surface cavity readiness identity is invalid")
        candidate_by_id = {
            candidate["candidate_id"]: candidate for candidate in candidates
        }
        expected_witnesses: list[dict[str, Any]] = []
        for candidate_id in row["candidate_ids"]:
            candidate = candidate_by_id[candidate_id]
            frame = candidate["frame"]
            aperture_inradius = _f64_from_bits(
                candidate["aperture_inradius_f64_be_bits"]
            )
            floor = _f64_from_bits(candidate["floor_f64_be_bits"])
            spill = _f64_from_bits(candidate["spill_f64_be_bits"])
            radius = min(
                READINESS_RADIUS_FRACTION * aperture_inradius,
                READINESS_RADIUS_CAP,
            )
            column, grid_row = candidate["center_cell_xy"]
            center_x = (column + 0.5) / SURFACE_CAVITY_GRID_SIZE
            center_y = (grid_row + 0.5) / SURFACE_CAVITY_GRID_SIZE
            p0 = (center_x, center_y, spill + radius)
            p1 = (
                center_x,
                center_y,
                floor + READINESS_FLOOR_DEPTH_FRACTION * (spill - floor),
            )
            identity = {
                "candidate_id": candidate_id,
                "frame_id": frame["frame_id"],
                "p0_f64_be_bits": [_f64_bits(value) for value in p0],
                "p1_f64_be_bits": [_f64_bits(value) for value in p1],
                "proxy_hash": row["proxy_hash"],
                "radius_f64_be_bits": _f64_bits(radius),
                "scale_bin_index": scale,
                "schema": "surface-cavity-readiness-witness-id-v1",
                "tolerance_f64_be_bits": _f64_bits(READINESS_TOLERANCE),
            }
            expected_witnesses.append(
                {
                    **identity,
                    "schema": "surface-cavity-readiness-witness-v1",
                    "witness_id": "scrw_"
                    + hashlib.sha256(canonical_dumps(identity)).hexdigest(),
                }
            )
        if row["witnesses"] != expected_witnesses:
            raise ContractError("surface cavity readiness witness binding is invalid")
    return record


def _build_snapshots(
    records: list[dict[str, Any]],
    *,
    requires_general_evidence: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    assets: dict[str, dict[str, Any]] = {}
    terminal_status = Counter(row["status"] for row in records)
    failures = Counter(
        row["failure_code"] for row in records if row["status"] == "rejected"
    )
    failure_stages = Counter(
        row["failure_stage"] for row in records if row["status"] == "rejected"
    )
    task_partitions = Counter(row["partition"] for row in records)
    tagged_partitions = Counter(
        row["partition"] for row in records if row["status"] == "tagged"
    )
    partition_status: dict[str, Counter[str]] = defaultdict(Counter)
    partition_failure_codes: dict[str, Counter[str]] = defaultdict(Counter)
    partition_failure_stages: dict[str, Counter[str]] = defaultdict(Counter)
    suffix_status: dict[str, Counter[str]] = defaultdict(Counter)
    suffix_failure_codes: dict[str, Counter[str]] = defaultdict(Counter)
    suffix_failure_stages: dict[str, Counter[str]] = defaultdict(Counter)
    front_occurrence_status: Counter[str] = Counter()
    front_category_status: dict[str, Counter[str]] = defaultdict(Counter)
    front_failure_group_codes: Counter[str] = Counter()
    front_failure_occurrence_codes: Counter[str] = Counter()
    strict_evidence_status: Counter[str] = Counter()
    strict_failure_codes: Counter[str] = Counter()
    strict_failure_stages: Counter[str] = Counter()
    for row in records:
        status = row["status"]
        partition = row["partition"]
        partition_status[partition][status] += 1
        if status == "rejected":
            partition_failure_codes[partition][row["failure_code"]] += 1
            partition_failure_stages[partition][row["failure_stage"]] += 1
        if row["kind"] == "trellis":
            suffix = row["provenance"]["route_suffix"]
            suffix_status[suffix][status] += 1
            if status == "rejected":
                suffix_failure_codes[suffix][row["failure_code"]] += 1
                suffix_failure_stages[suffix][row["failure_stage"]] += 1
        else:
            multiplicity = row["provenance"]["multiplicity"]
            front_occurrence_status[status] += multiplicity
            for category, count in row["provenance"]["category_counts"].items():
                front_category_status[category][status] += count
            if status == "rejected":
                front_failure_group_codes[row["failure_code"]] += 1
                front_failure_occurrence_codes[row["failure_code"]] += multiplicity
    for row in records:
        if row["status"] != "tagged":
            continue
        asset_id = row["asset_id"]
        general_rigid = None
        strict_evidence = None
        surface_cavity = None
        if requires_general_evidence or "general_rigid" in row:
            general_rigid = _validate_general_evidence(
                row.get("general_rigid"), asset_id=asset_id
            )
        if requires_general_evidence or "strict_evidence" in row:
            strict_evidence = _validate_strict_evidence(row.get("strict_evidence"))
        if "surface_cavity" in row:
            if general_rigid is None:
                raise ContractError("surface cavity evidence lacks general geometry")
            surface_cavity = _validate_surface_cavity_evidence(
                row["surface_cavity"],
                asset_id=asset_id,
                general_rigid=general_rigid,
            )
        if requires_general_evidence:
            strict_status = strict_evidence["status"]
            strict_evidence_status[strict_status] += 1
            canonical = row.get("canonical")
            proxy = row.get("proxy")
            if not isinstance(canonical, dict) or set(canonical) != {
                "component_count",
                "face_count",
                "intrinsic_extent",
                "mode",
                "strict_asset_id",
                "vertex_count",
            }:
                raise ContractError("tagged canonical summary schema is not closed")
            if not isinstance(proxy, dict) or set(proxy) != {
                "authority",
                "failure_reason",
                "part_count",
                "proxy_hash",
                "valid",
            }:
                raise ContractError("tagged proxy summary schema is not closed")
            canonical_mode = canonical["mode"]
            proxy_authority = proxy["authority"]
            if strict_status == "available":
                if (
                    canonical_mode != "strict_closed_solid_v1"
                    or proxy_authority != "strict_coacd_v1"
                    or canonical["strict_asset_id"] != strict_evidence["asset_id"]
                ):
                    raise ContractError("available strict evidence has the wrong authority")
            else:
                failure = strict_evidence["failure"]
                strict_failure_codes[failure["code"]] += 1
                strict_failure_stages[failure["stage"]] += 1
                if (
                    canonical_mode != "general_surface_v1"
                    or proxy_authority != "general_envelope_aabb_v1"
                    or canonical
                    != {
                        "component_count": 0,
                        "face_count": general_rigid["retained_face_count"],
                        "intrinsic_extent": {"den": 1, "num": 1},
                        "mode": "general_surface_v1",
                        "strict_asset_id": None,
                        "vertex_count": general_rigid["referenced_vertex_count"],
                    }
                    or proxy
                    != {
                        "authority": "general_envelope_aabb_v1",
                        "failure_reason": None,
                        "part_count": 1,
                        "proxy_hash": general_rigid["envelope_id"],
                        "valid": True,
                    }
                ):
                    raise ContractError("general-only evidence has the wrong authority")
                cavity = row.get("cavity")
                if (
                    not isinstance(cavity, dict)
                    or cavity.get("count") != 0
                    or cavity.get("proxy_valid_count") != 0
                    or cavity.get("routed_pose_count") != 0
                    or cavity.get("rows") != []
                    or cavity.get("scout_pose_count") != 0
                ):
                    raise ContractError("general-only evidence carries cavity authority")
        asset_decisions = _decision_map(row["asset_tags"], asset_id=asset_id, scale=None)
        scale_decisions = {
            scale: _decision_map(
                (
                    decision
                    for decision in row["scale_tags"]
                    if decision.get("scale_bin_index") == scale
                ),
                asset_id=asset_id,
                scale=scale,
            )
            for scale in range(8)
        }
        if len(row["scale_tags"]) != 8 * len(TAG_ORDER):
            raise ContractError("asset scale tag population is incomplete")
        for scale, by_tag in scale_decisions.items():
            for tag, decision in by_tag.items():
                if decision["eligible"] and not asset_decisions[tag]["eligible"]:
                    raise ContractError("eligible scale tag does not imply its asset tag")
        if strict_evidence is not None and strict_evidence["status"] == "unavailable":
            if any(row["eligible"] for row in asset_decisions.values()) or any(
                decision["eligible"]
                for decisions in scale_decisions.values()
                for decision in decisions.values()
            ):
                raise ContractError("unavailable strict evidence grants a strict tag")
        invariant = canonical_dumps(
            {
                "asset_tags": [asset_decisions[tag] for tag in TAG_ORDER],
                "canonical": row["canonical"],
                "cavity": row["cavity"],
                "general_rigid": general_rigid,
                "proxy": row["proxy"],
                "scale_tags": [
                    scale_decisions[scale][tag]
                    for scale in range(8)
                    for tag in TAG_ORDER
                ],
                "strict_evidence": strict_evidence,
                "surface_cavity": surface_cavity,
            }
        )
        state = assets.get(asset_id)
        if state is None:
            state = {
                "asset_decisions": asset_decisions,
                "canonical": row["canonical"],
                "cavity": row["cavity"],
                "front_categories": Counter(),
                "general_rigid": general_rigid,
                "invariant": invariant,
                "item_ids": [],
                "kinds": Counter(),
                "partitions": Counter(),
                "proxy": row["proxy"],
                "raw_occurrences": 0,
                "scale_decisions": scale_decisions,
                "strict_evidence": strict_evidence,
                "surface_cavity": surface_cavity,
            }
            assets[asset_id] = state
        elif state["invariant"] != invariant:
            raise ContractError("same canonical asset has inconsistent descriptors or tags")
        state["item_ids"].append(row["item_id"])
        state["kinds"][row["kind"]] += 1
        state["partitions"][row["partition"]] += 1
        if row["kind"] == "front":
            multiplicity = row["provenance"]["multiplicity"]
            state["raw_occurrences"] += multiplicity
            state["front_categories"].update(row["provenance"]["category_counts"])
        else:
            state["raw_occurrences"] += 1

    asset_rows: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    for asset_id in sorted(assets, key=lambda value: value.encode("ascii")):
        state = assets[asset_id]
        eligible_asset_tags = [
            tag for tag in TAG_ORDER if state["asset_decisions"][tag]["eligible"]
        ]
        if state["general_rigid"] is not None and state["general_rigid"]["eligible"]:
            eligible_asset_tags.append(GENERAL_TAG)
        if state["surface_cavity"] is not None and state["surface_cavity"]["eligible"]:
            eligible_asset_tags.append(SURFACE_CANDIDATE_TAG)
        strict_ready = any(
            state["scale_decisions"][scale]["cavity_container"]["eligible"]
            for scale in range(8)
        )
        candidate_ready = (
            state["surface_cavity"] is not None
            and any(row["eligible"] for row in state["surface_cavity"]["scale_rows"])
        )
        if strict_ready or candidate_ready:
            eligible_asset_tags.append(CAVITY_READY_TAG)
        asset_rows.append(
            {
                "asset_id": asset_id,
                "asset_tags": [state["asset_decisions"][tag] for tag in TAG_ORDER],
                "canonical": state["canonical"],
                "cavity": {
                    key: state["cavity"][key]
                    for key in (
                        "count",
                        "failure_counts",
                        "proxy_valid_count",
                        "routed_pose_count",
                        "scout_pose_count",
                        "work_counts",
                    )
                },
                "eligible_tags": eligible_asset_tags,
                "general_rigid": state["general_rigid"],
                "provenance": {
                    "front_category_counts": dict(sorted(state["front_categories"].items())),
                    "raw_occurrence_count": state["raw_occurrences"],
                    "source_item_ids": state["item_ids"],
                    "source_kind_counts": dict(sorted(state["kinds"].items())),
                    "source_partition_counts": dict(sorted(state["partitions"].items())),
                },
                "proxy": state["proxy"],
                "schema": "comob-v2-asset-tag-snapshot-v1",
                "strict_evidence": state["strict_evidence"],
                "surface_cavity": state["surface_cavity"],
            }
        )
        for scale in range(8):
            decisions = state["scale_decisions"][scale]
            eligible_scale_tags = [
                tag for tag in TAG_ORDER if decisions[tag]["eligible"]
            ]
            general_scale = None
            if state["general_rigid"] is not None:
                general_scale = state["general_rigid"]["scale_rows"][scale]
                if general_scale["eligible"]:
                    eligible_scale_tags.append(GENERAL_TAG)
            surface_scale = None
            if state["surface_cavity"] is not None:
                surface_scale = state["surface_cavity"]["scale_rows"][scale]
                if state["surface_cavity"]["eligible"]:
                    eligible_scale_tags.append(SURFACE_CANDIDATE_TAG)
            if decisions["cavity_container"]["eligible"] or (
                surface_scale is not None and surface_scale["eligible"]
            ):
                eligible_scale_tags.append(CAVITY_READY_TAG)
            scale_rows.append(
                {
                    "asset_id": asset_id,
                    "eligible_tags": eligible_scale_tags,
                    "general_rigid": general_scale,
                    "scale_bin_index": scale,
                    "scale_tags": [decisions[tag] for tag in TAG_ORDER],
                    "schema": "comob-v2-asset-scale-tag-snapshot-v1",
                    "source_partitions": sorted(state["partitions"]),
                    "surface_cavity": surface_scale,
                }
            )
    terminal = {
        "canonical_provenance_count": terminal_status["tagged"],
        "failure_codes": dict(sorted(failures.items())),
        "failure_stages": dict(sorted(failure_stages.items())),
        "source_terminal_accounting": {
            "front": {
                "category_occurrence_status_counts": {
                    category: {
                        "rejected": counts["rejected"],
                        "tagged": counts["tagged"],
                        "total": sum(counts.values()),
                    }
                    for category, counts in sorted(front_category_status.items())
                },
                "failure_code_group_counts": dict(sorted(front_failure_group_codes.items())),
                "failure_code_occurrence_counts": dict(
                    sorted(front_failure_occurrence_codes.items())
                ),
                "group_status_counts": {
                    "rejected": partition_status["3D_FRONT"]["rejected"],
                    "tagged": partition_status["3D_FRONT"]["tagged"],
                    "total": sum(partition_status["3D_FRONT"].values()),
                },
                "occurrence_status_counts": {
                    "rejected": front_occurrence_status["rejected"],
                    "tagged": front_occurrence_status["tagged"],
                    "total": sum(front_occurrence_status.values()),
                },
            },
            "partitions": {
                partition: {
                    "failure_codes": dict(sorted(partition_failure_codes[partition].items())),
                    "failure_stages": dict(sorted(partition_failure_stages[partition].items())),
                    "rejected": counts["rejected"],
                    "tagged": counts["tagged"],
                    "total": sum(counts.values()),
                }
                for partition, counts in sorted(partition_status.items())
            },
            "trellis_route_suffixes": {
                suffix: {
                    "failure_codes": dict(sorted(suffix_failure_codes[suffix].items())),
                    "failure_stages": dict(sorted(suffix_failure_stages[suffix].items())),
                    "rejected": counts["rejected"],
                    "tagged": counts["tagged"],
                    "total": sum(counts.values()),
                }
                for suffix, counts in sorted(suffix_status.items())
            },
        },
        "status_counts": dict(sorted(terminal_status.items())),
        "strict_evidence": {
            "failure_codes": dict(sorted(strict_failure_codes.items())),
            "failure_stages": dict(sorted(strict_failure_stages.items())),
            "status_counts": dict(sorted(strict_evidence_status.items())),
            "topology_recovered_rows": sum(
                count
                for code, count in strict_failure_codes.items()
                if code.startswith("geometry_")
            ),
        },
        "tagged_partition_counts": dict(sorted(tagged_partitions.items())),
        "task_partition_counts": dict(sorted(task_partitions.items())),
    }
    return asset_rows, scale_rows, terminal


def _snapshot_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(canonical_dumps(row) + b"\n" for row in rows)


def _pipeline_boundary_accounting(
    records: list[dict[str, Any]],
    stage_completion_status_counts: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Publish exact reached/rejected/unknown identities at C2 boundaries."""

    total = len(records)
    failure_stages = Counter(
        row["failure_stage"] for row in records if row["status"] == "rejected"
    )
    imported = stage_completion_status_counts.get(
        "decode", {"rejected": 0, "tagged": 0, "total": 0}
    )
    canonicalized = stage_completion_status_counts.get(
        "canonicalize", {"rejected": 0, "tagged": 0, "total": 0}
    )
    import_rejected = failure_stages["source"] + failure_stages["decode"]
    import_unknown = total - imported["total"] - import_rejected
    canonical_not_reached = import_rejected
    canonical_rejected = failure_stages["canonicalize"]
    canonical_unknown = (
        total
        - canonicalized["total"]
        - canonical_not_reached
        - canonical_rejected
    )
    if import_unknown < 0 or canonical_unknown < 0:
        raise ContractError("pipeline boundary accounting is internally inconsistent")
    result = {
        "canonical": {
            "accepted_rows": canonicalized["total"],
            "accepted_rejected_terminal_rows": canonicalized["rejected"],
            "accepted_tagged_terminal_rows": canonicalized["tagged"],
            "not_reached_rows": canonical_not_reached,
            "rejected_rows": canonical_rejected,
            "total_rows": total,
            "unavailable_or_interrupted_rows": canonical_unknown,
        },
        "import": {
            "accepted_rows": imported["total"],
            "accepted_rejected_terminal_rows": imported["rejected"],
            "accepted_tagged_terminal_rows": imported["tagged"],
            "rejected_rows": import_rejected,
            "total_rows": total,
            "unavailable_or_interrupted_rows": import_unknown,
        },
        "stage_completion_status_counts": stage_completion_status_counts,
    }
    if any("general_rigid" in row for row in records):
        general_tagged = sum(
            row["status"] == "tagged" and row.get("general_rigid", {}).get("eligible") is True
            for row in records
        )
        strict_available = sum(
            row["status"] == "tagged"
            and row.get("strict_evidence", {}).get("status") == "available"
            for row in records
        )
        strict_unavailable = sum(
            row["status"] == "tagged"
            and row.get("strict_evidence", {}).get("status") == "unavailable"
            for row in records
        )
        result["general_surface"] = {
            "accepted_rows": general_tagged,
            "rejected_rows": total - general_tagged,
            "total_rows": total,
        }
        result["strict_evidence"] = {
            "available_rows": strict_available,
            "not_applicable_terminal_rejections": total - strict_available - strict_unavailable,
            "total_rows": total,
            "unavailable_general_tagged_rows": strict_unavailable,
        }
    return result


def _tag_level_statistics(
    rows: list[dict[str, Any]], *, eligible_field: str
) -> tuple[dict[str, Any], dict[str, int]]:
    total = len(rows)
    counts = Counter(
        tag for row in rows for tag in row[eligible_field]
    )
    combinations_count = Counter(
        "+".join(row[eligible_field]) if row[eligible_field] else "(none)"
        for row in rows
    )
    tags = {
        tag: {
            "eligible_count": counts[tag],
            "eligible_percentage": _percentage(counts[tag], total),
            "ineligible_count": total - counts[tag],
        }
        for tag in STAT_TAG_ORDER
    }
    return tags, dict(sorted(combinations_count.items()))


def _capacity_proportional_category_projection(
    category_pools: dict[str, Any], target: int
) -> dict[str, Any]:
    capacities = {
        category: min(
            role["object_scale_unique_objects"]
            for role in category_row["roles"].values()
        )
        for category, category_row in category_pools.items()
    }
    if target <= 0:
        raise ContractError("category projection target must be positive")
    zero = sorted(category for category, count in capacities.items() if count <= 0)
    if zero:
        return {
            "capacities": dict(sorted(capacities.items())),
            "reason": "zero essential-role capacity: " + ",".join(zero),
            "status": "CAPACITY_FAILURE",
            "target_scenes": target,
        }
    total_capacity = sum(capacities.values())
    quotas = {
        category: target * capacity // total_capacity
        for category, capacity in capacities.items()
    }
    remaining = target - sum(quotas.values())
    ranking = sorted(
        capacities,
        key=lambda category: (
            -(target * capacities[category] % total_capacity),
            category.encode("utf-8"),
        ),
    )
    for category in ranking[:remaining]:
        quotas[category] += 1
    multipliers: dict[str, dict[str, int]] = {}
    for category, capacity in capacities.items():
        multiplier = Fraction(
            quotas[category] * total_capacity,
            target * capacity,
        )
        if not Fraction(1, 3) <= multiplier <= 3:
            raise ContractError("rounded proportional category quota exceeds 3x bound")
        multipliers[category] = {
            "den": multiplier.denominator,
            "num": multiplier.numerator,
        }
    return {
        "capacities": dict(sorted(capacities.items())),
        "correction_multiplier_after_rounding": dict(sorted(multipliers.items())),
        "quotas": dict(sorted(quotas.items())),
        "status": "PROPOSED_AWAITING_USER_APPROVAL",
        "target_scenes": target,
    }


def _aggregate_snapshots(
    asset_rows: list[dict[str, Any]],
    scale_rows: list[dict[str, Any]],
    *,
    tag_contract_path: Path,
    source_partitions: tuple[str, ...] = (),
) -> dict[str, Any]:
    if len(scale_rows) != 8 * len(asset_rows):
        raise ContractError("scale snapshot does not contain eight rows per asset")
    asset_ids = tuple(row["asset_id"] for row in asset_rows)
    if asset_ids != tuple(sorted(set(asset_ids), key=lambda value: value.encode("ascii"))):
        raise ContractError("asset snapshot is duplicate or reordered")
    scale_keys = tuple((row["asset_id"], row["scale_bin_index"]) for row in scale_rows)
    expected_scale_keys = tuple((asset_id, scale) for asset_id in asset_ids for scale in range(8))
    if scale_keys != expected_scale_keys:
        raise ContractError("scale snapshot is missing, duplicate, or reordered")

    asset_tag_stats, asset_combinations = _tag_level_statistics(
        asset_rows, eligible_field="eligible_tags"
    )
    scale_tag_stats, scale_combinations = _tag_level_statistics(
        scale_rows, eligible_field="eligible_tags"
    )
    asset_tags = {row["asset_id"]: set(row["eligible_tags"]) for row in asset_rows}
    scale_tags = {
        (row["asset_id"], row["scale_bin_index"]): set(row["eligible_tags"])
        for row in scale_rows
    }
    asset_by_id = {row["asset_id"]: row for row in asset_rows}
    object_asset_sets: dict[str, set[str]] = {
        tag: set() for tag in STAT_TAG_ORDER
    }
    object_scale_sets: dict[str, set[tuple[str, int]]] = {
        tag: set() for tag in STAT_TAG_ORDER
    }
    for row in asset_rows:
        surface_id = row["general_rigid"]["surface_equivalence_id"]
        for tag in row["eligible_tags"]:
            object_asset_sets[tag].add(surface_id)
    for row in scale_rows:
        source = asset_by_id[row["asset_id"]]
        surface_id = source["general_rigid"]["surface_equivalence_id"]
        for tag in row["eligible_tags"]:
            object_scale_sets[tag].add((surface_id, row["scale_bin_index"]))
    category_pools: dict[str, Any] = {}
    role_asset_bins: dict[tuple[str, str], dict[str, tuple[int, ...]]] = {}
    bottlenecks: list[dict[str, Any]] = []
    for category, roles in CATEGORY_ROLES.items():
        role_rows: dict[str, Any] = {}
        role_asset_sets: dict[str, set[str]] = {}
        role_scale_sets: dict[str, set[tuple[str, int]]] = {}
        for role, expression in roles.items():
            all_of = set(expression["all_of"])
            any_of = set(expression["any_of"])

            def passes(tags: set[str]) -> bool:
                return all_of <= tags and (not any_of or bool(any_of & tags))

            asset_pool: set[str] = set()
            for source_asset_id, tags in asset_tags.items():
                if not passes(tags):
                    continue
                source = asset_by_id[source_asset_id]
                identity = source["general_rigid"]["surface_equivalence_id"]
                asset_pool.add(identity)
            scale_pool: set[tuple[str, int]] = set()
            for (source_asset_id, scale), tags in scale_tags.items():
                if not passes(tags):
                    continue
                source = asset_by_id[source_asset_id]
                identity = source["general_rigid"]["surface_equivalence_id"]
                scale_pool.add((identity, scale))
            scale_assets = {asset_id for asset_id, _ in scale_pool}
            bins: dict[str, list[int]] = defaultdict(list)
            for asset_id, scale in sorted(scale_pool):
                bins[asset_id].append(scale)
            role_asset_bins[(category, role)] = {
                asset_id: tuple(values) for asset_id, values in sorted(bins.items())
            }
            role_asset_sets[role] = asset_pool
            role_scale_sets[role] = scale_pool
            role_rows[role] = {
                "identity_authority": "quota_object_id=general_surface_equivalence_id",
                "object_scale_rows": len(scale_pool),
                "object_scale_unique_objects": len(scale_assets),
                "required_tags": {
                    "all_of": list(expression["all_of"]),
                    "any_of": list(expression["any_of"]),
                },
                "unique_objects": len(asset_pool),
                "scale_bin_counts": {
                    str(scale): {
                        # Asset-level routing is scale-independent, so its
                        # per-bin population is deliberately constant.
                        "object_scale_rows": sum(
                            candidate_scale == scale
                            for _, candidate_scale in scale_pool
                        ),
                        "object_scale_unique_objects": len(
                            {
                                asset_id
                                for asset_id, candidate_scale in scale_pool
                                if candidate_scale == scale
                            }
                        ),
                        "unique_objects": len(asset_pool),
                    }
                    for scale in range(8)
                },
            }
            bottlenecks.append(
                {
                    "object_scale_unique_objects": len(scale_assets),
                    "category": category,
                    "role": role,
                }
            )
        overlaps = []
        for left, right in combinations(roles, 2):
            overlaps.append(
                {
                    "object_scale_rows": len(role_scale_sets[left] & role_scale_sets[right]),
                    "left_role": left,
                    "right_role": right,
                    "unique_objects": len(role_asset_sets[left] & role_asset_sets[right]),
                }
            )
        category_pools[category] = {"overlaps": overlaps, "roles": role_rows}

    partition_assets: dict[str, set[str]] = defaultdict(set)
    partition_scale_rows: dict[str, set[tuple[str, int]]] = defaultdict(set)
    partition_surfaces: dict[str, set[str]] = defaultdict(set)
    partition_surface_scale_rows: dict[str, set[tuple[str, int]]] = defaultdict(set)
    tag_partition_assets: dict[str, dict[str, set[str]]] = {
        tag: defaultdict(set) for tag in STAT_TAG_ORDER
    }
    raw_multiplicity = Counter()
    surface_sources: dict[str, set[str]] = defaultdict(set)
    for row in asset_rows:
        asset_id = row["asset_id"]
        raw_multiplicity[asset_id] = row["provenance"]["raw_occurrence_count"]
        surface_id = row["general_rigid"]["surface_equivalence_id"]
        surface_sources[surface_id].add(asset_id)
        for partition in row["provenance"]["source_partition_counts"]:
            partition_assets[partition].add(asset_id)
            partition_surfaces[partition].add(surface_id)
            for scale in range(8):
                partition_scale_rows[partition].add((asset_id, scale))
                partition_surface_scale_rows[partition].add((surface_id, scale))
            for tag in row["eligible_tags"]:
                tag_partition_assets[tag][partition].add(surface_id)
    all_partitions = tuple(sorted(set(partition_assets) | set(source_partitions)))
    source_contributions = {
        partition: {
            "unique_source_assets": len(partition_assets[partition]),
            "unique_source_asset_scale_rows": len(partition_scale_rows[partition]),
            "unique_surfaces": len(partition_surfaces[partition]),
            "unique_surface_scale_rows": len(partition_surface_scale_rows[partition]),
        }
        for partition in all_partitions
    }
    tag_source_support = {
        tag: {
            partition: len(tag_partition_assets[tag][partition])
            for partition in all_partitions
        }
        for tag in STAT_TAG_ORDER
    }
    small_source_support = sorted(
        (
            {"partition": partition, "tag": tag, "unique_objects": count}
            for tag, partitions in tag_source_support.items()
            for partition, count in partitions.items()
        ),
        key=lambda row: (
            row["unique_objects"],
            row["tag"].encode("utf-8"),
            row["partition"].encode("utf-8"),
        ),
    )

    contract = load_tag_contract(tag_contract_path)
    for target in (100_000, 1_000_000):
        verify_projection_golden(
            contract,
            tag_contract_path.parent / f"tag-projection-golden-{target}-v1.json",
            target,
        )
    projections: dict[str, Any] = {}
    for target in (100_000, 1_000_000):
        try:
            projections[str(target)] = {
                "status": "PROJECTED",
                **project_role_pools(contract, target, role_asset_bins),
            }
        except ContractError as exc:
            projections[str(target)] = {
                "reason": str(exc),
                "status": "CAPACITY_FAILURE",
                "target_scenes": target,
            }

    smallest = min(
        bottlenecks,
        key=lambda row: (
            row["object_scale_unique_objects"],
            row["category"].encode("utf-8"),
            row["role"].encode("utf-8"),
        ),
        default=None,
    )
    return {
        "asset_level": {
            "observed_tag_combinations": asset_combinations,
            "tag_counts": asset_tag_stats,
            "total_unique_assets": len(asset_rows),
        },
        "object_equivalence_level": {
            "general_surface_count": len(
                {
                    row["general_rigid"]["surface_equivalence_id"]
                    for row in asset_rows
                }
            ),
            "strict_solid_count": len(
                {
                    row["strict_evidence"]["asset_id"]
                    for row in asset_rows
                    if row["strict_evidence"] is not None
                    and row["strict_evidence"]["asset_id"] is not None
                }
            ),
            "tag_counts": {
                tag: {
                    "eligible_count": len(object_asset_sets[tag]),
                    "eligible_scale_rows": len(object_scale_sets[tag]),
                    "identity_authority": "quota_object_id=general_surface_equivalence_id",
                }
                for tag in STAT_TAG_ORDER
            },
        },
        "asset_scale_level": {
            "observed_tag_combinations": scale_combinations,
            "tag_counts": scale_tag_stats,
            "total_asset_scale_rows": len(scale_rows),
        },
        "category_pools": category_pools,
        "capacity_proportional_category_policy": {
            "capacity_definition": "E[c]=min_r unique_scale_ready_quota_object_ids[c,r]",
            "correction_bound": {"maximum": 3, "minimum": {"den": 3, "num": 1}},
            "identity_authority": "quota_object_id=general_surface_equivalence_id",
            "projections": {
                str(target): _capacity_proportional_category_projection(
                    category_pools, target
                )
                for target in (100_000, 1_000_000)
            },
            "user_approval_required": True,
        },
        "diversity": {
            "duplicate_heavy_top_assets": [
                {"asset_id": asset_id, "raw_occurrence_count": count}
                for asset_id, count in sorted(
                    raw_multiplicity.items(),
                    key=lambda row: (-row[1], row[0].encode("ascii")),
                )[:20]
            ],
            "maximum_raw_occurrence_multiplicity": max(raw_multiplicity.values(), default=0),
            "reused_asset_count": sum(value > 1 for value in raw_multiplicity.values()),
            "source_encoding_count": len(asset_rows),
            "surface_equivalence_count": len(surface_sources),
            "surface_fingerprint_face_truncated_source_count": sum(
                row["general_rigid"]["surface_fingerprint_face_truncated"]
                for row in asset_rows
            ),
            "surface_fingerprint_vertex_truncated_source_count": sum(
                row["general_rigid"]["surface_fingerprint_vertex_truncated"]
                for row in asset_rows
            ),
            "surfaces_with_multiple_source_encodings": sum(
                len(values) > 1 for values in surface_sources.values()
            ),
            "top_duplicate_surface_encodings": [
                {
                    "source_encoding_count": len(source_ids),
                    "surface_equivalence_id": surface_id,
                }
                for surface_id, source_ids in sorted(
                    surface_sources.items(),
                    key=lambda row: (-len(row[1]), row[0].encode("ascii")),
                )[:20]
            ],
        },
        "pool_bottleneck": smallest,
        "projections": projections,
        "sampling_policy": {
            "maximum_reuse_cap": 60,
            "raw_multiplicity_weight": 0,
            "sampling_unit": "unique_object_equivalence_first_then_eligible_scale",
        },
        "small_source_support": small_source_support,
        "source_contributions": source_contributions,
        "tag_source_support_unique_objects": tag_source_support,
    }


def _validate_invocation_record(
    path: Path,
    *,
    run_identity_sha256: str,
    shard_rows: list[dict[str, Any]],
) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    record = _canonical_object(path)
    if set(record) != {
        "initial_committed_shards",
        "run_identity_sha256",
        "schema",
        "shard_count",
    } or record.get("schema") != "comob-v2-tagging-invocation-start-v1":
        raise ContractError("tagging invocation-start schema is not closed")
    if record["run_identity_sha256"] != run_identity_sha256:
        raise ContractError("invocation start belongs to another run identity")
    if record["shard_count"] != len(shard_rows):
        raise ContractError("invocation start shard count differs from committed run")
    rows = record["initial_committed_shards"]
    if not isinstance(rows, list):
        raise ContractError("invocation start committed shard list is invalid")
    resumed: list[int] = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "commit_sha256",
            "item_count",
            "processing_seconds",
            "shard_index",
        }:
            raise ContractError("invocation start contains a malformed commit witness")
        index = row["shard_index"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index >= len(shard_rows)
        ):
            raise ContractError("invocation start contains a foreign shard index")
        expected = shard_rows[index]
        if row != {
            "commit_sha256": expected["commit_sha256"],
            "item_count": expected["item_count"],
            "processing_seconds": expected["processing_seconds"],
            "shard_index": index,
        }:
            raise ContractError("invocation start does not bind the observed commit")
        resumed.append(index)
    if resumed != sorted(set(resumed)):
        raise ContractError("invocation start shard witnesses are duplicate or reordered")
    fresh = tuple(index for index in range(len(shard_rows)) if index not in set(resumed))
    return tuple(resumed), fresh, _sha256_file(path)


def _validate_run_summary(
    summary: dict[str, Any],
    *,
    run_identity_sha256: str,
    item_count: int,
    result_bytes: int,
    result_sha256: str,
    status_counts: Counter[str],
    cumulative_processing_seconds: float,
    shard_rows: list[dict[str, Any]],
    invocation_record_sha256: str,
    expected_resumed_indices: tuple[int, ...],
    expected_fresh_indices: tuple[int, ...],
) -> None:
    expected_fields = {
        "cumulative_processing_seconds",
        "elapsed_seconds",
        "fresh_count",
        "fresh_shard_indices",
        "invocation_elapsed_seconds",
        "invocation_record_sha256",
        "item_count",
        "output_bytes",
        "rejected_count",
        "repeat_proxy_determinism_check",
        "resumed_count",
        "resumed_processing_seconds",
        "resumed_shard_indices",
        "run_identity_sha256",
        "schema",
        "shard_size",
        "tag_results_sha256",
        "tagged_count",
        "task_timeout_seconds",
        "throughput_fresh_items_per_second",
        "throughput_items_per_second",
        "worker_count",
    }
    if set(summary) != expected_fields:
        raise ContractError("tagging run summary schema fields are not closed")
    if summary.get("schema") != "comob-v2-tagging-run-summary-v1":
        raise ContractError("unexpected tagging run summary schema")
    expected = {
        "item_count": item_count,
        "output_bytes": result_bytes,
        "tag_results_sha256": result_sha256,
        "tagged_count": status_counts["tagged"],
        "rejected_count": status_counts["rejected"],
        "run_identity_sha256": run_identity_sha256,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ContractError(f"run summary {key} differs from closed results")
    if summary["invocation_record_sha256"] != invocation_record_sha256:
        raise ContractError("run summary does not bind the invocation start record")
    for key in (
        "fresh_count",
        "item_count",
        "output_bytes",
        "rejected_count",
        "resumed_count",
        "shard_size",
        "tagged_count",
        "worker_count",
    ):
        value = summary[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractError(f"run summary {key} is not a nonnegative integer")
    if summary["worker_count"] == 0 or summary["shard_size"] == 0:
        raise ContractError("run summary worker/shard size is zero")
    if summary["fresh_count"] + summary["resumed_count"] != item_count:
        raise ContractError("run summary fresh/resumed counts do not cover membership")
    all_indices = tuple(range(len(shard_rows)))
    index_sets: dict[str, tuple[int, ...]] = {}
    for field in ("fresh_shard_indices", "resumed_shard_indices"):
        values = summary[field]
        if (
            not isinstance(values, list)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in values)
            or tuple(values) != tuple(sorted(set(values)))
            or any(value not in all_indices for value in values)
        ):
            raise ContractError(f"run summary {field} is not a canonical shard set")
        index_sets[field] = tuple(values)
    fresh_indices = index_sets["fresh_shard_indices"]
    resumed_indices = index_sets["resumed_shard_indices"]
    if (
        fresh_indices != expected_fresh_indices
        or resumed_indices != expected_resumed_indices
    ):
        raise ContractError("run summary fresh/resumed sets differ from invocation start")
    if tuple(sorted(fresh_indices + resumed_indices)) != all_indices:
        raise ContractError("run summary fresh/resumed shard sets do not partition the run")
    expected_fresh_count = sum(shard_rows[index]["item_count"] for index in fresh_indices)
    expected_resumed_count = sum(shard_rows[index]["item_count"] for index in resumed_indices)
    if summary["fresh_count"] != expected_fresh_count or summary["resumed_count"] != expected_resumed_count:
        raise ContractError("run summary fresh/resumed counts differ from shard sets")
    for key in ("cumulative_processing_seconds", "elapsed_seconds"):
        value = summary.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or not math.isclose(
            float(value), cumulative_processing_seconds, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ContractError(f"run summary {key} differs from shard commits")
    resumed_processing = summary["resumed_processing_seconds"]
    expected_resumed_processing = sum(
        shard_rows[index]["processing_seconds"] for index in resumed_indices
    )
    if (
        isinstance(resumed_processing, bool)
        or not isinstance(resumed_processing, (int, float))
        or not math.isfinite(resumed_processing)
        or resumed_processing < 0
        or not math.isclose(
            float(resumed_processing),
            expected_resumed_processing,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ):
        raise ContractError("run summary resumed processing time differs from resumed shards")
    invocation_elapsed = summary["invocation_elapsed_seconds"]
    fresh_processing = cumulative_processing_seconds - expected_resumed_processing
    if (
        isinstance(invocation_elapsed, bool)
        or not isinstance(invocation_elapsed, (int, float))
        or not math.isfinite(invocation_elapsed)
        or invocation_elapsed <= 0
        or invocation_elapsed + 1e-9 < fresh_processing
    ):
        raise ContractError("run summary invocation wall time is invalid")
    fresh_rate = summary["throughput_fresh_items_per_second"]
    if expected_fresh_count == 0:
        if fresh_rate is not None:
            raise ContractError("fully resumed run reports a fresh throughput")
    elif (
        isinstance(fresh_rate, bool)
        or not isinstance(fresh_rate, (int, float))
        or not math.isfinite(fresh_rate)
        or fresh_rate < 0
        or not math.isclose(
            float(fresh_rate),
            expected_fresh_count / float(invocation_elapsed),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ContractError("run summary fresh throughput is inconsistent")
    expected_rate = item_count / max(cumulative_processing_seconds, 1e-9)
    cumulative_rate = summary["throughput_items_per_second"]
    if (
        isinstance(cumulative_rate, bool)
        or not isinstance(cumulative_rate, (int, float))
        or not math.isfinite(cumulative_rate)
        or cumulative_rate < 0
        or not math.isclose(
        float(cumulative_rate),
        expected_rate,
        rel_tol=1e-12,
        abs_tol=1e-12,
        )
    ):
        raise ContractError("run summary cumulative throughput is inconsistent")


def _markdown(statistics: dict[str, Any], statistics_json_sha256: str) -> bytes:
    membership = statistics["membership"]
    aggregate = statistics["tag_snapshot_statistics"]
    speed = statistics["speed"]
    front_groups = membership["task_partition_counts"].get("3D_FRONT", 0)
    trellis_tasks = membership["task_membership_count"] - front_groups
    revised_boundary = membership["pipeline_boundary_accounting"].get("general_surface")
    strict_accounting = membership.get("strict_evidence", {})
    overview_extra = []
    if revised_boundary is not None:
        strict_status = strict_accounting.get("status_counts", {})
        overview_extra = [
            f"- general-rigid tagged rows: **{revised_boundary['accepted_rows']:,}**",
            f"- strict evidence available / unavailable: "
            f"**{strict_status.get('available', 0):,} / "
            f"{strict_status.get('unavailable', 0):,}**",
            f"- topology-recovered general rows: "
            f"**{strict_accounting.get('topology_recovered_rows', 0):,}**",
        ]
    lines = [
        "# COMOB-v2 full tagging statistics",
        "",
        "## 한눈에 보기",
        "",
        f"- full task membership: **{membership['task_membership_count']:,}** "
        f"(Trellis {trellis_tasks:,} + 3D-FRONT groups {front_groups:,})",
        f"- raw source records: **{membership['raw_source_record_count']:,}** "
        f"(3D-FRONT occurrence {membership['front_occurrence_count']:,} 포함)",
        f"- tagged / rejected: **{membership['status_counts'].get('tagged', 0):,} / "
        f"{membership['status_counts'].get('rejected', 0):,}**",
        *overview_extra,
        f"- tagged source identities: **{aggregate['asset_level']['total_unique_assets']:,}**",
        f"- unique decoded surfaces: **{aggregate['object_equivalence_level']['general_surface_count']:,}**",
        f"- unique strict solids: **{aggregate['object_equivalence_level']['strict_solid_count']:,}**",
        f"- asset-scale rows: **{aggregate['asset_scale_level']['total_asset_scale_rows']:,}**",
        f"- committed shard processing time: **{speed['committed_shard_processing_seconds']:.2f} s**",
        f"- current invocation wall time through merged-result fsync: "
        f"**{speed['current_invocation_wall_seconds']:.2f} s**",
        f"- cumulative throughput: **{speed['throughput_items_per_second']:.3f} items/s**",
        f"- tag-results SHA-256: `{statistics['artifacts']['tag_results_sha256']}`",
        f"- statistics JSON SHA-256: `{statistics_json_sha256}`",
        "",
        "모든 수치는 catalog → ordered terminal result → paired shard commit → telemetry → "
        "asset/scale snapshot의 exact ID/hash/status join을 통과한 뒤 계산되었습니다.",
        "",
        "## Source catalog accounting",
        "",
        f"- 3D-FRONT houses / rooms / occurrences / UUIDs / congruence groups: "
        f"**{membership['front_house_count']:,} / {membership['front_room_count']:,} / "
        f"{membership['front_occurrence_count']:,} / {membership['front_uuid_count']:,} / "
        f"{membership['front_congruence_admitted_group_count']:,}**",
        f"- 3D-FRONT congruence rejections before tagging: "
        f"**{membership['front_congruence_rejection_count']:,}**",
        "",
        "### Trellis suffix identity",
        "",
        "| suffix | source rows | tagged | rejected |",
        "|---|---:|---:|---:|",
    ]
    trellis_terminal = membership["source_terminal_accounting"]["trellis_route_suffixes"]
    for suffix, count in membership["trellis_route_suffix_counts"].items():
        terminal = trellis_terminal[suffix]
        lines.append(
            f"| `{suffix}` | {count:,} | {terminal['tagged']:,} | {terminal['rejected']:,} |"
        )
    boundary = membership["pipeline_boundary_accounting"]
    lines.extend(
        [
            "",
            "### Import / canonical boundary identity",
            "",
            "| boundary | accepted | rejected at/before boundary | unavailable/interrupted | total |",
            "|---|---:|---:|---:|---:|",
            f"| import | {boundary['import']['accepted_rows']:,} | "
            f"{boundary['import']['rejected_rows']:,} | "
            f"{boundary['import']['unavailable_or_interrupted_rows']:,} | "
            f"{boundary['import']['total_rows']:,} |",
            f"| canonical | {boundary['canonical']['accepted_rows']:,} | "
            f"{boundary['canonical']['rejected_rows'] + boundary['canonical']['not_reached_rows']:,} | "
            f"{boundary['canonical']['unavailable_or_interrupted_rows']:,} | "
            f"{boundary['canonical']['total_rows']:,} |",
            "",
        "## Tag별 후보 수",
        "",
        "| tag | eligible source IDs | source eligible % | unique objects | source-scale rows | object-scale rows |",
        "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for tag in STAT_TAG_ORDER:
        asset = aggregate["asset_level"]["tag_counts"][tag]
        scale = aggregate["asset_scale_level"]["tag_counts"][tag]
        objects = aggregate["object_equivalence_level"]["tag_counts"][tag]
        lines.append(
            f"| `{tag}` | {asset['eligible_count']:,} | {asset['eligible_percentage']:.2f}% | "
            f"{objects['eligible_count']:,} | {scale['eligible_count']:,} | "
            f"{objects['eligible_scale_rows']:,} |"
        )
    lines.extend(
        [
            "",
            "## Category × role pool",
            "",
            "| category | role | unique objects | eligible object-scale rows | scale-pool unique objects |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for category, category_row in aggregate["category_pools"].items():
        for role, row in category_row["roles"].items():
            lines.append(
                f"| {category} | {role} | {row['unique_objects']:,} | "
                f"{row['object_scale_rows']:,} | {row['object_scale_unique_objects']:,} |"
            )
    lines.extend(
        [
            "",
            "### Category × role × scale bin",
            "",
            "| category | role | bin | unique objects | object-scale rows | scale-pool unique objects |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for category, category_row in aggregate["category_pools"].items():
        for role, row in category_row["roles"].items():
            for scale, counts in row["scale_bin_counts"].items():
                lines.append(
                    f"| {category} | {role} | {scale} | "
                    f"{counts['unique_objects']:,} | "
                    f"{counts['object_scale_rows']:,} | "
                    f"{counts['object_scale_unique_objects']:,} |"
                )
    bottleneck = aggregate["pool_bottleneck"]
    if bottleneck is not None:
        lines.extend(
            [
                "",
                f"최소 pool은 **{bottleneck['category']}:{bottleneck['role']}**이며 "
                f"scale-eligible unique object는 **{bottleneck['object_scale_unique_objects']:,}개**입니다.",
            ]
        )
    lines.extend(["", "### Role overlap", "", "| category | roles | asset overlap | asset-scale overlap |", "|---|---|---:|---:|"])
    overlap_count = 0
    for category, category_row in aggregate["category_pools"].items():
        for row in category_row["overlaps"]:
            overlap_count += 1
            lines.append(
                f"| {category} | {row['left_role']} ∩ {row['right_role']} | "
                f"{row['unique_objects']:,} | {row['object_scale_rows']:,} |"
            )
    if not overlap_count:
        lines.append("| - | single-role categories only | 0 | 0 |")

    lines.extend(
        [
            "",
            "## Source contribution 및 terminal 결과",
            "",
            "| source partition | task rows | tagged rows | source identities | unique surfaces | surface-scale rows |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    terminal = membership["task_partition_counts"]
    tagged = membership["tagged_partition_counts"]
    sources = aggregate["source_contributions"]
    for partition in sorted(terminal):
        source = sources.get(
            partition,
            {
                "unique_source_assets": 0,
                "unique_surfaces": 0,
                "unique_surface_scale_rows": 0,
            },
        )
        lines.append(
            f"| {partition} | {terminal[partition]:,} | {tagged.get(partition, 0):,} | "
            f"{source['unique_source_assets']:,} | {source['unique_surfaces']:,} | "
            f"{source['unique_surface_scale_rows']:,} |"
        )
    lines.extend(
        [
            "",
            "### Partition-specific rejection taxonomy",
            "",
            "| partition | failure code | rejected groups/rows |",
            "|---|---|---:|",
        ]
    )
    for partition, row in membership["source_terminal_accounting"]["partitions"].items():
        if not row["failure_codes"]:
            lines.append(f"| {partition} | (none) | 0 |")
        for code, count in row["failure_codes"].items():
            lines.append(f"| {partition} | `{code}` | {count:,} |")
    front_terminal = membership["source_terminal_accounting"]["front"]
    lines.extend(
        [
            "",
            f"3D-FRONT terminal group tagged/rejected: "
            f"**{front_terminal['group_status_counts']['tagged']:,} / "
            f"{front_terminal['group_status_counts']['rejected']:,}**; "
            f"occurrence-weighted tagged/rejected: "
            f"**{front_terminal['occurrence_status_counts']['tagged']:,} / "
            f"{front_terminal['occurrence_status_counts']['rejected']:,}**.",
        ]
    )
    lines.extend(["", "### Rejection taxonomy", "", "| code | count |", "|---|---:|"])
    for code, count in membership["failure_codes"].items():
        lines.append(f"| `{code}` | {count:,} |")
    if strict_accounting.get("failure_codes"):
        lines.extend(
            [
                "",
                "### General로 회수된 strict-evidence 실패",
                "",
                "이 항목들은 terminal rejection이 아니며 `general_rigid` pool에는 남아 있습니다.",
                "",
                "| strict failure code | recovered rows |",
                "|---|---:|",
            ]
        )
        for code, count in strict_accounting["failure_codes"].items():
            lines.append(f"| `{code}` | {count:,} |")

    lines.extend(["", "## Observed tag combinations", "", "### Asset level", "", "| combination | count |", "|---|---:|"])
    for name, count in aggregate["asset_level"]["observed_tag_combinations"].items():
        lines.append(f"| `{name}` | {count:,} |")
    lines.extend(["", "### Asset-scale level", "", "| combination | count |", "|---|---:|"])
    for name, count in aggregate["asset_scale_level"]["observed_tag_combinations"].items():
        lines.append(f"| `{name}` | {count:,} |")

    lines.extend(["", "## 100K / 1M structural reuse projection", ""])
    for target in ("100000", "1000000"):
        projection = aggregate["projections"][target]
        if projection["status"] != "PROJECTED":
            lines.extend(
                [
                    f"### {int(target):,} scenes",
                    "",
                    f"- **CAPACITY FAILURE**: {projection['reason']}",
                    "",
                ]
            )
            continue
        reuse = projection["global_reuse"]
        lines.extend(
            [
                f"### {int(target):,} scenes",
                "",
                f"- object draws: {projection['total_object_draws']:,}",
                f"- eligible asset union: {reuse['eligible_asset_count']:,}",
                f"- reuse p50 / p95 / positive p99 / max: "
                f"{reuse['p50']:,} / {reuse['p95']:,} / {reuse['positive_p99']:,} / {reuse['maximum']:,}",
                f"- mean reuse: {reuse['mean']['num']}/{reuse['mean']['den']}",
                f"- Gini: {reuse['gini']['num']}/{reuse['gini']['den']}",
                f"- proposed max-reuse cap 60: **{'PASS' if projection['maximum_reuse_cap_passes'] else 'FAIL'}**",
                "",
            ]
        )

    lines.extend(
        [
            "## 다양성 / 중복",
            "",
            f"- raw occurrence가 2개 이상인 canonical asset: "
            f"{aggregate['diversity']['reused_asset_count']:,}",
            f"- tagged source encodings / decoded surface equivalence: "
            f"{aggregate['diversity']['source_encoding_count']:,} / "
            f"{aggregate['diversity']['surface_equivalence_count']:,}",
            f"- source encoding이 2개 이상인 동일 surface: "
            f"{aggregate['diversity']['surfaces_with_multiple_source_encodings']:,}",
            f"- 65,536-row bounded fingerprint가 적용된 source (vertex / face): "
            f"{aggregate['diversity']['surface_fingerprint_vertex_truncated_source_count']:,} / "
            f"{aggregate['diversity']['surface_fingerprint_face_truncated_source_count']:,}",
            f"- 단일 asset 최대 raw occurrence multiplicity: "
            f"{aggregate['diversity']['maximum_raw_occurrence_multiplicity']:,}",
            "- sampling proposal: raw multiplicity를 weight로 쓰지 않고 surface/strict object equivalence를 먼저 뽑은 뒤 eligible scale을 순환",
            "",
            "| top duplicate asset | raw occurrences |",
            "|---|---:|",
        ]
    )
    for row in aggregate["diversity"]["duplicate_heavy_top_assets"]:
        lines.append(f"| `{row['asset_id']}` | {row['raw_occurrence_count']:,} |")
    lines.extend(
        [
            "",
            "| top duplicate surface | source encodings |",
            "|---|---:|",
        ]
    )
    for row in aggregate["diversity"]["top_duplicate_surface_encodings"]:
        lines.append(
            f"| `{row['surface_equivalence_id']}` | "
            f"{row['source_encoding_count']:,} |"
        )

    lines.extend(
        [
            "",
            "## Cavity / proxy 및 속도",
            "",
            f"- cavity-bearing source identities / strict solids: "
            f"{statistics['geometry']['cavity_asset_count']:,} / "
            f"{statistics['geometry']['cavity_strict_solid_count']:,}",
            f"- converged cavities: {statistics['geometry']['cavity_count']:,}",
            f"- general-envelope source identities / decoded surfaces: "
            f"{statistics['geometry']['general_envelope_asset_count']:,} / "
            f"{statistics['geometry']['general_surface_count']:,}",
            f"- strict proxy-valid source identities / strict solids: "
            f"{statistics['geometry']['strict_proxy_valid_asset_count']:,} / "
            f"{statistics['geometry']['strict_proxy_valid_solid_count']:,}",
            f"- all tagged proxy-authority-valid source identities: "
            f"{statistics['geometry']['proxy_valid_asset_count']:,}",
            f"- workers: {speed['worker_count']}",
            f"- item latency p50 / p95: {speed['item_latency_p50_seconds']} / {speed['item_latency_p95_seconds']} s",
            f"- peak measured worker RSS: {speed['peak_worker_rss_kib'] / 1024:.1f} MiB",
            f"- total attempts / measured attempts: {speed['attempt_count']:,} / "
            f"{speed['measured_attempt_count']:,}",
            f"- RSS unavailable attempts: {speed['rss_unavailable_attempt_count']:,}",
            f"- verified/decoded source bytes (measured rows): {speed['source_bytes']:,}",
            f"- source bytes unavailable attempts: {speed['source_bytes_unavailable_attempt_count']:,}",
            "",
            "## 판단할 지점",
            "",
            "1. 위 tag vocabulary와 category-role mapping을 유지할지",
            "2. 최소 role pool 및 containing container pool이 충분한지",
            "3. unique-object-equivalence-first sampling과 reuse cap 60을 그대로 적용할지",
            "",
            "이 통계는 structural tag pool만 측정합니다. 실제 placement 성공률은 상대 scale ≥0.3, "
            "parameterized placement, MuJoCo replay, penetration/floating, unique classification을 추가로 통과해야 합니다.",
            "",
        ]
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_statistics(
    *,
    tag_results_path: Path,
    run_summary_path: Path,
    run_identity_path: Path,
    invocation_record_path: Path,
    shard_root: Path,
    telemetry_root: Path,
    commit_root: Path,
    source_snapshot_path: Path,
    front_groups_path: Path,
    catalog_summary_path: Path,
    tag_contract_path: Path,
    asset_snapshot_path: Path,
    scale_snapshot_path: Path,
    output_json_path: Path,
    output_markdown_path: Path,
    output_manifest_path: Path,
    membership_path: Path | None = None,
) -> dict[str, Any]:
    expected_ids, task_rows, catalog_evidence = _load_catalog(
        source_snapshot_path=source_snapshot_path,
        front_groups_path=front_groups_path,
        catalog_summary_path=catalog_summary_path,
    )
    production_membership = None
    if membership_path is not None:
        membership_payload = membership_path.read_bytes()
        production_membership = validate_production_membership_against_catalog(
            json.loads(membership_payload),
            (
                (row["partition"], item_id)
                for item_id, row in task_rows.items()
            ),
        )
        if canonical_dumps(production_membership) + b"\n" != membership_payload:
            raise ContractError("production membership is not canonical JSON")
        if (
            production_membership["source_snapshot_sha256"]
            != _sha256_file(source_snapshot_path)
            or production_membership["front_groups_sha256"]
            != _sha256_file(front_groups_path)
            or production_membership["catalog_summary_sha256"]
            != _sha256_file(catalog_summary_path)
        ):
            raise ContractError("production membership source binding differs")
        selected_pairs = production_membership["item_ids"]
        if any(
            item_id not in task_rows or task_rows[item_id]["partition"] != partition
            for partition, item_id in selected_pairs
        ):
            raise ContractError("production membership differs from source catalog")
        expected_ids = tuple(item_id for _, item_id in selected_pairs)
        task_rows = {item_id: task_rows[item_id] for item_id in expected_ids}
        catalog_evidence = _catalog_evidence_for_membership(expected_ids, task_rows)
    run_identity = _canonical_object(run_identity_path)
    run_identity_sha256 = _verify_run_identity(run_identity)
    requires_general_evidence = "general_role_contract_sha256" in run_identity
    if run_identity["implementation_sha256"] != _implementation_sha256():
        raise ContractError("current implementation differs from tagging run identity")
    if run_identity["source_snapshot_sha256"] != _sha256_file(source_snapshot_path):
        raise ContractError("run identity source snapshot hash mismatch")
    if run_identity["front_groups_sha256"] != _sha256_file(front_groups_path):
        raise ContractError("run identity front group hash mismatch")
    if run_identity["catalog_summary_sha256"] != _sha256_file(catalog_summary_path):
        raise ContractError("run identity catalog summary hash mismatch")
    if run_identity["tag_contract_sha256"] != _sha256_file(tag_contract_path):
        raise ContractError("run identity tag contract hash mismatch")
    if (
        production_membership is not None
        and run_identity["manifest_sha256"]
        != production_membership["manifest_sha256"]
    ):
        raise ContractError("run identity manifest differs from production membership")
    if requires_general_evidence and run_identity["general_role_contract_sha256"] != _sha256_file(
        GENERAL_ROLE_CONTRACT_PATH
    ):
        raise ContractError("run identity general role contract hash mismatch")
    _bind_gltf_catalog_provenance(task_rows, run_identity)
    membership_bytes = canonical_dumps(
        {"item_ids": list(expected_ids), "schema": "comob-v2-tagging-membership-v1"}
    )
    if run_identity["membership_count"] != len(expected_ids) or run_identity[
        "membership_sha256"
    ] != hashlib.sha256(membership_bytes).hexdigest():
        raise ContractError("run identity does not bind the exact tagging membership")

    shard_size = run_identity["shard_size"]
    records, statuses, shard_hashes, shard_bytes, result_sha256 = _load_and_join_results(
        tag_results_path=tag_results_path,
        expected_ids=expected_ids,
        task_rows=task_rows,
        shard_size=shard_size,
    )
    speed, cumulative_seconds, shard_set = _validate_shards_and_telemetry(
        expected_ids=expected_ids,
        statuses=statuses,
        merged_shard_hashes=shard_hashes,
        merged_shard_bytes=shard_bytes,
        shard_size=shard_size,
        task_timeout_seconds=run_identity["task_timeout_seconds"],
        run_identity_sha256=run_identity_sha256,
        shard_root=shard_root,
        telemetry_root=telemetry_root,
        commit_root=commit_root,
        requires_general_evidence=requires_general_evidence,
    )
    resumed_indices, fresh_indices, invocation_record_sha256 = (
        _validate_invocation_record(
            invocation_record_path,
            run_identity_sha256=run_identity_sha256,
            shard_rows=shard_set["rows"],
        )
    )
    status_counts = Counter(statuses.values())
    summary = _canonical_object(run_summary_path)
    for field in (
        "repeat_proxy_determinism_check",
        "shard_size",
        "task_timeout_seconds",
        "worker_count",
    ):
        if summary.get(field) != run_identity.get(field):
            raise ContractError(f"run summary {field} differs from run identity")
    _validate_run_summary(
        summary,
        run_identity_sha256=run_identity_sha256,
        item_count=len(expected_ids),
        result_bytes=tag_results_path.stat().st_size,
        result_sha256=result_sha256,
        status_counts=status_counts,
        cumulative_processing_seconds=cumulative_seconds,
        shard_rows=shard_set["rows"],
        invocation_record_sha256=invocation_record_sha256,
        expected_resumed_indices=resumed_indices,
        expected_fresh_indices=fresh_indices,
    )

    asset_rows, scale_rows, terminal = _build_snapshots(
        records, requires_general_evidence=requires_general_evidence
    )
    terminal_source = terminal["source_terminal_accounting"]
    if {
        suffix: row["total"]
        for suffix, row in terminal_source["trellis_route_suffixes"].items()
    } != catalog_evidence["trellis_route_suffix_counts"]:
        raise ContractError("terminal Trellis suffix identity differs from source catalog")
    if (
        terminal_source["front"]["group_status_counts"]["total"]
        != catalog_evidence["front_group_count"]
        or terminal_source["front"]["occurrence_status_counts"]["total"]
        != catalog_evidence["front_occurrence_count"]
        or {
            category: row["total"]
            for category, row in terminal_source["front"][
                "category_occurrence_status_counts"
            ].items()
        }
        != catalog_evidence["front_category_occurrences"]
    ):
        raise ContractError("terminal 3D-FRONT accounting differs from source catalog")
    expected_tagged_raw_occurrences = (
        sum(
            row["tagged"]
            for row in terminal_source["trellis_route_suffixes"].values()
        )
        + terminal_source["front"]["occurrence_status_counts"]["tagged"]
    )
    if sum(
        row["provenance"]["raw_occurrence_count"] for row in asset_rows
    ) != expected_tagged_raw_occurrences:
        raise ContractError("asset snapshot provenance multiplicity is not closed")
    asset_bytes = _snapshot_bytes(asset_rows)
    scale_bytes = _snapshot_bytes(scale_rows)
    _atomic_write(asset_snapshot_path, asset_bytes)
    _atomic_write(scale_snapshot_path, scale_bytes)
    snapshot_statistics = _aggregate_snapshots(
        asset_rows,
        scale_rows,
        tag_contract_path=tag_contract_path,
        source_partitions=tuple(terminal["task_partition_counts"]),
    )
    geometry = {
        "cavity_asset_count": sum(row["cavity"]["count"] > 0 for row in asset_rows),
        "cavity_strict_solid_count": len(
            {
                row["strict_evidence"]["asset_id"]
                for row in asset_rows
                if row["cavity"]["count"] > 0
                and row["strict_evidence"] is not None
                and row["strict_evidence"]["asset_id"] is not None
            }
        ),
        "cavity_count": sum(row["cavity"]["count"] for row in asset_rows),
        "general_envelope_asset_count": sum(
            row["general_rigid"] is not None for row in asset_rows
        ),
        "general_surface_count": len(
            {
                row["general_rigid"]["surface_equivalence_id"]
                for row in asset_rows
                if row["general_rigid"] is not None
            }
        ),
        "proxy_valid_asset_count": sum(row["proxy"]["valid"] for row in asset_rows),
        "strict_proxy_valid_asset_count": sum(
            row["strict_evidence"] is not None
            and row["strict_evidence"]["status"] == "available"
            and row["proxy"]["valid"]
            for row in asset_rows
        ),
        "strict_proxy_valid_solid_count": len(
            {
                row["strict_evidence"]["asset_id"]
                for row in asset_rows
                if row["strict_evidence"] is not None
                and row["strict_evidence"]["status"] == "available"
                and row["proxy"]["valid"]
            }
        ),
    }
    speed.update(
        {
            "committed_shard_processing_seconds": cumulative_seconds,
            "current_invocation_wall_seconds": summary["invocation_elapsed_seconds"],
            "current_invocation_nonfresh_or_finalization_seconds": (
                summary["invocation_elapsed_seconds"]
                - (
                    cumulative_seconds
                    - summary["resumed_processing_seconds"]
                )
            ),
            "resumed_committed_processing_seconds": summary[
                "resumed_processing_seconds"
            ],
            "throughput_fresh_items_per_second": summary[
                "throughput_fresh_items_per_second"
            ],
            "throughput_items_per_second": summary["throughput_items_per_second"],
            "worker_count": summary["worker_count"],
        }
    )
    membership = {
        **catalog_evidence,
        **terminal,
        "pipeline_boundary_accounting": _pipeline_boundary_accounting(
            records, speed["stage_completion_status_counts"]
        ),
    }
    statistics: dict[str, Any] = {
        "artifacts": {
            "asset_snapshot_sha256": hashlib.sha256(asset_bytes).hexdigest(),
            "catalog_summary_sha256": _sha256_file(catalog_summary_path),
            "front_groups_sha256": _sha256_file(front_groups_path),
            "general_role_contract_sha256": (
                _sha256_file(GENERAL_ROLE_CONTRACT_PATH)
                if requires_general_evidence
                else None
            ),
            "invocation_record_sha256": invocation_record_sha256,
            "production_membership_sha256": (
                _sha256_file(membership_path)
                if membership_path is not None
                else None
            ),
            "run_identity_sha256": run_identity_sha256,
            "run_summary_sha256": _sha256_file(run_summary_path),
            "scale_snapshot_sha256": hashlib.sha256(scale_bytes).hexdigest(),
            "shard_set_sha256": shard_set["shard_set_sha256"],
            "source_snapshot_sha256": _sha256_file(source_snapshot_path),
            "tag_contract_sha256": _sha256_file(tag_contract_path),
            "tag_results_sha256": result_sha256,
        },
        "geometry": geometry,
        "membership": membership,
        "schema": "comob-v2-full-tag-statistics-v3",
        "speed": speed,
        "tag_snapshot_statistics": snapshot_statistics,
    }
    statistics_bytes = canonical_dumps(statistics) + b"\n"
    _atomic_write(output_json_path, statistics_bytes)
    statistics_sha256 = hashlib.sha256(statistics_bytes).hexdigest()
    markdown_bytes = _markdown(statistics, statistics_sha256)
    _atomic_write(output_markdown_path, markdown_bytes)
    manifest = {
        "inputs": {
            **(
                {
                    "production_membership": {
                        "path": str(membership_path),
                        "sha256": _sha256_file(membership_path),
                        "size": membership_path.stat().st_size,
                    }
                }
                if membership_path is not None
                else {}
            ),
            "catalog_summary": {
                "path": str(catalog_summary_path),
                "sha256": _sha256_file(catalog_summary_path),
                "size": catalog_summary_path.stat().st_size,
            },
            "front_groups": {
                "path": str(front_groups_path),
                "sha256": _sha256_file(front_groups_path),
                "size": front_groups_path.stat().st_size,
            },
            "general_role_contract": {
                "path": str(GENERAL_ROLE_CONTRACT_PATH),
                "sha256": _sha256_file(GENERAL_ROLE_CONTRACT_PATH),
                "size": GENERAL_ROLE_CONTRACT_PATH.stat().st_size,
            },
            "invocation_record": {
                "path": str(invocation_record_path),
                "sha256": invocation_record_sha256,
                "size": invocation_record_path.stat().st_size,
            },
            "run_identity": {
                "path": str(run_identity_path),
                "sha256": _sha256_file(run_identity_path),
                "size": run_identity_path.stat().st_size,
            },
            "run_summary": {
                "path": str(run_summary_path),
                "sha256": _sha256_file(run_summary_path),
                "size": run_summary_path.stat().st_size,
            },
            "source_snapshot": {
                "path": str(source_snapshot_path),
                "sha256": _sha256_file(source_snapshot_path),
                "size": source_snapshot_path.stat().st_size,
            },
            "tag_contract": {
                "path": str(tag_contract_path),
                "sha256": _sha256_file(tag_contract_path),
                "size": tag_contract_path.stat().st_size,
            },
            "tag_results": {
                "path": str(tag_results_path),
                "sha256": result_sha256,
                "size": tag_results_path.stat().st_size,
            },
            "validated_shard_set": {
                "commit_files": shard_set["file_count_per_kind"],
                "semantic_files": shard_set["file_count_per_kind"],
                "sha256": shard_set["shard_set_sha256"],
                "telemetry_files": shard_set["file_count_per_kind"],
            },
        },
        "outputs": {
            "asset_snapshot": {
                "path": str(asset_snapshot_path),
                "sha256": hashlib.sha256(asset_bytes).hexdigest(),
                "size": len(asset_bytes),
            },
            "markdown": {
                "path": str(output_markdown_path),
                "sha256": hashlib.sha256(markdown_bytes).hexdigest(),
                "size": len(markdown_bytes),
            },
            "scale_snapshot": {
                "path": str(scale_snapshot_path),
                "sha256": hashlib.sha256(scale_bytes).hexdigest(),
                "size": len(scale_bytes),
            },
            "statistics": {
                "path": str(output_json_path),
                "sha256": statistics_sha256,
                "size": len(statistics_bytes),
            },
        },
        "schema": "comob-v2-tag-statistics-manifest-v1",
    }
    _atomic_write(output_manifest_path, canonical_dumps(manifest) + b"\n")
    return statistics


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag-results", type=Path, required=True)
    parser.add_argument("--run-summary", type=Path, required=True)
    parser.add_argument("--run-identity", type=Path, required=True)
    parser.add_argument("--invocation-record", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--telemetry-root", type=Path, required=True)
    parser.add_argument("--commit-root", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--catalog-summary", type=Path, required=True)
    parser.add_argument("--membership", type=Path)
    parser.add_argument("--tag-contract", type=Path, default=Path("configs/tags/tag-contract-v1.json"))
    parser.add_argument("--asset-snapshot", type=Path, required=True)
    parser.add_argument("--scale-snapshot", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    build_statistics(
        tag_results_path=args.tag_results,
        run_summary_path=args.run_summary,
        run_identity_path=args.run_identity,
        invocation_record_path=args.invocation_record,
        shard_root=args.shard_root,
        telemetry_root=args.telemetry_root,
        commit_root=args.commit_root,
        source_snapshot_path=args.source_snapshot,
        front_groups_path=args.front_groups,
        catalog_summary_path=args.catalog_summary,
        tag_contract_path=args.tag_contract,
        asset_snapshot_path=args.asset_snapshot,
        scale_snapshot_path=args.scale_snapshot,
        output_json_path=args.output_json,
        output_markdown_path=args.output_markdown,
        output_manifest_path=args.output_manifest,
        membership_path=args.membership,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
