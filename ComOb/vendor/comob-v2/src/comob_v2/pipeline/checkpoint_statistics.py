"""Validate and report the representative prefix of one frozen production run."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.pipeline.membership import (
    validate_production_membership,
    validate_production_membership_against_catalog,
)
from comob_v2.pipeline.statistics import (
    STAT_TAG_ORDER,
    _aggregate_snapshots,
    _atomic_write,
    _bind_gltf_catalog_provenance,
    _build_snapshots,
    _canonical_object,
    _implementation_sha256,
    _load_and_join_results,
    _load_catalog,
    _sha256_file,
    _snapshot_bytes,
    _validate_shards_and_telemetry,
)
from comob_v2.pipeline.tagging import _verify_run_identity


def _membership_binding(item_ids: list[str]) -> str:
    payload = canonical_dumps(
        {"item_ids": item_ids, "schema": "comob-v2-tagging-membership-v1"}
    )
    return hashlib.sha256(payload).hexdigest()


def _validate_checkpoint_summary(
    summary: dict[str, Any],
    *,
    membership_count: int,
    expected_ids: tuple[str, ...],
    result_path: Path,
    result_sha256: str,
    statuses: dict[str, str],
    cumulative_processing_seconds: float,
    shard_rows: list[dict[str, Any]],
    invocation_path: Path,
    run_identity: dict[str, Any],
    run_identity_sha256: str,
) -> dict[str, Any]:
    fields = {
        "checkpoint_item_count",
        "checkpoint_results_bytes",
        "checkpoint_results_sha256",
        "checkpoint_shard_count",
        "cumulative_processing_seconds",
        "first_item_id",
        "fresh_count",
        "fresh_shard_indices",
        "invocation_elapsed_seconds",
        "invocation_record_sha256",
        "last_item_id",
        "membership_count",
        "next_shard_index",
        "repeat_proxy_determinism_check",
        "resumed_count",
        "resumed_processing_seconds",
        "resumed_shard_indices",
        "run_identity_sha256",
        "schema",
        "shard_size",
        "status_counts",
        "task_timeout_seconds",
        "throughput_fresh_items_per_second",
        "throughput_items_per_second",
        "worker_count",
    }
    if set(summary) != fields or summary.get("schema") != (
        "comob-v2-tagging-checkpoint-summary-v1"
    ):
        raise ContractError("tagging checkpoint summary schema is not closed")
    shard_count = len(shard_rows)
    status_counts = Counter(statuses.values())
    exact = {
        "checkpoint_item_count": len(expected_ids),
        "checkpoint_results_bytes": result_path.stat().st_size,
        "checkpoint_results_sha256": result_sha256,
        "checkpoint_shard_count": shard_count,
        "first_item_id": expected_ids[0],
        "last_item_id": expected_ids[-1],
        "membership_count": membership_count,
        "next_shard_index": shard_count,
        "repeat_proxy_determinism_check": run_identity[
            "repeat_proxy_determinism_check"
        ],
        "run_identity_sha256": run_identity_sha256,
        "shard_size": run_identity["shard_size"],
        "status_counts": {
            "rejected": status_counts["rejected"],
            "tagged": status_counts["tagged"],
        },
        "task_timeout_seconds": run_identity["task_timeout_seconds"],
        "worker_count": run_identity["worker_count"],
    }
    for field, value in exact.items():
        if summary.get(field) != value:
            raise ContractError(f"checkpoint summary {field} is inconsistent")
    if not math.isclose(
        float(summary["cumulative_processing_seconds"]),
        cumulative_processing_seconds,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ContractError("checkpoint processing time differs from commits")

    invocation = _canonical_object(invocation_path)
    if (
        set(invocation)
        != {
            "initial_committed_shards",
            "run_identity_sha256",
            "schema",
            "shard_count",
        }
        or invocation["schema"] != "comob-v2-tagging-invocation-start-v1"
        or invocation["run_identity_sha256"] != run_identity_sha256
        or invocation["shard_count"]
        != math.ceil(membership_count / run_identity["shard_size"])
        or summary["invocation_record_sha256"] != _sha256_file(invocation_path)
    ):
        raise ContractError("checkpoint invocation record is inconsistent")
    resumed: list[int] = []
    for row in invocation["initial_committed_shards"]:
        if (
            not isinstance(row, dict)
            or set(row)
            != {"commit_sha256", "item_count", "processing_seconds", "shard_index"}
            or isinstance(row["shard_index"], bool)
            or not isinstance(row["shard_index"], int)
            or not 0 <= row["shard_index"] < shard_count
        ):
            raise ContractError("checkpoint invocation contains a foreign shard")
        expected = shard_rows[row["shard_index"]]
        if row != {
            "commit_sha256": expected["commit_sha256"],
            "item_count": expected["item_count"],
            "processing_seconds": expected["processing_seconds"],
            "shard_index": row["shard_index"],
        }:
            raise ContractError("checkpoint invocation commit witness is invalid")
        resumed.append(row["shard_index"])
    if resumed != sorted(set(resumed)):
        raise ContractError("checkpoint resumed shards are duplicate or reordered")
    fresh = [index for index in range(shard_count) if index not in set(resumed)]
    if (
        summary["resumed_shard_indices"] != resumed
        or summary["fresh_shard_indices"] != fresh
        or summary["resumed_count"]
        != sum(shard_rows[index]["item_count"] for index in resumed)
        or summary["fresh_count"]
        != sum(shard_rows[index]["item_count"] for index in fresh)
    ):
        raise ContractError("checkpoint fresh/resumed accounting is invalid")
    resumed_seconds = sum(
        shard_rows[index]["processing_seconds"] for index in resumed
    )
    if not math.isclose(
        float(summary["resumed_processing_seconds"]),
        resumed_seconds,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ContractError("checkpoint resumed time is invalid")
    wall = summary["invocation_elapsed_seconds"]
    fresh_seconds = cumulative_processing_seconds - resumed_seconds
    if (
        isinstance(wall, bool)
        or not isinstance(wall, (int, float))
        or not math.isfinite(wall)
        or wall <= 0
        or wall + 1e-9 < fresh_seconds
    ):
        raise ContractError("checkpoint wall time is invalid")
    expected_fresh_rate = summary["fresh_count"] / wall if fresh else None
    if summary["throughput_fresh_items_per_second"] != expected_fresh_rate:
        raise ContractError("checkpoint fresh throughput is invalid")
    expected_rate = len(expected_ids) / max(cumulative_processing_seconds, 1e-9)
    if not math.isclose(
        float(summary["throughput_items_per_second"]),
        expected_rate,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ContractError("checkpoint cumulative throughput is invalid")
    return invocation


def _surface_diagnostics(
    asset_rows: list[dict[str, Any]], scale_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    candidate_asset_count = 0
    candidate_objects: set[str] = set()
    surface_ready: set[str] = set()
    strict_ready: set[str] = set()
    candidate_count_distribution: Counter[int] = Counter()
    ready_candidate_count = 0
    proxy_status: Counter[str] = Counter()
    proxy_failures: Counter[str] = Counter()
    truncated = 0
    by_asset = {row["asset_id"]: row for row in asset_rows}
    for row in asset_rows:
        surface = row["surface_cavity"]
        surface_id = row["general_rigid"]["surface_equivalence_id"]
        candidate_count_distribution[surface["candidate_count"]] += 1
        if surface["eligible"]:
            candidate_asset_count += 1
            candidate_objects.add(surface_id)
        if surface["face_selection_truncated"]:
            truncated += 1
        proxy = surface["readiness_proxy"]
        authority = proxy["authority"] or "not_attempted"
        proxy_status[f"{authority}:{'valid' if proxy['valid'] else 'invalid'}"] += 1
        if proxy["failure_reason"] is not None:
            proxy_failures[proxy["failure_reason"]] += 1
        ready_ids = {
            candidate_id
            for scale in surface["scale_rows"]
            for candidate_id in scale["candidate_ids"]
        }
        ready_candidate_count += len(ready_ids)
        if ready_ids:
            surface_ready.add(surface_id)
    for row in scale_rows:
        if "cavity_container" in row["eligible_tags"]:
            source = by_asset[row["asset_id"]]
            strict_ready.add(source["general_rigid"]["surface_equivalence_id"])
    return {
        "candidate_asset_count": candidate_asset_count,
        "candidate_count_distribution": {
            str(key): value for key, value in sorted(candidate_count_distribution.items())
        },
        "candidate_unique_object_count": len(candidate_objects),
        "face_selection_truncated_asset_count": truncated,
        "proxy_failure_counts": dict(sorted(proxy_failures.items())),
        "proxy_status_counts": dict(sorted(proxy_status.items())),
        "ready_candidate_count": ready_candidate_count,
        "strict_and_surface_ready_unique_objects": len(strict_ready & surface_ready),
        "strict_or_surface_ready_unique_objects": len(strict_ready | surface_ready),
        "strict_ready_unique_objects": len(strict_ready),
        "surface_candidate_not_ready_unique_objects": len(
            candidate_objects - surface_ready
        ),
        "surface_ready_unique_objects": len(surface_ready),
    }


def _markdown(statistics: dict[str, Any]) -> bytes:
    terminal = statistics["terminal"]
    aggregate = statistics["tag_snapshot_statistics"]
    checkpoint = statistics["checkpoint"]
    surface = statistics["surface_cavity"]
    lines = [
        "# COMOB-v2 10K tagging checkpoint statistics",
        "",
        "## 한눈에 보기",
        "",
        f"- frozen 100K membership 중 검수 prefix: **{checkpoint['checkpoint_item_count']:,}**",
        f"- tagged / rejected: **{terminal['status_counts'].get('tagged', 0):,} / "
        f"{terminal['status_counts'].get('rejected', 0):,}**",
        f"- unique source assets / surfaces: **{aggregate['asset_level']['total_unique_assets']:,} / "
        f"{aggregate['object_equivalence_level']['general_surface_count']:,}**",
        f"- workers / throughput: **{checkpoint['worker_count']} / "
        f"{checkpoint['throughput_fresh_items_per_second']:.3f} items/s**",
        f"- wall time: **{checkpoint['invocation_elapsed_seconds']:.2f} s**",
        f"- checkpoint result SHA-256: `{checkpoint['checkpoint_results_sha256']}`",
        "",
        "### Prefix source 구성",
        "",
        "| partition | rows |",
        "|---|---:|",
    ]
    for partition, count in terminal["task_partition_counts"].items():
        lines.append(f"| `{partition}` | {count:,} |")
    lines.extend(
        [
            "",
            "## Tag별 통계",
            "",
            "| tag | asset rows | unique objects | usable object-scale rows |",
            "|---|---:|---:|---:|",
        ]
    )
    asset_tags = aggregate["asset_level"]["tag_counts"]
    object_tags = aggregate["object_equivalence_level"]["tag_counts"]
    for tag in STAT_TAG_ORDER:
        lines.append(
            f"| `{tag}` | {asset_tags[tag]['eligible_count']:,} | "
            f"{object_tags[tag]['eligible_count']:,} | "
            f"{object_tags[tag]['eligible_scale_rows']:,} |"
        )
    lines.extend(
        [
            "",
            "## Category / role capacity",
            "",
            "| category | role | unique scale-ready objects U[c,r] | object-scale rows |",
            "|---|---|---:|---:|",
        ]
    )
    category_capacities: dict[str, int] = {}
    for category, category_row in aggregate["category_pools"].items():
        role_counts = []
        for role, role_row in category_row["roles"].items():
            count = role_row["object_scale_unique_objects"]
            role_counts.append(count)
            lines.append(
                f"| `{category}` | `{role}` | {count:,} | "
                f"{role_row['object_scale_rows']:,} |"
            )
        category_capacities[category] = min(role_counts)
    lines.extend(
        [
            "",
            "### Category bottleneck E[c]",
            "",
            "| category | E[c] |",
            "|---|---:|",
        ]
    )
    for category, count in sorted(category_capacities.items()):
        lines.append(f"| `{category}` | {count:,} |")
    proposed = aggregate["capacity_proportional_category_policy"]["projections"][
        "100000"
    ]
    lines.extend(
        [
            "",
            "### 100K scene category 수 제안 — 사용자 승인 전",
            "",
        ]
    )
    if proposed["status"] == "PROPOSED_AWAITING_USER_APPROVAL":
        lines.extend(["| category | proposed scenes |", "|---|---:|"])
        for category, count in proposed["quotas"].items():
            lines.append(f"| `{category}` | {count:,} |")
    else:
        lines.append(f"- **CAPACITY_FAILURE**: {proposed['reason']}")
    lines.extend(
        [
            "",
            "## Surface cavity / containing 진단",
            "",
            f"- candidate unique objects: **{surface['candidate_unique_object_count']:,}**",
            f"- surface proxy-ready unique objects: **{surface['surface_ready_unique_objects']:,}**",
            f"- strict proxy-ready unique objects: **{surface['strict_ready_unique_objects']:,}**",
            f"- strict OR surface ready union: **{surface['strict_or_surface_ready_unique_objects']:,}**",
            f"- strict AND surface overlap: **{surface['strict_and_surface_ready_unique_objects']:,}**",
            f"- candidate이지만 not-ready: **{surface['surface_candidate_not_ready_unique_objects']:,}**",
            f"- ready candidate instances: **{surface['ready_candidate_count']:,}**",
            f"- >65,536-face detector truncation assets: **{surface['face_selection_truncated_asset_count']:,}**",
            "",
            "### Candidate 개수 분포",
            "",
            "| candidates/asset | assets |",
            "|---:|---:|",
        ]
    )
    for count, assets in surface["candidate_count_distribution"].items():
        lines.append(f"| {count} | {assets:,} |")
    lines.extend(
        [
            "",
            "### Readiness proxy 상태",
            "",
            "| status | assets |",
            "|---|---:|",
        ]
    )
    for status, count in surface["proxy_status_counts"].items():
        lines.append(f"| `{status}` | {count:,} |")
    lines.extend(
        [
            "",
            "## Rejection",
            "",
            "| failure code | rows |",
            "|---|---:|",
        ]
    )
    for code, count in terminal["failure_codes"].items():
        lines.append(f"| `{code}` | {count:,} |")
    lines.extend(
        [
            "",
            "## 판정 gate",
            "",
            "이 문서는 10K 결과 검수용이다. Tag/category 분포와 geometry example을 "
            "승인하기 전에는 동일 run의 나머지 90K를 resume하지 않는다.",
            "",
        ]
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_checkpoint_statistics(
    *,
    tag_results_path: Path,
    checkpoint_summary_path: Path,
    run_identity_path: Path,
    invocation_record_path: Path,
    shard_root: Path,
    telemetry_root: Path,
    commit_root: Path,
    membership_path: Path,
    source_snapshot_path: Path,
    front_groups_path: Path,
    catalog_summary_path: Path,
    tag_contract_path: Path,
    asset_snapshot_path: Path,
    scale_snapshot_path: Path,
    output_json_path: Path,
    output_markdown_path: Path,
) -> dict[str, Any]:
    membership_payload = membership_path.read_bytes()
    membership = validate_production_membership(json.loads(membership_payload))
    if canonical_dumps(membership) + b"\n" != membership_payload:
        raise ContractError("production membership is not canonical JSON")
    _, all_task_rows, catalog = _load_catalog(
        source_snapshot_path=source_snapshot_path,
        front_groups_path=front_groups_path,
        catalog_summary_path=catalog_summary_path,
    )
    membership = validate_production_membership_against_catalog(
        membership,
        (
            (row["partition"], item_id)
            for item_id, row in all_task_rows.items()
        ),
    )
    full_pairs = membership["item_ids"]
    full_ids = [item_id for _, item_id in full_pairs]
    if any(
        item_id not in all_task_rows
        or all_task_rows[item_id]["partition"] != partition
        for partition, item_id in full_pairs
    ):
        raise ContractError("production membership differs from source catalog")
    run_identity = _canonical_object(run_identity_path)
    run_identity_sha256 = _verify_run_identity(run_identity)
    independently_observed_bindings = {
        "catalog_summary_sha256": _sha256_file(catalog_summary_path),
        "front_groups_sha256": _sha256_file(front_groups_path),
        "manifest_sha256": run_identity.get("manifest_sha256"),
        "source_snapshot_sha256": _sha256_file(source_snapshot_path),
    }
    if any(
        membership[field] != value
        for field, value in independently_observed_bindings.items()
    ):
        raise ContractError(
            "production membership source binding differs from checkpoint authorities"
        )
    if run_identity["implementation_sha256"] != _implementation_sha256():
        raise ContractError("current implementation differs from checkpoint run")
    if (
        run_identity["membership_count"] != len(full_ids)
        or run_identity["membership_sha256"] != _membership_binding(full_ids)
        or run_identity["source_snapshot_sha256"] != _sha256_file(source_snapshot_path)
        or run_identity["front_groups_sha256"] != _sha256_file(front_groups_path)
        or run_identity["catalog_summary_sha256"] != _sha256_file(catalog_summary_path)
        or run_identity["tag_contract_sha256"] != _sha256_file(tag_contract_path)
    ):
        raise ContractError("checkpoint run identity differs from frozen inputs")
    selected_task_rows = {item_id: all_task_rows[item_id] for item_id in full_ids}
    _bind_gltf_catalog_provenance(selected_task_rows, run_identity)
    checkpoint_count = membership["checkpoint_count"]
    expected_ids = tuple(full_ids[:checkpoint_count])
    prefix_task_rows = {item_id: selected_task_rows[item_id] for item_id in expected_ids}
    records, statuses, shard_hashes, shard_bytes, result_sha256 = (
        _load_and_join_results(
            tag_results_path=tag_results_path,
            expected_ids=expected_ids,
            task_rows=prefix_task_rows,
            shard_size=run_identity["shard_size"],
        )
    )
    speed, cumulative_seconds, shard_set = _validate_shards_and_telemetry(
        expected_ids=expected_ids,
        statuses=statuses,
        merged_shard_hashes=shard_hashes,
        merged_shard_bytes=shard_bytes,
        shard_size=run_identity["shard_size"],
        task_timeout_seconds=run_identity["task_timeout_seconds"],
        run_identity_sha256=run_identity_sha256,
        shard_root=shard_root,
        telemetry_root=telemetry_root,
        commit_root=commit_root,
        requires_general_evidence=True,
    )
    checkpoint = _canonical_object(checkpoint_summary_path)
    _validate_checkpoint_summary(
        checkpoint,
        membership_count=len(full_ids),
        expected_ids=expected_ids,
        result_path=tag_results_path,
        result_sha256=result_sha256,
        statuses=statuses,
        cumulative_processing_seconds=cumulative_seconds,
        shard_rows=shard_set["rows"],
        invocation_path=invocation_record_path,
        run_identity=run_identity,
        run_identity_sha256=run_identity_sha256,
    )
    asset_rows, scale_rows, terminal = _build_snapshots(
        records, requires_general_evidence=True
    )
    aggregate = _aggregate_snapshots(
        asset_rows,
        scale_rows,
        tag_contract_path=tag_contract_path,
        source_partitions=tuple(terminal["task_partition_counts"]),
    )
    asset_bytes = _snapshot_bytes(asset_rows)
    scale_bytes = _snapshot_bytes(scale_rows)
    _atomic_write(asset_snapshot_path, asset_bytes)
    _atomic_write(scale_snapshot_path, scale_bytes)
    statistics = {
        "artifacts": {
            "asset_snapshot_sha256": hashlib.sha256(asset_bytes).hexdigest(),
            "checkpoint_summary_sha256": _sha256_file(checkpoint_summary_path),
            "membership_sha256": _sha256_file(membership_path),
            "run_identity_sha256": run_identity_sha256,
            "scale_snapshot_sha256": hashlib.sha256(scale_bytes).hexdigest(),
            "shard_set_sha256": shard_set["shard_set_sha256"],
            "tag_results_sha256": result_sha256,
        },
        "checkpoint": checkpoint,
        "membership": {
            "checkpoint_partition_counts": membership[
                "checkpoint_partition_counts"
            ],
            "full_partition_counts": membership["partition_counts"],
            "membership_sha256": membership["membership_sha256"],
        },
        "schema": "comob-v2-tagging-checkpoint-statistics-v1",
        "speed": speed,
        "surface_cavity": _surface_diagnostics(asset_rows, scale_rows),
        "tag_snapshot_statistics": aggregate,
        "terminal": terminal,
    }
    statistics_bytes = canonical_dumps(statistics) + b"\n"
    _atomic_write(output_json_path, statistics_bytes)
    _atomic_write(output_markdown_path, _markdown(statistics))
    return statistics


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag-results", type=Path, required=True)
    parser.add_argument("--checkpoint-summary", type=Path, required=True)
    parser.add_argument("--run-identity", type=Path, required=True)
    parser.add_argument("--invocation-record", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--telemetry-root", type=Path, required=True)
    parser.add_argument("--commit-root", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--catalog-summary", type=Path, required=True)
    parser.add_argument(
        "--tag-contract",
        type=Path,
        default=Path("configs/tags/tag-contract-v1.json"),
    )
    parser.add_argument("--asset-snapshot", type=Path, required=True)
    parser.add_argument("--scale-snapshot", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()
    build_checkpoint_statistics(
        tag_results_path=args.tag_results,
        checkpoint_summary_path=args.checkpoint_summary,
        run_identity_path=args.run_identity,
        invocation_record_path=args.invocation_record,
        shard_root=args.shard_root,
        telemetry_root=args.telemetry_root,
        commit_root=args.commit_root,
        membership_path=args.membership,
        source_snapshot_path=args.source_snapshot,
        front_groups_path=args.front_groups,
        catalog_summary_path=args.catalog_summary,
        tag_contract_path=args.tag_contract,
        asset_snapshot_path=args.asset_snapshot,
        scale_snapshot_path=args.scale_snapshot,
        output_json_path=args.output_json,
        output_markdown_path=args.output_markdown,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
