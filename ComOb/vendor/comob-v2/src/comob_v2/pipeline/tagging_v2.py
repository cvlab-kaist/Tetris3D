"""Sharded runner for the four broad redesign tags.

This module reuses the proven source decoders and bounded worker supervisor.
It intentionally keeps publication small: one run identity, JSONL shards,
matching telemetry, and one commit record per shard.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
from typing import Any

from comob_v2.assets.canonical import AssetRejected
from comob_v2.assets.importer import ImportRejected
from comob_v2.catalog.trellis import TrellisRejected
from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import CanonicalizationError, ContractError
from comob_v2.pipeline import tagging as legacy
from comob_v2.tags.essential import evaluate_essential_tags, load_redesign_config


IMPLEMENTATION_VERSION = "essential-tagging-v2.1.3"
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "redesign-v1.json"
_CONFIG: dict[str, Any] | None = None


def _config() -> dict[str, Any]:
    global _CONFIG
    if _CONFIG is None:
        path = Path(os.environ.get("COMOB_V2_REDESIGN_CONFIG", str(DEFAULT_CONFIG)))
        _CONFIG = load_redesign_config(path)
    return _CONFIG


def initialize_worker() -> None:
    """Fail worker initialization immediately if the central config is invalid."""

    _config()


def _failure_code(message: str) -> str:
    lowered = message.lower()
    if "nondegenerate" in lowered or "degenerate" in lowered:
        return "geometry_degenerate"
    if "non-finite" in lowered or "nonfinite" in lowered:
        return "geometry_nonfinite"
    if "zero extent" in lowered:
        return "geometry_zero_extent"
    if "index is out of range" in lowered:
        return "geometry_index_invalid"
    if "collision proxy" in lowered or "lightweight collision proxy" in lowered:
        return "proxy_unavailable"
    return "essential_contract_error"


def rejection_record(
    task: legacy.TagTask,
    *,
    stage: str,
    code: str,
    detail: str | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "failure_code": code,
        "failure_stage": stage,
        "item_id": task.item_id,
        "kind": task.kind,
        "partition": task.partition,
        "provenance": legacy._task_provenance(task),
        "schema": "comob-v2-essential-tag-item-v2",
        "status": "rejected",
    }
    if detail:
        row["failure_detail"] = detail.replace("\n", " ")[:400]
    return row


def tag_one_task(
    task: legacy.TagTask,
    *,
    general_only: bool = False,
) -> tuple[bytes, dict[str, object]]:
    """Decode and evaluate one item; expected data failures become explicit rows."""

    started = time.monotonic()
    stage = "decode"
    source_bytes = 0
    timings: dict[str, float] = {}
    try:
        stage_started = time.monotonic()
        imported, source_bytes = legacy._decode_task(task)
        timings["decode"] = time.monotonic() - stage_started
        stage = "general_object"
        asset_id = legacy._general_asset_id(task)
        stage_started = time.monotonic()
        evaluation = evaluate_essential_tags(
            asset_id,
            imported.vertices,
            imported.faces,
            config=_config(),
            general_only=general_only,
        )
        timings["essential_tags"] = time.monotonic() - stage_started
        optional_failures = {
            name: value["reason"]
            for name, value in (
                ("stable_standing", evaluation["stable_standing"]),
                ("can_contain", evaluation["can_contain"]),
                ("stack_provider", evaluation["stack_provider"]),
            )
            if value["reason"] is not None
            and (
                str(value["reason"]).startswith("stable_proxy_error")
                or str(value["reason"]).startswith("cavity_detector_error")
                or value["reason"] == "optional_tags_skipped_after_timeout"
            )
        }
        record: dict[str, object] = {
            "asset_id": asset_id,
            "can_contain": evaluation["can_contain"],
            "general_object": evaluation["general_object"],
            "general_record": evaluation["general_record"],
            "item_id": task.item_id,
            "kind": task.kind,
            "partition": task.partition,
            "provenance": legacy._task_provenance(task),
            "proxy": evaluation["proxy"],
            "schema": "comob-v2-essential-tag-item-v2",
            "stable_standing": evaluation["stable_standing"],
            "stack_provider": evaluation["stack_provider"],
            "status": "tagged",
        }
        status = "tagged"
    except TrellisRejected as exc:
        record = rejection_record(task, stage="source", code=exc.code, detail=str(exc))
        optional_failures = {}
        status = "rejected"
    except ImportRejected as exc:
        code = getattr(exc, "code", "import_rejected")
        record = rejection_record(task, stage="decode", code=code, detail=str(exc))
        optional_failures = {}
        status = "rejected"
    except AssetRejected as exc:
        code = getattr(exc, "code", "asset_rejected")
        record = rejection_record(task, stage="geometry", code=code, detail=str(exc))
        optional_failures = {}
        status = "rejected"
    except MemoryError:
        record = rejection_record(task, stage=stage, code="memory_error")
        optional_failures = {}
        status = "rejected"
    except ContractError as exc:
        record = rejection_record(
            task,
            stage=stage,
            code=_failure_code(str(exc)),
            detail=str(exc),
        )
        optional_failures = {}
        status = "rejected"
    except Exception as exc:
        # Unexpected Python failures are data-visible and retain their type.
        # Central invariant failures are not converted to a generic success.
        record = rejection_record(
            task,
            stage=stage,
            code="unexpected_" + type(exc).__name__.lower(),
            detail=str(exc),
        )
        optional_failures = {}
        status = "rejected"
    try:
        payload = canonical_dumps(record)
    except CanonicalizationError as exc:
        # This is an implementation invariant, not a source-geometry failure.
        # Emit a parseable reason so the parent can stop with the exact cause
        # instead of treating a dead worker as a timeout.
        record = rejection_record(
            task,
            stage="serialization",
            code="record_serialization_error",
            detail=str(exc),
        )
        payload = canonical_dumps(record)
        optional_failures = {}
        status = "rejected"
    elapsed = time.monotonic() - started
    attempt = {
        "disposition": status,
        "elapsed_seconds": elapsed,
        "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "source_bytes": source_bytes,
    }
    telemetry: dict[str, object] = {
        "attempt_count": 1,
        "attempts": [attempt],
        "elapsed_seconds": elapsed,
        "item_id": task.item_id,
        "maxrss_kib": attempt["maxrss_kib"],
        "optional_failures": optional_failures,
        "schema": "comob-v2-essential-tag-telemetry-v2",
        "source_bytes": source_bytes,
        "status": status,
        "timings": timings,
    }
    return payload, telemetry


def worker_failure(
    task: legacy.TagTask,
    code: str,
    attempts: tuple[dict[str, object], ...],
) -> tuple[bytes, dict[str, object]]:
    record = rejection_record(task, stage="infrastructure", code=code)
    telemetry: dict[str, object] = {
        "attempt_count": len(attempts),
        "attempts": list(attempts),
        "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in attempts),
        "item_id": task.item_id,
        "maxrss_kib": None,
        "optional_failures": {},
        "schema": "comob-v2-essential-tag-telemetry-v2",
        "source_bytes": None,
        "status": "rejected",
        "timings": {},
    }
    return canonical_dumps(record), telemetry


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _binding_hash(tasks: tuple[legacy.TagTask, ...]) -> tuple[int, str]:
    rows = legacy._binding_set(tasks)
    return len(rows), hashlib.sha256(canonical_dumps(list(rows))).hexdigest()


def build_run_identity(
    tasks: tuple[legacy.TagTask, ...],
    *,
    manifest: Path,
    front_groups: Path,
    source_snapshot: Path,
    catalog_summary: Path,
    membership: Path,
    config: Path,
    shard_size: int,
    workers: int,
    task_timeout_seconds: float,
) -> dict[str, object]:
    binding_count, binding_sha256 = _binding_hash(tasks)
    membership_rows = canonical_dumps([task.item_id for task in tasks])
    record: dict[str, object] = {
        "catalog_summary_sha256": _sha256_file(catalog_summary),
        "config_sha256": _sha256_file(config),
        "front_groups_sha256": _sha256_file(front_groups),
        "gltf_binding_count": binding_count,
        "gltf_bindings_sha256": binding_sha256,
        "implementation_version": IMPLEMENTATION_VERSION,
        "manifest_sha256": _sha256_file(manifest),
        "membership_count": len(tasks),
        "membership_file_sha256": _sha256_file(membership),
        "membership_order_sha256": hashlib.sha256(membership_rows).hexdigest(),
        "schema": "comob-v2-essential-tagging-run-v2",
        "shard_size": shard_size,
        "source_snapshot_sha256": _sha256_file(source_snapshot),
        "task_timeout_seconds": task_timeout_seconds,
        "worker_count": workers,
    }
    record["run_identity_sha256"] = hashlib.sha256(canonical_dumps(record)).hexdigest()
    return record


def _validate_frozen_production_checkpoint(
    tasks: tuple[legacy.TagTask, ...],
    membership: dict[str, Any],
    *,
    stop_after_committed_items: int | None,
) -> None:
    """Keep every 10K checkpoint inside one frozen 100K identity."""

    # The legacy production guard owns the frozen 100K cohort and its 10K
    # interval.  This runner additionally permits later multiples of that
    # same interval so cumulative statistics can be emitted without changing
    # membership or output identity.
    legacy._validate_production_cli_options(
        membership,
        limit=None,
        stop_after_committed_items=None,
    )
    if len(tasks) != legacy.PRODUCTION_TARGET_COUNT:
        raise ContractError("renewed production tagging requires exactly 100,000 tasks")
    checkpoint_interval = int(membership["checkpoint_count"])
    if stop_after_committed_items is not None and (
        stop_after_committed_items < checkpoint_interval
        or stop_after_committed_items >= len(tasks)
        or stop_after_committed_items % checkpoint_interval
    ):
        raise ContractError(
            "renewed production checkpoint must be a pre-final frozen interval boundary"
        )
    expected = tuple((partition, item_id) for partition, item_id in membership["item_ids"])
    actual = tuple((task.partition, task.item_id) for task in tasks)
    if actual != expected:
        raise ContractError("renewed production task order differs from frozen membership")


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _validate_existing_shard(
    output_root: Path,
    shard_index: int,
    expected: tuple[legacy.TagTask, ...],
    identity_sha256: str,
) -> dict[str, object] | None:
    semantic_path = output_root / "shards" / f"shard-{shard_index:05d}.jsonl"
    telemetry_path = output_root / "telemetry" / f"shard-{shard_index:05d}.jsonl"
    commit_path = output_root / "commits" / f"shard-{shard_index:05d}.json"
    exists = (semantic_path.exists(), telemetry_path.exists(), commit_path.exists())
    if not any(exists):
        return None
    if not all(exists):
        raise ContractError(f"partial committed shard {shard_index}")
    commit = json.loads(commit_path.read_bytes())
    semantic = semantic_path.read_bytes()
    telemetry = telemetry_path.read_bytes()
    if (
        commit.get("schema") != "comob-v2-essential-tagging-shard-v2"
        or commit.get("shard_index") != shard_index
        or commit.get("run_identity_sha256") != identity_sha256
        or commit.get("item_count") != len(expected)
        or commit.get("semantic_sha256") != hashlib.sha256(semantic).hexdigest()
        or commit.get("telemetry_sha256") != hashlib.sha256(telemetry).hexdigest()
    ):
        raise ContractError(f"committed shard {shard_index} failed validation")
    semantic_rows = semantic.splitlines()
    telemetry_rows = telemetry.splitlines()
    expected_ids = [task.item_id for task in expected]
    if [json.loads(row)["item_id"] for row in semantic_rows] != expected_ids:
        raise ContractError(f"semantic shard {shard_index} item order mismatch")
    if [json.loads(row)["item_id"] for row in telemetry_rows] != expected_ids:
        raise ContractError(f"telemetry shard {shard_index} item order mismatch")
    return commit


def run_tagging(
    tasks: tuple[legacy.TagTask, ...],
    *,
    output_root: Path,
    identity: dict[str, object],
    workers: int,
    trellis_roots: tuple[str, ...],
    front_root: str,
    shard_size: int,
    task_timeout_seconds: float,
    stop_after_committed_items: int | None,
) -> dict[str, object]:
    if workers <= 0 or shard_size <= 0 or task_timeout_seconds <= 0:
        raise ContractError("workers, shard size, and timeout must be positive")
    if identity.get("membership_count") != len(tasks):
        raise ContractError("essential run identity membership count mismatch")
    if identity.get("shard_size") != shard_size:
        raise ContractError("essential run identity shard size mismatch")
    if identity.get("worker_count") != workers:
        raise ContractError("essential run identity worker count mismatch")
    if identity.get("task_timeout_seconds") != task_timeout_seconds:
        raise ContractError("essential run identity timeout mismatch")
    if stop_after_committed_items is not None and (
        stop_after_committed_items <= 0
        or stop_after_committed_items >= len(tasks)
        or stop_after_committed_items % shard_size
    ):
        raise ContractError("checkpoint must be a positive pre-final shard boundary")
    for name in legacy._NATIVE_THREAD_ENV:
        os.environ[name] = "1"
    identity_bytes = canonical_dumps(identity) + b"\n"
    identity_path = output_root / "run-identity.json"
    if identity_path.exists() and identity_path.read_bytes() != identity_bytes:
        raise ContractError("output root belongs to a different essential-tag run")
    if not identity_path.exists():
        _atomic_write(identity_path, identity_bytes)
    identity_sha256 = str(identity["run_identity_sha256"])
    shards = tuple(
        tasks[start : start + shard_size]
        for start in range(0, len(tasks), shard_size)
    )
    started = time.monotonic()
    committed_items = 0
    resumed_items = 0
    status_counts: Counter[str] = Counter()
    context = mp.get_context("spawn")
    for shard_index, shard in enumerate(shards):
        existing = _validate_existing_shard(
            output_root, shard_index, shard, identity_sha256
        )
        if existing is not None:
            committed_items += len(shard)
            resumed_items += len(shard)
        else:
            shard_started = time.monotonic()
            indexed = tuple(enumerate(shard))
            results = legacy._run_supervised_batch(
                indexed,
                workers=workers,
                context=context,
                trellis_roots=trellis_roots,
                front_root=front_root,
                tag_contract_path="configs/tags/tag-contract-v1.json",
                repeat_proxy=False,
                task_timeout_seconds=task_timeout_seconds,
                worker_mode="essential_v2",
            )
            ordered = tuple(results[index] for index in range(len(shard)))
            invariant_failures = [
                json.loads(payload)
                for payload, _ in ordered
                if json.loads(payload).get("failure_code")
                == "record_serialization_error"
            ]
            if invariant_failures:
                first = invariant_failures[0]
                raise ContractError(
                    "essential-tag record serialization failed for "
                    f"{first['item_id']}: {first.get('failure_detail', '')}"
                )
            semantic = b"".join(row + b"\n" for row, _ in ordered)
            telemetry = b"".join(canonical_dumps(row) + b"\n" for _, row in ordered)
            _atomic_write(
                output_root / "shards" / f"shard-{shard_index:05d}.jsonl",
                semantic,
            )
            _atomic_write(
                output_root / "telemetry" / f"shard-{shard_index:05d}.jsonl",
                telemetry,
            )
            commit = {
                "item_count": len(shard),
                "processing_seconds": time.monotonic() - shard_started,
                "run_identity_sha256": identity_sha256,
                "schema": "comob-v2-essential-tagging-shard-v2",
                "semantic_sha256": hashlib.sha256(semantic).hexdigest(),
                "shard_index": shard_index,
                "telemetry_sha256": hashlib.sha256(telemetry).hexdigest(),
            }
            _atomic_write(
                output_root / "commits" / f"shard-{shard_index:05d}.json",
                canonical_dumps(commit) + b"\n",
            )
            committed_items += len(shard)
        elapsed = time.monotonic() - started
        fresh = committed_items - resumed_items
        rate = fresh / elapsed if fresh else 0.0
        target = stop_after_committed_items or len(tasks)
        remaining = max(0, target - committed_items)
        eta_seconds = remaining / rate if rate else float("inf")
        print(
            "essential-tagging: "
            f"{committed_items:,}/{target:,} "
            f"fresh_rate={rate:.3f}/s eta={eta_seconds / 60:.1f}m",
            flush=True,
        )
        if stop_after_committed_items is not None and committed_items >= stop_after_committed_items:
            break
    target_count = stop_after_committed_items or len(tasks)
    if committed_items != target_count:
        raise ContractError("essential tagging stopped away from its requested boundary")
    merged = bytearray()
    for shard_index, shard in enumerate(shards):
        if len(merged.splitlines()) >= target_count:
            break
        commit = _validate_existing_shard(output_root, shard_index, shard, identity_sha256)
        if commit is None:
            raise ContractError("checkpoint prefix has an uncommitted shard")
        payload = (output_root / "shards" / f"shard-{shard_index:05d}.jsonl").read_bytes()
        merged.extend(payload)
        for raw in payload.splitlines():
            status_counts[json.loads(raw)["status"]] += 1
    result_payload = bytes(merged)
    if len(result_payload.splitlines()) != target_count:
        raise ContractError("merged checkpoint row count mismatch")
    result_name = "checkpoint-tag-results.jsonl" if target_count < len(tasks) else "tag-results.jsonl"
    _atomic_write(output_root / result_name, result_payload)
    elapsed = time.monotonic() - started
    summary: dict[str, object] = {
        "elapsed_seconds": elapsed,
        "fresh_count": target_count - resumed_items,
        "item_count": target_count,
        "membership_count": len(tasks),
        "next_shard_index": target_count // shard_size,
        "rejected_count": status_counts["rejected"],
        "resumed_count": resumed_items,
        "run_identity_sha256": identity_sha256,
        "schema": "comob-v2-essential-tagging-summary-v2",
        "tag_results_sha256": hashlib.sha256(result_payload).hexdigest(),
        "tagged_count": status_counts["tagged"],
        "throughput_fresh_items_per_second": (
            (target_count - resumed_items) / elapsed if target_count > resumed_items else None
        ),
        "worker_count": workers,
    }
    _atomic_write(output_root / "run-summary.json", canonical_dumps(summary) + b"\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--catalog-summary", type=Path, required=True)
    parser.add_argument("--front-root", required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--trellis-root", action="append", default=[])
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--shard-size", type=int)
    parser.add_argument("--task-timeout-seconds", type=float)
    parser.add_argument("--stop-after-committed-items", type=int)
    args = parser.parse_args()

    config = load_redesign_config(args.config)
    os.environ["COMOB_V2_REDESIGN_CONFIG"] = str(args.config.resolve())
    shard_size = args.shard_size or int(config["tagging"]["shard_size"])
    timeout = args.task_timeout_seconds or float(config["tagging"]["task_timeout_seconds"])
    membership_record = json.loads(args.membership.read_bytes())
    from comob_v2.pipeline.membership import validate_production_membership

    membership_record = validate_production_membership(membership_record)
    if membership_record["source_snapshot_sha256"] != _sha256_file(
        args.source_snapshot
    ) or membership_record["catalog_summary_sha256"] != _sha256_file(
        args.catalog_summary
    ):
        raise ContractError("production membership catalog binding differs")
    tasks = legacy.load_tasks(
        args.manifest,
        args.front_groups,
        sample_membership_path=args.membership,
    )
    _validate_frozen_production_checkpoint(
        tasks,
        membership_record,
        stop_after_committed_items=args.stop_after_committed_items,
    )
    roots = tuple(args.trellis_root) or legacy.DEFAULT_TRELLIS_ROOTS
    tasks = legacy.bind_gltf_inputs(tasks, roots, workers=args.workers)
    identity = build_run_identity(
        tasks,
        manifest=args.manifest,
        front_groups=args.front_groups,
        source_snapshot=args.source_snapshot,
        catalog_summary=args.catalog_summary,
        membership=args.membership,
        config=args.config,
        shard_size=shard_size,
        workers=args.workers,
        task_timeout_seconds=timeout,
    )
    summary = run_tagging(
        tasks,
        output_root=args.output_root,
        identity=identity,
        workers=args.workers,
        trellis_roots=roots,
        front_root=args.front_root,
        shard_size=shard_size,
        task_timeout_seconds=timeout,
        stop_after_committed_items=args.stop_after_committed_items,
    )
    print(canonical_dumps(summary).decode("utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
