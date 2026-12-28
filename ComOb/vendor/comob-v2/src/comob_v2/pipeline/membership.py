"""Deterministic production membership and representative checkpoint ordering."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError


SCHEMA = "comob-v2-production-tagging-membership-v1"
_DIGEST_SCHEMA = "comob-v2-production-tagging-membership-digest-v1"
_SELECTION_DOMAIN = b"comob-v2-production-100k-select-v1"
_ORDER_DOMAIN = b"comob-v2-production-100k-order-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _rank(domain: bytes, item_id: str) -> bytes:
    """Return the exact rank frozen by resolution 093 Section 1."""

    return hashlib.sha256(domain + item_id.encode("ascii")).digest()


def _largest_remainder(counts: dict[str, int], target: int) -> dict[str, int]:
    total = sum(counts.values())
    if target < 0 or target > total or not counts:
        raise ContractError("membership target is outside its source population")
    quotas = {
        partition: target * count // total for partition, count in counts.items()
    }
    remaining = target - sum(quotas.values())
    ranking = sorted(
        counts,
        key=lambda partition: (
            -(target * counts[partition] % total),
            partition.encode("utf-8"),
        ),
    )
    for partition in ranking[:remaining]:
        quotas[partition] += 1
    return dict(sorted(quotas.items()))


def _membership_digest(item_ids: list[list[str]]) -> str:
    return hashlib.sha256(
        canonical_dumps({"item_ids": item_ids, "schema": _DIGEST_SCHEMA})
    ).hexdigest()


def validate_production_membership(record: Any) -> dict[str, Any]:
    required = {
        "catalog_summary_sha256",
        "checkpoint_count",
        "checkpoint_partition_counts",
        "front_groups_sha256",
        "holdout_partition_counts",
        "item_ids",
        "manifest_sha256",
        "membership_sha256",
        "partition_counts",
        "schema",
        "selection_policy",
        "source_partition_counts",
        "source_snapshot_sha256",
        "target_count",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise ContractError("production membership schema is not closed")
    if record["schema"] != SCHEMA:
        raise ContractError("unexpected production membership schema")
    target = record["target_count"]
    checkpoint = record["checkpoint_count"]
    if (
        isinstance(target, bool)
        or not isinstance(target, int)
        or isinstance(checkpoint, bool)
        or not isinstance(checkpoint, int)
        or not 0 < checkpoint < target
    ):
        raise ContractError("production membership sizes are invalid")
    item_ids = record["item_ids"]
    if not isinstance(item_ids, list) or len(item_ids) != target:
        raise ContractError("production membership item count is invalid")
    pairs: list[tuple[str, str]] = []
    for row in item_ids:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or not all(isinstance(value, str) and value for value in row)
        ):
            raise ContractError("production membership row is invalid")
        pairs.append((row[0], row[1]))
    if len(set(pairs)) != len(pairs) or len({item_id for _, item_id in pairs}) != len(
        pairs
    ):
        raise ContractError("production membership contains duplicate identities")
    partition_counts = dict(Counter(partition for partition, _ in pairs))
    checkpoint_counts = dict(
        Counter(partition for partition, _ in pairs[:checkpoint])
    )
    for field, expected in (
        ("partition_counts", partition_counts),
        ("checkpoint_partition_counts", checkpoint_counts),
    ):
        value = record[field]
        if value != dict(sorted(expected.items())):
            raise ContractError(f"production membership {field} is inconsistent")
    source = record["source_partition_counts"]
    holdout = record["holdout_partition_counts"]
    if (
        not isinstance(source, dict)
        or not isinstance(holdout, dict)
        or set(source) != set(partition_counts)
        or set(holdout) != set(partition_counts)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (*source.values(), *holdout.values())
        )
        or any(
            source[partition] - partition_counts[partition] != holdout[partition]
            for partition in partition_counts
        )
    ):
        raise ContractError("production membership source/holdout accounting is invalid")
    if record["membership_sha256"] != _membership_digest(item_ids):
        raise ContractError("production membership digest is invalid")
    hashes = (
        "catalog_summary_sha256",
        "front_groups_sha256",
        "manifest_sha256",
        "source_snapshot_sha256",
    )
    if any(
        not isinstance(record[field], str)
        or len(record[field]) != 64
        or any(character not in "0123456789abcdef" for character in record[field])
        for field in hashes
    ):
        raise ContractError("production membership source binding is invalid")
    if record["selection_policy"] != {
        "largest_remainder_tie_break": "partition_utf8_ascending",
        "order_rank_domain": _ORDER_DOMAIN.decode("ascii"),
        "partition_quota": "largest_remainder_proportional_to_source_count",
        "rank_framing": "domain_utf8_then_item_id_ascii",
        "selection_rank_domain": _SELECTION_DOMAIN.decode("ascii"),
    }:
        raise ContractError("production membership selection policy is invalid")
    return record


def _build_production_membership_from_pairs(
    task_pairs: Iterable[tuple[str, str]],
    *,
    target_count: int,
    checkpoint_count: int,
    manifest_sha256: str,
    front_groups_sha256: str,
    source_snapshot_sha256: str,
    catalog_summary_sha256: str,
) -> dict[str, Any]:
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for partition, item_id in task_pairs:
        if item_id in seen:
            raise ContractError("source tasks contain duplicate item IDs")
        seen.add(item_id)
        grouped[partition].append(item_id)
    source_counts = {partition: len(rows) for partition, rows in grouped.items()}
    quotas = _largest_remainder(source_counts, target_count)
    checkpoint_quotas = _largest_remainder(quotas, checkpoint_count)
    checkpoint_rows: list[tuple[str, str]] = []
    remainder_rows: list[tuple[str, str]] = []
    for partition in sorted(grouped):
        selected = sorted(
            grouped[partition],
            key=lambda item_id: (
                _rank(_SELECTION_DOMAIN, item_id),
                item_id.encode("ascii"),
            ),
        )[: quotas[partition]]
        selected = sorted(
            selected,
            key=lambda item_id: (
                _rank(_ORDER_DOMAIN, item_id),
                item_id.encode("ascii"),
            ),
        )
        split = checkpoint_quotas[partition]
        checkpoint_rows.extend((partition, item_id) for item_id in selected[:split])
        remainder_rows.extend((partition, item_id) for item_id in selected[split:])

    def order_key(row: tuple[str, str]) -> tuple[bytes, bytes]:
        _, item_id = row
        return _rank(_ORDER_DOMAIN, item_id), item_id.encode("ascii")

    ordered = sorted(checkpoint_rows, key=order_key) + sorted(
        remainder_rows, key=order_key
    )
    item_ids = [list(row) for row in ordered]
    record = {
        "catalog_summary_sha256": catalog_summary_sha256,
        "checkpoint_count": checkpoint_count,
        "checkpoint_partition_counts": checkpoint_quotas,
        "front_groups_sha256": front_groups_sha256,
        "holdout_partition_counts": {
            partition: source_counts[partition] - quotas[partition]
            for partition in sorted(source_counts)
        },
        "item_ids": item_ids,
        "manifest_sha256": manifest_sha256,
        "membership_sha256": _membership_digest(item_ids),
        "partition_counts": quotas,
        "schema": SCHEMA,
        "selection_policy": {
            "largest_remainder_tie_break": "partition_utf8_ascending",
            "order_rank_domain": _ORDER_DOMAIN.decode("ascii"),
            "partition_quota": "largest_remainder_proportional_to_source_count",
            "rank_framing": "domain_utf8_then_item_id_ascii",
            "selection_rank_domain": _SELECTION_DOMAIN.decode("ascii"),
        },
        "source_partition_counts": dict(sorted(source_counts.items())),
        "source_snapshot_sha256": source_snapshot_sha256,
        "target_count": target_count,
    }
    return validate_production_membership(record)


def build_production_membership(
    tasks: Iterable[Any],
    *,
    target_count: int,
    checkpoint_count: int,
    manifest_sha256: str,
    front_groups_sha256: str,
    source_snapshot_sha256: str,
    catalog_summary_sha256: str,
) -> dict[str, Any]:
    return _build_production_membership_from_pairs(
        ((task.partition, task.item_id) for task in tasks),
        target_count=target_count,
        checkpoint_count=checkpoint_count,
        manifest_sha256=manifest_sha256,
        front_groups_sha256=front_groups_sha256,
        source_snapshot_sha256=source_snapshot_sha256,
        catalog_summary_sha256=catalog_summary_sha256,
    )


def validate_production_membership_against_catalog(
    record: Any,
    task_pairs: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    """Rebuild the complete ordered cohort from its bound full catalog."""

    validated = validate_production_membership(record)
    rebuilt = _build_production_membership_from_pairs(
        task_pairs,
        target_count=validated["target_count"],
        checkpoint_count=validated["checkpoint_count"],
        manifest_sha256=validated["manifest_sha256"],
        front_groups_sha256=validated["front_groups_sha256"],
        source_snapshot_sha256=validated["source_snapshot_sha256"],
        catalog_summary_sha256=validated["catalog_summary_sha256"],
    )
    if rebuilt != validated:
        raise ContractError(
            "production membership differs from the deterministic full-catalog rebuild"
        )
    return validated


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--catalog-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-count", type=int, default=100_000)
    parser.add_argument("--checkpoint-count", type=int, default=10_000)
    args = parser.parse_args()

    from comob_v2.pipeline.tagging import load_tasks

    catalog = json.loads(args.catalog_summary.read_bytes())
    bindings = {
        "catalog_summary_sha256": _sha256_file(args.catalog_summary),
        "front_groups_sha256": _sha256_file(args.front_groups),
        "manifest_sha256": _sha256_file(args.manifest),
        "source_snapshot_sha256": _sha256_file(args.source_snapshot),
    }
    expected_catalog_bindings = {
        "front_groups_sha256": catalog.get("front_group_jsonl_sha256"),
        "manifest_sha256": catalog.get("manifest_sha256"),
        "source_snapshot_sha256": catalog.get("source_snapshot_sha256"),
    }
    if any(
        expected_catalog_bindings[field] != bindings[field]
        for field in expected_catalog_bindings
    ):
        raise ContractError("catalog summary differs from production membership inputs")
    tasks = load_tasks(args.manifest, args.front_groups, sample_membership_path=None)
    record = build_production_membership(
        tasks,
        target_count=args.target_count,
        checkpoint_count=args.checkpoint_count,
        **bindings,
    )
    _atomic_write(args.output, canonical_dumps(record) + b"\n")
    print(canonical_dumps({key: value for key, value in record.items() if key != "item_ids"}).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
