"""Materialize the immutable full C3 catalog needed by tagging workers."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import time

from comob_v2.catalog.front import build_front_inventory
from comob_v2.catalog.snapshot import (
    build_real_c3_sample_membership,
    build_real_c3_source_snapshot,
)
from comob_v2.catalog.trellis import parse_trellis_manifest
from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def build_catalog_artifacts(
    manifest_path: Path, front_root: Path, output_root: Path
) -> dict[str, object]:
    started = time.monotonic()
    manifest_bytes = manifest_path.read_bytes()
    trellis = parse_trellis_manifest(manifest_bytes)
    parsed_seconds = time.monotonic() - started
    print(
        f"catalog: parsed {len(trellis):,} Trellis rows in {parsed_seconds:.2f}s",
        flush=True,
    )

    front_started = time.monotonic()
    front = build_front_inventory(front_root)
    front_seconds = time.monotonic() - front_started
    print(
        "catalog: inventoried "
        f"{len(front.rooms):,} rooms, {len(front.occurrences):,} occurrences, "
        f"{len(front.groups):,} groups in {front_seconds:.2f}s",
        flush=True,
    )

    snapshot_started = time.monotonic()
    snapshot = build_real_c3_source_snapshot(trellis, front)
    membership = build_real_c3_sample_membership(snapshot, trellis, front)
    group_lines: list[bytes] = []
    for group in front.groups:
        representative = group.occurrences[0]
        category_counts = Counter(row.category_hint for row in group.occurrences)
        group_lines.append(
            canonical_dumps(
                {
                    "category_counts": dict(sorted(category_counts.items())),
                    "front_group_id": group.front_group_id,
                    "multiplicity": len(group.occurrences),
                    "representative": {
                        "accessor_collection_sha256": representative.accessor_collection_sha256,
                        "category_hint": representative.category_hint,
                        "node_name": representative.node_name,
                        "primitive_count": representative.primitive_count,
                        "room_id": representative.room_id,
                        "room_instance_path": [
                            list(pair) for pair in representative.room_instance_path
                        ],
                        "room_relative_path": representative.room_relative_path,
                        "room_sha256": representative.room_sha256,
                        "room_size": representative.room_size,
                        "source_record_id": representative.source_record_id,
                        "uuid": representative.uuid,
                    },
                    "schema": "c3-front-tagging-group-v1",
                    "uuid": group.uuid,
                }
            )
            + b"\n"
        )
    membership_record = {
        "digest": membership.digest,
        "item_ids": [list(row) for row in membership.item_ids],
        "partition_counts": dict(membership.partition_counts),
        "schema": "c3-real-sample-membership-artifact-v1",
        "scope": membership.scope,
        "source_snapshot_sha256": membership.source_snapshot_sha256,
    }
    summary = {
        "elapsed_seconds": time.monotonic() - started,
        "front_category_counts": dict(front.category_counts),
        "front_group_count": len(front.groups),
        "front_group_jsonl_sha256": hashlib.sha256(b"".join(group_lines)).hexdigest(),
        "front_occurrence_count": len(front.occurrences),
        "front_room_bytes": front.room_bytes,
        "front_room_count": len(front.rooms),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sample_count": len(membership.item_ids),
        "sample_membership_digest": membership.digest,
        "schema": "c3-tagging-catalog-summary-v1",
        "source_snapshot_bytes": len(snapshot.jsonl),
        "source_snapshot_sha256": snapshot.sha256,
        "trellis_count": len(trellis),
    }
    _atomic_write(output_root / "source-snapshot.jsonl", snapshot.jsonl)
    _atomic_write(output_root / "front-groups.jsonl", b"".join(group_lines))
    _atomic_write(
        output_root / "sample-membership.json",
        canonical_dumps(membership_record) + b"\n",
    )
    _atomic_write(output_root / "catalog-summary.json", canonical_dumps(summary) + b"\n")
    print(
        f"catalog: published snapshot {snapshot.sha256} in "
        f"{time.monotonic() - snapshot_started:.2f}s",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = build_catalog_artifacts(args.manifest, args.front_root, args.output_root)
    except (ContractError, OSError) as exc:
        print(f"catalog: ERROR: {exc}", flush=True)
        return 2
    print(canonical_dumps(summary).decode("utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
