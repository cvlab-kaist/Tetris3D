"""Durable, independently versioned refinement of the continuously measured pool."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import time

from .common import ROOT, atomic_json, digest, exclusive_lock, file_sha, read_json
from .metadata_pipeline import DATASETS, jsonl_writer
from .metadata_roles import select_one, selection_identity, tags_names, validate_policy
from .metadata_semantics import build_index
from .workers import bounded_map

WORK = ROOT / "outputs/metadata"
PINNED = ("Sofa_bcfc7aa7-555f-4b9f-b242-2b78b4e6bd7e", "Cabinet_Shelf_Desk_5aa1b510-1f7f-4cc8-a018-b92c395afec1",
          "B07QFRS812", "B07RJFG359", "B07G34HDQL", "B07G341G97", "Bed_0c669d87-9e77-41ff-81c4-d7abcb4207e7",
          "Cabinet_Shelf_Desk_2e731c41-1add-4d54-aca6-74d3d1524e45", "Others_c0c851cf-236e-4f80-9283-506c7ce37bec")


def connect(path):
    db = sqlite3.connect(path, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS jobs(dataset TEXT, object_id TEXT, receipt TEXT, old_roles TEXT, "
               "state TEXT, selection TEXT, roles TEXT, semantic_class TEXT, semantic_method TEXT, error TEXT, "
               "review_required INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0, PRIMARY KEY(dataset,object_id))")
    db.execute("CREATE INDEX IF NOT EXISTS role_jobs_state ON jobs(state)")
    return db


def discover(db, source, limit=None):
    with sqlite3.connect(f"file:{source}/queue.sqlite3?mode=ro", uri=True) as original:
        rows = original.execute("SELECT dataset,object_id,receipt,roles FROM jobs WHERE state='done'").fetchall()
        source_failures = dict(original.execute("SELECT dataset,count(*) FROM jobs WHERE state='failed' GROUP BY dataset"))
    rows.sort(key=lambda x: (x[1] not in PINNED, not json.loads(x[3])["can_contain"], digest([x[0], x[1]])))
    if limit is not None:
        rows = rows[:limit]
    before = db.total_changes
    db.executemany("INSERT INTO jobs(dataset,object_id,receipt,old_roles,state) VALUES (?,?,?,?,'pending') "
        "ON CONFLICT(dataset,object_id) DO UPDATE SET receipt=excluded.receipt,old_roles=excluded.old_roles,state='pending',"
        "selection=NULL,roles=NULL,error=NULL,attempts=0 WHERE jobs.receipt != excluded.receipt", rows)
    db.commit()
    return db.total_changes - before, source_failures


def report(db, identity, policy, source_failures, state):
    datasets = {}
    for ds in DATASETS:
        states = dict(db.execute("SELECT state,count(*) FROM jobs WHERE dataset=? GROUP BY state", (ds,)))
        roles, old, semantics, changes = Counter(), Counter(), Counter(), Counter()
        for new, previous, cls in db.execute("SELECT roles,old_roles,semantic_class FROM jobs WHERE dataset=? AND state='done'", (ds,)):
            new, previous = json.loads(new), json.loads(previous)
            roles.update({k: int(v) for k, v in new.items()})
            old.update({k: int(v) for k, v in previous.items()})
            if new["can_contain"]:
                semantics[cls] += 1
            for role in ("stack_provider", "can_contain"):
                if new[role] != previous[role]:
                    changes[role + ("_added" if new[role] else "_removed")] += 1
        datasets[ds] = {"states": states, "requested": sum(states.values()), "roles": dict(roles),
                        "previous_roles_on_completed": dict(old), "changes": dict(changes),
                        "container_semantics": dict(semantics), "invalid_sources": source_failures.get(ds, 0),
                        "container_review_required": db.execute("SELECT count(*) FROM jobs WHERE dataset=? AND state='done' AND review_required=1", (ds,)).fetchone()[0]}
    return {"schema": "comob-role-refinement-status-v2", "selection_identity": identity, "policy": policy,
            "datasets": datasets, "state": state, "updated_at": time.time(), "excluded_datasets": ["toys4k"],
            "scope": "metadata_and_tags_only", "semantic_review_scope": "source descriptions plus explicit reviewed examples; not every model visually inspected"}


def export_dataset(db, output, dataset, identity, policy, source_failures):
    pool = output / dataset / "pool"
    count, roles = 0, Counter()
    with exclusive_lock(pool):
        (pool / "export-fingerprint.json").unlink(missing_ok=True)
        with jsonl_writer(pool / "inventory.jsonl") as prepared, jsonl_writer(pool / "tagged-inventory.jsonl") as tagged, \
             jsonl_writer(pool / "metadata.jsonl") as metadata:
            for path, in db.execute("SELECT selection FROM jobs WHERE dataset=? AND state='done' ORDER BY object_id", (dataset,)):
                selected = read_json(path)
                row = selected["record"]
                prepared({**row, "tag_stage": "general"})
                tagged(row)
                metadata({"object_id": row["source"]["object_id"], "item_id": row["item_id"],
                    "measurement": selected["measurement"], "features": selected["features"], "geometry": selected["geometry"],
                    "semantic_evidence": row["semantic_evidence"], "supplement_key": selected["supplement_key"],
                    "source_sha256": row["source"].get("source_sha256"), "measurement_producer": row["measurement_producer"],
                    "selection_identity": identity, "policy_sha256": digest(policy)})
                count += 1
                roles.update({k: int(row[k]["eligible"]) for k in tags_names()})
        prepared_sha = file_sha(pool / "inventory.jsonl")
        failure_count = db.execute("SELECT count(*) FROM jobs WHERE dataset=? AND state='failed'", (dataset,)).fetchone()[0]
        base = {"schema": "comob-generator-stage-summary-v1", "terminal": True, "complete": failure_count == 0,
                "requested": count + failure_count, "accepted": count, "failed": failure_count, "roles": dict(roles),
                "invalid_sources": source_failures.get(dataset, 0), "snapshot": True, "policy_sha256": digest(policy), "selection_identity": identity}
        atomic_json(pool / "prepare-summary.json", {**base, "stage": "prepare", "inventory_sha256": prepared_sha})
        atomic_json(pool / "tag-summary.json", {**base, "stage": "tag", "inventory_sha256": file_sha(pool / "tagged-inventory.jsonl"),
                                                "input_inventory_sha256": prepared_sha})
        atomic_json(pool / "policy.json", policy)
        atomic_json(pool / "export-fingerprint.json", {"selection_identity": identity, "count": count,
                                                       "metadata_sha256": file_sha(pool / "metadata.jsonl")})
    return {"dataset": dataset, "count": count, "pool": str(pool), "roles": dict(roles)}


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    policy = validate_policy(read_json(args.policy))
    index_path = root / "semantic-index.json"
    if not index_path.exists() or args.refresh_semantics:
        build_index(args.source_data, index_path)
    identity = selection_identity(policy, file_sha(index_path), file_sha(args.reviews))
    output = root / "profiles" / identity
    with exclusive_lock(output):
        atomic_json(output / "identity.json", {"selection_identity": identity, "policy": policy,
            "semantic_index_sha256": file_sha(index_path), "visual_reviews_sha256": file_sha(args.reviews),
            "source_metadata": str(args.source.resolve())})
        db = connect(output / "queue.sqlite3")
        db.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        db.commit()
        dirty = not (output / "exports.json").exists()
        while True:
            added, source_failures = discover(db, args.source.resolve(), args.limit)
            dirty |= added > 0
            entries = db.execute("SELECT dataset,object_id,receipt FROM jobs WHERE state='pending' ORDER BY rowid").fetchall()
            tasks = [{"receipt": p, "policy": policy, "identity": identity, "root": str(root), "output": str(output),
                      "semantic_index": str(index_path), "reviews": str(args.reviews.resolve())} for _, _, p in entries]
            last_status, last_commit, uncommitted = 0, time.monotonic(), 0
            for index, outcome in bounded_map(select_one, tasks, workers=args.workers, timeout=args.task_timeout) if tasks else []:
                ds, oid, receipt = entries[index]
                if outcome["ok"]:
                    v = outcome["value"]
                    db.execute("UPDATE jobs SET state='done',selection=?,roles=?,semantic_class=?,semantic_method=?,review_required=?,error=NULL,attempts=attempts+1 WHERE dataset=? AND object_id=? AND receipt=?",
                        (v["selection"], json.dumps(v["roles"]), v["semantic_class"], v["semantic_method"], v["review_required"], ds, oid, receipt))
                else:
                    db.execute("UPDATE jobs SET state='failed',error=?,attempts=attempts+1 WHERE dataset=? AND object_id=? AND receipt=?",
                        (json.dumps(outcome), ds, oid, receipt))
                # Receipts are committed before the queue. A crash can replay the
                # last small batch safely; avoid one disk sync per model.
                uncommitted += 1
                if uncommitted >= 100 or time.monotonic() - last_commit >= 1:
                    db.commit()
                    last_commit, uncommitted = time.monotonic(), 0
                dirty = True
                if time.monotonic() - last_status > 15:
                    current = report(db, identity, policy, source_failures, "processing")
                    atomic_json(root / "status.json", current)
                    if args.public:
                        atomic_json(args.public / "status.json", current)
                    print(json.dumps({"done": sum(d["states"].get("done", 0) for d in current["datasets"].values()),
                                      "requested": sum(d["requested"] for d in current["datasets"].values())}), flush=True)
                    last_status = time.monotonic()
            db.commit()
            if dirty:
                atomic_json(root / "status.json", report(db, identity, policy, source_failures, "exporting"))
                exports = []
                for ds in DATASETS:
                    exports.append(export_dataset(db, output, ds, identity, policy, source_failures))
                    print(json.dumps({"exported": ds, "count": exports[-1]["count"]}), flush=True)
                atomic_json(output / "exports.json", exports)
                atomic_json(root / "current.json", {"selection_identity": identity, "profile": str(output), "exports": exports})
                dirty = False
            if args.public:
                from .metadata_role_gallery import build, publication
                marker, public_identity = publication(output, args.public)
                if not marker.exists() or read_json(marker) != public_identity:
                    build(output, args.public, root / "status.json")
            current = report(db, identity, policy, source_failures, "watching_measurements" if args.watch else "complete")
            atomic_json(root / "status.json", current)
            if args.public:
                atomic_json(args.public / "status.json", current)
            if not args.watch:
                return int(any(d["states"].get("failed", 0) for d in current["datasets"].values()))
            time.sleep(args.poll_seconds)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=WORK / "metadata-v1")
    p.add_argument("--root", type=Path, default=WORK / "metadata-v2")
    p.add_argument("--source-data", type=Path, default=WORK.parent / "source_data")
    p.add_argument("--policy", type=Path, default=ROOT / "configs/metadata-policy-v2.json")
    p.add_argument("--reviews", type=Path, default=ROOT / "configs/metadata-semantic-reviews.json")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--task-timeout", type=float, default=300)
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--limit", type=int)
    p.add_argument("--public", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--refresh-semantics", action="store_true")
    args = p.parse_args(argv)
    if args.workers < 1 or args.task_timeout <= 0 or args.poll_seconds <= 0:
        p.error("worker counts and durations must be positive")
    return run(args)
