"""Durable measurement/tag queue, fed by prepared pools and verified downloads."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import tempfile
import time
import zlib

import numpy as np

from .common import ROOT, DEFAULT_TAG_CONFIG, atomic_bytes, atomic_json, digest, exclusive_lock, file_sha, json_bytes, read_json
from .measurements import measure_one, load_measurement, measurement_identity
from .metadata_policy import classify, policy_identity, validate_policy
from .workers import bounded_map

DATASETS = ("3dfuture", "abo", "hssd", "objaverse")
DEFAULT_POLICY = ROOT / "configs/metadata-policy-v1.json"
WORK = ROOT / "outputs/metadata"
DEFAULT_DOWNLOADS = []


def packed(value):
    return zlib.compress(json_bytes(value))


def unpacked(value):
    return json.loads(zlib.decompress(value))


def connect(root, readonly=False):
    path = Path(root) / "queue.sqlite3"
    if readonly:
        return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30)
    Path(root).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS jobs (dataset TEXT, object_id TEXT, source_version TEXT, task BLOB, "
               "state TEXT, attempts INTEGER DEFAULT 0, receipt TEXT, selection TEXT, features BLOB, roles TEXT, "
               "error TEXT, updated REAL, PRIMARY KEY(dataset,object_id))")
    db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state,dataset)")
    # Queue assignment orders within each pending dataset. Without the final
    # key SQLite can scan every completed model on each empty-dataset lookup.
    db.execute("CREATE INDEX IF NOT EXISTS jobs_state_order ON jobs(state,dataset,object_id)")
    db.commit()
    return db


def get_state(db, key, default=None):
    row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_state(db, key, value):
    db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (key, json.dumps(value)))


def enqueue(db, task):
    if task["dataset"] not in DATASETS:
        raise ValueError("This metadata workflow excludes Toys4k")
    db.execute("INSERT INTO jobs(dataset,object_id,source_version,task,state,updated) VALUES (?,?,?,?,?,?) "
               "ON CONFLICT(dataset,object_id) DO UPDATE SET source_version=excluded.source_version,task=excluded.task,"
               "state='pending',attempts=0,receipt=NULL,selection=NULL,features=NULL,roles=NULL,error=NULL,updated=excluded.updated "
               "WHERE jobs.source_version != excluded.source_version",
               (task["dataset"], task["object_id"], task["source_version"], packed(task), "pending", time.time()))


def ingest_pools(db, root, work, producer, stable_config):
    for dataset in DATASETS[:-1]:
        pool = work / dataset / "pool"
        inventory = pool / "tagged-inventory.jsonl"
        if not inventory.is_file():
            continue
        summary = read_json(pool / "tag-summary.json")
        if not summary.get("terminal"):
            continue
        checksum = summary["inventory_sha256"]
        if get_state(db, f"pool:{dataset}") == checksum:
            continue
        if file_sha(inventory) != checksum:
            raise ValueError(f"Pool inventory does not match committed summary: {dataset}")
        with inventory.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                source_version = digest([row["item_id"], row["general_object"]["surface_equivalence_id"],
                                         row.get("tag_producer"), row.get("tag_config_sha256")])
                enqueue(db, {"dataset": dataset, "object_id": row["source"]["object_id"], "source_version": source_version,
                             "record": row, "root": str(root), "producer": producer, "stable_config": stable_config})
        set_state(db, f"pool:{dataset}", checksum)
        db.commit()


def discover_downloads(db, config_path, root, producer, stable_config):
    """Read only the downloader's committed SHA-verified rows, never glob .parts."""
    config = read_json(config_path)
    destination = Path(config["destination"]).resolve()
    guard = config.get("mount_guard")
    if guard:
        mount = Path(guard["path"])
        device = mount.stat().st_dev
        if not os.path.ismount(mount) or (os.major(device), os.minor(device)) != (guard["major"], guard["minor"]):
            raise ValueError(f"Download disk is not mounted as configured: {mount}")
    index = Path(config["state_dir"]) / "objaverse-verified.sqlite3"
    if not index.exists():
        return {"profile": config.get("profile"), "verified": 0, "state": "index_not_ready"}
    key = f"download:{index}"
    old = get_state(db, key, {})
    stat = index.stat()
    cursor = old.get("cursor", 0) if old.get("inode") == stat.st_ino else 0
    with sqlite3.connect(f"{index.as_uri()}?mode=ro", uri=True, timeout=30) as download:
        count, maximum = download.execute("SELECT count(*),coalesce(max(rowid),0) FROM verified").fetchone()
        if maximum < cursor:
            cursor = 0
        records = download.execute("SELECT rowid,uid,path,sha256,size,mtime_ns FROM verified WHERE rowid>? ORDER BY rowid", (cursor,))
        for ordinal, uid, relative, checksum, size, mtime in records:
            relative = PurePosixPath(relative)
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "glbs" or relative.suffix != ".glb":
                raise ValueError("Invalid path in verified download index")
            path = destination.joinpath(*relative.parts)
            # Keep derived data on the selected metadata volume, independently
            # of the downloader's source disk and its remaining batch budget.
            asset_cache = Path(root) / "objaverse/asset-cache"
            source = {"dataset": "objaverse", "object_id": uid, "mesh": str(path), "source_sha256": checksum,
                      "verified_size": size, "verified_mtime_ns": mtime, "download_partition": config.get("profile"),
                      "download_index": str(index), "subset": "TRELLIS-500K ObjaverseXL_sketchfab"}
            enqueue(db, {"dataset": "objaverse", "object_id": uid, "source_version": digest([checksum, size, mtime]),
                         "source": source, "root": str(root), "producer": producer, "stable_config": stable_config,
                         "asset_cache": str(asset_cache)})
            cursor = ordinal
        set_state(db, key, {"cursor": cursor, "inode": stat.st_ino})
        db.commit()
    status_path = Path(config["state_dir"]) / "objaverse-status.json"
    status = read_json(status_path) if status_path.exists() else {}
    return {"profile": config.get("profile"), "verified": count, "state": status.get("state", "unknown"),
            "batch_objects": status.get("batch_objects"), "batch_verified_objects": status.get("batch_verified_objects"),
            "updated_at": status.get("updated_at")}


def select_one(task):
    receipt, arrays = load_measurement(task["receipt"])
    row, features = classify(receipt, arrays, task["policy"])
    # Different original models can have byte-identical normalized geometry and
    # therefore the same item_id/source_version. Keep their provenance separate.
    key = digest([receipt["producer"], receipt["source_version"], row["item_id"],
                  row["source"]["dataset"], row["source"]["object_id"]])
    target = Path(task["output"]) / "records" / row["source"]["dataset"] / key[:2] / f"{key}.json"
    atomic_json(target, {"record": row, "features": features, "measurement": task["receipt"],
                         "geometry": receipt["measurements"]["geometry"],
                         "policy_sha256": digest(task["policy"]), "selection_identity": policy_identity(task["policy"])})
    return {"receipt": task["receipt"], "selection": str(target), "features": features,
            "geometry": receipt["measurements"]["geometry"],
            "roles": {role: bool(row[role]["eligible"]) for role in ("general_object", "stable_standing", "stack_provider", "can_contain")}}


def process_one(task):
    measured = measure_one(task)
    return {**select_one({"receipt": measured["path"], "policy": task["policy"], "output": task["selection_root"]}),
            "cache_hit": measured["cache_hit"]}


class QueuedTasks:
    """Feed idle workers continuously; a slow asset must not stall a whole batch.

    bounded_map only needs an iterable and an initial length for worker startup.
    Active task payloads are released after their result is committed. Discovery
    can add new queue entries while this iterator is being consumed.
    """
    def __init__(self, db, policy, selection_root, prefetch=96, limit=None):
        self.db, self.policy, self.selection_root = db, policy, selection_root
        self.prefetch, self.limit = prefetch, limit
        self.initial = db.execute("SELECT count(*) FROM jobs WHERE state='pending'").fetchone()[0]
        self.buffers = {d: deque() for d in DATASETS}
        self.active, self.index, self.dataset_index = {}, 0, 0
        self.accepting = True

    def __len__(self):
        return min(self.initial, self.limit) if self.limit is not None else self.initial

    def __iter__(self):
        return self

    def __next__(self):
        if not self.accepting or (self.limit is not None and self.index >= self.limit):
            raise StopIteration
        for _ in DATASETS:
            dataset = DATASETS[self.dataset_index % len(DATASETS)]
            self.dataset_index += 1
            buffer = self.buffers[dataset]
            if not buffer:
                buffer.extend(self.db.execute("SELECT object_id,source_version,task FROM jobs WHERE state='pending' AND dataset=? ORDER BY object_id LIMIT ?",
                                               (dataset, self.prefetch)).fetchall())
            while buffer:
                object_id, source_version, data = buffer.popleft()
                changed = self.db.execute("UPDATE jobs SET state='running',attempts=attempts+1,updated=? WHERE dataset=? AND object_id=? AND source_version=? AND state='pending'",
                                          (time.time(),dataset,object_id,source_version)).rowcount
                self.db.commit()
                if not changed:
                    continue
                task = unpacked(data)
                task.update(policy=self.policy, selection_root=str(self.selection_root))
                self.active[self.index] = task
                self.index += 1
                return task
        raise StopIteration

    def pop(self, index):
        return self.active.pop(index)


def store_outcome(db, task, result):
    identity = (task["dataset"], task["object_id"])
    current = db.execute("SELECT source_version FROM jobs WHERE dataset=? AND object_id=?", identity).fetchone()
    if current is None or current[0] != task["source_version"]:
        return  # A newer verified version was discovered while this worker ran.
    if result["ok"]:
        value = result["value"]
        features = {"candidates": value["features"], "geometry": value["geometry"]}
        db.execute("UPDATE jobs SET state='done',receipt=?,selection=?,features=?,roles=?,error=NULL,updated=? WHERE dataset=? AND object_id=?",
                   (value["receipt"], value["selection"], packed(features), json.dumps(value["roles"]), time.time(), *identity))
    else:
        attempts = db.execute("SELECT attempts FROM jobs WHERE dataset=? AND object_id=?", identity).fetchone()[0]
        transient = result.get("error", "").startswith(("task_timeout", "worker_exit", "OSError"))
        state = "pending" if transient and attempts < 2 else "failed"
        db.execute("UPDATE jobs SET state=?,error=?,updated=? WHERE dataset=? AND object_id=?",
                   (state, json.dumps(result), time.time(), *identity))
    db.commit()


def status_report(db, producer, policy, downloads, started, state="processing"):
    datasets = {d: {"queued": 0, "pending": 0, "running": 0, "done": 0, "failed": 0,
                    "roles": dict.fromkeys(("general_object", "stable_standing", "stack_provider", "can_contain"), 0)} for d in DATASETS}
    # One SQLite read snapshot also stays consistent with the recovery writer.
    for dataset, job_state, roles in db.execute("SELECT dataset,state,roles FROM jobs"):
        state_key = "running" if job_state == "running_large" else job_state
        datasets[dataset][state_key] += 1
        datasets[dataset]["queued"] += 1
        if job_state == "done":
            for role, enabled in json.loads(roles).items():
                datasets[dataset]["roles"][role] += int(enabled)
    for row in datasets.values():
        row["rates_among_measured"] = {k: v/row["done"] if row["done"] else None for k,v in row["roles"].items()}
    return {"schema": "comob-metadata-progress-v1", "updated_at": time.time(), "started_at": started,
            "pid": os.getpid(), "state": state, "measurement_producer": producer, "policy": policy,
            "selection_identity": policy_identity(policy), "datasets": datasets, "downloads": downloads,
            "excluded_datasets": ["toys4k"], "scope": "metadata_and_tags_only", "recovery": get_state(db,"recovery")}


@contextmanager
def jsonl_writer(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name+".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield lambda value: stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def export_dataset(selection_paths, output, dataset, policy, failures=0, *, fingerprint=None):
    pool = Path(output) / dataset / "pool"
    count, roles = 0, Counter()
    with exclusive_lock(pool):
        # Remove the old commit marker before replacing any file. A killed
        # export cannot later reuse partially replaced files under the old key.
        (pool/"export-fingerprint.json").unlink(missing_ok=True)
        with jsonl_writer(pool/"inventory.jsonl") as prepared, jsonl_writer(pool/"tagged-inventory.jsonl") as tagged, \
             jsonl_writer(pool/"metadata.jsonl") as metadata:
            for path in selection_paths:
                selected = read_json(path)
                row = selected["record"]
                tagged(row)
                prepared({**row, "tag_stage": "general"})
                metadata({"object_id": row["source"]["object_id"], "item_id": row["item_id"],
                          "measurement": selected["measurement"], "features": selected["features"],
                          "geometry": selected.get("geometry") or read_json(selected["measurement"])["measurements"]["geometry"],
                          "stable_standing": row["stable_standing"],
                          "source_sha256": row["source"].get("source_sha256"),
                          "measurement_producer": row["measurement_producer"],
                          "policy_sha256": selected["policy_sha256"]})
                count += 1
                roles.update({k: int(row[k]["eligible"]) for k in ("stable_standing", "stack_provider", "can_contain")})
        prepared_sha = file_sha(pool/"inventory.jsonl")
        base = {"schema": "comob-generator-stage-summary-v1", "terminal": True, "complete": failures == 0,
                "requested": count+failures, "accepted": count, "failed": failures, "roles": dict(roles),
                "snapshot": True, "policy_sha256": digest(policy), "selection_identity": policy_identity(policy)}
        atomic_json(pool/"prepare-summary.json", {**base, "stage": "prepare", "inventory_sha256": prepared_sha})
        atomic_json(pool/"tag-summary.json", {**base, "stage": "tag", "inventory_sha256": file_sha(pool/"tagged-inventory.jsonl"),
                    "input_inventory_sha256": prepared_sha})
        atomic_json(pool/"policy.json", policy)
        if fingerprint is not None:
            atomic_json(pool/"export-fingerprint.json", {"fingerprint": fingerprint})
    return {"dataset": dataset, "count": count, "pool": str(pool), "roles": dict(roles)}


SWEEPS = {
    "stack_provider": {"area_footprint_fraction_min": ("area_footprint_fraction", [0,.02,.04,.08,.16,.25,.5]),
        "usable_width_fraction_min": ("usable_width_fraction", [.04,.08,.12,.16,.24,.32]),
        "usable_area_min": ("usable_area_normalized", [.005,.01,.025,.05,.1,.2]),
        "hole_fraction_max": ("hole_fraction", [0,.01,.02,.05,.1,.25,.5])},
    "can_contain": {"depth_normalized_min": ("depth_normalized", [.02,.04,.06,.1,.15,.25]),
        "depth_object_height_fraction_min": ("depth_to_object_height", [.05,.1,.15,.25,.4,.6]),
        "depth_aperture_fraction_min": ("depth_to_aperture_diameter", [.05,.1,.15,.2,.3,.5,1.])}}


def distributions(db, policy, datasets=DATASETS):
    datasets = tuple(datasets)
    values = defaultdict(list)
    counts = Counter()
    sweeps = {d: {role: {key: [0]*len(options) for key,(_,options) in entries.items()} for role,entries in SWEEPS.items()} for d in datasets}
    records = db.execute("SELECT dataset,features FROM jobs WHERE state='done' AND dataset IN ("+
                         ",".join("?" for _ in datasets)+")", datasets) if datasets else []
    for dataset, blob in records:
        counts[dataset] += 1
        feature = unpacked(blob)
        for name,value in feature["geometry"].items():
            if isinstance(value,(int,float)):
                values[(dataset,"geometry",name)].append(value)
        for role, candidates in feature["candidates"].items():
            # Per-object best feature summaries; different maxima need not belong to the same region.
            for name in {k for c in candidates for k in c["metrics"]}:
                numbers = [c["metrics"][name] for c in candidates]
                value = min(numbers) if name in ("hole_fraction", "normal_deviation_degrees_max", "plane_deviation_normalized_max") else max(numbers)
                values[(dataset,role,name)].append(value)
            for key,(metric,options) in SWEEPS[role].items():
                for i,threshold in enumerate(options):
                    passed = any(not (set(c["failed_thresholds"])-{key}) and
                                 (c["metrics"][metric] <= threshold if key.endswith("_max") else c["metrics"][metric] >= threshold)
                                 for c in candidates)
                    sweeps[dataset][role][key][i] += int(passed)
    result = {"schema": "comob-metadata-distributions-v1", "updated_at": time.time(), "policy": policy,
              "denominator": "successfully_measured_objects", "sweep_definition": "one threshold varies; other thresholds stay fixed; same candidate must pass all",
              "quantile_definition": "best per-object feature among measured candidates; feature maxima can come from different regions; absent candidates excluded", "datasets": {}}
    for dataset in datasets:
        result["datasets"][dataset] = {"measured": counts[dataset], "quantiles": {}, "sweeps": {}}
        target = result["datasets"][dataset]
        for (d,role,name), numbers in values.items():
            if d != dataset:
                continue
            target["quantiles"].setdefault(role,{})[name] = {"candidate_objects": len(numbers),
                **dict(zip(("min","p10","p25","p50","p75","p90","p95","p99","max"),
                           np.quantile(numbers,[0,.1,.25,.5,.75,.9,.95,.99,1]).tolist()))}
        for role, entries in SWEEPS.items():
            target["sweeps"][role] = {key: [{"threshold": threshold, "accepted": count,
                "fraction": count/counts[dataset] if counts[dataset] else None}
                for threshold,count in zip(options,sweeps[dataset][role][key])] for key,(_,options) in entries.items()}
    return result


def publish_exports(db, root, selection_root, policy, public):
    # Read one WAL snapshot for manifests, distributions, and failures. Recovery
    # may keep committing while this export runs; those changes go in the next one.
    owns_transaction = not db.in_transaction
    if owns_transaction:
        db.execute("BEGIN")
    try:
        return _publish_exports_snapshot(db, root, selection_root, policy, public)
    finally:
        if owns_transaction:
            db.rollback()  # Release our read snapshot; no database writes here.


def _publish_exports_snapshot(db, root, selection_root, policy, public):
    exports = []
    cache_path = root/"export-cache.json"
    previous = read_json(cache_path) if cache_path.exists() else {}
    snapshots, changed = {}, []
    policy_key = policy_identity(policy)
    for dataset in DATASETS:
        paths = [row[0] for row in db.execute("SELECT selection FROM jobs WHERE dataset=? AND state='done' ORDER BY object_id", (dataset,))]
        failures = db.execute("SELECT count(*) FROM jobs WHERE dataset=? AND state='failed'", (dataset,)).fetchone()[0]
        # Per-source selection paths bind source version, original identity,
        # measurement producer, and policy. Counts alone would miss replacements.
        fingerprint = digest([policy_key, paths, failures])
        cached = previous.get(dataset, {})
        pool = selection_root/dataset/"pool"
        reusable = (cached.get("fingerprint") == fingerprint and
                    cached.get("export",{}).get("pool") == str(pool) and
                    "distribution" in cached and
                    all((pool/name).is_file() for name in ("inventory.jsonl", "tagged-inventory.jsonl", "metadata.jsonl",
                        "prepare-summary.json", "tag-summary.json", "policy.json", "export-fingerprint.json")) and
                    read_json(pool/"export-fingerprint.json").get("fingerprint") == fingerprint)
        if reusable:
            snapshot = cached
        else:
            snapshot = {"fingerprint": fingerprint,
                        "export": export_dataset(paths, selection_root, dataset, policy, failures, fingerprint=fingerprint)}
            changed.append(dataset)
        snapshots[dataset] = snapshot
        exports.append(snapshot["export"])
    report = distributions(db, policy, changed)
    for dataset, snapshot in snapshots.items():
        if dataset in changed:
            snapshot["distribution"] = report["datasets"][dataset]
        else:
            report["datasets"][dataset] = snapshot["distribution"]
    atomic_json(root/"distributions.json", report)
    atomic_json(root/"exports.json", {"updated_at": time.time(), "exports": exports})
    with jsonl_writer(root/"failures.jsonl") as failed:
        for dataset, object_id, source_version, task, error in db.execute("SELECT dataset,object_id,source_version,task,error FROM jobs WHERE state='failed' ORDER BY dataset,object_id"):
            task = unpacked(task)
            failed({"dataset": dataset, "object_id": object_id, "source_version": source_version,
                    "source": task.get("source", task.get("record",{}).get("source")), **json.loads(error)})
    if public:
        atomic_json(public/"distributions.json", report)
    # Commit cache last: an interrupted export must be regenerated on restart.
    atomic_json(cache_path, snapshots)
    return exports


def watch(args):
    root = args.root.resolve()
    stable_config = read_json(DEFAULT_TAG_CONFIG)["stable_standing"]
    producer = measurement_identity(stable_config)
    policy = validate_policy(read_json(args.policy))
    selection_root = root / "profiles" / policy_identity(policy)
    identity = {"measurement_producer": producer, "selection_identity": policy_identity(policy),
                "datasets": list(DATASETS), "download_configs": [str(p.resolve()) for p in args.download_config]}
    with exclusive_lock(root):
        identity_path = root/"identity.json"
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError("Measurement pipeline identity changed; use a new root or select a new policy separately")
        atomic_json(identity_path, identity)
        if args.public:
            atomic_bytes(args.public/"index.html", (ROOT/"gallery/metadata.html").read_bytes())
        db = connect(root)
        db.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        if args.retry_failed:
            db.execute("UPDATE jobs SET state='pending',attempts=0 WHERE state='failed'")
        db.commit()
        ingest_pools(db, root, args.work.resolve(), producer, stable_config)
        last_scan = last_export = last_status = 0
        last_export_recovery_revision = -1
        started = time.time()
        downloads = []
        dirty = True
        while True:
            now = time.time()
            if get_state(db,"recovery_exports_revision",0) != last_export_recovery_revision:
                dirty = True
            if now-last_scan >= args.poll_seconds:
                downloads = []
                for config in args.download_config:
                    try:
                        downloads.append(discover_downloads(db, config, root, producer, stable_config))
                    except (OSError, ValueError, sqlite3.Error) as error:
                        downloads.append({"config": str(config), "state": "discovery_error", "error": str(error)})
                last_scan = now
            enough_space = all(shutil.disk_usage(p).free >= args.reserve_gib*2**30 for p in
                               {root, *(Path(read_json(c)["root"]).parent for c in args.download_config if c.exists())})
            tasks = QueuedTasks(db, policy, selection_root, args.batch_size,
                                args.batch_size if args.once else None) if enough_space else []
            report = status_report(db, producer, policy, downloads, started,
                                   "processing" if tasks else "watching_downloads" if enough_space else "waiting_for_disk_space")
            atomic_json(root/"status.json", report)
            if args.public:
                atomic_json(args.public/"status.json", report)
            for index, result in bounded_map(process_one, tasks, workers=args.workers, timeout=args.task_timeout) if tasks else []:
                task = tasks.pop(index)
                store_outcome(db, task, result)
                dirty = True
                if not result["ok"]:
                    print(json.dumps({"dataset": task["dataset"], "object_id": task["object_id"], "error": result["error"]}), flush=True)
                if time.time()-last_scan >= args.poll_seconds:
                    downloads = []
                    for config in args.download_config:
                        try:
                            downloads.append(discover_downloads(db, config, root, producer, stable_config))
                        except (OSError, ValueError, sqlite3.Error) as error:
                            downloads.append({"config": str(config), "state": "discovery_error", "error": str(error)})
                    last_scan = time.time()
                    tasks.accepting = all(shutil.disk_usage(p).free >= args.reserve_gib*2**30 for p in
                        {root, *(Path(read_json(c)["root"]).parent for c in args.download_config if c.exists())})
                if time.time()-last_status >= 15:
                    report = status_report(db, producer, policy, downloads, started)
                    atomic_json(root/"status.json", report)
                    if args.public:
                        atomic_json(args.public/"status.json", report)
                    print(json.dumps({"datasets": {k:{s:v[s] for s in ("queued","done","pending","failed")} for k,v in report["datasets"].items()}}), flush=True)
                    last_status = time.time()
                if time.time()-last_export >= args.export_seconds:
                    exported_revision = get_state(db,"recovery_exports_revision",0)
                    print(json.dumps({"exports": publish_exports(db, root, selection_root, policy, args.public)}), flush=True)
                    last_export_recovery_revision = exported_revision
                    last_export = time.time()
                    dirty = False
            if get_state(db,"recovery_exports_revision",0) != last_export_recovery_revision:
                dirty = True
            if dirty and (args.once or time.time()-last_export >= args.export_seconds or (not tasks and time.time()-last_export >= 60)):
                exported_revision = get_state(db,"recovery_exports_revision",0)
                print(json.dumps({"exports": publish_exports(db, root, selection_root, policy, args.public)}), flush=True)
                last_export_recovery_revision = exported_revision
                last_export = time.time()
                dirty = False
            if args.once:
                return 0
            if not tasks:
                time.sleep(min(args.poll_seconds, 30))


def select(args):
    policy = validate_policy(read_json(args.policy))
    output = args.output.resolve()
    with exclusive_lock(output):
        with connect(args.root.resolve(), readonly=True) as db:
            paths = [row[0] for row in db.execute("SELECT receipt FROM jobs WHERE state='done' ORDER BY dataset,object_id")]
        tasks = [{"receipt": p, "policy": policy, "output": str(output)} for p in paths]
        selected = defaultdict(list)
        failures = []
        for index, result in bounded_map(select_one, tasks, workers=args.workers, timeout=args.task_timeout):
            if result["ok"]:
                path = result["value"]["selection"]
                selected[read_json(path)["record"]["source"]["dataset"]].append(path)
            else:
                failures.append({"receipt": paths[index], **result})
        exports = [export_dataset(sorted(selected[d]), output, d, policy) for d in DATASETS]
        atomic_json(output/"selection-summary.json", {"requested": len(tasks), "failed": len(failures),
                    "failures": failures, "policy": policy, "exports": exports, "selection_identity": policy_identity(policy)})
        print(json.dumps({"requested": len(tasks), "failed": len(failures), "exports": exports}), flush=True)
        return 2 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    watcher = sub.add_parser("watch", help="Measure prepared pools and new SHA-verified Objaverse downloads")
    selector = sub.add_parser("select", help="Reapply thresholds from cached metadata only")
    for p in (watcher,selector):
        p.add_argument("--root", type=Path, default=WORK/"metadata-v1")
        p.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
        p.add_argument("--workers", type=int, default=12)
        p.add_argument("--task-timeout", type=float, default=300)
    watcher.add_argument("--work", type=Path, default=WORK)
    watcher.add_argument("--download-config", type=Path, action="append")
    watcher.add_argument("--batch-size", type=int, default=96, help="Queue prefetch count; also the object limit with --once")
    watcher.add_argument("--poll-seconds", type=float, default=60)
    watcher.add_argument("--export-seconds", type=float, default=600)
    watcher.add_argument("--reserve-gib", type=float, default=20)
    watcher.add_argument("--public", type=Path)
    watcher.add_argument("--once", action="store_true", help="One discovery/batch/export for validation")
    watcher.add_argument("--retry-failed", action="store_true")
    selector.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.workers <= 0 or not np.isfinite(args.task_timeout) or args.task_timeout <= 0:
        parser.error("workers and timeout must be positive")
    if args.command == "watch":
        args.download_config = args.download_config or DEFAULT_DOWNLOADS
        if args.batch_size <= 0 or min(args.poll_seconds,args.export_seconds,args.reserve_gib) <= 0:
            parser.error("batch size, periods, reserve must be positive")
        return watch(args)
    return select(args)
