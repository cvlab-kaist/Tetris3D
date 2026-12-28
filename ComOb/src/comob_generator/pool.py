from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import trimesh

from comob_v2.pipeline.composition_cache import (
    CACHE_PROXY_VERTEX_LIMIT, CACHE_SCHEMA, CACHE_VERSION, cache_entry_path, load_cached_materialized_arrays,
)
from comob_v2.tags.essential import build_lightweight_proxy, evaluate_essential_tags
from comob_v2.tags.general import build_general_rigid_bundle

from .common import (
    DEFAULT_TAG_CONFIG, atomic_bytes, atomic_json, atomic_jsonl, digest,
    exclusive_lock, file_sha, json_bytes, producer_hash, read_json, read_jsonl,
)
from .workers import bounded_map
from .source_tags import refine


def _blank_tag():
    return {"eligible": False, "witnesses": [], "reason": "essential_tag_stage_not_run"}


def _source_binding(source):
    path = Path(source["mesh"]).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not a mesh file: {path}")
    return {**source, "mesh": str(path), "source_sha256": file_sha(path)}


def _decode(source):
    if source.get("coordinate_transform") == "gltf_y_up_to_z_up":
        from comob_v2.assets.importer import import_glb_path
        mesh = import_glb_path(Path(source["mesh"]))
    else:
        mesh = trimesh.load(source["mesh"], force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Source did not decode into a triangle mesh")
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    asset_id = "a_" + hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
    return vertices, faces, asset_id


def _item_id(source):
    # Preserve the existing Toys4k cache identity (dataset prefix + raw GLB bytes).
    h = hashlib.sha256(source["dataset"].lower().encode() + b"\0")
    with Path(source["mesh"]).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return "src_" + h.hexdigest()


def _cache_matches(root, item_id, asset_id, surface_id):
    path = cache_entry_path(root, item_id)
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(z["metadata"].tobytes())
    expected = dict(item_id=item_id, asset_id=asset_id,
                    surface_equivalence_id=surface_id, cache_version=CACHE_VERSION,
                    schema=CACHE_SCHEMA, proxy_vertex_limit=CACHE_PROXY_VERTEX_LIMIT)
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Existing geometry cache has a different identity: {path}")
    return True


def _write_cache(root, item_id, asset_id, surface, proxy):
    """Lossless v2 cache layout; external caches are never written."""
    metadata = dict(asset_id=asset_id, item_id=item_id,
                    surface_equivalence_id=surface.surface_equivalence_id,
                    cache_version=CACHE_VERSION, schema=CACHE_SCHEMA,
                    proxy_vertex_limit=CACHE_PROXY_VERTEX_LIMIT,
                    proxy_vertices_encoding="float64")
    stream = io.BytesIO()
    np.savez_compressed(stream, metadata=np.frombuffer(json_bytes(metadata), dtype=np.uint8),
                        proxy_vertices_f64=np.asarray(proxy.vertices, dtype="<f8"),
                        proxy_faces=np.asarray(proxy.faces, dtype="<i4"),
                        surface_vertices_int=np.asarray(surface.vertices_int, dtype="<i8"),
                        surface_faces=np.asarray(surface.faces, dtype="<u4"))
    atomic_bytes(cache_entry_path(root, item_id), stream.getvalue())


def prepare_one(task):
    started = time.monotonic()
    source, output, producer = task
    source = _source_binding(source)
    key = digest({"source": source, "producer": producer})
    receipt_path = Path(output) / "prepare-cache" / producer / f"{key}.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        row = receipt["record"]
        if _cache_matches(Path(row["cache_root"]), row["item_id"], row["asset_id"],
                          row["general_object"]["surface_equivalence_id"]):
            return {"record": row, "cache_hit": True, "elapsed_seconds": time.monotonic() - started}
    item_id = _item_id(source)
    vertices, faces, asset_id = _decode(source)
    general, surface = build_general_rigid_bundle(asset_id, vertices, faces)
    reuse = Path(source["reuse_cache"]) if source.get("reuse_cache") else None
    root = Path(output) / "asset-cache"
    reused_geometry = False
    if reuse is not None and _cache_matches(reuse, item_id, asset_id, surface.surface_equivalence_id):
        root = reuse
        reused_geometry = True
        # The versioned cache fixes the proxy algorithm and vertex limit.
        proxy_stats = {"mode": "bounded_convex_hull_or_box_v1", "vertex_limit": CACHE_PROXY_VERTEX_LIMIT}
    else:
        proxy = build_lightweight_proxy(surface, vertex_limit=CACHE_PROXY_VERTEX_LIMIT)
        _write_cache(root, item_id, asset_id, surface, proxy)
        proxy_stats = {"mode": "bounded_convex_hull_or_box_v1", "vertex_count": len(proxy.vertices),
                       "face_count": len(proxy.faces)}
    row = dict(schema="comob-generator-inventory-v1", status="tagged", tag_stage="general",
               item_id=item_id, asset_id=asset_id, partition=source["dataset"], kind="general_object",
               general_record=general,
               general_object={"eligible": True, "eligible_scale_bins": list(range(len(general["scale_rows"]))),
                               "normalized_extent_xyz": general["normalized_extent_xyz"],
                               "surface_equivalence_id": surface.surface_equivalence_id, "reason": None},
               stable_standing=_blank_tag(), stack_provider=_blank_tag(), can_contain=_blank_tag(),
               proxy=proxy_stats, source=source, cache_root=str(root.resolve()),
               preparation_producer=producer)
    atomic_json(receipt_path, {"key": key, "record": row})
    return {"record": row, "cache_hit": False, "reused_geometry": reused_geometry,
            "elapsed_seconds": time.monotonic() - started}


def tag_one(task):
    started = time.monotonic()
    row, output, producer, config = task
    source = _source_binding(row["source"])
    if source["source_sha256"] != row["source"]["source_sha256"]:
        raise ValueError("Source changed after prepare; rerun prepare before tagging")
    key = digest({"prepared_record": row, "producer": producer, "config": config})
    receipt_path = Path(output) / "tag-cache" / producer / f"{key}.json"
    if receipt_path.exists():
        result = read_json(receipt_path)["record"]
        return {"record": result, "cache_hit": True, "elapsed_seconds": time.monotonic() - started}
    vertices, faces, asset_id = _decode(source)
    if asset_id != row["asset_id"]:
        raise ValueError("Decoded geometry changed after prepare")
    evaluated = evaluate_essential_tags(asset_id, vertices, faces, config=config)
    if evaluated["general_object"]["surface_equivalence_id"] != row["general_object"]["surface_equivalence_id"]:
        raise ValueError("Tagging geometry differs from the prepared cache")
    arrays = load_cached_materialized_arrays(Path(row["cache_root"]), item_id=row["item_id"],
        asset_id=row["asset_id"], surface_id=row["general_object"]["surface_equivalence_id"])
    if arrays is None:
        raise ValueError("Prepared source surface is missing")
    evaluated = refine(evaluated, arrays.surface_vertices, arrays.surface_faces, config)
    result = {**row, **evaluated, "tag_stage": "essential", "tag_producer": producer,
              "tag_config_sha256": digest(config)}
    atomic_json(receipt_path, {"key": key, "record": result})
    return {"record": result, "cache_hit": False, "elapsed_seconds": time.monotonic() - started}


def sources_from_args(args):
    sources = []
    if args.config:
        config = read_json(args.config)
        model_path = Path(config["models"])
        if not model_path.is_absolute():
            model_path = Path(args.config).resolve().parent / model_path
        for row in read_json(model_path):
            mesh = Path(row["glb"])
            if not mesh.is_absolute():
                mesh = model_path.parent / mesh
            sources.append(dict(dataset=config["dataset"], object_id=row["model"], mesh=str(mesh.resolve()),
                                reuse_cache=config.get("reuse_cache")))
    for manifest in args.manifest or []:
        for row in read_jsonl(manifest):
            if not all(row.get(k) for k in ("dataset", "object_id", "mesh")):
                raise ValueError("Manifest rows require dataset, object_id and mesh")
            mesh = Path(row["mesh"])
            if not mesh.is_absolute():
                mesh = Path(manifest).resolve().parent / mesh
            sources.append({**row, "mesh": str(mesh.resolve())})
    if not sources:
        raise ValueError("Supply --config or at least one --manifest")
    ids = [(row["dataset"], row["object_id"]) for row in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate (dataset, object_id) in the source manifests")
    ranked = sorted(sources, key=lambda row: digest([args.seed, row["dataset"], row["object_id"]]))
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("limit must be positive")
        ranked = ranked[:args.limit]
    # Small geometry first is operational; the selected population is already fixed.
    return sorted(ranked, key=lambda row: (Path(row["mesh"]).stat().st_size, row["object_id"]))


def run_stage(args, stage):
    root = Path(args.output if stage == "prepare" else args.pool).resolve()
    producer = producer_hash(stage)
    input_inventory_sha = None
    if stage == "prepare":
        sources = sources_from_args(args)
        tasks = [(row, str(root), producer) for row in sources]
    else:
        payload = (root / "inventory.jsonl").read_bytes()
        input_inventory_sha = hashlib.sha256(payload).hexdigest()
        sources = [json.loads(line) for line in payload.splitlines() if line.strip()]
        config = read_json(args.tag_config or DEFAULT_TAG_CONFIG)
        tasks = [(row, str(root), producer, config) for row in sources]
    if not tasks:
        raise ValueError("No objects to process")
    rows, failures = {}, {}
    hits = 0
    started = time.monotonic()
    summary = {}
    role_names = ("stable_standing", "stack_provider", "can_contain")
    counts = dict.fromkeys(role_names, 0)
    optional_errors = Counter()
    last_published = float("-inf")
    filename = "inventory.jsonl" if stage == "prepare" else "tagged-inventory.jsonl"
    with exclusive_lock(root):
        if input_inventory_sha is not None and file_sha(root / "inventory.jsonl") != input_inventory_sha:
            raise ValueError("Prepared pool changed while starting tag; run tag again")
        atomic_json(root / f"{stage}-request.json", {"producer": producer, "requested": len(tasks),
                                                    "workers": args.workers, "timeout": args.task_timeout})
        def publish(terminal=False, interrupted=False):
            nonlocal last_published
            now = time.monotonic()
            if not terminal and now - last_published < 1:
                return
            inventory_sha = None
            if terminal:
                # Per-object receipts are already durable. Publishing the entire
                # inventory per result would perform quadratic I/O as pools grow.
                ordered = sorted(rows.values(), key=lambda row: (row["item_id"], row["source"]["object_id"]))
                atomic_jsonl(root / filename, ordered)
                inventory_sha = file_sha(root / filename)
                atomic_json(root / f"{stage}-failures.json", [failures[i] for i in sorted(failures)])
            summary.update(schema="comob-generator-stage-summary-v1", stage=stage, producer=producer,
                           requested=len(tasks), completed=len(rows) + len(failures), accepted=len(rows),
                           failed=len(failures), cache_hits=hits, terminal=terminal, interrupted=interrupted,
                           complete=terminal and not failures and not interrupted,
                           elapsed_seconds=time.monotonic() - started, roles=counts,
                           optional_tag_errors=dict(optional_errors), inventory=str(root / filename),
                           input_inventory_sha256=input_inventory_sha,
                           inventory_sha256=inventory_sha)
            atomic_json(root / f"{stage}-summary.json", summary)
            last_published = now
        try:
            publish()
            for index, outcome in bounded_map(prepare_one if stage == "prepare" else tag_one, tasks,
                                              workers=args.workers, timeout=args.task_timeout):
                if outcome["ok"]:
                    row = outcome["value"]["record"]
                    rows[index] = row
                    hits += int(outcome["value"]["cache_hit"])
                    for name in role_names:
                        counts[name] += int(bool(row[name]["eligible"]))
                        reason = str(row[name].get("reason", ""))
                        if "error" in reason:
                            optional_errors[reason] += 1
                else:
                    source = sources[index].get("source", sources[index])
                    failures[index] = {"source": source, **outcome}
                publish()
                done = len(rows) + len(failures)
                if done % 10 == 0 or not outcome["ok"] or done == len(tasks):
                    print(f"{stage}: {done}/{len(tasks)} accepted={len(rows)} failed={len(failures)} cache_hits={hits}", flush=True)
        except KeyboardInterrupt:
            publish(terminal=True, interrupted=True)
            return 130
        publish(terminal=True)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if summary["complete"] else 2
