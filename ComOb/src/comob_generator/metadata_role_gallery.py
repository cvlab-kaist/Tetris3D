"""Publish a reproducible review sample of current role selections."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np
import trimesh

from .common import ROOT, atomic_bytes, atomic_json, digest, read_json, file_sha
from .metadata_roles import geometry
from .metadata_role_pipeline import PINNED

BASKET_EXAMPLES = ("fcb2d13a1d0e84a2ec046dad8317166fe84ecc89", "0beacceb2745b82153ec62fed64b5dc6bc4a4bfb",
                   "1aaa92f4c3f79ecef8fd7e61f1f8f509d08c78fd", "ab9e7948fa591932fcf4813a2eed1d4269b5498e")


def publication(profile, output):
    files = [Path(__file__), Path(__file__).with_name("metadata_role_stats.py"),
             *(ROOT / "gallery" / name for name in ("roles.html", "roles.js", "roles.css"))]
    marker = Path(profile) / "publications" / f"{digest(str(Path(output).resolve()))}.json"
    identity = {"exports_sha256": file_sha(Path(profile) / "exports.json"),
                "pool_fingerprints": {e["dataset"]: file_sha(Path(e["pool"]) / "export-fingerprint.json")
                                      for e in read_json(Path(profile) / "exports.json")},
                "gallery_code": digest({str(p): file_sha(p) for p in files})}
    return marker, identity


def build(profile, output, status_path, samples=18):
    profile, output = Path(profile), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{profile}/queue.sqlite3?mode=ro", uri=True) as db:
        entries = db.execute("SELECT dataset,object_id,selection,roles,old_roles,review_required FROM jobs WHERE state='done'").fetchall()
    entries.sort(key=lambda x: (x[1] not in PINNED, x[1] not in BASKET_EXAMPLES, digest([x[0], x[1]])))
    counts, chosen = defaultdict(int), []
    for entry in entries:
        ds, oid, path, roles, previous, review = entry
        roles, previous = json.loads(roles), json.loads(previous)
        categories = [role for role in ("stack_provider", "can_contain") if roles[role]]
        if previous["can_contain"] and not roles["can_contain"]:
            categories.append("contain_removed")
        if review:
            categories.append("review_required")
        if oid in BASKET_EXAMPLES:
            categories.append("basket_examples")
        if not categories:
            categories.append("general_object")
        keys = [(ds, cat) for cat in categories]
        if oid not in (*PINNED, *BASKET_EXAMPLES) and all(counts[k] >= samples for k in keys):
            continue
        selected = read_json(path)
        if oid not in PINNED and selected["geometry"]["faces"] > 800000:
            continue
        for k in keys:
            counts[k] += 1
        chosen.append((entry, roles, previous, categories, selected))
    cards = []
    for entry, roles, previous, categories, selected in chosen:
        ds, oid, path, _, _, review = entry
        row = selected["record"]
        key = digest([row["role_selection_identity"], ds, oid, row["source"].get("source_sha256"), "preview-v2"])
        glb = Path("assets") / f"{key}.glb"
        evidence = Path("assets") / f"{key}.json"
        if not (output / glb).exists():
            vertices, faces = geometry(row)
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            mesh.visual.vertex_colors = [145, 177, 205, 255]
            scene = trimesh.Scene()
            scene.add_geometry(mesh, node_name="original_surface")
            if row["stack_provider"]["eligible"]:
                polygon = np.asarray(row["stack_provider"]["witnesses"][0]["support_polygon_normalized"])
                normal = np.asarray(row["stack_provider"]["witnesses"][0]["normal_object"])
                plane = trimesh.Trimesh(vertices=polygon + normal * .004, faces=[[0, 1, 2], [0, 2, 3]], process=False)
                plane.visual.vertex_colors = [45, 180, 105, 170]
                scene.add_geometry(plane, node_name="support_region")
            atomic_bytes(output / glb, scene.export(file_type="glb"))
        atomic_json(output / evidence, {"dataset": ds, "object_id": oid, "record": row,
            "previous_roles": previous, "features": selected["features"], "geometry": selected["geometry"],
            "selection_identity": selected["selection_identity"]})
        support = next((c["metrics"] for c in selected["features"]["stack_provider"] if c["passes"]), None)
        cavity = next((c["metrics"] for c in selected["features"]["can_contain"] if c["passes"]),
                      next(iter([c["metrics"] for c in selected["features"]["can_contain"]]), None))
        cards.append({"dataset": ds, "id": oid, "glb": glb.as_posix(), "evidence": evidence.as_posix(),
            "roles": roles, "previous": previous, "categories": categories, "review_required": bool(review),
            "semantic": row["semantic_evidence"], "support": support, "cavity": cavity, "pinned": oid in PINNED,
            "support_quaternion": row["stack_provider"]["witnesses"][0]["orientation_quaternion_wxyz"] if roles["stack_provider"] else None})
    for source, target in (("roles.html", "index.html"), ("roles.js", "roles.js"), ("roles.css", "roles.css")):
        atomic_bytes(output / target, (ROOT / "gallery" / source).read_bytes())
    manifest = {"selection_identity": profile.name, "cards": cards,
        "sample_only": True, "sample_count": len(cards), "sample_method": "pinned feedback cases plus deterministic samples by dataset and role; previews limited to 800k faces",
        "policy": read_json(profile / "identity.json")["policy"]}
    atomic_json(output / "status.json", read_json(status_path))
    from .metadata_role_stats import build as build_stats
    stats = build_stats(profile, read_json(profile / "exports.json"), read_json(profile / "identity.json")["policy"])
    atomic_json(output / "distributions.json", stats)
    atomic_json(output / "manifest.json", manifest)
    marker, identity = publication(profile, output)
    atomic_json(marker, identity)
    return {"cards": len(cards), "output": str(output)}
