#!/usr/bin/env python3
"""Read-only verification of committed scene records and saved physical evidence."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run  # noqa: F401 -- apply the same source paths and CPU thread limits

import trimesh
from comob_generator.common import Simulation, atomic_json, digest, file_sha, read_json, read_jsonl
from comob_generator.generate import validate_scene
from comob_v2.interactions.classifier import classify_relations
from comob_v2.interactions.relations import NodeRelations, PairRelations, SceneRelations


def verify(root):
    root = Path(root).resolve()
    identity = read_json(root / "run-identity.json")
    summary = read_json(root / "summary.json")
    cfg = identity["simulation"]
    settings = Simulation(cfg["seconds"], cfg["timestep"], cfg["quiet_seconds"])
    accepted, failed, objects, previews = Counter(), Counter(), set(), 0
    scene_ids = set()
    receipt_count = 0
    for path in sorted((root / "cells").glob("*.json")):
        receipt = read_json(path)
        receipt_count += 1
        assert receipt["identity_sha256"] == digest(identity), path
        if receipt["status"] != "accepted":
            failed[receipt["interaction"]] += 1
            continue
        scene_path = root / receipt["scene"]
        assert file_sha(scene_path) == receipt["scene_sha256"], scene_path
        record = read_json(scene_path)
        validate_scene(record, identity["mode"], settings)
        assert record["cell_id"] == receipt["cell_id"]
        assert record["scene_id"] not in scene_ids
        scene_ids.add(record["scene_id"])
        ids = {o["object_id"] for o in record["objects"]}
        graph = record["evidence"]["relations"]
        relations = SceneRelations.build((NodeRelations(**r) for r in graph["nodes"]),
                                         (PairRelations(**r) for r in graph["pairs"]))
        assert {r.object_id for r in relations.nodes} == ids
        assert classify_relations(relations).primary == record["interaction"]
        evidence = record["evidence"]
        ground = evidence.get("source_ground_evidence", evidence.get("gates", {}).get("source_ground"))
        contact = evidence.get("source_mesh_contact_distances", evidence.get("gates", {}).get("source_mesh"))
        assert ground and {r["object_id"] for r in ground} == ids
        for row in ground:
            assert row["minimum_source_z_m"] >= -row["penetration_tolerance_m"] - 1e-12
            if row["ground_relation"]:
                assert row["minimum_source_z_m"] <= row["floating_tolerance_m"] + 1e-12
        assert contact
        for row in contact:
            assert {row["source"], row["target"]} <= ids
            assert row["distance_m"] <= row["tolerance_m"] + 1e-12
            assert row["penetration_clearance_m"] <= row["penetration_tolerance_m"] + 1e-12
            assert not row["intersecting_after_tolerance_shift"]
        actual_objects = [o["item_id"] for o in record["objects"] if o["kind"] == "real_object"]
        assert receipt["real_object_item_ids"] == actual_objects
        objects.update(actual_objects)
        if receipt.get("preview"):
            preview = root / receipt["preview"]
            assert file_sha(preview) == receipt["preview_sha256"]
            mesh_scene = trimesh.load(preview, force="scene", process=False)
            assert len(mesh_scene.geometry) == len(record["objects"])
            assert all(len(mesh.faces) > 0 for mesh in mesh_scene.geometry.values())
            previews += 1
        accepted[record["interaction"]] += 1
    assert summary["accepted"] == sum(accepted.values())
    assert summary["failed"] == sum(failed.values())
    assert summary["pending"] == summary["target_scenes"] - receipt_count
    assert summary["complete"] == (summary["pending"] == 0 and sum(failed.values()) == 0)
    index = read_jsonl(root / "scene-index.jsonl")
    assert len(index) == sum(accepted.values())
    assert len({r["cell_id"] for r in index}) == len(index)
    return dict(valid=True, run=str(root), mode=identity["mode"], accepted=sum(accepted.values()),
                failed=sum(failed.values()), pending=summary["pending"],
                accepted_per_interaction=dict(accepted), failed_per_interaction=dict(failed),
                real_objects=len(objects), previews_decoded=previews, simulation=cfg,
                checks=["content_hashes", "mode_dynamics", "actual_steps", "complete_relation_graph",
                        "reclassified_relations", "stored_source_ground_and_contact_gates", "GLB_decode", "accounting"],
                physics_resimulated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    if args.report:
        atomic_json(args.report, result)
    print(json.dumps(result, sort_keys=True, indent=2))
