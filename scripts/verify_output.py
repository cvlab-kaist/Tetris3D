"""Verify one completed inference directory in place, without using CUDA."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from tetris3d.contract import SUPPORT_SOURCE, read, sha, write


def check(value, reason):
    if not value:
        raise ValueError(reason)


def floor_coverage(path, extent, step, ss_ids):
    ss = read(path / "ss/manifest.json")["condition_audit"]
    slat = read(path / "slat/input_audit.json")
    check(ss["floor_extent"] == slat["floor_extent"] == extent, f"{path.name}: floor extent")
    rows = slat["surface_rows_by_source"]
    ss_cells = ss["nearest_surface_floor_winner_count"]
    slat_rows = rows[SUPPORT_SOURCE]
    relation = step["contexts"][0]["relation_id"]
    with np.load(path / "slat/conditioning.npz", allow_pickle=False) as data:
        valid = data["surface_field_features"][:, 9] == 1
        ids = data["interaction_type_ids"]
        check(valid.sum() == sum(rows.values()), f"{path.name}: SLat surface count mismatch")
        slat_hits = int((valid & (ids == relation)).sum())
    ss_hits = int((ss_ids == relation).sum())
    check(ss_hits >= ss_cells and slat_hits >= slat_rows, f"{path.name}: floor relation missing")
    if all(c["relation_id"] != relation for c in step["contexts"][1:]):
        check((ss_hits, slat_hits) == (ss_cells, slat_rows), f"{path.name}: floor counts disagree")
    if relation and (not ss_cells or not slat_rows):
        print(f"Warning: {path.name} has a floor relation but {ss_cells} SS cells and {slat_rows} SLat rows")
    return dict(extent=extent, ss_cells=ss_cells, slat_rows=slat_rows)


def verify(folder):
    folder = folder.resolve(strict=True)
    output = folder / "inference"
    task = read(folder / "task.json")
    for path, signature in task["pinned_inputs"].items():
        check(sha(path) == signature, f"Prepared input changed: {path}")
    plan = read(folder / "prepared/generation_plan.json")
    extent = read(folder / "prepared/support_frame.json").get("extent")
    status = read(output / "status.json")
    audit = read(folder / "late_conditioning_audit.json")
    check(audit["passed"] and audit["complete"], "Attention policy failed")
    check(status["complete"] and status["completed"] == len(plan["steps"]), "Incomplete scene")
    identity = read(output / "run_identity.json")["sha256"]
    mesh_hashes = {}
    results = []
    for step in plan["steps"]:
        name = step["object_key"]
        path = output / name
        record = read(path / "result.json")
        check(record["complete"] and record["run_identity"] == identity, f"{name}: wrong run")
        check(record["physical_dependency_step"] == step, f"{name}: dependency mismatch")
        contexts = record["context"]
        sources = [c["object_id"] for c in contexts]
        check(sources == [SUPPORT_SOURCE, *mesh_hashes], f"{name}: non-causal context")
        for source in contexts:
            check(sha(source["mesh_path"]) == source["sha256"], f"{name}: context modified")
            if source["object_id"] != SUPPORT_SOURCE:
                check(
                    source["original_mesh_sha256"] == mesh_hashes[source["object_id"]],
                    f"{name}: source mesh changed",
                )
        parity = read(path / "actual_depth_tensor_parity.json")
        geometry = read(folder / "checks" / name / "geometry_audit.json")
        check(
            geometry["passed"]
            and parity["exact_cells"] == geometry["exact_depth_cells"] > 0
            and parity["passed"]
            and all(parity["bitwise_equal"].values()),
            f"{name}: depth mismatch",
        )
        coverage = {}
        with np.load(path / "ss/tensors/model_condition_masks.npz", allow_pickle=False) as a:
            check(all(np.isfinite(a[k]).all() for k in a.files), f"{name}: invalid SS conditioning")
            check(int(a["depth_valid_mask"].sum()) == parity["exact_cells"], f"{name}: mask mismatch")
            if extent is not None:
                active = a["physical_attribute_valid_mask"].reshape(-1)
                ids = a["physical_attribute_ids"].reshape(-1)[active]
                coverage["floor"] = floor_coverage(path, extent, step, ids)
        for stage in ["ss", "slat"]:
            cfg = read(path / stage / "cfg_audit.json")
            check(
                cfg["positive_calls"] == 12 and cfg["negative_calls"] > 0, f"{name}: {stage} sampling"
            )
        digest = sha(path / "object.glb")
        check(digest == record["decimated_sha256"], f"{name}: GLB changed")
        mesh_hashes[name] = digest
        mesh = trimesh.load(path / "object.glb", force="mesh", process=False)
        check(
            len(mesh.faces)
            and np.isfinite(mesh.vertices).all()
            and 0 <= mesh.faces.min() <= mesh.faces.max() < len(mesh.vertices),
            f"{name}: invalid mesh",
        )
        results.append(
            dict(
                object_id=name,
                sources=sources,
                exact_cells=parity["exact_cells"],
                faces=len(mesh.faces),
                vertices=len(mesh.vertices),
                sha256=digest,
                **coverage,
            )
        )
    for suffix, extra in [("", 0), ("_with_support", 1)]:
        scene = trimesh.load(output / f"composited_scene{suffix}.glb", force="scene", process=False)
        check(len(scene.graph.nodes_geometry) == len(results) + extra, "Composite node count mismatch")
    write(folder / "verified.json", dict(passed=True, objects=results))
    print(f"Verified {len(results)} objects and both composites")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
