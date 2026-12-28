"""Versioned role refinement; existing metadata-v1 receipts remain immutable."""
from __future__ import annotations

import copy
from functools import lru_cache
import io
import math
from pathlib import Path

import numpy as np

from comob_v2.pipeline.composition_cache import load_cached_materialized_arrays
from .common import ROOT, atomic_bytes, atomic_json, digest, file_sha, read_json
from .measurements import load_measurement
from .metadata_policy import support_candidates, cavity_candidates
from .metadata_role_geometry import canonical_frame, wall_measurements
from .metadata_semantics import describe
from .metadata_lattice import measure_gaps

SCHEMA = "comob-metadata-role-policy-v2"


@lru_cache(maxsize=1)
def code_identity():
    names = ("metadata_roles.py", "metadata_role_geometry.py", "metadata_semantics.py", "metadata_policy.py", "metadata_lattice.py")
    return digest({name: file_sha(Path(__file__).with_name(name)) for name in names})


def selection_identity(policy, semantic_sha, review_sha):
    return digest({"policy": policy, "code": code_identity(), "source_annotations": semantic_sha, "visual_reviews": review_sha})


def validate_policy(policy):
    if policy.get("schema") != SCHEMA:
        raise ValueError("Invalid role refinement policy schema")
    template = read_json(ROOT / "configs/metadata-policy-v2.json")
    for role in ("stack_provider", "can_contain", "container_quality", "perforated_container"):
        if set(policy.get(role, {})) != set(template[role]):
            raise ValueError(f"Missing or unknown thresholds: {role}")
        for k, v in policy[role].items():
            if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"Invalid threshold {role}.{k}")
    if not 0 < policy["stack_provider"]["plane_band_fraction"] or policy["stack_provider"]["normal_degrees_max"] > 90:
        raise ValueError("Invalid support plane tolerance")
    if policy.get("semantic_policy", {}).get("unknown_action") not in ("review", "geometry_only"):
        raise ValueError("Unknown semantic policy")
    return policy


@lru_cache(maxsize=4)
def cached_json(path):
    return read_json(path)


def geometry(record):
    result = load_cached_materialized_arrays(Path(record["cache_root"]), item_id=record["item_id"],
        asset_id=record["asset_id"], surface_id=record["general_object"]["surface_equivalence_id"])
    if result is None:
        raise ValueError("Original surface cache missing for role refinement")
    return result.surface_vertices, result.surface_faces


def supplement_keys(receipt, policy):
    """Bind evidence to its exact source/frame, even for equivalent surfaces."""
    meta = receipt["measurements"]
    legacy = digest([receipt["producer"], receipt.get("raster_sha256"), meta["surface_equivalence_id"],
                  file_sha(Path(__file__).with_name("metadata_role_geometry.py")),
                  policy["can_contain"]["basin_depth_height_fraction_min"]])
    binding = digest(meta)
    return digest(["comob-role-geometry-supplement-v2", legacy, binding]), legacy, binding


def read_supplement(root, key):
    base = Path(root) / "supplements" / key[:2] / key
    path, npz = base.with_suffix(".json"), base.with_suffix(".npz")
    if path.exists() and npz.exists():
        data = read_json(path)
        if data["key"] != key or file_sha(npz) != data["raster_sha256"]:
            raise ValueError("Supplement cache checksum mismatch")
        with np.load(npz, allow_pickle=False) as payload:
            extra = {k: payload[k] for k in payload.files}
        return data, extra
    return None


def supplement(receipt, arrays, policy, root):
    """Cache geometric evidence separately from the acceptance decision."""
    meta = receipt["measurements"]
    key, legacy, binding = supplement_keys(receipt, policy)
    cached = read_supplement(root, key)
    if cached is not None:
        if cached[0].get("measurement_binding_sha256") != binding:
            raise ValueError("Supplement source/frame binding mismatch")
        return cached
    data = {"schema": "comob-role-geometry-supplement-v2", "key": key,
            "measurement_binding_sha256": binding, "cavities": {}}
    extra = {}
    vertices = faces = None
    def load():
        nonlocal vertices, faces
        if vertices is None:
            vertices, faces = geometry(receipt["record"])
        return vertices, faces
    # A falling/stable-pose search can miss the normal intended upright pose.
    # Preserve its provenance: scene generation must still validate stability.
    if not any(np.dot(frame["normal"], [0, 0, 1]) > .9995 for frame in meta["stack_frames"]):
        data["canonical_frame"], extra["canonical_cosine"] = canonical_frame(meta, arrays, *load())
    # No acceptance thresholds are used to suppress wall evidence. Tiny one-cell
    # basins have no resolved interior and are explicitly marked unresolved.
    candidates = cavity_candidates(meta, arrays, policy["can_contain"])
    # An old wall measurement is reusable only when every candidate ID matches.
    # Candidate IDs bind the original asset, frame, mask, floor and rim faces.
    old = read_supplement(root, legacy)
    reusable = old is not None and set(old[0]["cavities"]) == {c["witness"]["candidate_id"] for c in candidates}
    for candidate in candidates:
        witness = candidate["witness"]
        if reusable:
            data["cavities"][witness["candidate_id"]] = old[0]["cavities"][witness["candidate_id"]]
        elif witness["aperture_area_cells"] < 4:
            data["cavities"][witness["candidate_id"]] = {"resolved": False, "reason": "subgrid_opening"}
        else:
            data["cavities"][witness["candidate_id"]] = {"resolved": True,
                **wall_measurements(meta, arrays, witness, *load())}
    buf = io.BytesIO()
    np.savez_compressed(buf, **extra)
    base = Path(root) / "supplements" / key[:2] / key
    path, npz = base.with_suffix(".json"), base.with_suffix(".npz")
    atomic_bytes(npz, buf.getvalue())
    data["raster_sha256"] = file_sha(npz)
    atomic_json(path, data)
    return data, extra


def lattice_supplement(receipt, arrays, policy, semantic, data, root):
    if semantic["class"] != "container" or not semantic.get("allows_perforated_walls"):
        return
    geo = None
    for candidate in cavity_candidates(receipt["measurements"], arrays, policy["can_contain"]):
        witness = candidate["witness"]
        wall = data["cavities"].get(witness["candidate_id"], {})
        if not wall.get("resolved"):
            continue
        key = digest([data["key"], witness["candidate_id"], file_sha(Path(__file__).with_name("metadata_lattice.py"))])
        path = Path(root) / "lattice" / key[:2] / f"{key}.json"
        if path.exists():
            measured = read_json(path)
        else:
            if geo is None:
                geo = geometry(receipt["record"])
            measured = {"lattice_measurement_key": key, **measure_gaps(receipt["measurements"], arrays, witness, *geo)}
            atomic_json(path, measured)
        wall.update(measured)


def classify(receipt, arrays, policy, semantic, supplement_data, supplement_arrays, identity):
    meta = copy.deepcopy(receipt["measurements"])
    arrays = dict(arrays)
    if "canonical_frame" in supplement_data:
        i = len(meta["stack_frames"])
        meta["stack_frames"].append(supplement_data["canonical_frame"])
        arrays.update({f"stack_{i}_height": arrays["cavity_height"], f"stack_{i}_owner": arrays["cavity_owner"],
                       f"stack_{i}_cosine": supplement_arrays["canonical_cosine"]})
    candidates = {"stack_provider": support_candidates(meta, arrays, policy["stack_provider"]),
                  "can_contain": cavity_candidates(meta, arrays, policy["can_contain"])}
    cfg = policy["container_quality"]
    for c in candidates["can_contain"]:
        wall = supplement_data["cavities"].get(c["witness"]["candidate_id"])
        if wall is None or "resolved" not in wall:
            raise ValueError("Missing source-bound cavity measurement")
        c["metrics"].update(wall)
        failures = c["failed_thresholds"]
        if not wall.get("resolved"):
            failures.append("unresolved_interior")
        else:
            perforated = (semantic["class"] == "container" and semantic.get("allows_perforated_walls")
                          and wall["wall_coverage_min"] < cfg["wall_coverage_min"])
            c["metrics"]["wall_validation"] = "perforated" if perforated else "continuous"
            c["metrics"]["perforated_policy_eligible"] = bool(semantic["class"] == "container" and semantic.get("allows_perforated_walls"))
            c["metrics"]["perforated_wall_required"] = policy["perforated_container"]["wall_coverage_min"]
            c["metrics"]["perforated_gap_allowed"] = policy["perforated_container"]["gap_aperture_fraction_max"]
            if perforated:
                if wall["wall_coverage_min"] < policy["perforated_container"]["wall_coverage_min"]:
                    failures.append("perforated_wall_coverage_min")
                if wall.get("side_gap_to_aperture_max", float("inf")) > policy["perforated_container"]["gap_aperture_fraction_max"]:
                    failures.append("perforated_gap_aperture_fraction_max")
            elif wall["wall_coverage_min"] < cfg["wall_coverage_min"]:
                failures.append("wall_coverage_min")
            for threshold, metric in (("free_floor_fraction_min", "free_floor_fraction"),
                                      ("capacity_bbox_fraction_min", "capacity_bbox_fraction")):
                if wall[metric] < cfg[threshold]:
                    failures.append(threshold)
        if semantic["class"] in ("non_container", "occupied_container"):
            failures.append("semantic_" + semantic["class"])
        if semantic["class"] == "unknown":
            for threshold, metric in (("unknown_opening_footprint_fraction_min", "opening_footprint_fraction"),
                                      ("unknown_capacity_bbox_fraction_min", "capacity_bbox_fraction")):
                if c["metrics"].get(metric, 0) < cfg[threshold]:
                    failures.append(threshold)
            c["review_required"] = not failures
            if policy["semantic_policy"]["unknown_action"] == "review":
                failures.append("semantic_review_required")
        c["passes"] = not failures
        c["witness"]["source_quality"] = {"policy": SCHEMA, **c["metrics"], "semantic_class": semantic["class"]}
    tags = {}
    for role, rows in candidates.items():
        kept = [r["witness"] for r in rows if r["passes"]][:6 if role == "stack_provider" else 4]
        for w in kept:
            if role == "stack_provider":
                w["policy"] = SCHEMA
                w["orientation_source"] = ("canonical_not_simulation_validated" if "canonical_frame" in supplement_data
                    and w["orientation_quaternion_wxyz"] == [1., 0., 0., 0.] else "near_recorded_stable_pose")
        tags[role] = {"eligible": bool(kept), "witnesses": kept, "candidate_count": len(rows),
                      "reason": None if kept else "no_candidate_passes_role_policy", "policy": SCHEMA,
                      "thresholds": policy[role]}
        if role == "can_contain":
            tags[role]["review_required"] = any(c.get("review_required", False) for c in rows)
    row = {**receipt["record"], **tags, "stable_standing": meta["stable_standing"], "tag_stage": "essential",
           "tag_producer": digest([receipt["producer"], identity]), "tag_config_sha256": digest(policy),
           "measurement_producer": receipt["producer"], "metadata_policy": policy["name"],
           "semantic_evidence": semantic, "role_selection_identity": identity,
           "container_quality_thresholds": cfg, "perforated_container_thresholds": policy["perforated_container"]}
    features = {role: [{"metrics": c["metrics"], "passes": c["passes"], "failed_thresholds": c["failed_thresholds"]}
                      for c in rows] for role, rows in candidates.items()}
    return row, features


def select_one(task):
    receipt, arrays = load_measurement(task["receipt"])
    policy = task["policy"]
    semantic = describe(receipt["record"], cached_json(task["semantic_index"]), cached_json(task["reviews"])["reviews"])
    data, extra = supplement(receipt, arrays, policy, task["root"])
    lattice_supplement(receipt, arrays, policy, semantic, data, task["root"])
    row, features = classify(receipt, arrays, policy, semantic, data, extra, task["identity"])
    key = digest([task["receipt"], row["source"]["dataset"], row["source"]["object_id"]])
    target = Path(task["output"]) / "records" / row["source"]["dataset"] / key[:2] / f"{key}.json"
    atomic_json(target, {"record": row, "features": features, "measurement": task["receipt"],
        "geometry": receipt["measurements"]["geometry"], "policy_sha256": digest(policy),
        "selection_identity": task["identity"], "supplement_key": data["key"]})
    return {"selection": str(target), "roles": {r: row[r]["eligible"] for r in tags_names()},
            "semantic_class": semantic["class"], "semantic_method": semantic["method"],
            "review_required": row["can_contain"]["review_required"]}


def tags_names():
    return ("general_object", "stable_standing", "stack_provider", "can_contain")
