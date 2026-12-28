"""Cheap, repeatable role selection from immutable measured source rasters."""
from __future__ import annotations

import math
import struct
import numpy as np
from scipy import ndimage

from comob_v2.tags.essential import _rotation_matrix
from .common import digest, file_sha
from .source_tags import _rectangle, bits

POLICY_SCHEMA = "comob-metadata-policy-v1"


def policy_identity(policy):
    return digest({"policy": policy, "classifier": file_sha(__file__)})


def validate_policy(policy):
    if policy.get("schema") != POLICY_SCHEMA:
        raise ValueError("Unsupported metadata policy schema")
    required = {
        "stack_provider": {"normal_degrees_max", "plane_band_fraction", "top_band_fraction",
            "area_footprint_fraction_min", "usable_width_fraction_min", "usable_area_min", "hole_fraction_max"},
        "can_contain": {"basin_depth_height_fraction_min", "opening_footprint_fraction_min", "opening_inradius_cells_min",
            "aperture_diameter_horizontal_fraction_min", "rim_height_fraction_min", "depth_normalized_min",
            "depth_object_height_fraction_min", "depth_aperture_fraction_min"}}
    for role, fields in required.items():
        if set(policy.get(role, {})) != fields:
            raise ValueError(f"Missing or unknown {role} thresholds")
        for key, value in policy[role].items():
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {role}.{key}")
        if role == "stack_provider" and (policy[role]["plane_band_fraction"] <= 0 or policy[role]["normal_degrees_max"] > 90):
            raise ValueError("Plane band must be positive and normal tolerance at most 90 degrees")
    return policy


def support_candidates(meta, arrays, config):
    """Retain EVERY connected candidate, including too-small/holed regions."""
    candidates = []
    for i, frame in enumerate(meta["stack_frames"]):
        height, owner, cosine = (arrays[f"stack_{i}_{key}"] for key in ("height", "owner", "cosine"))
        occupied = np.isfinite(height)
        extent = frame["extent"]
        band = config["plane_band_fraction"] / extent
        near = occupied & (cosine >= math.cos(math.radians(config["normal_degrees_max"]))) & (height >= frame["top"] - config["top_band_fraction"] / extent)
        if not near.any():
            continue
        levels = np.unique(np.round(height[near] / (2 * band)).astype(int))
        levels = sorted(levels, key=lambda k: -np.count_nonzero(near & (np.abs(height - k * 2 * band) <= band)))
        seen = set()
        for level in levels:  # No threshold-dependent top-k truncation.
            plane = float(np.median(height[near & (np.abs(height - level * 2 * band) <= band)]))
            labels, count = ndimage.label(near & (np.abs(height - plane) <= band))
            for component in range(1, count + 1):
                region = labels == component
                identity = np.packbits(region).tobytes()
                if identity in seen:
                    continue
                seen.add(identity)
                cells = int(region.sum())
                filled = ndimage.binary_fill_holes(region)
                holes = float((filled.sum() - cells) / max(1, filled.sum()))
                x0, y0, x1, y1 = _rectangle(region)
                x0, y0, x1, y1 = x0 + .5, y0 + .5, x1 - .5, y1 - .5
                width, depth = (x1-x0) / 64 * extent, (y1-y0) / 64 * extent
                area = width * depth
                polygon = np.array([[x0,y0], [x1,y0], [x1,y1], [x0,y1]]) / 64
                polygon = (np.c_[polygon, np.full(4, plane)] * extent + frame["minimum"]) @ _rotation_matrix(tuple(frame["quaternion"]))
                metrics = {"area_footprint_fraction": float(cells / max(1, occupied.sum())),
                    "usable_width_fraction": min(width, depth), "usable_area_normalized": area,
                    "usable_area_footprint_fraction": float(area / max(occupied.sum()/4096*extent**2, 1e-12)),
                    "hole_fraction": holes,
                    "normal_deviation_degrees_max": float(np.degrees(np.arccos(np.clip(cosine[region].min(), -1, 1)))),
                    "plane_deviation_normalized_max": float(np.abs(height[region] - plane).max() * extent),
                    "distance_from_top_normalized": float((frame["top"] - plane) * extent)}
                witness = {"orientation_quaternion_wxyz": frame["quaternion"], "normal_object": frame["normal"],
                    "contact_origin_normalized": polygon.mean(0).tolist(), "support_polygon_normalized": polygon.tolist(),
                    "local_extent_normalized": min(width,depth), "area_score_normalized": area,
                    "region_area_normalized": float(cells/4096*extent**2), "region_face_count": int(len(np.unique(owner[region]))),
                    "region_normal_cosine_min": float(cosine[region].min()), "region_plane_band_fraction": config["plane_band_fraction"],
                    "hole_fraction": holes, "source_support_cells": cells, "geometry": "original_surface",
                    "policy": POLICY_SCHEMA, "measurements": metrics}
                failures = [key for key, passed in {
                    "area_footprint_fraction_min": metrics["area_footprint_fraction"] >= config["area_footprint_fraction_min"],
                    "usable_width_fraction_min": min(width,depth) >= config["usable_width_fraction_min"],
                    "usable_area_min": area >= config["usable_area_min"],
                    "hole_fraction_max": holes <= config["hole_fraction_max"]}.items() if not passed]
                candidates.append({"metrics": metrics, "witness": witness, "passes": not failures, "failed_thresholds": failures})
    return sorted(candidates, key=lambda w: -w["metrics"]["usable_area_normalized"])


def cavity_candidates(meta, arrays, config):
    height, filled, owner = (arrays[f"cavity_{k}"] for k in ("height", "filled", "owner"))
    occupied = np.isfinite(height)
    if not occupied.any() or meta["cavity_z_span"] <= 0:
        return []
    depth_grid = np.zeros_like(height)
    depth_grid[occupied] = filled[occupied] - height[occupied]
    basin = occupied & (depth_grid > 1e-12) & (depth_grid >= config["basin_depth_height_fraction_min"] * meta["cavity_z_span"])
    labels, count = ndimage.label(basin)
    rows, columns = np.nonzero(occupied)
    span = max(np.ptp(rows)+1, np.ptp(columns)+1) / 64
    extent = bits(meta["cavity_frame"]["extent_f64_be_bits"])
    object_height = meta["cavity_z_span"] * extent
    result = []
    f64 = lambda v: struct.pack(">d", float(v)).hex()
    for i in range(1, count+1):
        region = labels == i
        cells = int(region.sum())
        distances = ndimage.distance_transform_cdt(region, metric="taxicab")
        inradius = int(distances.max())
        floor, spill = float(np.median(height[region])), float(np.median(filled[region]))
        depth = spill-floor
        metrics = {"depth_normalized": depth*extent,
            "depth_to_object_height": depth*extent / max(object_height, 1e-12),
            "depth_to_aperture_diameter": depth / max(2*inradius/64, 1e-12),
            "opening_footprint_fraction": float(cells/occupied.sum()), "opening_inradius_cells": inradius,
            "aperture_diameter_normalized": 2*inradius/64*extent,
            "aperture_diameter_horizontal_fraction": 2*inradius/64/span,
            "rim_height_fraction": spill/meta["cavity_z_span"]}
        row, col = np.argwhere(distances == inradius)[0]
        mask = np.packbits(region.reshape(-1), bitorder="little").tobytes().hex()
        rim = ndimage.binary_dilation(region) & occupied & ~region
        witness = {"schema": "surface-cavity-candidate-v1", "tag": "surface_cavity_candidate",
            "asset_id": meta["asset_id"], "surface_equivalence_id": meta["surface_equivalence_id"],
            "frame": meta["cavity_frame"], "center_cell_xy": [int(col), int(row)],
            "floor_f64_be_bits": f64(floor), "spill_f64_be_bits": f64(spill), "depth_f64_be_bits": f64(depth),
            "aperture_inradius_f64_be_bits": f64(inradius/64), "aperture_area_cells": cells,
            "opening_mask_hex": mask, "floor_face_set_sha256": digest(np.unique(owner[region]).tolist()),
            "rim_face_set_sha256": digest(np.unique(owner[rim]).tolist())}
        witness["candidate_id"] = "sc_" + digest(witness)
        witness["source_quality"] = {"policy": POLICY_SCHEMA, **metrics}
        criteria = {"opening_footprint_fraction_min": metrics["opening_footprint_fraction"],
            "opening_inradius_cells_min": inradius,
            "aperture_diameter_horizontal_fraction_min": metrics["aperture_diameter_horizontal_fraction"],
            "rim_height_fraction_min": metrics["rim_height_fraction"],
            "depth_normalized_min": metrics["depth_normalized"],
            "depth_object_height_fraction_min": metrics["depth_to_object_height"],
            "depth_aperture_fraction_min": metrics["depth_to_aperture_diameter"]}
        failures = [k for k,v in criteria.items() if v < config[k]]
        result.append({"metrics": metrics, "witness": witness, "passes": not failures, "failed_thresholds": failures})
    return sorted(result, key=lambda c: (-c["witness"]["aperture_area_cells"], -c["metrics"]["depth_normalized"]))


def classify(receipt, arrays, policy):
    validate_policy(policy)
    meta = receipt["measurements"]
    candidates = {"stack_provider": support_candidates(meta, arrays, policy["stack_provider"]),
                  "can_contain": cavity_candidates(meta, arrays, policy["can_contain"])}
    tags = {}
    for role, rows in candidates.items():
        kept = [r["witness"] for r in rows if r["passes"]][:6 if role == "stack_provider" else 4]
        tags[role] = {"eligible": bool(kept), "witnesses": kept, "candidate_count": len(rows),
                      "reason": None if kept else "no_candidate_passes_metadata_policy", "policy": POLICY_SCHEMA,
                      "thresholds": policy[role]}
    policy_sha = digest(policy)
    row = {**receipt["record"], **tags, "stable_standing": meta["stable_standing"], "tag_stage": "essential",
           "tag_producer": digest([receipt["producer"], policy_identity(policy)]), "tag_config_sha256": policy_sha,
           "measurement_producer": receipt["producer"], "metadata_policy": policy["name"]}
    # All failed candidates' numerical features are kept, never just positives.
    features = {role: [{"metrics": c["metrics"], "passes": c["passes"], "failed_thresholds": c["failed_thresholds"]}
                       for c in rows] for role, rows in candidates.items()}
    return row, features
