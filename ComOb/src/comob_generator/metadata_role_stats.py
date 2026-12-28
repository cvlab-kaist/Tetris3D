"""One-threshold-at-a-time sensitivity, retaining all other rejection reasons."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .common import atomic_json

SWEEPS = {
    "stack_provider": {
        "area_footprint_fraction_min": ("area_footprint_fraction", [0, .02, .04, .08, .16, .25, .5]),
        "usable_width_fraction_min": ("usable_width_fraction", [.04, .08, .12, .16, .24, .32]),
        "usable_area_min": ("usable_area_normalized", [.005, .01, .025, .05, .1, .2]),
        "hole_fraction_max": ("hole_fraction", [0, .01, .02, .05, .1, .25])},
    "can_contain": {
        "wall_coverage_min": ("wall_coverage_min", [.5, .7, .85, .95, 1]),
        "free_floor_fraction_min": ("free_floor_fraction", [.25, .5, .65, .8, 1]),
        "capacity_bbox_fraction_min": ("capacity_bbox_fraction", [.005, .01, .02, .05, .1, .2]),
        "depth_object_height_fraction_min": ("depth_to_object_height", [.05, .1, .15, .25, .4, .6]),
        "depth_aperture_fraction_min": ("depth_to_aperture_diameter", [.05, .1, .2, .3, .5, 1])}}


def passes_at(candidate, threshold, metric, value):
    if threshold == "wall_coverage_min":
        other = set(candidate["failed_thresholds"]) - {"wall_coverage_min", "perforated_wall_coverage_min", "perforated_gap_aperture_fraction_max"}
        m = candidate["metrics"]
        if other or "wall_coverage_min" not in m:
            return False
        return m["wall_coverage_min"] >= value or bool(m.get("perforated_policy_eligible")
            and m["wall_coverage_min"] >= m["perforated_wall_required"]
            and m.get("side_gap_to_aperture_max", float("inf")) <= m["perforated_gap_allowed"])
    if set(candidate["failed_thresholds"]) - {threshold}:
        return False
    measured = candidate["metrics"].get(metric)
    return measured is not None and (measured <= value if threshold.endswith("_max") else measured >= value)


def object_sweep(candidates, threshold, metric, options):
    """Reduce each one-threshold sweep to its best feasible candidate once."""
    feasible = []
    for c in candidates:
        failures = set(c["failed_thresholds"])
        m = c["metrics"]
        if threshold == "wall_coverage_min":
            if failures - {"wall_coverage_min", "perforated_wall_coverage_min", "perforated_gap_aperture_fraction_max"}:
                continue
            if (m.get("perforated_policy_eligible") and m.get("wall_coverage_min", -1) >= m["perforated_wall_required"]
                    and m.get("side_gap_to_aperture_max", float("inf")) <= m["perforated_gap_allowed"]):
                return [1]*len(options)
        elif failures - {threshold}:
            continue
        if m.get(metric) is not None:
            feasible.append(m[metric])
    if not feasible:
        return [0]*len(options)
    if threshold.endswith("_max"):
        best = min(feasible)
        return [int(best <= value) for value in options]
    best = max(feasible)
    return [int(best >= value) for value in options]


def build(profile, exports, policy):
    datasets = {}
    for export in exports:
        values = defaultdict(list)
        counts = {role: {key: [0]*len(options) for key, (_, options) in rules.items()} for role, rules in SWEEPS.items()}
        n = 0
        with (Path(export["pool"]) / "metadata.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                n += 1
                for role, rules in SWEEPS.items():
                    candidates = row["features"][role]
                    for key, (metric, options) in rules.items():
                        available = [c["metrics"][metric] for c in candidates if isinstance(c["metrics"].get(metric), (int, float))]
                        if available:
                            values[role, metric].append(min(available) if key.endswith("_max") else max(available))
                        for i, accepted in enumerate(object_sweep(candidates, key, metric, options)):
                            counts[role][key][i] += accepted
        datasets[export["dataset"]] = {"measured": n, "current_roles": export["roles"], "sweeps": {}, "quantiles": {}}
        for role, rules in SWEEPS.items():
            for key, (_, options) in rules.items():
                baseline = policy[role].get(key, policy["container_quality"].get(key))
                if baseline in options:
                    assert counts[role][key][options.index(baseline)] == export["roles"].get(role, 0), (export["dataset"], role, key)
            datasets[export["dataset"]]["sweeps"][role] = {
                key: [{"threshold": value, "accepted": counts[role][key][i], "fraction": counts[role][key][i]/n if n else 0}
                      for i, value in enumerate(options)] for key, (_, options) in rules.items()}
            datasets[export["dataset"]]["quantiles"][role] = {
                metric: {"candidate_objects": len(vals), "p10": float(np.quantile(vals, .1)),
                         "p50": float(np.quantile(vals, .5)), "p90": float(np.quantile(vals, .9))}
                for (r, metric), vals in values.items() if r == role}
    result = {"selection_identity": Path(profile).name, "policy": policy, "datasets": datasets,
              "scope": "One numeric threshold at a time. Semantic gates, orientation/plane extraction, and all other thresholds remain fixed."}
    atomic_json(Path(profile) / "distributions.json", result)
    return result
