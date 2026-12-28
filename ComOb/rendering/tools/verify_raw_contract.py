#!/usr/bin/env python3
"""Independently re-verify the raw contract on a rendered corpus.

This does not trust the renderer's own gates: it re-reads the published files
and re-derives every invariant from the plan document's section 1.4.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comob_rendering.view_selection import (  # noqa: E402
    visibility_percent_classification,
)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _check(problems: list[str], ok: bool, message: str) -> None:
    if not ok:
        problems.append(message)


def verify_target(target_dir: Path, scene: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    resolution = int(config["resolution"])
    background = float(config["rendering"]["depth_background"])
    visible_range = config["view_selection"]["visible_fraction_range"]
    percent_bins = int(config["view_selection"].get("visibility_percent_bins", 100))
    max_outside = int(config["view_selection"]["maximum_visible_outside_amodal_pixels_final"])
    done = _json(target_dir / "done.json")
    cameras = _json(target_dir / "cameras.json")
    target_id = done["target_object_id"]
    rows = {r["object_id"]: r for r in scene["objects"]}
    label = int(rows[target_id]["instance_label"])
    labels_present = {int(r["instance_label"]) for r in scene["objects"]}
    problems: list[str] = []
    stats: list[dict[str, float]] = []

    _check(problems, done.get("complete") is True, "done.json is not complete")
    _check(
        problems,
        len(scene["objects"]) <= 255 and max(labels_present) <= 255 and min(labels_present) >= 1,
        "instance labels outside uint8 object range",
    )
    ordered = [r["object_id"] for r in scene["objects"]]
    _check(
        problems,
        all(int(rows[o]["instance_label"]) == i + 1 for i, o in enumerate(ordered)),
        "objects_rendered order is not label order",
    )
    _check(
        problems,
        cameras["objects_rendered"] == ordered,
        "cameras.json objects_rendered disagrees with the scene contract",
    )

    for view in cameras["views"]:
        index = int(view["view_index"])
        scene_rgb = cv2.imread(str(target_dir / "scene" / f"rgb_{index:04d}.webp"), cv2.IMREAD_UNCHANGED)
        target_rgb = cv2.imread(str(target_dir / "target" / f"rgb_{index:04d}.webp"), cv2.IMREAD_UNCHANGED)
        instance = cv2.imread(str(target_dir / "scene" / f"instance_{index:04d}.png"), cv2.IMREAD_UNCHANGED)
        depth = cv2.imread(str(target_dir / "scene" / f"depth_{index:04d}.exr"), cv2.IMREAD_UNCHANGED)
        for name, image in (("scene rgb", scene_rgb), ("target rgb", target_rgb),
                            ("instance", instance), ("depth", depth)):
            _check(problems, image is not None, f"view {index}: {name} is unreadable")
        if any(x is None for x in (scene_rgb, target_rgb, instance, depth)):
            continue

        _check(problems, scene_rgb.shape[:2] == (resolution, resolution), f"view {index}: scene rgb size")
        _check(problems, target_rgb.shape == (resolution, resolution, 4), f"view {index}: target rgb is not RGBA")
        _check(problems, instance.dtype == np.uint8 and instance.ndim == 2,
               f"view {index}: instance is not grayscale uint8")
        _check(problems, depth.dtype == np.float32 and depth.shape == (resolution, resolution, 3),
               f"view {index}: depth is not float32 RGB")
        _check(problems, np.array_equal(depth[..., 0], depth[..., 1]) and np.array_equal(depth[..., 0], depth[..., 2]),
               f"view {index}: depth channels are not bitwise identical")

        planar = depth[..., 0]
        foreground = planar < background
        _check(problems, bool(np.all(planar[~foreground] == background)),
               f"view {index}: depth background is not exactly {background}")
        _check(problems, bool(np.all(planar[foreground] > 0.0)) and bool(np.isfinite(planar).all()),
               f"view {index}: depth foreground is not positive/finite")

        present = set(int(v) for v in np.unique(instance))
        _check(problems, present <= (labels_present | {0}),
               f"view {index}: instance has labels outside the scene contract")

        amodal = target_rgb[..., 3] > 127
        visible = instance == label
        outside = int(np.count_nonzero(visible & ~amodal))
        _check(problems, outside <= max_outside,
               f"view {index}: visible is not a subset of amodal ({outside}px)")
        amodal_px = int(np.count_nonzero(amodal))
        _check(problems, amodal_px > 0, f"view {index}: amodal mask is empty")
        visible_px = int(np.count_nonzero(visible))
        fraction = float(visible_px / amodal_px) if amodal_px else 0.0
        # The published contract gates on integer percent bins with a ceil
        # lower boundary, so re-derive acceptance the same way rather than
        # comparing the raw float against the nominal range.
        visibility = visibility_percent_classification(
            visible_pixels=visible_px,
            amodal_pixels=amodal_px,
            visible_range=visible_range,
            percent_bins=percent_bins,
        )
        _check(problems, bool(visibility["lower_pass"]),
               f"view {index}: visible fraction {fraction:.4f} fails the percent-bin gate")

        # instance/depth agreement: every labelled pixel must have real depth
        _check(problems, bool(np.all(foreground[instance > 0])),
               f"view {index}: labelled pixels without foreground depth")

        camera = np.asarray(view["cam2world"], dtype=np.float64)
        rotation = camera[:3, :3]
        rigid = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
        det = abs(float(np.linalg.det(rotation)) - 1.0)
        focal = (resolution / 2.0) / math.tan(math.radians(float(view["fov_degrees"])) / 2.0)
        k = np.asarray(view["intrinsics_K"], dtype=np.float64)
        k_error = float(np.max(np.abs(k - np.asarray(
            ((focal, 0.0, resolution / 2.0), (0.0, focal, resolution / 2.0), (0.0, 0.0, 1.0))))))
        _check(problems, max(rigid, det, k_error) <= 1.0e-8,
               f"view {index}: camera is not rigid / K disagrees with FoV")
        stats.append({
            "visible_fraction": fraction,
            "below_nominal_lower_bound": float(fraction < float(visible_range[0])),
            "visible_outside_amodal": outside,
            "occlusion_ratio": 1.0 - fraction,
            "depth_min": float(planar[foreground].min()) if foreground.any() else 0.0,
            "depth_max": float(planar[foreground].max()) if foreground.any() else 0.0,
        })

    normalization = scene["normalization"]
    bounds = np.asarray(normalization["render_bounds"], dtype=np.float64)
    extent = bounds[1] - bounds[0]
    _check(problems, abs(float(np.max(extent)) - 1.0) <= 1.0e-9,
           f"scene normalized longest extent is {float(np.max(extent)):.12f}, not 1")
    center = (bounds[0] + bounds[1]) / 2.0
    _check(problems, float(np.max(np.abs(center))) <= 1.0e-9,
           f"scene normalized center offset {float(np.max(np.abs(center))):.3g}")
    return {"problems": problems, "views": stats}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--sample", type=int, default=0, help="0 verifies every target")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = args.corpus_root.resolve()
    config = _json(args.config or (root / "render_config.json"))
    dataset = str(config["dataset_name"])

    targets = sorted((root / "rendering" / dataset).glob("*/targets/*/done.json"))
    if args.sample and len(targets) > args.sample:
        targets = random.Random(args.seed).sample(targets, args.sample)

    all_problems: list[str] = []
    view_stats: list[dict[str, float]] = []
    interactions: Counter[str] = Counter()
    verified = 0
    for done_path in targets:
        target_dir = done_path.parent
        scene_dir = target_dir.parents[1]
        scene = _json(scene_dir / "mesh_instances.json")
        try:
            result = verify_target(target_dir, scene, config)
        except Exception as exc:  # noqa: BLE001
            all_problems.append(f"{scene_dir.name}/{target_dir.name}: {type(exc).__name__}: {exc}")
            continue
        verified += 1
        interactions[str(scene.get("interaction", "unknown"))] += 1
        view_stats.extend(result["views"])
        all_problems.extend(f"{scene_dir.name}/{target_dir.name}: {p}" for p in result["problems"])

    fractions = np.asarray([v["visible_fraction"] for v in view_stats]) if view_stats else np.zeros(0)
    outside = np.asarray([v["visible_outside_amodal"] for v in view_stats]) if view_stats else np.zeros(0)
    report = {
        "schema": "comob-raw-contract-verification-v1",
        "corpus_root": str(root),
        "targets_verified": verified,
        "views_verified": len(view_stats),
        "interaction_counts": dict(sorted(interactions.items())),
        "problem_count": len(all_problems),
        "problems": all_problems[:200],
        "visible_fraction": {
            "minimum": float(fractions.min()) if fractions.size else None,
            "median": float(np.median(fractions)) if fractions.size else None,
            "maximum": float(fractions.max()) if fractions.size else None,
        },
        "visible_outside_amodal_pixels": {
            "median": float(np.median(outside)) if outside.size else None,
            "maximum": int(outside.max()) if outside.size else None,
        },
        # Views the percent-bin gate admits although the raw fraction is under
        # the nominal lower bound; these round up into the boundary bin.
        "views_below_nominal_lower_bound": int(
            sum(v["below_nominal_lower_bound"] for v in view_stats)
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not all_problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
