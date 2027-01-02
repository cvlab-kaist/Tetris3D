"""Validate an RGB-D scene before allocating model weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .contract import compile_plan, read, select_depth, sha, write
from .floor import frame_from_depth, supplied_frame


def prepare_scene(args) -> dict:
    source = args.scene.resolve(strict=True)
    meta = read(source)
    annotation = read(args.plan) if args.plan else meta
    plan = compile_plan(meta["objects"], annotation)
    frame_id = str(meta.get("frame", 0))
    if not frame_id.removeprefix("img_").isascii() or not frame_id.removeprefix("img_").isdigit():
        raise ValueError("frame must be a nonnegative view index or img_ followed by digits")
    images = {k: (source.parent / meta[k]).resolve(strict=True) for k in ("rgb", "depth", "labels")}
    rgb = np.asarray(Image.open(images["rgb"]).convert("RGB"))
    labels = np.asarray(Image.open(images["labels"]))
    depth = np.load(images["depth"], allow_pickle=False)
    if (
        labels.ndim != 2
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() > 65535
        or not isinstance(depth, np.ndarray)
        or depth.shape != labels.shape
        or rgb.shape[:2] != depth.shape
        or depth.dtype.kind != "f"
    ):
        raise ValueError(
            "Expected aligned RGB, integer label map and floating-point camera-Z in meters"
        )
    depth = depth.astype(np.float32)
    k = np.asarray(meta["K"], dtype=np.float64)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1] != 0
        or k[1, 0] != 0
    ):
        raise ValueError("K must be a finite 3x3 pinhole intrinsics matrix with positive fx, fy")
    if args.floor_estimation:
        mask = labels != 0
        if "floor_mask" in meta:
            floor_mask = np.asarray(Image.open(source.parent / meta["floor_mask"]))
            if floor_mask.shape != mask.shape:
                raise ValueError("floor_mask must be aligned and single-channel")
            mask = mask | (floor_mask == 0)
        frame = frame_from_depth(depth, k, mask)
        frame["method"] = "estimated"
    else:
        if "floor" not in meta:
            raise ValueError(
                "--no-floor-estimation requires floor.cam2world_opengl and floor.vertices_world"
            )
        frame = supplied_frame(meta["floor"])
    frame["extent"] = args.floor_extent
    print("Floor:", frame["method"], frame["extent"], flush=True)
    folder = args.output / "prepared"
    folder.mkdir(parents=True)
    write(folder / "generation_plan.json", plan)
    write(folder / "support_frame.json", frame)
    np.save(folder / "depth.npy", depth, allow_pickle=False)
    Image.fromarray(labels.astype("uint16")).save(folder / "labels.png")
    Image.fromarray(rgb).save(folder / "rgb.png")
    variant = "selected"
    objects = []
    for step in plan["steps"]:
        key, instance = step["object_key"], step["instance_id"]
        try:
            full, selected, counts = select_depth(
                depth,
                labels == instance,
                ratio=args.depth_ratio,
                reliable=args.reliable_depth,
                border=args.border_px,
                adaptive=getattr(args, "adaptive_depth", False),
                seed=args.seed + instance,
            )
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        if len(selected) < 64:
            raise ValueError(
                f"{key} retains only {len(selected)} pixels. Need at least 64. "
                "Check alignment, try --adaptive-depth in reliable mode or increase the depth ratio."
            )
        if "jump_radius" in counts:
            print(
                f"{key} uses border {counts['border_px']} and depth jump radius {counts['jump_radius']}",
                flush=True,
            )
        artifact = folder / key
        artifact.mkdir()
        indices = artifact / "depth_indices.npz"
        np.savez_compressed(indices, full=full, selected=selected)
        write(artifact / "depth_selection.json", counts)
        objects.append(dict(instance_id=instance, object_key=key, depth_indices=str(indices), **counts))
    scene = dict(
        scene=str(meta.get("scene", source.stem)),
        dataset=str(meta.get("dataset", "custom")),
        frame=frame_id,
        folder=str(folder),
        K=k.tolist(),
        support_frame=str(folder / "support_frame.json"),
        rgb=str(folder / "rgb.png"),
        depth=str(folder / "depth.npy"),
        instance_labels=str(folder / "labels.png"),
        objects=objects,
        floor_method=frame["method"],
        seed=args.seed,
    )
    write(folder / "scene.json", scene)
    return dict(
        scene_file=str(folder / "scene.json"),
        objects=len(objects),
        variant=variant,
        ratio=args.depth_ratio,
        reliable=args.reliable_depth,
        crop_mode="interaction_visible1p5_floorvertical",
        crop_scale=1.5,
        preflight=str(args.output / "checks"),
        output=str(args.output / "inference"),
        pinned_inputs={str(p): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()},
    )


def check_geometry(task: dict) -> list:
    """Build the real SS request and validate all projections and frozen cubes on CPU."""
    from pixal3d.inference.contracts import SpatialInferenceSpec
    from pixal3d.inference.occluded_amodal import create_occluded_amodal_live_request

    from .frozen_geometry import crop_support_for_step, prepare_fixed_cube

    scene = read(task["scene_file"])
    graph = read(Path(scene["folder"]) / "generation_plan.json")
    frame = read(scene["support_frame"])
    rgb = np.asarray(Image.open(scene["rgb"]).convert("RGB"))
    labels = np.asarray(Image.open(scene["instance_labels"])).astype(np.int32)
    raw = np.load(scene["depth"], allow_pickle=False)
    spec = SpatialInferenceSpec(
        variant="rayfill_depth_B",
        use_depth=True,
        use_occupancy=False,
        occlusion_null_capability="masked_null_mix_v3",
        occlusion_feature_mode="masked_null_mix",
    )
    checks = []
    for step, obj in zip(graph["steps"], scene["objects"], strict=True):

        def request(ids):
            z = np.zeros_like(raw)
            z.ravel()[ids] = raw.ravel()[ids]
            return create_occluded_amodal_live_request(
                scene_id=scene["scene"],
                object_id=step["object_key"],
                view_index=int(scene["frame"].removeprefix("img_")),
                scene_rgb=rgb,
                segmentation=labels,
                metric_depth=z,
                intrinsics=np.array(scene["K"]),
                cam2world=np.array(frame["cam2world_opengl"]),
                target_instance_id=obj["instance_id"],
                instance_inventory=(obj["instance_id"],),
                scene_meshes=(),
            )

        support, parents = crop_support_for_step(labels, step, task["crop_mode"])
        with np.load(obj["depth_indices"], allow_pickle=False) as ids:
            _, audit = prepare_fixed_cube(
                request(ids["full"]),
                request(ids["selected"]),
                spec,
                fraction=task["ratio"],
                crop_scale=task["crop_scale"],
                crop_support_mask=support,
                floor_relation=step["contexts"][0]["relation"],
                support_vertices_world=np.asarray(frame["vertices_world"]),
            )
        audit.update(crop_parent_ids=parents, object_id=obj["object_key"])
        write(Path(task["preflight"]) / obj["object_key"] / "geometry_audit.json", audit)
        row = dict(
            object_id=obj["object_key"],
            pixels=obj["selected"],
            cells=audit["exact_depth_cells"],
            projection_max_error_pixels=audit["projection"]["projection_max_error_pixels"],
        )
        checks.append(row)
        print("CHECK", row, flush=True)
    write(Path(task["preflight"]) / "validation.json", dict(passed=True, results=checks))
    return checks
