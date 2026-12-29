"""Raw GSO evaluation inputs; no target GT mesh, SS latent, or SAM3D mesh.

Only file decoding and inventory adaptation are new.  Camera/cube, image
warping, exact-depth splatting and learned conditions use the existing kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def read_json(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)


def read_selection(root: Path) -> list[dict]:
    """Read exactly the selected scene/target/view triples, without globbing views."""
    selection = read_json(root / "selection.json")
    if selection.get("status") != "complete" or selection.get("errors"):
        raise ValueError("selection is not complete")
    rows = selection["views"]
    if selection["count"] != len(rows):
        raise ValueError("selection count differs")
    seen = set()
    for row in rows:
        for key in ("scene_id", "target_id"):
            value = row[key]
            if not isinstance(value, str) or Path(value).name != value or value in ("", ".", ".."):
                raise ValueError(f"unsafe {key}")
        pair = row["scene_id"], row["target_id"]
        if pair in seen or type(row["view_index"]) is not int or row["view_index"] < 0:
            raise ValueError("selection must contain one view per scene-target")
        seen.add(pair)
    return rows


def crop_support_audit(mask: np.ndarray, affine: np.ndarray, size: int = 512) -> dict:
    """Count source visible pixel centers outside the actual model crop."""
    rows, cols = np.nonzero(mask)
    points = np.stack([cols + .5, rows + .5, np.ones(len(rows))], axis=1)
    crop = points @ affine.T
    outside = ((crop[:, :2] < 0) | (crop[:, :2] >= size)).any(axis=1)
    return {"visible_pixels": len(rows), "visible_pixels_outside_crop": int(outside.sum()),
            "visible_fraction_outside_crop": float(outside.mean()) if len(rows) else 0.0}


def ss_boundary_audit(coords: np.ndarray) -> dict:
    boundary = ((coords == 0) | (coords == 63)).any(axis=1)
    return {"r64_voxels": len(coords), "cube_boundary_voxels": int(boundary.sum()),
            "cube_boundary_contact": bool(boundary.any()),
            "meaning": "boundary contact is a truncation warning, not proof of truncation"}


def project_nodes(coords, resolution, local_to_world, cam2world, intrinsics, affine=None):
    """Independent float64 camera projection for auditing the runtime queries."""
    nodes = np.asarray(coords, dtype=np.float64) / (resolution - 1) - .5
    world = nodes @ local_to_world[:3, :3].T + local_to_world[:3, 3]
    inverse_camera = np.linalg.inv(cam2world)
    camera = world @ inverse_camera[:3, :3].T + inverse_camera[:3, 3]
    depth = -camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = np.stack([intrinsics[0, 0] * camera[:, 0] / depth + intrinsics[0, 2],
                           intrinsics[1, 2] - intrinsics[1, 1] * camera[:, 1] / depth], axis=1)
    if affine is not None:
        pixels = (np.column_stack([pixels, np.ones(len(pixels))]) @ affine.T)[:, :2]
    return pixels, depth


def query_alignment_audit(coords, resolution, matrix, request, queries, image_size, affine=None):
    """Compare actual model query NDC with the shared camera/cube/crop contract."""
    pixels, depth = project_nodes(coords, resolution, matrix, request.cam2world, request.intrinsics, affine)
    expected = 2.0 * (pixels + .5) / image_size - 1.0
    active = np.isfinite(expected).all(1) & (depth > 0)
    error_pixels = np.abs(np.asarray(queries)[active] - expected[active]) * image_size / 2
    maximum = float(error_pixels.max()) if error_pixels.size else 0.0
    if not active.any() or maximum > .01:
        raise ValueError(f"camera/cube/crop model-query mismatch: {maximum} px")
    return {"projection_max_error_pixels": maximum, "checked_front_queries": int(active.sum()),
            "coordinate_policy": "endpoint coord/(R-1)-0.5; feature NDC=2*(pixel+0.5)/size-1",
            "input_resolution_preserved": True}


@dataclass
class GSOEvalInput:
    row: dict
    request: Any
    context_sources: list
    relation_by_source: dict[str, int]
    relation_by_instance_id: dict[int, int]
    floor_z_world: float
    audit: dict


def load_selected_view(selection_root: Path, raw_root: Path, row: dict) -> GSOEvalInput:
    """Decode one selected 1024-native view and transform only context geometry."""
    import OpenEXR
    from .occluded_amodal import LiveOccludedAmodalMesh, create_occluded_amodal_live_request
    from ..datasets.comob_simulation_relations import resolve_target_context_relations
    from ..utils.slat_surface_field_geometry import SurfaceSourceMesh

    sid, tid, index = row["scene_id"], row["target_id"], int(row["view_index"])
    scene_root = raw_root / "rendering/comob_render_v1" / sid
    target_root = scene_root / "targets" / tid
    selected = selection_root / sid / tid / f"view_{index:04d}"
    metadata = read_json(selected / "view_metadata.json")
    if (metadata["scene_id"], metadata["target_id"], metadata["view_index"]) != (sid, tid, index):
        raise ValueError("selected view metadata differs")
    scene = read_json(scene_root / "mesh_instances.json")
    cameras = read_json(target_root / "cameras.json")
    views = {int(v["view_index"]): v for v in cameras["views"]}
    camera = views[index]
    k = np.asarray(camera["intrinsics_K"], dtype=np.float64)
    pose = np.asarray(camera["cam2world"], dtype=np.float64)
    if not np.array_equal(k, metadata["intrinsics_K"]) or not np.array_equal(pose, metadata["cam2world"]):
        raise ValueError("selection camera differs from renderer camera")
    labels_by_id = cameras["instance_labels"]
    target_label = int(labels_by_id[tid])
    prefix = target_root / "scene"
    with Image.open(prefix / f"rgb_{index:04d}.webp") as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(prefix / f"instance_{index:04d}.png") as image:
        labels = np.array(image)
    with Image.open(selected / "inputs/target_visible_mask.png") as image:
        exported_mask = np.array(image.convert("L")) > 0
    if labels.ndim != 2 or labels.shape != rgb.shape[:2]:
        raise ValueError("RGB/instance lattice differs")
    visible = labels == target_label
    if not np.array_equal(visible, exported_mask):
        raise ValueError("selected visible mask differs from renderer instance labels")
    exr = OpenEXR.File(str(prefix / f"depth_{index:04d}.exr"))
    depth_rgb = np.asarray(exr.channels()["RGB"].pixels)
    if (depth_rgb.dtype != np.float32 or depth_rgb.shape != (*labels.shape, 3)
            or not np.array_equal(depth_rgb[..., 0], depth_rgb[..., 1])
            or not np.array_equal(depth_rgb[..., 0], depth_rgb[..., 2])):
        raise ValueError("depth must be float32 identical RGB at source resolution")
    depth = np.ascontiguousarray(depth_rgb[..., 0])
    if not np.isfinite(depth[visible]).all() or np.any((depth[visible] <= 0) | (depth[visible] >= 1e4)):
        raise ValueError("invalid target-visible planar depth")
    relative_source = Path(scene["source_json_relative_to_run"])
    if relative_source.is_absolute() or ".." in relative_source.parts:
        raise ValueError("source scene path escapes source_full")
    source_path = raw_root.parents[1] / "source_full" / relative_source
    source = read_json(source_path)
    relations = resolve_target_context_relations(
        interaction=scene["interaction"], target_id=tid,
        object_ids=scene["objects_rendered"], relation_pairs=source["evidence"]["relations"]["pairs"],
    )
    meshes, sources = [], []
    geometry_audit = []
    for obj in scene["objects"]:
        if obj["object_id"] == tid:
            continue
        geometry = obj["geometry"]
        if geometry["kind"] != "content-addressed-primitive-npz":
            raise ValueError("this GSO adapter expects primitive context geometry")
        relative = Path(geometry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("primitive path escapes corpus")
        with np.load(raw_root / relative, allow_pickle=False) as arrays:
            vertices, faces = arrays["vertices"], arrays["faces"]
        matrix = np.asarray(obj["source_local_to_render_world"], dtype=np.float64)
        world = np.asarray(vertices, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        error = float(np.abs(np.stack([world.min(0), world.max(0)]) - obj["render_world_bounds"]).max())
        if error > 2e-5:
            raise ValueError(f"primitive world transform/bounds differ: {error}")
        label = int(labels_by_id[obj["object_id"]])
        meshes.append(LiveOccludedAmodalMesh.create(instance_id=label, vertices_world=world, faces=faces))
        sources.append(SurfaceSourceMesh(obj["object_id"], world, faces, np.eye(4)))
        geometry_audit.append({"object_id": obj["object_id"], "bounds_error": error,
                               "mesh_path": str(raw_root / relative), "faces": len(faces)})
    floor = read_json(scene_root / "virtual_floor.json")
    floor_z = float(floor["floor_value_render"])
    if not np.isfinite(floor_z):
        raise ValueError("floor height is nonfinite")
    request = create_occluded_amodal_live_request(
        scene_id=sid, object_id=tid, view_index=index, scene_rgb=rgb, segmentation=labels,
        metric_depth=depth, intrinsics=k, cam2world=pose, target_instance_id=target_label,
        instance_inventory=tuple(map(int, labels_by_id.values())), scene_meshes=tuple(meshes),
    )
    audit = {"selection_row": row, "interaction": scene["interaction"],
             "source_resolution": list(rgb.shape[:2]), "intrinsics": k.tolist(), "cam2world": pose.tolist(),
             "camera_convention": cameras["camera_convention"], "depth_convention": cameras["depth_convention"],
             "rgb": str(prefix / f"rgb_{index:04d}.webp"), "depth": str(prefix / f"depth_{index:04d}.exr"),
             "instance": str(prefix / f"instance_{index:04d}.png"), "target_instance_label": target_label,
             "target_visible_pixels": int(visible.sum()),
             "ignore_pixels": int(((labels != 0) & ~visible).sum()),
             "ignore_policy": "all non-target foreground; NOT intersection with target amodal silhouette",
             "target_gt_mesh_used": False, "target_amodal_rgb_used": False, "sam3d_output_used": False,
             "relation_source": str(source_path), "relations": relations,
             "floor_z_world": floor_z, "context_geometry": geometry_audit}
    return GSOEvalInput(row, request, sources, relations,
                        {int(labels_by_id[key]): value for key, value in relations.items()}, floor_z, audit)
