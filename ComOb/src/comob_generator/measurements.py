"""Policy-independent source measurements. Acceptance thresholds live elsewhere.

The retained 64x64 rasters contain rejected regions as well as accepted ones.
Changing a role threshold never requires decoding a mesh or running MuJoCo.
Orientation search/resolution and stable-pose simulation remain measurement
settings and are included in the producer identity.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np

from comob_v2.tags.essential import _rotation_matrix, _face_rows, _stable_standing, build_lightweight_proxy
from comob_v2.tags.general import build_general_rigid_bundle, GRID_DENOMINATOR
from comob_v2.tags.surface_cavity import _priority_fill, CandidateFrame
from comob_v2.pipeline.composition_cache import load_cached_materialized_arrays
from comob_v2.assets.importer import import_glb_path, Y_UP_TO_Z_UP

from .common import ROOT, atomic_bytes, atomic_json, digest, file_sha, read_json, runtime_versions
from .source_tags import _quaternion
from .measurement_raster import raster_top_surface as _raster_top_surface

SCHEMA = "comob-source-measurements-v1"
# These are measurement settings, not the adjustable role acceptance policy.
SETTINGS = {"grid_size": 64, "stable_alignment_degrees": 12.0,
            "normal_bin_width": .05, "bins_per_pose": 4, "direction_limit": 6,
            "cavity_frame": "canonical_pos_z", "surface_faces": "all"}


def measurement_identity(stable_config):
    engine = ROOT / "vendor/comob-v2/src/comob_v2"
    files = [Path(__file__), ROOT / "src/comob_generator/measurement_raster.py",
             ROOT / "src/comob_generator/source_tags.py", ROOT / "src/comob_generator/common.py",
             ROOT / "src/comob_generator/pool.py", ROOT / "run.py",
             *engine.joinpath("tags").glob("*.py"), *engine.joinpath("contracts").glob("*.py"),
             engine / "assets/importer.py", engine / "assets/gltf_rest_pose.py", engine / "assets/gltf_skin_grid.py",
             engine / "pipeline/composition_cache.py"]
    return digest({"schema": SCHEMA, "settings": SETTINGS, "stable_config": stable_config,
                   "runtime": runtime_versions(),
                   "code": {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(files)}})


def measure(vertices, faces, stable, asset_id, surface_id):
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-30)
    directions = []
    for witness in stable.get("witnesses", []):
        up = _rotation_matrix(tuple(witness["final_quaternion_wxyz"]))[2]
        aligned = np.abs(normals @ up) >= math.cos(math.radians(SETTINGS["stable_alignment_degrees"]))
        n = normals[aligned].copy()
        n[(n @ up) < 0] *= -1
        if not len(n):
            continue
        _, inverse = np.unique(np.round(n / SETTINGS["normal_bin_width"]).astype(int), axis=0, return_inverse=True)
        weights = np.bincount(inverse, weights=lengths[aligned])
        for index in np.argsort(-weights)[:SETTINGS["bins_per_pose"]]:
            normal = np.sum(n[inverse == index] * lengths[aligned][inverse == index, None], axis=0)
            norm = np.linalg.norm(normal)
            if norm <= 1e-15:
                continue
            normal /= norm
            if all(normal @ other < .999 for other in directions):
                directions.append(normal)
    arrays, frames = {}, []
    for i, normal in enumerate(directions[:SETTINGS["direction_limit"]]):
        quaternion = _quaternion(normal)
        rotation = _rotation_matrix(tuple(quaternion))
        points = vertices @ rotation.T
        minimum, extent = points.min(0), float(np.ptp(points, axis=0).max())
        coordinates = (points - minimum) / extent
        height, owner = _raster_top_surface(coordinates, faces)
        cosine = np.zeros_like(height)
        valid = owner >= 0
        cosine[valid] = np.abs(normals[owner[valid]] @ normal)
        arrays[f"stack_{i}_height"] = height
        arrays[f"stack_{i}_owner"] = owner.astype(np.int32)
        arrays[f"stack_{i}_cosine"] = cosine
        frames.append({"quaternion": quaternion, "normal": normal.tolist(), "minimum": minimum.tolist(),
                       "extent": extent, "top": float(coordinates[:, 2].max())})
    minimum, extent = vertices.min(0), float(np.ptp(vertices, axis=0).max())
    coordinates = (vertices - minimum) / extent
    height, owner = _raster_top_surface(coordinates, faces)
    arrays.update(cavity_height=height, cavity_owner=owner.astype(np.int32), cavity_filled=_priority_fill(height))
    frame_id = "scf_" + digest([SCHEMA, asset_id, surface_id, minimum.tolist(), extent])
    frame = CandidateFrame(frame_id, "canonical_pos_z", np.eye(3), minimum, extent)
    extents = np.ptp(vertices, axis=0)
    meta = {"schema": SCHEMA, "settings": SETTINGS, "asset_id": asset_id, "surface_equivalence_id": surface_id,
            "geometry": {"vertices": len(vertices), "faces": len(faces), "extent_xyz_normalized": extents.tolist(),
                         "smallest_to_largest_extent": float(extents.min() / extent),
                         "middle_to_largest_extent": float(np.sort(extents)[1] / extent),
                         "surface_area_normalized": float(lengths.sum() / 2)},
            "stack_frames": frames, "cavity_frame": frame.record(),
            "cavity_z_span": float(np.ptp(coordinates[:, 2])),
            "stable_standing": stable}
    return meta, arrays


def paths(root, producer, dataset, object_id, source_version):
    key = digest([dataset, object_id, source_version, producer])
    base = Path(root) / "measurements" / producer / dataset / key[:2] / key
    return base.with_suffix(".json"), base.with_suffix(".npz")


def load_measurement(path):
    receipt = read_json(path)
    with np.load(receipt["raster_path"], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return receipt, arrays


def measure_one(task):
    receipt_path, raster_path = paths(task["root"], task["producer"], task["dataset"],
                                      task["object_id"], task["source_version"])
    if receipt_path.exists() and raster_path.exists():
        receipt = read_json(receipt_path)
        return {"path": str(receipt_path), "cache_hit": True}
    if "record" in task:
        row = task["record"]
        arrays = load_cached_materialized_arrays(Path(row["cache_root"]), item_id=row["item_id"],
            asset_id=row["asset_id"], surface_id=row["general_object"]["surface_equivalence_id"])
        if arrays is None:
            raise ValueError("Prepared source geometry cache is missing")
        vertices, faces = arrays.surface_vertices, arrays.surface_faces
        stable = row["stable_standing"]
        stable_origin = {"mode": "reused", "tag_producer": row.get("tag_producer"),
                         "tag_config_sha256": row.get("tag_config_sha256")}
    else:
        source = task["source"]
        path = Path(source["mesh"])
        stat = path.stat()
        if path.is_symlink() or stat.st_size != source["verified_size"] or stat.st_mtime_ns != source["verified_mtime_ns"]:
            raise ValueError("Downloaded source differs from downloader verification")
        if file_sha(path) != source["source_sha256"]:
            raise ValueError("Downloaded source SHA256 differs from verified manifest")
        imported = import_glb_path(path)
        after = path.stat()
        if (after.st_size, after.st_mtime_ns, after.st_ino) != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
            raise ValueError("Source changed during import")
        asset_id = "a_" + hashlib.sha256(imported.vertices.tobytes() + imported.faces.tobytes()).hexdigest()
        general, surface = build_general_rigid_bundle(asset_id, imported.vertices, imported.faces)
        proxy = build_lightweight_proxy(surface, vertex_limit=task["stable_config"]["proxy_vertex_limit"])
        stable = _stable_standing(proxy, _face_rows(proxy), task["stable_config"])
        vertices = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR
        faces = surface.faces
        # No duplicate normalized PLY: preserve GLB locator and its explicit transform.
        from .pool import _write_cache, _blank_tag
        item_id = "src_" + digest(["objaverse", source["object_id"], source["source_sha256"]])
        cache_root = Path(task["asset_cache"])
        _write_cache(cache_root, item_id, asset_id, surface, proxy)
        row = {"schema": "comob-generator-inventory-v1", "status": "tagged", "tag_stage": "general",
               "item_id": item_id, "asset_id": asset_id, "partition": "objaverse", "kind": "general_object",
               "general_record": general, "general_object": {"eligible": True,
                    "eligible_scale_bins": list(range(len(general["scale_rows"]))),
                    "normalized_extent_xyz": general["normalized_extent_xyz"],
                    "surface_equivalence_id": surface.surface_equivalence_id, "reason": None},
               "stable_standing": stable, "stack_provider": _blank_tag(), "can_contain": _blank_tag(),
               "source": {**source, "coordinate_transform": "gltf_y_up_to_z_up", "coordinate_transform_matrix": Y_UP_TO_Z_UP.tolist()},
               "cache_root": str(cache_root), "preparation_producer": task["producer"],
               "proxy": {"mode": "bounded_convex_hull_or_box_v1", "vertex_count": len(proxy.vertices), "face_count": len(proxy.faces)}}
        stable_origin = {"mode": "measured", "config": task["stable_config"]}
    meta, arrays = measure(vertices, faces, stable, row["asset_id"], row["general_object"]["surface_equivalence_id"])
    meta["stable_origin"] = stable_origin
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    atomic_bytes(raster_path, stream.getvalue())
    receipt = {"schema": SCHEMA, "producer": task["producer"], "source_version": task["source_version"],
               "record": row, "measurements": meta, "raster_path": str(raster_path), "raster_sha256": file_sha(raster_path)}
    # Receipt is the commit marker; killed workers are safe to retry.
    atomic_json(receipt_path, receipt)
    return {"path": str(receipt_path), "cache_hit": False}
