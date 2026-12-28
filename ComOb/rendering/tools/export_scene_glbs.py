#!/usr/bin/env python3
"""Reconstruct COMOB-v3 scene JSON files and export review GLBs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from comob_v2.pipeline import composition_cache


SCAFFOLD_COLOR = np.asarray((75, 139, 224, 150), dtype=np.uint8)
REAL_OBJECT_COLOR = np.asarray((235, 108, 55, 255), dtype=np.uint8)


def _box(
    extents: tuple[float, float, float], center: tuple[float, float, float]
) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def _regular_polygon(
    radius: float, sections: int, phase: float = 0.0
) -> tuple[tuple[float, float], ...]:
    return tuple(
        (
            radius * math.cos(phase + 2.0 * math.pi * index / sections),
            radius * math.sin(phase + 2.0 * math.pi * index / sections),
        )
        for index in range(sections)
    )


def _wedge(parameters: dict[str, Any]) -> trimesh.Trimesh:
    width = float(parameters["width_m"])
    depth = float(parameters["depth_m"])
    height = float(parameters["height_m"])
    low_lip = float(parameters.get("low_lip_height_m", 0.0))
    x0, x1 = -width / 2.0, width / 2.0
    y0, y1 = -depth / 2.0, depth / 2.0
    if low_lip > 0.0:
        vertices = np.asarray(
            (
                (x0, y0, 0),
                (x1, y0, 0),
                (x1, y1, 0),
                (x0, y1, 0),
                (x0, y0, height),
                (x1, y0, height),
                (x0, y1, low_lip),
                (x1, y1, low_lip),
            ),
            dtype=np.float64,
        )
        faces = np.asarray(
            (
                (0, 2, 1),
                (0, 3, 2),
                (4, 5, 7),
                (4, 7, 6),
                (0, 1, 5),
                (0, 5, 4),
                (3, 7, 2),
                (3, 6, 7),
                (0, 4, 6),
                (0, 6, 3),
                (1, 2, 7),
                (1, 7, 5),
            ),
            dtype=np.int64,
        )
    else:
        vertices = np.asarray(
            (
                (x0, y0, 0),
                (x1, y0, 0),
                (x1, y1, 0),
                (x0, y1, 0),
                (x0, y0, height),
                (x1, y0, height),
            ),
            dtype=np.float64,
        )
        faces = np.asarray(
            (
                (0, 2, 1),
                (0, 3, 2),
                (4, 1, 5),
                (4, 0, 1),
                (3, 5, 2),
                (3, 4, 5),
                (0, 4, 3),
                (1, 2, 5),
            ),
            dtype=np.int64,
        )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _round_container(parameters: dict[str, Any]) -> trimesh.Trimesh:
    inner_radius = float(parameters["inner_radius_m"])
    outer_radius = float(parameters["outer_radius_m"])
    height = float(parameters["height_m"])
    floor_raise = float(parameters["floor_raise_m"])
    ring = trimesh.creation.annulus(
        r_min=inner_radius, r_max=outer_radius, height=height, sections=48
    )
    ring.apply_translation((0.0, 0.0, height / 2.0))
    parts = [ring]
    if floor_raise > 0.0:
        bottom = trimesh.creation.cylinder(
            radius=outer_radius, height=floor_raise, sections=48
        )
        bottom.apply_translation((0.0, 0.0, floor_raise / 2.0))
        parts.append(bottom)
    return trimesh.util.concatenate(parts)


def _open_bin(parameters: dict[str, Any]) -> trimesh.Trimesh:
    inner_w = float(parameters["inner_width_m"])
    inner_d = float(parameters["inner_depth_m"])
    outer_w = float(parameters["outer_width_m"])
    outer_d = float(parameters["outer_depth_m"])
    wall = float(parameters["wall_m"])
    height = float(parameters["height_m"])
    floor_raise = float(parameters["floor_raise_m"])
    parts: list[trimesh.Trimesh] = []
    if floor_raise > 0.0:
        parts.append(
            _box(
                (outer_w, outer_d, floor_raise),
                (0.0, 0.0, floor_raise / 2.0),
            )
        )
    parts.extend(
        (
            _box(
                (wall, outer_d, height),
                (-(inner_w + wall) / 2.0, 0.0, height / 2.0),
            ),
            _box(
                (wall, outer_d, height),
                ((inner_w + wall) / 2.0, 0.0, height / 2.0),
            ),
            _box(
                (inner_w, wall, height),
                (0.0, -(inner_d + wall) / 2.0, height / 2.0),
            ),
            _box(
                (inner_w, wall, height),
                (0.0, (inner_d + wall) / 2.0, height / 2.0),
            ),
        )
    )
    return trimesh.util.concatenate(parts)


def _poly_bin(parameters: dict[str, Any]) -> trimesh.Trimesh:
    sections = int(parameters["sections"])
    inner_radius = float(parameters["inner_radius_m"])
    outer_radius = float(parameters["outer_radius_m"])
    wall = float(parameters["wall_m"])
    height = float(parameters["height_m"])
    floor_raise = float(parameters["floor_raise_m"])
    vertices_xy = np.asarray(
        _regular_polygon(inner_radius, sections, math.pi / sections),
        dtype=np.float64,
    )
    parts: list[trimesh.Trimesh] = []
    if floor_raise > 0.0:
        bottom = trimesh.creation.cylinder(
            radius=outer_radius, height=floor_raise, sections=sections
        )
        bottom.apply_translation((0.0, 0.0, floor_raise / 2.0))
        parts.append(bottom)
    for index in range(sections):
        first, second = vertices_xy[index], vertices_xy[(index + 1) % sections]
        midpoint = 0.5 * (first + second)
        direction = second - first
        length = float(np.linalg.norm(direction)) + 2.0 * wall
        angle = math.atan2(float(direction[1]), float(direction[0]))
        normal = midpoint / float(np.linalg.norm(midpoint))
        center = midpoint + normal * wall / 2.0
        part = _box((length, wall, height), (0.0, 0.0, height / 2.0))
        part.apply_transform(
            trimesh.transformations.rotation_matrix(angle, (0.0, 0.0, 1.0))
        )
        part.apply_translation((float(center[0]), float(center[1]), 0.0))
        parts.append(part)
    return trimesh.util.concatenate(parts)


def _bowl(parameters: dict[str, Any]) -> trimesh.Trimesh:
    inner_radius = float(parameters["inner_radius_m"])
    outer_radius = float(parameters["outer_radius_m"])
    height = float(parameters["height_m"])
    floor_raise = float(parameters["floor_raise_m"])
    t = np.linspace(0.0, math.pi / 2.0, 20)
    outer_profile = np.column_stack(
        (outer_radius * np.sin(t), height * (1.0 - np.cos(t)))
    )
    inner_profile = np.column_stack(
        (
            inner_radius * np.sin(t),
            floor_raise + (height - floor_raise) * (1.0 - np.cos(t)),
        )
    )[::-1]
    profile = np.vstack((outer_profile, inner_profile, outer_profile[:1]))
    return trimesh.creation.revolve(profile, sections=48)


def reconstruct_primitive(kind: str, parameters: dict[str, Any], interaction: str) -> trimesh.Trimesh:
    if kind in {"box", "plank"}:
        width = float(parameters["width_m"])
        depth = float(parameters["depth_m"])
        height = float(parameters["height_m"])
        return _box((width, depth, height), (0.0, 0.0, height / 2.0))
    if kind == "cylinder":
        radius = float(parameters["radius_m"])
        height = float(parameters["height_m"])
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=48)
        mesh.apply_translation((0.0, 0.0, height / 2.0))
        return mesh
    if kind == "cone":
        radius = float(parameters["radius_m"])
        height = float(parameters["height_m"])
        mesh = trimesh.creation.cone(radius=radius, height=height, sections=48)
        # trimesh versions disagree on whether a cone starts at z=0 or is
        # centered at the origin.  The COMOB primitive contract is always
        # grounded at z=0, so derive the shift from actual generated bounds.
        mesh.apply_translation((0.0, 0.0, -float(mesh.bounds[0, 2])))
        return mesh
    if kind == "sphere":
        radius = float(parameters["radius_m"])
        mesh = (
            trimesh.creation.uv_sphere(radius=radius, count=[48, 24])
            if interaction == "piled"
            else trimesh.creation.icosphere(subdivisions=2, radius=radius)
        )
        mesh.apply_scale(np.asarray(parameters["ellipsoid_scale_xyz"], dtype=np.float64))
        mesh.apply_translation((0.0, 0.0, -float(mesh.bounds[0, 2])))
        return mesh
    if kind == "wedge":
        return _wedge(parameters)
    if kind in {"tube", "cup"}:
        return _round_container(parameters)
    if kind == "torus":
        major = float(parameters["major_radius_m"])
        minor = float(parameters["minor_radius_m"])
        mesh = trimesh.creation.torus(
            major_radius=major,
            minor_radius=minor,
            major_sections=48,
            minor_sections=16,
        )
        mesh.apply_translation((0.0, 0.0, minor))
        return mesh
    if kind == "open_bin":
        return _open_bin(parameters)
    if kind == "poly_bin":
        return _poly_bin(parameters)
    if kind == "bowl":
        return _bowl(parameters)
    raise ValueError(f"unsupported primitive kind: {kind}")


def rotation_matrix_wxyz(values: list[float]) -> np.ndarray:
    quaternion = np.asarray(values, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion_wxyz must contain four finite values")
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _validate_primitive(mesh: trimesh.Trimesh, record: dict[str, Any]) -> dict[str, Any]:
    primitive = record["primitive"]
    expected_bounds = np.asarray(
        (primitive["bounds"]["minimum"], primitive["bounds"]["maximum"]),
        dtype=np.float64,
    )
    bounds_error = float(np.max(np.abs(mesh.bounds - expected_bounds)))
    if bounds_error > 2e-6:
        raise ValueError(
            f'{record["object_id"]} primitive bounds mismatch: {bounds_error:.9g} m'
        )
    if len(mesh.vertices) != int(primitive["render_vertices"]):
        raise ValueError(f'{record["object_id"]} primitive vertex count mismatch')
    if len(mesh.faces) != int(primitive["render_faces"]):
        raise ValueError(f'{record["object_id"]} primitive face count mismatch')
    return {
        "object_id": record["object_id"],
        "kind": primitive["kind"],
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "maximum_local_bounds_error_m": bounds_error,
    }


def reconstruct_scene(
    scene_path: Path, cache_root: Path
) -> tuple[trimesh.Scene, dict[str, Any]]:
    record = json.loads(scene_path.read_text())
    if record.get("schema") != "comob-v3-pilot-scene-v1":
        raise ValueError(f"unsupported scene schema: {record.get('schema')}")
    scene = trimesh.Scene()
    checks: list[dict[str, Any]] = []
    for entity in record["objects"]:
        if entity["kind"] == "real_object":
            arrays = composition_cache.load_cached_materialized_arrays(
                cache_root,
                item_id=entity["item_id"],
                asset_id=entity["asset_id"],
                surface_id=entity["surface_id"],
            )
            if arrays is None:
                raise FileNotFoundError(f'cache entry not found: {entity["item_id"]}')
            mesh = trimesh.Trimesh(
                vertices=arrays.surface_vertices.copy(),
                faces=arrays.surface_faces.copy(),
                process=False,
                validate=False,
            )
            local_scale = float(entity["scale_m"])
            color = REAL_OBJECT_COLOR
            checks.append(
                {
                    "object_id": entity["object_id"],
                    "kind": "real_object",
                    "vertices": len(mesh.vertices),
                    "faces": len(mesh.faces),
                    "scale_m": local_scale,
                }
            )
        elif entity["kind"] == "primitive":
            primitive = entity["primitive"]
            mesh = reconstruct_primitive(
                primitive["kind"], primitive["parameters"], record["interaction"]
            )
            checks.append(_validate_primitive(mesh, entity))
            local_scale = 1.0
            color = SCAFFOLD_COLOR
        else:
            raise ValueError(f'unknown entity kind: {entity["kind"]}')
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation_matrix_wxyz(entity["quaternion_wxyz"]) * local_scale
        transform[:3, 3] = np.asarray(entity["position_xyz_m"], dtype=np.float64)
        mesh.apply_transform(transform)
        scene.add_geometry(
            mesh,
            geom_name=f'{entity["object_id"]}_{entity["kind"]}',
            node_name=entity["object_id"],
        )
    return scene, {
        "scene_id": record["scene_id"],
        "interaction": record["interaction"],
        "object_rank": record["object_rank"],
        "sample_index": record["sample_index"],
        "source_json": str(scene_path),
        "objects": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--object-rank", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for interaction in ("stacking", "leaning", "touching", "containing", "piled"):
        scene_path = (
            args.run_root
            / "scenes"
            / f"object-{args.object_rank}"
            / interaction
            / "sample-0.json"
        )
        scene, check = reconstruct_scene(scene_path, args.cache_root)
        output_path = args.output_dir / f"object-{args.object_rank}-{interaction}.glb"
        payload = scene.export(file_type="glb")
        if not isinstance(payload, bytes) or not payload.startswith(b"glTF"):
            raise RuntimeError(f"GLB export failed: {output_path}")
        output_path.write_bytes(payload)
        check["output_glb"] = str(output_path)
        check["output_bytes"] = len(payload)
        manifest.append(check)
        print(f"exported {output_path} ({len(payload):,} bytes)")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
