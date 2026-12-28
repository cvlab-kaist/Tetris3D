"""Broad geometry-only unary tags for the interaction redesign.

The four tags in this module only supply candidates.  Scene-level relations
remain authoritative after MuJoCo settlement in the composition pipeline.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from comob_v2.contracts.errors import ContractError
from comob_v2.tags.general import (
    GRID_DENOMINATOR,
    GeneralSurface,
    build_general_rigid_bundle,
)
from comob_v2.tags.surface_cavity import detect_canonical_top_cavities


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "redesign-v1.json"
STACK_PROVIDER_PLANE_BAND_FRACTION = 0.005
_EXPECTED_TOP_LEVEL = {
    "composition",
    "schema",
    "stable_standing",
    "stack_provider",
    "tagging",
    "version",
}


def load_redesign_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the small runtime config and reject missing central parameters."""

    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot load redesign config: {path}") from exc
    if not isinstance(value, dict) or set(value) != _EXPECTED_TOP_LEVEL:
        raise ContractError("redesign config has unexpected top-level fields")
    if value["schema"] != "comob-v2-redesign-v1" or value["version"] != 1:
        raise ContractError("redesign config schema/version mismatch")
    stable = value["stable_standing"]
    stack = value["stack_provider"]
    tagging = value["tagging"]
    composition = value["composition"]
    required_stable = {
        "angular_speed_max_rad_s",
        "candidate_limit",
        "linear_speed_max_m_s",
        "maximum_angle_drift_degrees",
        "maximum_xy_drift_fraction",
        "penetration_tolerance_m",
        "proxy_vertex_limit",
        "quiet_steps",
        "settle_steps",
        "timestep_seconds",
    }
    if not isinstance(stable, dict) or set(stable) != required_stable:
        raise ContractError("stable-standing config fields mismatch")
    if not isinstance(stack, dict) or set(stack) != {
        "normal_duplicate_cosine",
        "witness_limit",
    }:
        raise ContractError("stack-provider config fields mismatch")
    if not isinstance(tagging, dict) or set(tagging) != {
        "shard_size",
        "task_timeout_seconds",
    }:
        raise ContractError("tagging config fields mismatch")
    if not isinstance(composition, dict) or set(composition) != {
        "maximum_object_role_attempts",
        "piled_settle_steps",
        "quiet_steps",
        "settle_steps",
        "timestep_seconds",
    }:
        raise ContractError("composition config fields mismatch")
    positive = (
        stable["angular_speed_max_rad_s"],
        stable["candidate_limit"],
        stable["linear_speed_max_m_s"],
        stable["maximum_angle_drift_degrees"],
        stable["maximum_xy_drift_fraction"],
        stable["penetration_tolerance_m"],
        stable["proxy_vertex_limit"],
        stable["quiet_steps"],
        stable["settle_steps"],
        stable["timestep_seconds"],
        stack["normal_duplicate_cosine"],
        stack["witness_limit"],
        tagging["shard_size"],
        tagging["task_timeout_seconds"],
        composition["maximum_object_role_attempts"],
        composition["piled_settle_steps"],
        composition["quiet_steps"],
        composition["settle_steps"],
        composition["timestep_seconds"],
    )
    if any(isinstance(row, bool) or not isinstance(row, (int, float)) or row <= 0 for row in positive):
        raise ContractError("redesign config numeric fields must be positive")
    if stable["quiet_steps"] >= stable["settle_steps"]:
        raise ContractError("stable-standing quiet window must be shorter than settle")
    if composition["quiet_steps"] >= composition["settle_steps"]:
        raise ContractError("composition quiet window must be shorter than settle")
    if composition["piled_settle_steps"] <= composition["settle_steps"]:
        raise ContractError("piled settle horizon must exceed the default")
    if not 0.0 < stack["normal_duplicate_cosine"] < 1.0:
        raise ContractError("stack-provider duplicate cosine must be in (0, 1)")
    return value


@dataclass(frozen=True, slots=True)
class ProxyMesh:
    vertices: np.ndarray
    faces: np.ndarray


def _box_proxy(minimum: np.ndarray, maximum: np.ndarray) -> ProxyMesh:
    center = (minimum + maximum) * 0.5
    half = np.maximum((maximum - minimum) * 0.5, 0.001)
    signs = np.asarray(
        (
            (-1, -1, -1),
            (1, -1, -1),
            (1, 1, -1),
            (-1, 1, -1),
            (-1, -1, 1),
            (1, -1, 1),
            (1, 1, 1),
            (-1, 1, 1),
        ),
        dtype=np.float64,
    )
    vertices = center + signs * half
    faces = np.asarray(
        (
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
        ),
        dtype=np.int32,
    )
    return ProxyMesh(vertices, faces)


def _record_float(value: float) -> float:
    """Return a finite JSON float, normalizing the representation of zero."""

    result = float(value)
    if not math.isfinite(result):
        raise ContractError("essential-tag witness contains a non-finite value")
    return 0.0 if result == 0.0 else result


def _record_vector(values: Iterable[float]) -> list[float]:
    return [_record_float(value) for value in values]


def _lightweight_convex_proxy(surface: GeneralSurface, vertex_limit: int) -> ProxyMesh:
    """Build one bounded convex proxy without CoACD or topology requirements."""

    all_points = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR
    detector_faces = surface.faces[surface.detector_face_indices.astype(np.int64)]
    selected = np.unique(detector_faces.reshape(-1))
    points = all_points[selected]
    extrema = np.asarray(
        [
            all_points[int(np.argmin(all_points[:, axis]))]
            for axis in range(3)
        ]
        + [
            all_points[int(np.argmax(all_points[:, axis]))]
            for axis in range(3)
        ],
        dtype=np.float64,
    )
    points = np.unique(np.concatenate((points, extrema), axis=0), axis=0)
    if len(points) > vertex_limit:
        indices = np.linspace(0, len(points) - 1, vertex_limit, dtype=np.int64)
        points = points[indices]
    minimum = np.min(all_points, axis=0)
    maximum = np.max(all_points, axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - np.mean(points, axis=0)) < 3:
        return _box_proxy(minimum, maximum)
    try:
        from scipy.spatial import ConvexHull, QhullError

        hull = ConvexHull(points)
    except (QhullError, ValueError):
        return _box_proxy(minimum, maximum)
    vertices = np.ascontiguousarray(points, dtype=np.float64)
    faces = np.ascontiguousarray(hull.simplices, dtype=np.int32)
    if not len(faces):
        return _box_proxy(minimum, maximum)
    return ProxyMesh(vertices, faces)


def build_lightweight_proxy(
    surface: GeneralSurface, *, vertex_limit: int = 1024
) -> ProxyMesh:
    """Build the same bounded simulation proxy used by essential tagging."""

    if isinstance(vertex_limit, bool) or vertex_limit < 4:
        raise ContractError("lightweight proxy vertex limit must be at least four")
    return _lightweight_convex_proxy(surface, vertex_limit)


def _face_rows(proxy: ProxyMesh) -> tuple[tuple[float, np.ndarray, np.ndarray, float], ...]:
    center = np.mean(proxy.vertices, axis=0)
    rows: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for face in proxy.faces:
        triangle = proxy.vertices[face]
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        length = float(np.linalg.norm(cross))
        if not math.isfinite(length) or length <= 1e-12:
            continue
        normal = cross / length
        origin = np.mean(triangle, axis=0)
        if float(normal @ (origin - center)) < 0.0:
            normal = -normal
        edges = (
            np.linalg.norm(triangle[1] - triangle[0]),
            np.linalg.norm(triangle[2] - triangle[1]),
            np.linalg.norm(triangle[0] - triangle[2]),
        )
        rows.append((0.5 * length, normal, origin, float(max(edges))))
    rows.sort(key=lambda row: (-row[0], tuple(float(value) for value in row[1])))
    return tuple(rows)


def _quaternion_from_to(source: Iterable[float], target: Iterable[float]) -> tuple[float, float, float, float]:
    left = np.asarray(tuple(source), dtype=np.float64)
    right = np.asarray(tuple(target), dtype=np.float64)
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    dot = float(np.clip(left @ right, -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1.0 + 1e-12:
        axis_seed = np.asarray((1.0, 0.0, 0.0))
        if abs(float(left @ axis_seed)) > 0.9:
            axis_seed = np.asarray((0.0, 1.0, 0.0))
        axis = np.cross(left, axis_seed)
        axis /= np.linalg.norm(axis)
        return tuple(_record_vector((0.0, axis[0], axis[1], axis[2])))  # type: ignore[return-value]
    cross = np.cross(left, right)
    quaternion = np.asarray((1.0 + dot, cross[0], cross[1], cross[2]))
    quaternion /= np.linalg.norm(quaternion)
    return tuple(_record_vector(quaternion))  # type: ignore[return-value]


def _rotation_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _candidate_orientations(
    faces: tuple[tuple[float, np.ndarray, np.ndarray, float], ...],
    *,
    limit: int,
    duplicate_cosine: float,
) -> tuple[tuple[str, tuple[float, float, float, float]], ...]:
    result: list[tuple[str, tuple[float, float, float, float]]] = [
        ("canonical_source_up", (1.0, 0.0, 0.0, 0.0))
    ]
    retained_normals: list[np.ndarray] = []
    for _, normal, _, _ in faces:
        # Opposite faces are different support poses.  Only normals pointing in
        # the same direction are duplicates.
        if any(float(normal @ previous) >= duplicate_cosine for previous in retained_normals):
            continue
        retained_normals.append(normal)
        result.append(
            (
                f"support_hull_{len(retained_normals) - 1}",
                _quaternion_from_to(normal, (0.0, 0.0, -1.0)),
            )
        )
        if len(result) >= limit:
            break
    return tuple(result)


def _settle_one(
    proxy: ProxyMesh,
    candidates: tuple[tuple[str, tuple[float, float, float, float]], ...],
    config: dict[str, Any],
) -> tuple[dict[str, Any] | None, Counter[str]]:
    import mujoco

    spec = mujoco.MjSpec()
    spec.modelname = "comob_v2_stable_standing"
    spec.option.timestep = float(config["timestep_seconds"])
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.iterations = 60
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.05],
        friction=[0.9, 0.01, 0.001],
    )
    spec.add_mesh(
        name="proxy",
        uservert=proxy.vertices.reshape(-1).tolist(),
        userface=proxy.faces.reshape(-1).tolist(),
    )
    body = spec.worldbody.add_body(name="object")
    body.add_joint(name="free", type=mujoco.mjtJoint.mjJNT_FREE, damping=0.05)
    body.add_geom(
        name="object_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="proxy",
        density=500.0,
        friction=[0.9, 0.01, 0.001],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object"))
    joint_id = int(model.body_jntadr[body_id])
    qpos_address = int(model.jnt_qposadr[joint_id])
    dof_address = int(model.jnt_dofadr[joint_id])
    failures: Counter[str] = Counter()
    settle_steps = int(config["settle_steps"])
    quiet_steps = int(config["quiet_steps"])
    extent = max(float(np.ptp(proxy.vertices, axis=0).max()), 1e-6)
    for candidate_id, quaternion in candidates:
        mujoco.mj_resetData(model, data)
        rotation = _rotation_matrix(quaternion)
        rotated = proxy.vertices @ rotation.T
        minimum_z = float(np.min(rotated[:, 2]))
        initial_position = np.asarray((0.0, 0.0, -minimum_z + 0.0005))
        data.qpos[qpos_address : qpos_address + 3] = initial_position
        data.qpos[qpos_address + 3 : qpos_address + 7] = quaternion
        mujoco.mj_forward(model, data)
        maximum_linear = 0.0
        maximum_angular = 0.0
        minimum_distance = 0.0
        ground_steps = 0
        for step in range(settle_steps):
            mujoco.mj_step(model, data)
            if step < settle_steps - quiet_steps:
                continue
            maximum_linear = max(
                maximum_linear,
                float(np.linalg.norm(data.qvel[dof_address : dof_address + 3])),
            )
            maximum_angular = max(
                maximum_angular,
                float(np.linalg.norm(data.qvel[dof_address + 3 : dof_address + 6])),
            )
            touching_ground = False
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                left_body = int(model.geom_bodyid[contact.geom1])
                right_body = int(model.geom_bodyid[contact.geom2])
                if {left_body, right_body} == {0, body_id}:
                    touching_ground = True
                    minimum_distance = min(minimum_distance, float(contact.dist))
            ground_steps += int(touching_ground)
        final_position = data.qpos[qpos_address : qpos_address + 3].copy()
        final_quaternion = data.qpos[qpos_address + 3 : qpos_address + 7].copy()
        if not np.isfinite(final_position).all() or not np.isfinite(final_quaternion).all():
            raise ContractError("stable-standing settle produced a non-finite state")
        dot = abs(float(np.asarray(quaternion) @ final_quaternion))
        angle = 2.0 * math.acos(float(np.clip(dot, -1.0, 1.0)))
        xy_drift = float(np.linalg.norm(final_position[:2] - initial_position[:2]))
        checks = {
            "angular_speed": maximum_angular <= float(config["angular_speed_max_rad_s"]),
            "ground_contact": ground_steps >= math.ceil(0.8 * quiet_steps),
            "linear_speed": maximum_linear <= float(config["linear_speed_max_m_s"]),
            "orientation_drift": math.degrees(angle) <= float(config["maximum_angle_drift_degrees"]),
            "penetration": minimum_distance >= -float(config["penetration_tolerance_m"]),
            "xy_drift": xy_drift <= float(config["maximum_xy_drift_fraction"]) * extent,
        }
        if all(checks.values()):
            return (
                {
                    "candidate_id": candidate_id,
                    "final_quaternion_wxyz": _record_vector(final_quaternion),
                    "ground_contact_fraction": _record_float(ground_steps / quiet_steps),
                    "maximum_angular_speed_rad_s": _record_float(maximum_angular),
                    "maximum_linear_speed_m_s": _record_float(maximum_linear),
                    "minimum_ground_distance_m": _record_float(minimum_distance),
                    "orientation_drift_degrees": _record_float(math.degrees(angle)),
                    "support_height_normalized": _record_float(final_position[2]),
                    "xy_drift_normalized": _record_float(xy_drift),
                },
                failures,
            )
        for name, passing in checks.items():
            if not passing:
                failures[name] += 1
    return None, failures


def _stable_standing(
    proxy: ProxyMesh,
    face_rows: tuple[tuple[float, np.ndarray, np.ndarray, float], ...],
    config: dict[str, Any],
) -> dict[str, Any]:
    candidates = _candidate_orientations(
        face_rows,
        limit=int(config["candidate_limit"]),
        duplicate_cosine=0.985,
    )
    try:
        witness, failures = _settle_one(proxy, candidates, config)
    except (ValueError, RuntimeError) as exc:
        return {
            "candidate_count": len(candidates),
            "eligible": False,
            "reason": f"stable_proxy_error:{type(exc).__name__}:{exc}"[:240],
            "witnesses": [],
        }
    return {
        "candidate_count": len(candidates),
        "eligible": witness is not None,
        "failure_counts": dict(sorted(failures.items())),
        "reason": None if witness is not None else "no_bounded_stable_settle",
        "witnesses": [] if witness is None else [witness],
    }


def _stack_provider(
    proxy: ProxyMesh,
    face_rows: tuple[tuple[float, np.ndarray, np.ndarray, float], ...],
    config: dict[str, Any],
) -> dict[str, Any]:
    witnesses: list[dict[str, Any]] = []
    normals: list[np.ndarray] = []
    duplicate_cosine = float(config["normal_duplicate_cosine"])
    proxy_center = np.mean(proxy.vertices, axis=0)
    plane_tolerance = max(
        1e-9,
        float(np.ptp(proxy.vertices, axis=0).max())
        * STACK_PROVIDER_PLANE_BAND_FRACTION,
    )
    for seed_area, normal, seed_origin, _ in face_rows:
        if any(float(normal @ previous) >= duplicate_cosine for previous in normals):
            continue
        patch_area = 0.0
        patch_origin_sum = np.zeros(3, dtype=np.float64)
        patch_vertices: list[np.ndarray] = []
        patch_face_count = 0
        for face in proxy.faces:
            triangle = proxy.vertices[face]
            cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = float(np.linalg.norm(cross))
            if length <= 1e-12:
                continue
            face_normal = cross / length
            face_origin = np.mean(triangle, axis=0)
            if float(face_normal @ (face_origin - proxy_center)) < 0.0:
                face_normal = -face_normal
            if float(face_normal @ normal) < duplicate_cosine:
                continue
            if (
                float(np.max(np.abs((triangle - seed_origin) @ normal)))
                > plane_tolerance
            ):
                continue
            area = 0.5 * length
            patch_area += area
            patch_origin_sum += area * face_origin
            patch_vertices.extend(triangle)
            patch_face_count += 1
        if patch_area <= 1e-12 or not patch_vertices:
            continue
        orientation = _quaternion_from_to(normal, (0.0, 0.0, 1.0))
        unique_vertices = np.unique(
            np.asarray(patch_vertices, dtype=np.float64), axis=0
        )
        oriented = unique_vertices @ _rotation_matrix(orientation).T
        local_extent = float(np.max(np.ptp(oriented[:, :2], axis=0)))
        normals.append(normal)
        witnesses.append(
            {
                "area_score_normalized": _record_float(patch_area),
                "contact_origin_normalized": _record_vector(
                    patch_origin_sum / patch_area
                ),
                "local_extent_normalized": _record_float(local_extent),
                "normal_object": _record_vector(normal),
                "orientation_quaternion_wxyz": list(orientation),
                "region_area_normalized": _record_float(patch_area),
                "region_face_count": patch_face_count,
                "region_normal_cosine_min": _record_float(duplicate_cosine),
                "region_plane_band_fraction": _record_float(
                    STACK_PROVIDER_PLANE_BAND_FRACTION
                ),
                "seed_face_area_normalized": _record_float(seed_area),
            }
        )
        if len(witnesses) >= int(config["witness_limit"]):
            break
    return {
        "eligible": bool(witnesses),
        "reason": None if witnesses else "no_accessible_convex_surface",
        "witnesses": witnesses,
    }


def evaluate_essential_tags(
    asset_id: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    config: dict[str, Any],
    general_only: bool = False,
) -> dict[str, Any]:
    """Evaluate the four broad tags for one decoded source object."""

    general, surface = build_general_rigid_bundle(asset_id, vertices, faces)
    stable_config = config["stable_standing"]
    proxy = build_lightweight_proxy(
        surface, vertex_limit=int(stable_config["proxy_vertex_limit"])
    )
    face_rows = _face_rows(proxy)
    if not face_rows:
        raise ContractError("lightweight collision proxy has no usable surface")
    if general_only:
        stable = {
            "candidate_count": 0,
            "eligible": False,
            "reason": "optional_tags_skipped_after_timeout",
            "witnesses": [],
        }
        can_contain = {
            "candidate_count": 0,
            "eligible": False,
            "reason": "optional_tags_skipped_after_timeout",
            "witnesses": [],
        }
        stack = {
            "eligible": False,
            "reason": "optional_tags_skipped_after_timeout",
            "witnesses": [],
        }
    else:
        stable = _stable_standing(proxy, face_rows, stable_config)
        stack = _stack_provider(proxy, face_rows, config["stack_provider"])
        try:
            cavity_rows = detect_canonical_top_cavities(asset_id, surface)
            can_contain = {
                "candidate_count": len(cavity_rows),
                "eligible": bool(cavity_rows),
                "reason": None if cavity_rows else "no_canonical_top_cavity",
                "witnesses": [row.record() for row in cavity_rows],
            }
        except (MemoryError, RuntimeError, ValueError) as exc:
            can_contain = {
                "candidate_count": 0,
                "eligible": False,
                "reason": f"cavity_detector_error:{type(exc).__name__}:{exc}"[:240],
                "witnesses": [],
            }
    return {
        "can_contain": can_contain,
        "general_object": {
            "eligible": True,
            "eligible_scale_bins": list(range(len(general["scale_rows"]))),
            "normalized_extent_xyz": general["normalized_extent_xyz"],
            "reason": None,
            "surface_equivalence_id": surface.surface_equivalence_id,
        },
        "general_record": general,
        "proxy": {
            "face_count": len(proxy.faces),
            "mode": "bounded_convex_hull_or_box_v1",
            "vertex_count": len(proxy.vertices),
        },
        "stable_standing": stable,
        "stack_provider": stack,
    }
