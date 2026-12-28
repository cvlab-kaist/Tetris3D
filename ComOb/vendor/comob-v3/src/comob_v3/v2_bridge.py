"""Narrow, read-only bridge to COMOB-v2 code and its materialized cache."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
from typing import Any, Iterable

import numpy as np

from comob_v2.pipeline import composition as v2_composition
from comob_v2.pipeline import composition_cache
from comob_v2.tags.general import SCALE_BINS

from .primitives import ApertureTag, ConditionalInfeasible, PrimitiveContractError


V2_ROOT = Path(__file__).resolve().parents[3] / "comob-v2"
DEFAULT_TAG_RESULTS = V2_ROOT / "outputs/tagging/redesign-production-100k-v2/tag-results.jsonl"
DEFAULT_ASSET_CACHE = V2_ROOT / "outputs/asset-cache"
PILOT_SCALE_INDEX = 4
PILOT_SCALE_M = float(SCALE_BINS[PILOT_SCALE_INDEX])
_STABLE_FALLBACK_CACHE: dict[str, tuple[float, float, float, float]] = {}


def hash_u64(*values: object) -> int:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big")


def scene_seed(
    base_seed: int,
    item_id: str,
    interaction: str,
    sample_index: int,
    attempt: int,
) -> int:
    return hash_u64(base_seed, item_id, interaction, sample_index, attempt, "comob-v3-scene-v1")


def select_pilot_inventory(
    *,
    tag_results: Path = DEFAULT_TAG_RESULTS,
    count: int = 100,
    seed: int = 20_260_819,
) -> tuple[v2_composition.InventoryRow, ...]:
    inventory = v2_composition.load_inventory(tag_results)
    if len(inventory) != 79_671:
        raise PrimitiveContractError(
            f"P1 expects the complete 79,671-row v2 inventory, got {len(inventory)}"
        )
    if not 1 <= count <= len(inventory):
        raise PrimitiveContractError("pilot inventory count is out of range")
    ranked = sorted(
        inventory,
        key=lambda row: (
            hash_u64(seed, row.item_id, "pilot-object-rank"),
            row.item_id.encode("utf-8"),
        ),
    )
    return tuple(ranked[:count])


def load_cached_asset(
    row: v2_composition.InventoryRow,
    *,
    cache_root: Path = DEFAULT_ASSET_CACHE,
) -> v2_composition.MaterializedAsset:
    arrays = composition_cache.load_cached_materialized_arrays(
        cache_root,
        item_id=row.item_id,
        asset_id=row.asset_id,
        surface_id=row.surface_id,
    )
    if arrays is None:
        raise PrimitiveContractError(f"input/cache_missing:{row.item_id}")
    return v2_composition.MaterializedAsset(
        v2_composition.ProxyMesh(arrays.proxy_vertices, arrays.proxy_faces),
        arrays.surface_vertices,
        arrays.surface_faces,
        v2_composition._exact_bounds_vertices(arrays.surface_vertices),
    )


def rotation_matrix(quaternion_wxyz: Iterable[float]) -> np.ndarray:
    return v2_composition._rotation_matrix(tuple(float(value) for value in quaternion_wxyz))


def quaternion_multiply(
    left: Iterable[float], right: Iterable[float]
) -> tuple[float, float, float, float]:
    return v2_composition._qmul(
        tuple(float(value) for value in left),
        tuple(float(value) for value in right),
    )


def uniform_quaternion(*values: object) -> tuple[float, float, float, float]:
    return v2_composition._uniform_quaternion(*values)


def quaternion_angle_degrees(left: Iterable[float], right: Iterable[float]) -> float:
    return v2_composition._quaternion_angle_degrees(left, right)


def rotated_bounds(
    vertices: np.ndarray,
    scale_m: float,
    quaternion_wxyz: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    rotated = np.asarray(vertices, dtype=np.float64) * scale_m @ rotation_matrix(quaternion_wxyz).T
    return np.min(rotated, axis=0), np.max(rotated, axis=0)


def stable_quaternion(
    row: v2_composition.InventoryRow,
    materialized: v2_composition.MaterializedAsset,
    *,
    witness_index: int | None = 0,
) -> tuple[tuple[float, float, float, float], str]:
    witnesses = row.record.get("stable_standing", {}).get("witnesses", ())
    if witnesses and witness_index is not None:
        witness = witnesses[witness_index % len(witnesses)]
        quaternion = tuple(float(value) for value in witness["final_quaternion_wxyz"])
        return quaternion, "v2_stable_standing_witness"

    cached_fallback = _STABLE_FALLBACK_CACHE.get(row.item_id)
    if cached_fallback is not None:
        return cached_fallback, "convex_hull_stable_pose_fallback"

    hull_points = (
        materialized.bounds_vertices
        if materialized.bounds_vertices is not None
        else materialized.surface_vertices
    )
    normalized = _convex_hull_support_quaternion(hull_points, item_id=row.item_id)
    _STABLE_FALLBACK_CACHE[row.item_id] = normalized  # type: ignore[assignment]
    return normalized, "convex_hull_support_face_fallback"  # type: ignore[return-value]


def _quaternion_align_vectors(
    source: np.ndarray, target: np.ndarray
) -> tuple[float, float, float, float]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source /= np.linalg.norm(source)
    target /= np.linalg.norm(target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot < -1.0 + 1e-12:
        basis = np.zeros(3, dtype=np.float64)
        basis[int(np.argmin(np.abs(source)))] = 1.0
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return (0.0, float(axis[0]), float(axis[1]), float(axis[2]))
    cross = np.cross(source, target)
    quaternion = np.asarray((1.0 + dot, cross[0], cross[1], cross[2]))
    quaternion /= np.linalg.norm(quaternion)
    return tuple(float(value) for value in quaternion)  # type: ignore[return-value]


def _convex_hull_support_quaternion(
    points: np.ndarray,
    *,
    item_id: str,
) -> tuple[float, float, float, float]:
    """Find the widest exact convex-hull support face without pose enumeration."""

    from scipy.spatial import ConvexHull, QhullError

    vertices = np.ascontiguousarray(points, dtype=np.float64)
    try:
        hull = ConvexHull(vertices)
    except (QhullError, ValueError) as exc:
        raise ConditionalInfeasible(
            f"proposal/conditional_infeasible:no_stable_pose:{item_id}"
        ) from exc

    faces = np.asarray(hull.simplices, dtype=np.int64).copy()
    normals = np.asarray(hull.equations[:, :3], dtype=np.float64)
    triangle_normals = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    reverse = np.einsum("ij,ij->i", triangle_normals, normals) < 0.0
    faces[reverse, 1], faces[reverse, 2] = (
        faces[reverse, 2].copy(),
        faces[reverse, 1].copy(),
    )

    # With outward-oriented triangles trimesh gives the same uniform-density
    # convex mass center that MuJoCo uses for the collision hull.
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, validate=False)
    center_mass = np.asarray(mesh.center_mass, dtype=np.float64)
    if center_mass.shape != (3,) or not np.isfinite(center_mass).all():
        raise ConditionalInfeasible(
            f"proposal/conditional_infeasible:no_stable_pose:{item_id}"
        )

    plane_groups: dict[tuple[float, ...], list[int]] = {}
    for face_index, equation in enumerate(np.asarray(hull.equations)):
        key = tuple(float(value) for value in np.round(equation, decimals=8))
        plane_groups.setdefault(key, []).append(face_index)

    candidates: list[tuple[float, float, tuple[float, float, float, float]]] = []
    for indices in plane_groups.values():
        normal = normals[indices[0]]
        face_vertices = vertices[np.unique(faces[indices].reshape(-1))]
        origin = face_vertices[0]
        projected_center = center_mass - normal * float(
            np.dot(center_mass - origin, normal)
        )
        basis_seed = np.zeros(3, dtype=np.float64)
        basis_seed[int(np.argmin(np.abs(normal)))] = 1.0
        axis_u = np.cross(normal, basis_seed)
        axis_u /= np.linalg.norm(axis_u)
        axis_v = np.cross(normal, axis_u)
        polygon_xy = np.column_stack((face_vertices @ axis_u, face_vertices @ axis_v))
        point_xy = np.asarray((projected_center @ axis_u, projected_center @ axis_v))
        try:
            support = ConvexHull(polygon_xy)
        except (QhullError, ValueError):
            continue
        signed = support.equations[:, :2] @ point_xy + support.equations[:, 2]
        if float(np.max(signed)) > 1e-9:
            continue
        margin = float(np.min(-signed))
        area = float(support.volume)
        quaternion = _quaternion_align_vectors(
            normal, np.asarray((0.0, 0.0, -1.0))
        )
        candidates.append((margin, area, quaternion))
    if not candidates:
        raise ConditionalInfeasible(
            f"proposal/conditional_infeasible:no_stable_pose:{item_id}"
        )
    # Largest interior edge margin is the most robust support; area and
    # quaternion provide deterministic tie breaks.
    return max(candidates, key=lambda row: (row[0], row[1], row[2]))[2]


def f64_be_bits(value: float) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise PrimitiveContractError("cavity witness cannot encode a non-finite value")
    return struct.pack(">d", value).hex()


def _inside_convex_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = point - polygon
    cross = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
    return bool(np.min(cross) >= -1e-12 or np.max(cross) <= 1e-12)


def cavity_witness(
    aperture: ApertureTag,
    *,
    source_bounds_physical: np.ndarray,
    scale_m: float = PILOT_SCALE_M,
    candidate_id: str = "primitive_cavity_00",
) -> dict[str, Any]:
    """Serialize a primitive aperture in v2's canonical normalized frame."""

    bounds = np.asarray(source_bounds_physical, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise PrimitiveContractError("source bounds for cavity witness must be 2x3")
    minimum_local = bounds[0] / scale_m
    maximum_local = bounds[1] / scale_m
    extent = float(np.max(maximum_local - minimum_local))
    if extent <= 0.0:
        raise PrimitiveContractError("cavity frame extent must be positive")
    polygon = np.asarray(aperture.polygon_xy, dtype=np.float64)
    mask = np.zeros((64, 64), dtype=bool)
    for row in range(64):
        for column in range(64):
            normalized = np.asarray(((column + 0.5) / 64.0, (row + 0.5) / 64.0))
            local_xy = minimum_local[:2] + normalized * extent
            physical_xy = local_xy * scale_m
            mask[row, column] = _inside_convex_polygon(physical_xy, polygon)
    rows, columns = np.nonzero(mask)
    if not len(rows):
        raise PrimitiveContractError("analytic aperture vanished on the v2 64x64 mask")
    center = np.mean(polygon, axis=0) / scale_m
    center_normalized = (center - minimum_local[:2]) / extent
    distances = (
        ((columns + 0.5) / 64.0 - center_normalized[0]) ** 2
        + ((rows + 0.5) / 64.0 - center_normalized[1]) ** 2
    )
    nearest = int(np.argmin(distances))
    floor = (aperture.floor_raise_m / scale_m - minimum_local[2]) / extent
    spill = (aperture.rim_height_m / scale_m - minimum_local[2]) / extent
    packed = np.packbits(mask.reshape(-1).astype(np.uint8), bitorder="little")
    return {
        "candidate_id": candidate_id,
        "frame": {
            "label": "canonical_pos_z",
            "basis_f64_be_bits": [
                f64_be_bits(value)
                for value in (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            ],
            "minimum_f64_be_bits": [f64_be_bits(value) for value in minimum_local],
            "extent_f64_be_bits": f64_be_bits(extent),
        },
        "opening_mask_hex": packed.tobytes().hex(),
        "center_cell_xy": [int(columns[nearest]), int(rows[nearest])],
        "floor_f64_be_bits": f64_be_bits(float(floor)),
        "spill_f64_be_bits": f64_be_bits(float(spill)),
        "aperture_inradius_f64_be_bits": f64_be_bits(
            aperture.inradius_m / (scale_m * extent)
        ),
        "provenance": "comob_v3_analytic_primitive_aperture_v1",
    }


def provider_witness(
    polygon_xyz_physical: Iterable[Iterable[float]],
    *,
    scale_m: float = PILOT_SCALE_M,
) -> dict[str, Any]:
    polygon = np.asarray(tuple(tuple(row) for row in polygon_xyz_physical), dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3:
        raise PrimitiveContractError("provider polygon is invalid")
    origin = np.mean(polygon, axis=0) / scale_m
    polygon_xy = polygon[:, :2]
    area = 0.5 * abs(
        float(
            np.dot(polygon_xy[:, 0], np.roll(polygon_xy[:, 1], -1))
            - np.dot(polygon_xy[:, 1], np.roll(polygon_xy[:, 0], -1))
        )
    )
    return {
        "candidate_id": "primitive_top_patch_00",
        "contact_origin_normalized": origin.tolist(),
        "normal_object": [0.0, 0.0, 1.0],
        "orientation_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "region_normal_cosine_min": 0.985,
        "region_plane_band_fraction": 0.002,
        "area_score_normalized": area / (scale_m * scale_m),
        "provenance": "comob_v3_analytic_primitive_top_patch_v1",
    }
