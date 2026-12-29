"""World-space primitive occlusion with analytic camera-ray intersections."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .config import (
    APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE,
    SyntheticOcclusionSpec,
)
from .rng import categorical, digest, uniform01


PRIMITIVE_KINDS = ("box", "sphere", "cylinder", "cone")
OCCLUDER_LINEAR_SCALE_MIN = 0.25
OCCLUDER_LINEAR_SCALE_MAX = 0.5
VISIBLE_CENTER_PIXEL_RADIUS = 1
VISIBLE_CENTER_DEPTH_TOLERANCE_M = 0.005
SIDECAR_SCHEMA = "pixal3d-amodal-primitive-centers-v2"
SIDECAR_ROOT_SCHEMA = "pixal3d-amodal-primitive-centers-root-v2"


@dataclass(frozen=True)
class Primitive:
    """One world-axis-aligned primitive centered near the target surface."""

    kind: str
    center_world: np.ndarray
    parameters: tuple[float, ...]
    target_volume_m3: float


@dataclass(frozen=True)
class SyntheticMaskResult:
    mask: np.ndarray
    primitive_depth: np.ndarray
    primitives: tuple[Primitive, ...]
    occluded_fraction: float
    remaining_fraction: float
    accepted: bool
    attempt: int | None


@dataclass(frozen=True)
class PrimitiveCenterSidecar:
    candidate_centers_world: np.ndarray
    aabb_min_world: np.ndarray
    aabb_max_world: np.ndarray
    mesh_sha256: str
    source_mesh: str
    voxel_size_m: float

    @property
    def aabb_volume_m3(self) -> float:
        extent = self.aabb_max_world - self.aabb_min_world
        return float(np.prod(np.maximum(extent, 0.0)))


def _float64_payload_sha256(value: np.ndarray) -> str:
    """Hash one portable little-endian float64 sidecar payload."""
    canonical = np.ascontiguousarray(np.asarray(value).astype("<f8", copy=False))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _finite_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite {shape}")
    return np.ascontiguousarray(array)


def sample_primitives(
    sidecar: PrimitiveCenterSidecar,
    *,
    sample_key: str,
    attempt: int,
    spec: SyntheticOcclusionSpec,
) -> tuple[Primitive, ...]:
    """Apply the paper's shape/volume formulas with equal shape probability."""
    centers = np.asarray(sidecar.candidate_centers_world, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) == 0:
        raise ValueError("primitive sidecar has no finite [P,3] centers")
    if not np.isfinite(centers).all():
        raise ValueError("primitive centers must be finite")
    object_volume = sidecar.aabb_volume_m3
    if not np.isfinite(object_volume) or object_volume <= 0:
        raise ValueError("target AABB volume must be positive")
    result: list[Primitive] = []
    for ordinal in range(spec.occluder_count):
        address = (sample_key, int(attempt), ordinal)
        kind = PRIMITIVE_KINDS[
            categorical(spec.seed, "primitive/kind", len(PRIMITIVE_KINDS), *address)
        ]
        center = centers[
            categorical(spec.seed, "primitive/center", len(centers), *address)
        ].copy()
        scale = OCCLUDER_LINEAR_SCALE_MIN + (
            OCCLUDER_LINEAR_SCALE_MAX - OCCLUDER_LINEAR_SCALE_MIN
        ) * uniform01(spec.seed, "primitive/scale", *address)
        volume = float(scale**3 * object_volume)
        if kind == "box":
            ratios = np.asarray(
                [
                    0.6
                    + 0.8
                    * uniform01(spec.seed, f"primitive/box-ratio-{axis}", *address)
                    for axis in "xyz"
                ],
                dtype=np.float64,
            )
            lengths = ratios * (volume / float(np.prod(ratios))) ** (1.0 / 3.0)
            parameters = tuple(float(value) for value in lengths)
        elif kind == "sphere":
            radius = (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0)
            parameters = (float(radius),)
        elif kind == "cylinder":
            aspect = 2.0 + 4.0 * uniform01(
                spec.seed, "primitive/cylinder-aspect", *address
            )
            radius = (volume / (2.0 * math.pi * aspect)) ** (1.0 / 3.0)
            parameters = (float(radius), float(2.0 * aspect * radius))
        else:
            aspect = 1.5 + 2.5 * uniform01(
                spec.seed, "primitive/cone-aspect", *address
            )
            radius = (3.0 * volume / (math.pi * aspect)) ** (1.0 / 3.0)
            parameters = (float(radius), float(aspect * radius))
        result.append(
            Primitive(
                kind=kind,
                center_world=np.ascontiguousarray(center),
                parameters=parameters,
                target_volume_m3=volume,
            )
        )
    return tuple(result)


def visible_surface_candidate_centers(
    sidecar: PrimitiveCenterSidecar,
    *,
    amodal_mask: np.ndarray,
    target_amodal_depth: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    pixel_radius: int = VISIBLE_CENTER_PIXEL_RADIUS,
    depth_tolerance_m: float = VISIBLE_CENTER_DEPTH_TOLERANCE_M,
) -> np.ndarray:
    """Keep only mesh samples that agree with the view's frontmost depth.

    The sidecar intentionally remains view-independent and may contain rear or
    self-occluded surface samples.  Synthetic occluder centers, however, must
    be selected only from the target surface visible in the current camera.
    Candidate points are projected with the same Blender/OpenGL convention as
    :func:`camera_rays_for_pixels` and matched against the amodal object depth.

    The returned array preserves sidecar order, so address-based sampling is
    deterministic after the view-specific filter.  An empty result is valid;
    the caller then uses the established complete-image fallback.
    """
    centers = np.asarray(sidecar.candidate_centers_world, dtype=np.float64)
    mask = np.asarray(amodal_mask)
    depth = np.asarray(target_amodal_depth, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
        raise ValueError("primitive centers must be finite [P,3]")
    if mask.ndim != 2 or mask.dtype != np.bool_ or depth.shape != mask.shape:
        raise ValueError("amodal mask/depth shape differs")
    if isinstance(pixel_radius, bool) or not isinstance(pixel_radius, int) or pixel_radius < 0:
        raise ValueError("visible-center pixel radius must be nonnegative")
    if (
        isinstance(depth_tolerance_m, bool)
        or not isinstance(depth_tolerance_m, (int, float))
        or not np.isfinite(depth_tolerance_m)
        or float(depth_tolerance_m) < 0
    ):
        raise ValueError("visible-center depth tolerance must be finite and nonnegative")
    if len(centers) == 0:
        return np.empty((0, 3), dtype=np.float64)

    k = _finite_array(intrinsics, (3, 3), "intrinsics")
    camera = _finite_array(cam2world, (4, 4), "cam2world")
    world_to_camera = np.linalg.inv(camera)
    centers_h = np.concatenate(
        [centers, np.ones((len(centers), 1), dtype=np.float64)], axis=1
    )
    camera_centers = centers_h @ world_to_camera.T
    planar_depth = -camera_centers[:, 2]
    positive = np.isfinite(planar_depth) & (planar_depth > 0)
    safe_depth = np.where(positive, planar_depth, 1.0)
    pixel_u = k[0, 0] * camera_centers[:, 0] / safe_depth + k[0, 2]
    pixel_v = k[1, 2] - k[1, 1] * camera_centers[:, 1] / safe_depth
    center_x = np.floor(pixel_u + 0.5).astype(np.int64)
    center_y = np.floor(pixel_v + 0.5).astype(np.int64)

    matched = np.zeros(len(centers), dtype=np.bool_)
    height, width = mask.shape
    tolerance = float(depth_tolerance_m)
    for offset_y in range(-pixel_radius, pixel_radius + 1):
        for offset_x in range(-pixel_radius, pixel_radius + 1):
            sample_x = center_x + offset_x
            sample_y = center_y + offset_y
            inside = (
                positive
                & (sample_x >= 0)
                & (sample_x < width)
                & (sample_y >= 0)
                & (sample_y < height)
            )
            if not bool(inside.any()):
                continue
            indices = np.nonzero(inside)[0]
            sampled_depth = depth[sample_y[indices], sample_x[indices]]
            sampled_support = mask[sample_y[indices], sample_x[indices]]
            depth_match = (
                sampled_support
                & np.isfinite(sampled_depth)
                & (sampled_depth > 0)
                & (np.abs(planar_depth[indices] - sampled_depth) <= tolerance)
            )
            matched[indices[depth_match]] = True
    return np.ascontiguousarray(centers[matched], dtype=np.float64)


def _positive_min(*values: np.ndarray) -> np.ndarray:
    stacked = np.stack(
        [np.where(np.isfinite(value) & (value > 0), value, np.inf) for value in values],
        axis=0,
    )
    return stacked.min(axis=0)


def _intersect_sphere(origin: np.ndarray, direction: np.ndarray, primitive: Primitive) -> np.ndarray:
    center = primitive.center_world
    radius = primitive.parameters[0]
    oc = origin - center
    b = np.einsum("ij,ij->i", direction, oc)
    c = np.einsum("ij,ij->i", oc, oc) - radius * radius
    discriminant = b * b - c
    root = np.sqrt(np.maximum(discriminant, 0.0))
    t0 = -b - root
    t1 = -b + root
    hit = _positive_min(t0, t1)
    return np.where(discriminant >= 0, hit, np.inf)


def _intersect_box(origin: np.ndarray, direction: np.ndarray, primitive: Primitive) -> np.ndarray:
    half = np.asarray(primitive.parameters, dtype=np.float64) / 2.0
    low = primitive.center_world - half
    high = primitive.center_world + half
    parallel = np.abs(direction) < 1e-12
    outside_parallel = parallel & ((origin < low) | (origin > high))
    safe_direction = np.where(parallel, 1.0, direction)
    t0 = (low - origin) / safe_direction
    t1 = (high - origin) / safe_direction
    t_near = np.where(parallel, -np.inf, np.minimum(t0, t1)).max(axis=1)
    t_far = np.where(parallel, np.inf, np.maximum(t0, t1)).min(axis=1)
    valid = (~outside_parallel.any(axis=1)) & (t_far >= np.maximum(t_near, 0.0))
    hit = np.where(t_near > 0, t_near, t_far)
    return np.where(valid & (hit > 0), hit, np.inf)


def _intersect_cylinder(origin: np.ndarray, direction: np.ndarray, primitive: Primitive) -> np.ndarray:
    radius, height = primitive.parameters
    local_o = origin - primitive.center_world
    a = direction[:, 0] ** 2 + direction[:, 1] ** 2
    b = 2.0 * (local_o[:, 0] * direction[:, 0] + local_o[:, 1] * direction[:, 1])
    c = local_o[:, 0] ** 2 + local_o[:, 1] ** 2 - radius**2
    disc = b * b - 4.0 * a * c
    safe_a = np.where(np.abs(a) > 1e-12, a, 1.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    side0 = (-b - root) / (2.0 * safe_a)
    side1 = (-b + root) / (2.0 * safe_a)
    z0 = local_o[:, 2] + side0 * direction[:, 2]
    z1 = local_o[:, 2] + side1 * direction[:, 2]
    side0 = np.where((disc >= 0) & (np.abs(z0) <= height / 2.0), side0, np.inf)
    side1 = np.where((disc >= 0) & (np.abs(z1) <= height / 2.0), side1, np.inf)
    safe_dz = np.where(np.abs(direction[:, 2]) > 1e-12, direction[:, 2], 1.0)
    cap0 = (-height / 2.0 - local_o[:, 2]) / safe_dz
    cap1 = (height / 2.0 - local_o[:, 2]) / safe_dz
    for cap in (cap0, cap1):
        x = local_o[:, 0] + cap * direction[:, 0]
        y = local_o[:, 1] + cap * direction[:, 1]
        cap[(np.abs(direction[:, 2]) <= 1e-12) | (x * x + y * y > radius**2)] = np.inf
    return _positive_min(side0, side1, cap0, cap1)


def _intersect_cone(origin: np.ndarray, direction: np.ndarray, primitive: Primitive) -> np.ndarray:
    """Intersect a +Z-apex, -Z-base finite cone and its circular base."""
    radius, height = primitive.parameters
    local_o = origin - primitive.center_world
    apex_z = height / 2.0
    k2 = (radius / height) ** 2
    q = apex_z - local_o[:, 2]
    a = direction[:, 0] ** 2 + direction[:, 1] ** 2 - k2 * direction[:, 2] ** 2
    b = 2.0 * (
        local_o[:, 0] * direction[:, 0]
        + local_o[:, 1] * direction[:, 1]
        + k2 * q * direction[:, 2]
    )
    c = local_o[:, 0] ** 2 + local_o[:, 1] ** 2 - k2 * q**2
    disc = b * b - 4.0 * a * c
    safe_a = np.where(np.abs(a) > 1e-12, a, 1.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    side0 = (-b - root) / (2.0 * safe_a)
    side1 = (-b + root) / (2.0 * safe_a)
    for side in (side0, side1):
        z = local_o[:, 2] + side * direction[:, 2]
        side[(disc < 0) | (z < -height / 2.0) | (z > height / 2.0)] = np.inf
    safe_dz = np.where(np.abs(direction[:, 2]) > 1e-12, direction[:, 2], 1.0)
    base = (-height / 2.0 - local_o[:, 2]) / safe_dz
    x = local_o[:, 0] + base * direction[:, 0]
    y = local_o[:, 1] + base * direction[:, 1]
    base[(np.abs(direction[:, 2]) <= 1e-12) | (x * x + y * y > radius**2)] = np.inf
    return _positive_min(side0, side1, base)


def intersect_primitive_rays(
    origins_world: np.ndarray,
    directions_world: np.ndarray,
    primitive: Primitive,
) -> np.ndarray:
    origin = np.asarray(origins_world, dtype=np.float64)
    direction = np.asarray(directions_world, dtype=np.float64)
    if origin.shape != direction.shape or origin.ndim != 2 or origin.shape[1] != 3:
        raise ValueError("ray origins/directions must be [N,3]")
    norms = np.linalg.norm(direction, axis=1)
    if not np.isfinite(origin).all() or not np.isfinite(direction).all() or np.any(norms <= 0):
        raise ValueError("rays must be finite with nonzero directions")
    direction = direction / norms[:, None]
    if primitive.kind == "sphere":
        return _intersect_sphere(origin, direction, primitive)
    if primitive.kind == "box":
        return _intersect_box(origin, direction, primitive)
    if primitive.kind == "cylinder":
        return _intersect_cylinder(origin, direction, primitive)
    if primitive.kind == "cone":
        return _intersect_cone(origin, direction, primitive)
    raise ValueError(f"unknown primitive kind: {primitive.kind}")


def camera_rays_for_pixels(
    pixel_uv: np.ndarray,
    *,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Blender-camera rays for `(column,row)` source pixel centers."""
    pixels = np.asarray(pixel_uv, dtype=np.float64)
    k = _finite_array(intrinsics, (3, 3), "intrinsics")
    camera = _finite_array(cam2world, (4, 4), "cam2world")
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("pixel_uv must be finite [N,2]")
    camera_directions = np.stack(
        [
            (pixels[:, 0] - k[0, 2]) / k[0, 0],
            -(pixels[:, 1] - k[1, 2]) / k[1, 1],
            -np.ones(len(pixels), dtype=np.float64),
        ],
        axis=1,
    )
    world_directions = camera_directions @ camera[:3, :3].T
    world_directions /= np.linalg.norm(world_directions, axis=1, keepdims=True)
    origins = np.broadcast_to(camera[:3, 3], world_directions.shape).copy()
    return np.ascontiguousarray(origins), np.ascontiguousarray(world_directions)


def render_primitive_depth(
    *,
    height: int,
    width: int,
    target_mask: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    primitives: Sequence[Primitive],
) -> np.ndarray:
    """Render nearest primitive planar camera-Z only on target-mask pixels."""
    mask = np.asarray(target_mask)
    if mask.shape != (height, width) or mask.dtype != np.bool_:
        raise ValueError("target_mask must be bool [H,W]")
    rows, columns = np.nonzero(mask)
    output = np.full((height, width), np.inf, dtype=np.float64)
    if len(rows) == 0:
        return output
    pixels = np.stack([columns.astype(np.float64), rows.astype(np.float64)], axis=1)
    origins, directions = camera_rays_for_pixels(
        pixels, intrinsics=intrinsics, cam2world=cam2world
    )
    nearest_t = np.full(len(rows), np.inf, dtype=np.float64)
    for primitive in primitives:
        nearest_t = np.minimum(
            nearest_t,
            intersect_primitive_rays(origins, directions, primitive),
        )
    finite_hit = np.isfinite(nearest_t)
    safe_t = np.where(finite_hit, nearest_t, 0.0)
    hit = origins + safe_t[:, None] * directions
    world_to_camera = np.linalg.inv(_finite_array(cam2world, (4, 4), "cam2world"))
    hit_h = np.concatenate([hit, np.ones((len(hit), 1), dtype=np.float64)], axis=1)
    planar = -(hit_h @ world_to_camera.T)[:, 2]
    planar[~finite_hit | (planar <= 0)] = np.inf
    output[rows, columns] = planar
    return np.ascontiguousarray(output)


def generate_synthetic_mask(
    *,
    amodal_mask: np.ndarray,
    target_amodal_depth: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    sidecar: PrimitiveCenterSidecar,
    sample_key: str,
    spec: SyntheticOcclusionSpec,
) -> SyntheticMaskResult:
    """Try bounded deterministic candidates; fallback is an empty complete mask."""
    mask = np.asarray(amodal_mask)
    target_depth = np.asarray(target_amodal_depth, dtype=np.float64)
    if mask.ndim != 2 or mask.dtype != np.bool_ or target_depth.shape != mask.shape:
        raise ValueError("amodal mask/depth shape differs")
    amodal_count = int(mask.sum())
    if amodal_count <= 0:
        raise ValueError("amodal target is empty")
    empty_depth = np.full(mask.shape, np.inf, dtype=np.float64)
    empty = np.zeros_like(mask)
    visible_centers = visible_surface_candidate_centers(
        sidecar,
        amodal_mask=mask,
        target_amodal_depth=target_depth,
        intrinsics=intrinsics,
        cam2world=cam2world,
    )
    if len(visible_centers) == 0:
        return SyntheticMaskResult(
            mask=empty,
            primitive_depth=empty_depth,
            primitives=(),
            occluded_fraction=0.0,
            remaining_fraction=1.0,
            accepted=False,
            attempt=None,
        )
    visible_sidecar = PrimitiveCenterSidecar(
        candidate_centers_world=visible_centers,
        aabb_min_world=sidecar.aabb_min_world,
        aabb_max_world=sidecar.aabb_max_world,
        mesh_sha256=sidecar.mesh_sha256,
        source_mesh=sidecar.source_mesh,
        voxel_size_m=sidecar.voxel_size_m,
    )
    for attempt in range(spec.max_candidates):
        primitives = sample_primitives(
            visible_sidecar, sample_key=sample_key, attempt=attempt, spec=spec
        )
        primitive_depth = render_primitive_depth(
            height=mask.shape[0],
            width=mask.shape[1],
            target_mask=mask,
            intrinsics=intrinsics,
            cam2world=cam2world,
            primitives=primitives,
        )
        synthetic = (
            mask
            & np.isfinite(target_depth)
            & (target_depth > 0)
            & np.isfinite(primitive_depth)
            & (primitive_depth < target_depth - spec.depth_epsilon_m)
        )
        occluded = int(synthetic.sum())
        remaining = amodal_count - occluded
        occluded_fraction = occluded / amodal_count
        remaining_fraction = remaining / amodal_count
        coverage_range = (
            APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE
            if spec.occluded_fraction_range is None
            else spec.occluded_fraction_range
        )
        coverage_ok = coverage_range[0] <= occluded_fraction <= coverage_range[1]
        if (
            occluded > 0
            and remaining >= spec.minimum_visible_pixels
            and remaining_fraction >= spec.minimum_remaining_fraction
            and coverage_ok
        ):
            return SyntheticMaskResult(
                mask=np.ascontiguousarray(synthetic),
                primitive_depth=np.ascontiguousarray(primitive_depth),
                primitives=primitives,
                occluded_fraction=float(occluded_fraction),
                remaining_fraction=float(remaining_fraction),
                accepted=True,
                attempt=attempt,
            )
    return SyntheticMaskResult(
        mask=empty,
        primitive_depth=empty_depth,
        primitives=(),
        occluded_fraction=0.0,
        remaining_fraction=1.0,
        accepted=False,
        attempt=None,
    )


def generate_front_assumed_synthetic_mask(
    *,
    amodal_mask: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    sidecar: PrimitiveCenterSidecar,
    sample_key: str,
    spec: SyntheticOcclusionSpec,
) -> SyntheticMaskResult:
    """Render a primitive mask while treating every primitive hit as nearer."""
    mask = np.asarray(amodal_mask)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("amodal_mask must be bool [H,W]")
    amodal_count = int(mask.sum())
    if amodal_count <= 0:
        raise ValueError("amodal target is empty")
    empty_depth = np.full(mask.shape, np.inf, dtype=np.float64)
    empty = np.zeros_like(mask)
    for attempt in range(spec.max_candidates):
        primitives = sample_primitives(
            sidecar, sample_key=sample_key, attempt=attempt, spec=spec
        )
        primitive_depth = render_primitive_depth(
            height=mask.shape[0],
            width=mask.shape[1],
            target_mask=mask,
            intrinsics=intrinsics,
            cam2world=cam2world,
            primitives=primitives,
        )
        synthetic = np.ascontiguousarray(mask & np.isfinite(primitive_depth))
        occluded = int(synthetic.sum())
        remaining = amodal_count - occluded
        occluded_fraction = occluded / amodal_count
        remaining_fraction = remaining / amodal_count
        coverage_range = (
            APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE
            if spec.occluded_fraction_range is None
            else spec.occluded_fraction_range
        )
        if (
            occluded > 0
            and coverage_range[0] <= occluded_fraction <= coverage_range[1]
            and remaining >= spec.minimum_visible_pixels
            and remaining_fraction >= spec.minimum_remaining_fraction
        ):
            return SyntheticMaskResult(
                mask=synthetic,
                primitive_depth=np.ascontiguousarray(primitive_depth),
                primitives=primitives,
                occluded_fraction=float(occluded_fraction),
                remaining_fraction=float(remaining_fraction),
                accepted=True,
                attempt=attempt,
            )
    return SyntheticMaskResult(
        mask=empty,
        primitive_depth=empty_depth,
        primitives=(),
        occluded_fraction=0.0,
        remaining_fraction=1.0,
        accepted=False,
        attempt=None,
    )


def load_center_sidecar(path: str | Path) -> PrimitiveCenterSidecar:
    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        required = {
            "candidate_centers_world",
            "aabb_min_world",
            "aabb_max_world",
            "metadata_json_utf8",
        }
        if set(archive.files) != required:
            raise ValueError("primitive sidecar schema differs")
        metadata = json.loads(bytes(archive["metadata_json_utf8"]).decode("utf-8"))
        if metadata.get("schema_version") != SIDECAR_SCHEMA:
            raise ValueError("primitive sidecar version differs")
        centers = np.ascontiguousarray(
            archive["candidate_centers_world"], dtype=np.float64
        )
        aabb_min = np.ascontiguousarray(archive["aabb_min_world"], dtype=np.float64)
        aabb_max = np.ascontiguousarray(archive["aabb_max_world"], dtype=np.float64)
        if (
            centers.ndim != 2
            or centers.shape[1] != 3
            or len(centers) == 0
            or aabb_min.shape != (3,)
            or aabb_max.shape != (3,)
            or not np.isfinite(centers).all()
            or not np.isfinite(aabb_min).all()
            or not np.isfinite(aabb_max).all()
            or int(metadata.get("candidate_count", -1)) != len(centers)
            or metadata.get("candidate_centers_world_fp64_le_sha256")
            != _float64_payload_sha256(centers)
            or metadata.get("aabb_min_world_fp64_le_sha256")
            != _float64_payload_sha256(aabb_min)
            or metadata.get("aabb_max_world_fp64_le_sha256")
            != _float64_payload_sha256(aabb_max)
        ):
            raise ValueError("primitive sidecar world-coordinate payload differs")
        return PrimitiveCenterSidecar(
            candidate_centers_world=centers,
            aabb_min_world=aabb_min,
            aabb_max_world=aabb_max,
            mesh_sha256=str(metadata["mesh_sha256"]),
            source_mesh=str(metadata["source_mesh"]),
            voxel_size_m=float(metadata["voxel_size_m"]),
        )


def build_center_sidecar(
    mesh_path: str | Path,
    output_path: str | Path,
    *,
    source_mesh: str,
    sample_count: int = 100_000,
    voxel_size_m: float = 0.1,
    seed: int = 20260818,
) -> PrimitiveCenterSidecar:
    """Materialize deterministic area-weighted surface candidates.

    This explicit preprocessing helper is never called from a DataLoader
    worker, avoiding GLB parsing and output races during training.
    """
    import trimesh

    path = Path(mesh_path).resolve(strict=True)
    mesh_bytes = path.read_bytes()
    mesh_sha = hashlib.sha256(mesh_bytes).hexdigest()
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.to_geometry()
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"mesh has no triangle geometry: {path}")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2.0
    if not np.isfinite(vertices).all() or float(areas.sum()) <= 0:
        raise ValueError("mesh geometry is invalid")
    rng_seed = int.from_bytes(digest(seed, "primitive-sidecar", source_mesh, mesh_sha)[:8], "big")
    rng = np.random.default_rng(rng_seed)
    triangle_ids = rng.choice(len(faces), size=int(sample_count), p=areas / areas.sum())
    u = rng.random(int(sample_count))
    v = rng.random(int(sample_count))
    reflected = u + v > 1.0
    u[reflected] = 1.0 - u[reflected]
    v[reflected] = 1.0 - v[reflected]
    selected = triangles[triangle_ids]
    points = selected[:, 0] + u[:, None] * (selected[:, 1] - selected[:, 0]) + v[:, None] * (selected[:, 2] - selected[:, 0])
    voxel_keys = np.floor(points / float(voxel_size_m)).astype(np.int64)
    _, first = np.unique(voxel_keys, axis=0, return_index=True)
    centers = np.ascontiguousarray(points[np.sort(first)], dtype=np.float64)
    sidecar = PrimitiveCenterSidecar(
        candidate_centers_world=centers,
        aabb_min_world=np.ascontiguousarray(vertices.min(axis=0)),
        aabb_max_world=np.ascontiguousarray(vertices.max(axis=0)),
        mesh_sha256=mesh_sha,
        source_mesh=source_mesh,
        voxel_size_m=float(voxel_size_m),
    )
    metadata = {
        "schema_version": SIDECAR_SCHEMA,
        "mesh_sha256": mesh_sha,
        "source_mesh": source_mesh,
        "sample_count": int(sample_count),
        "candidate_count": int(len(centers)),
        "candidate_centers_world_fp64_le_sha256": _float64_payload_sha256(
            sidecar.candidate_centers_world
        ),
        "aabb_min_world_fp64_le_sha256": _float64_payload_sha256(
            sidecar.aabb_min_world
        ),
        "aabb_max_world_fp64_le_sha256": _float64_payload_sha256(
            sidecar.aabb_max_world
        ),
        "voxel_size_m": float(voxel_size_m),
        "seed": int(seed),
        "numpy_version": np.__version__,
    }
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".npz",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(
                handle,
                candidate_centers_world=sidecar.candidate_centers_world,
                aabb_min_world=sidecar.aabb_min_world,
                aabb_max_world=sidecar.aabb_max_world,
                metadata_json_utf8=np.frombuffer(payload, dtype=np.uint8),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    return sidecar


__all__ = [
    "OCCLUDER_LINEAR_SCALE_MAX",
    "OCCLUDER_LINEAR_SCALE_MIN",
    "PRIMITIVE_KINDS",
    "Primitive",
    "PrimitiveCenterSidecar",
    "SIDECAR_ROOT_SCHEMA",
    "SyntheticMaskResult",
    "VISIBLE_CENTER_DEPTH_TOLERANCE_M",
    "VISIBLE_CENTER_PIXEL_RADIUS",
    "build_center_sidecar",
    "camera_rays_for_pixels",
    "generate_synthetic_mask",
    "generate_front_assumed_synthetic_mask",
    "intersect_primitive_rays",
    "load_center_sidecar",
    "render_primitive_depth",
    "sample_primitives",
    "visible_surface_candidate_centers",
]
