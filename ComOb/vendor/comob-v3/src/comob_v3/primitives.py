"""Parameterized static primitive scaffolds with analytic geometry tags.

The viewer mesh and the physics representation are deliberately separate.
Concave containers keep an open cavity by using several convex collision
parts instead of letting MuJoCo convexify the whole render mesh.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable

import numpy as np
import trimesh


CATALOG = (
    "box",
    "plank",
    "cylinder",
    "cone",
    "sphere",
    "wedge",
    "tube",
    "torus",
    "cup",
    "open_bin",
    "poly_bin",
    "bowl",
)
STANDABLE_KINDS = frozenset(
    {"box", "plank", "cylinder", "cone", "wedge", "tube", "cup", "open_bin", "poly_bin", "bowl"}
)
CONTAINABLE_KINDS = frozenset({"tube", "cup", "open_bin", "poly_bin", "bowl"})


class PrimitiveContractError(ValueError):
    """Raised when generated geometry disagrees with its analytic contract."""


class ConditionalInfeasible(PrimitiveContractError):
    """Raised when the object bounds cannot satisfy a requested scaffold."""


def _finite(values: Iterable[float], *, count: int, label: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != count or not all(math.isfinite(value) for value in result):
        raise PrimitiveContractError(f"{label} must contain {count} finite values")
    return result


@dataclass(frozen=True, slots=True)
class ObjectBounds:
    """Exact local-space bounds used to condition one primitive proposal."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]

    def __post_init__(self) -> None:
        minimum_values = _finite(self.minimum, count=3, label="bounds minimum")
        maximum_values = _finite(self.maximum, count=3, label="bounds maximum")
        object.__setattr__(self, "minimum", minimum_values)
        object.__setattr__(self, "maximum", maximum_values)
        minimum = np.asarray(minimum_values)
        maximum = np.asarray(maximum_values)
        if np.any(maximum <= minimum):
            raise PrimitiveContractError("object bounds must have three positive extents")

    @classmethod
    def from_vertices(cls, vertices: np.ndarray) -> "ObjectBounds":
        points = np.asarray(vertices, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise PrimitiveContractError("bounds vertices must be a non-empty Nx3 array")
        if not np.isfinite(points).all():
            raise PrimitiveContractError("bounds vertices contain non-finite coordinates")
        return cls(tuple(np.min(points, axis=0)), tuple(np.max(points, axis=0)))

    @property
    def extents(self) -> np.ndarray:
        return np.asarray(self.maximum) - np.asarray(self.minimum)

    @property
    def maximum_extent(self) -> float:
        return float(np.max(self.extents))

    @property
    def footprint_diagonal(self) -> float:
        return float(np.linalg.norm(self.extents[:2]))

    def as_json(self) -> dict[str, list[float]]:
        return {"minimum": list(self.minimum), "maximum": list(self.maximum)}


@dataclass(frozen=True, slots=True)
class TopPatch:
    polygon_xyz: tuple[tuple[float, float, float], ...]
    normal_xyz: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.polygon_xyz) < 3:
            raise PrimitiveContractError("top patch needs at least three vertices")
        points = np.asarray(self.polygon_xyz, dtype=np.float64)
        if points.shape != (len(self.polygon_xyz), 3) or not np.isfinite(points).all():
            raise PrimitiveContractError("top patch polygon is invalid")
        normal = np.asarray(_finite(self.normal_xyz, count=3, label="top patch normal"))
        if abs(float(np.linalg.norm(normal)) - 1.0) > 1e-8:
            raise PrimitiveContractError("top patch normal must be unit length")

    @property
    def height(self) -> float:
        return float(np.mean(np.asarray(self.polygon_xyz)[:, 2]))

    def as_json(self) -> dict[str, Any]:
        return {
            "polygon_xyz_m": [list(row) for row in self.polygon_xyz],
            "normal_xyz": list(self.normal_xyz),
            "height_m": self.height,
        }


@dataclass(frozen=True, slots=True)
class ApertureTag:
    shape: str
    polygon_xy: tuple[tuple[float, float], ...]
    inradius_m: float
    floor_raise_m: float
    rim_height_m: float

    def __post_init__(self) -> None:
        if self.shape not in {"circle", "rectangle", "regular_polygon", "bowl"}:
            raise PrimitiveContractError("unknown aperture shape")
        points = np.asarray(self.polygon_xy, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise PrimitiveContractError("aperture polygon must be Nx2 with N>=3")
        if not np.isfinite(points).all() or self.inradius_m <= 0.0:
            raise PrimitiveContractError("aperture geometry is invalid")
        if not 0.0 <= self.floor_raise_m < self.rim_height_m:
            raise PrimitiveContractError("aperture floor must be below its rim")

    @property
    def effective_depth_m(self) -> float:
        return self.rim_height_m - self.floor_raise_m

    def as_json(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "polygon_xy_m": [list(row) for row in self.polygon_xy],
            "inradius_m": self.inradius_m,
            "floor_raise_m": self.floor_raise_m,
            "rim_height_m": self.rim_height_m,
            "effective_depth_m": self.effective_depth_m,
        }


@dataclass(frozen=True, slots=True)
class AnalyticTag:
    stable_quaternion_wxyz: tuple[float, float, float, float]
    ground_footprint_xy: tuple[tuple[float, float], ...]
    standable: bool
    containable: bool
    top_patch: TopPatch | None = None
    aperture: ApertureTag | None = None

    def __post_init__(self) -> None:
        quaternion = _finite(
            self.stable_quaternion_wxyz, count=4, label="stable quaternion"
        )
        if abs(sum(value * value for value in quaternion) - 1.0) > 1e-8:
            raise PrimitiveContractError("stable quaternion must be normalized")
        footprint = np.asarray(self.ground_footprint_xy, dtype=np.float64)
        if footprint.ndim != 2 or footprint.shape[1] != 2 or len(footprint) < 3:
            raise PrimitiveContractError("ground footprint must be an Nx2 polygon")
        if self.containable != (self.aperture is not None):
            raise PrimitiveContractError("containable flag and aperture tag disagree")

    def as_json(self) -> dict[str, Any]:
        return {
            "stable_quaternion_wxyz": list(self.stable_quaternion_wxyz),
            "ground_footprint_xy_m": [list(row) for row in self.ground_footprint_xy],
            "standable": self.standable,
            "containable": self.containable,
            "top_patch": None if self.top_patch is None else self.top_patch.as_json(),
            "aperture": None if self.aperture is None else self.aperture.as_json(),
        }


@dataclass(slots=True)
class PrimitiveInstance:
    kind: str
    render_mesh: trimesh.Trimesh
    collision_parts: tuple[trimesh.Trimesh, ...]
    parameters: dict[str, Any]
    tag: AnalyticTag
    static_scaffold: bool = True

    def validate(self) -> None:
        if self.kind not in CATALOG:
            raise PrimitiveContractError(f"unknown primitive kind: {self.kind}")
        if not self.static_scaffold:
            raise PrimitiveContractError("v3 primitives must be static scaffolds")
        if not len(self.render_mesh.vertices) or not len(self.render_mesh.faces):
            raise PrimitiveContractError("render mesh is empty")
        if not self.collision_parts:
            raise PrimitiveContractError("primitive has no collision parts")
        render_minimum = np.asarray(self.render_mesh.bounds[0], dtype=np.float64)
        if abs(float(render_minimum[2])) > 1e-8:
            raise PrimitiveContractError(
                f"primitive is not grounded: minimum z={render_minimum[2]:.9g}"
            )
        for index, part in enumerate(self.collision_parts):
            if not len(part.vertices) or not len(part.faces):
                raise PrimitiveContractError(f"collision part {index} is empty")
            minimum_z = float(part.bounds[0, 2])
            if minimum_z < -1e-8:
                raise PrimitiveContractError(
                    f"collision part {index} penetrates floor: {minimum_z:.9g}"
                )
        if self.tag.containable:
            assert self.tag.aperture is not None
            aperture = self.tag.aperture
            expected = aperture.rim_height_m - aperture.floor_raise_m
            if not math.isclose(
                expected, aperture.effective_depth_m, rel_tol=0.0, abs_tol=1e-12
            ):
                raise PrimitiveContractError("effective depth contract is inconsistent")
            render_maximum_z = float(self.render_mesh.bounds[1, 2])
            if not math.isclose(
                aperture.rim_height_m, render_maximum_z, rel_tol=0.0, abs_tol=2e-6
            ):
                raise PrimitiveContractError("aperture rim and render mesh disagree")

    @property
    def bounds(self) -> ObjectBounds:
        return ObjectBounds(
            tuple(float(value) for value in self.render_mesh.bounds[0]),
            tuple(float(value) for value in self.render_mesh.bounds[1]),
        )

    def as_json(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": "comob-v3-primitive-v1",
            "kind": self.kind,
            "static_scaffold": self.static_scaffold,
            "parameters": self.parameters,
            "bounds": self.bounds.as_json(),
            "render_vertices": int(len(self.render_mesh.vertices)),
            "render_faces": int(len(self.render_mesh.faces)),
            "collision_part_count": len(self.collision_parts),
            "tag": self.tag.as_json(),
        }


def _box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def _regular_polygon(radius: float, sections: int, phase: float = 0.0) -> tuple[tuple[float, float], ...]:
    return tuple(
        (
            float(radius * math.cos(phase + 2.0 * math.pi * index / sections)),
            float(radius * math.sin(phase + 2.0 * math.pi * index / sections)),
        )
        for index in range(sections)
    )


def _rectangle(width: float, depth: float) -> tuple[tuple[float, float], ...]:
    return (
        (-width / 2.0, -depth / 2.0),
        (width / 2.0, -depth / 2.0),
        (width / 2.0, depth / 2.0),
        (-width / 2.0, depth / 2.0),
    )


def _patch(polygon_xy: tuple[tuple[float, float], ...], z: float, normal=(0.0, 0.0, 1.0)) -> TopPatch:
    return TopPatch(tuple((x, y, float(z)) for x, y in polygon_xy), tuple(normal))


def _tag(
    footprint: tuple[tuple[float, float], ...],
    *,
    standable: bool,
    top_patch: TopPatch | None = None,
    aperture: ApertureTag | None = None,
) -> AnalyticTag:
    return AnalyticTag((1.0, 0.0, 0.0, 0.0), footprint, standable, aperture is not None, top_patch, aperture)


def _colored(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.visual.vertex_colors = np.tile(np.asarray((104, 154, 205, 255), dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def _finish(
    kind: str,
    render: trimesh.Trimesh,
    collision_parts: Iterable[trimesh.Trimesh],
    parameters: dict[str, Any],
    tag: AnalyticTag,
) -> PrimitiveInstance:
    parts = tuple(collision_parts)
    minimum_z = min(
        [float(render.bounds[0, 2])] + [float(part.bounds[0, 2]) for part in parts]
    )
    shift = -minimum_z
    if abs(shift) > 0.0:
        render.apply_translation((0.0, 0.0, shift))
        for part in parts:
            part.apply_translation((0.0, 0.0, shift))
        top_patch = tag.top_patch
        if top_patch is not None:
            top_patch = TopPatch(
                tuple((x, y, z + shift) for x, y, z in top_patch.polygon_xyz),
                top_patch.normal_xyz,
            )
        aperture = tag.aperture
        if aperture is not None:
            aperture = ApertureTag(
                aperture.shape,
                aperture.polygon_xy,
                aperture.inradius_m,
                aperture.floor_raise_m + shift,
                aperture.rim_height_m + shift,
            )
        tag = AnalyticTag(
            tag.stable_quaternion_wxyz,
            tag.ground_footprint_xy,
            tag.standable,
            aperture is not None,
            top_patch,
            aperture,
        )
    instance = PrimitiveInstance(kind, _colored(render), parts, parameters, tag)
    instance.validate()
    return instance


def _condition_scale(bounds: ObjectBounds | None) -> float | None:
    return None if bounds is None else bounds.maximum_extent


def _bounded(value: float, object_scale: float | None, *, label: str) -> float:
    if object_scale is None:
        return float(value)
    low = math.nextafter(0.5 * object_scale, math.inf)
    high = math.nextafter(2.0 * object_scale, -math.inf)
    if value > high * 1.02:
        raise ConditionalInfeasible(f"{label} exceeds strict size-ratio envelope")
    return float(np.clip(value, low, high))


def _wall_ring_parts(r_out: float, wall: float, height: float, sections: int = 16) -> tuple[trimesh.Trimesh, ...]:
    radius = r_out - wall / 2.0
    chord = 2.0 * radius * math.tan(math.pi / sections) + wall
    result = []
    for index in range(sections):
        angle = 2.0 * math.pi * index / sections
        part = _box((wall, chord, height), (radius, 0.0, height / 2.0))
        part.apply_transform(trimesh.transformations.rotation_matrix(angle, (0.0, 0.0, 1.0)))
        result.append(part)
    return tuple(result)


def _sample_floor(rng: np.random.Generator, height: float, *, allow_ground: bool) -> float:
    if allow_ground and rng.random() < 0.25:
        return 0.0
    return float(rng.uniform(0.06, 0.45) * height)


def _container_dimensions(
    rng: np.random.Generator,
    bounds: ObjectBounds | None,
    *,
    circular: bool,
) -> tuple[float, float, float, float]:
    object_scale = _condition_scale(bounds)
    if bounds is None:
        inner_x = float(rng.uniform(0.24, 0.82))
        inner_y = inner_x if circular else float(rng.uniform(0.24, 0.82))
        height = float(rng.uniform(0.28, 0.95))
    else:
        # Use the 3-D hull diagonal as an orientation-invariant envelope.
        # Contained objects are released in full SO(3) and may rotate further
        # while settling; an aperture fitted only to the initial XY AABB can
        # become a wall penetration after that physically valid rotation.
        margin = float(rng.uniform(1.01, 1.05))
        diameter = float(np.linalg.norm(bounds.extents) * margin)
        inner_x = inner_y = diameter
        height = float(max(bounds.extents[2] * rng.uniform(0.72, 1.05), 0.56 * object_scale))
    wall_fraction = (0.025, 0.045) if bounds is not None else (0.045, 0.09)
    wall = float(max(0.008, min(inner_x, inner_y) * rng.uniform(*wall_fraction)))
    outer_max = max(inner_x + 2.0 * wall, inner_y + 2.0 * wall, height)
    if object_scale is not None:
        _bounded(outer_max, object_scale, label="container")
    return inner_x, inner_y, height, wall


def _make_box(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    if bounds is not None and interaction == "stacking":
        margin = float(rng.uniform(1.10, 1.28))
        w, d = bounds.extents[:2] * margin
        h = object_scale * rng.uniform(0.50, 1.15)
    elif bounds is not None and interaction == "leaning":
        w = object_scale * rng.uniform(0.40, 0.68)
        d = object_scale * rng.uniform(1.18, 1.38)
        h = max(bounds.extents[2] * rng.uniform(1.18, 1.38), object_scale * 0.95)
    else:
        base = 1.0 if object_scale is None else object_scale
        w, d, h = rng.uniform(0.3, 1.4, 3) if bounds is None else rng.uniform(0.62, 1.35, 3) * base
    maximum = _bounded(float(max(w, d, h)), object_scale, label="box")
    if max(w, d, h) != maximum:
        factor = maximum / max(w, d, h)
        w, d, h = w * factor, d * factor, h * factor
    render = _box((float(w), float(d), float(h)), (0.0, 0.0, float(h) / 2.0))
    footprint = _rectangle(float(w), float(d))
    return _finish("box", render, (render.copy(),), {"width_m": float(w), "depth_m": float(d), "height_m": float(h)}, _tag(footprint, standable=True, top_patch=_patch(footprint, float(h))))


def _make_plank(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    if bounds is None:
        w = float(rng.uniform(0.6, 1.6)); d = float(rng.uniform(0.25, 0.7)); h = float(rng.uniform(0.02, 0.08))
    else:
        w = float(max(bounds.extents[0] * rng.uniform(1.10, 1.30), 0.75 * object_scale))
        d = float(max(bounds.extents[1] * rng.uniform(1.10, 1.30), 0.55 * object_scale))
        h = float(object_scale * rng.uniform(0.06, 0.14))
        maximum = _bounded(max(w, d), object_scale, label="plank")
        if max(w, d) != maximum:
            factor = maximum / max(w, d); w *= factor; d *= factor
    render = _box((w, d, h), (0.0, 0.0, h / 2.0))
    footprint = _rectangle(w, d)
    return _finish("plank", render, (render.copy(),), {"width_m": w, "depth_m": d, "height_m": h}, _tag(footprint, standable=True, top_patch=_patch(footprint, h)))


def _make_cylinder(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    if bounds is None:
        radius = float(rng.uniform(0.12, 0.5)); height = float(rng.uniform(0.2, 1.2))
    else:
        desired_diameter = float(np.linalg.norm(bounds.extents[:2]) * rng.uniform(1.08, 1.22)) if interaction == "stacking" else float(object_scale * rng.uniform(0.65, 1.35))
        radius = desired_diameter / 2.0
        height = float(object_scale * rng.uniform(0.52, 1.25))
        maximum = _bounded(max(2.0 * radius, height), object_scale, label="cylinder")
        if max(2.0 * radius, height) != maximum:
            factor = maximum / max(2.0 * radius, height); radius *= factor; height *= factor
    render = trimesh.creation.cylinder(radius=radius, height=height, sections=48)
    render.apply_translation((0.0, 0.0, height / 2.0))
    polygon = _regular_polygon(radius, 48)
    return _finish("cylinder", render, (render.copy(),), {"radius_m": radius, "height_m": height}, _tag(polygon, standable=True, top_patch=_patch(polygon, height)))


def _make_cone(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    if bounds is None:
        radius = float(rng.uniform(0.15, 0.5)); height = float(rng.uniform(0.3, 1.0))
    else:
        radius = float(object_scale * rng.uniform(0.30, 0.70))
        height_range = (0.28, 0.68) if interaction == "piled" else (0.65, 1.45)
        height = float(object_scale * rng.uniform(*height_range))
        maximum = _bounded(max(2.0 * radius, height), object_scale, label="cone")
        if max(2.0 * radius, height) != maximum:
            factor = maximum / max(2.0 * radius, height); radius *= factor; height *= factor
    render = trimesh.creation.cone(radius=radius, height=height, sections=48)
    render.apply_translation((0.0, 0.0, height / 2.0))
    footprint = _regular_polygon(radius, 48)
    return _finish("cone", render, (render.copy(),), {"radius_m": radius, "height_m": height}, _tag(footprint, standable=True))


def _make_sphere(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    radius = float(rng.uniform(0.12, 0.45) if bounds is None else object_scale * rng.uniform(0.28, 0.58))
    scales = np.ones(3, dtype=np.float64)
    ellipsoid = bool(rng.random() < 0.70)
    if ellipsoid:
        if interaction == "piled":
            # A circular XY section gives the piled layout an exact analytic
            # support point in every neighbor direction.  Vertical aspect
            # variation remains, so this does not collapse sphere diversity.
            radial = float(rng.uniform(0.55, 1.6))
            scales = np.asarray(
                (radial, radial, float(rng.uniform(0.55, 1.6))),
                dtype=np.float64,
            )
        else:
            scales = rng.uniform(0.55, 1.6, 3)
    maximum = 2.0 * radius * float(np.max(scales))
    bounded = _bounded(maximum, object_scale, label="sphere")
    radius *= bounded / maximum
    render = (
        trimesh.creation.uv_sphere(radius=radius, count=[48, 24])
        if interaction == "piled"
        else trimesh.creation.icosphere(subdivisions=2, radius=radius)
    )
    render.apply_scale(scales)
    render.apply_translation((0.0, 0.0, -float(render.bounds[0, 2])))
    rx, ry = radius * scales[0], radius * scales[1]
    footprint = _regular_polygon(float(min(rx, ry) * 0.45), 24)
    return _finish("sphere", render, (render.copy(),), {"radius_m": radius, "ellipsoid_scale_xyz": scales.tolist(), "ellipsoid": ellipsoid}, _tag(footprint, standable=False))


def _make_wedge(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    base = 1.0 if object_scale is None else object_scale
    width = float(rng.uniform(0.5, 1.2) if bounds is None else base * rng.uniform(0.72, 1.30))
    depth = float(rng.uniform(0.3, 0.8) if bounds is None else base * rng.uniform(0.55, 1.05))
    angle_range = (20.0, 42.0) if interaction == "piled" else (28.0, 62.0)
    angle = math.radians(float(rng.uniform(*angle_range)))
    height = float(depth * math.tan(angle) * rng.uniform(0.55, 0.90))
    maximum = _bounded(max(width, depth, height), object_scale, label="wedge")
    if max(width, depth, height) != maximum:
        factor = maximum / max(width, depth, height); width *= factor; depth *= factor; height *= factor
    x0, x1 = -width / 2.0, width / 2.0
    y0, y1 = -depth / 2.0, depth / 2.0
    low_lip = float(0.06 * height) if interaction == "piled" else 0.0
    if low_lip > 0.0:
        vertices = np.asarray(
            (
                (x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0),
                (x0, y0, height), (x1, y0, height),
                (x0, y1, low_lip), (x1, y1, low_lip),
            ),
            dtype=np.float64,
        )
        faces = np.asarray(
            (
                (0, 2, 1), (0, 3, 2),
                (4, 5, 7), (4, 7, 6),
                (0, 1, 5), (0, 5, 4),
                (3, 7, 2), (3, 6, 7),
                (0, 4, 6), (0, 6, 3),
                (1, 2, 7), (1, 7, 5),
            ),
            dtype=np.int64,
        )
    else:
        vertices = np.asarray(((x0,y0,0),(x1,y0,0),(x1,y1,0),(x0,y1,0),(x0,y0,height),(x1,y0,height)), dtype=np.float64)
        faces = np.asarray(((0,2,1),(0,3,2),(4,1,5),(4,0,1),(3,5,2),(3,4,5),(0,4,3),(1,2,5)), dtype=np.int64)
    render = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    footprint = _rectangle(width, depth)
    return _finish("wedge", render, (render.copy(),), {"width_m": width, "depth_m": depth, "height_m": height, "low_lip_height_m": low_lip, "slope_degrees": math.degrees(math.atan2(height - low_lip, depth))}, _tag(footprint, standable=True))


def _make_round_container(kind: str, rng: np.random.Generator, bounds: ObjectBounds | None, *, allow_ground: bool) -> PrimitiveInstance:
    inner_x, _, height, wall = _container_dimensions(rng, bounds, circular=True)
    inner_radius = inner_x / 2.0
    outer_radius = inner_radius + wall
    floor_raise = _sample_floor(rng, height, allow_ground=allow_ground)
    ring = trimesh.creation.annulus(r_min=inner_radius, r_max=outer_radius, height=height, sections=48)
    ring.apply_translation((0.0, 0.0, height / 2.0))
    render_parts = [ring]
    collision_parts = list(_wall_ring_parts(outer_radius, wall, height))
    if floor_raise > 0.0:
        bottom = trimesh.creation.cylinder(radius=outer_radius, height=floor_raise, sections=48)
        bottom.apply_translation((0.0, 0.0, floor_raise / 2.0))
        render_parts.append(bottom)
        collision_parts.append(bottom.copy())
    render = trimesh.util.concatenate(render_parts)
    aperture_polygon = _regular_polygon(inner_radius, 48)
    aperture = ApertureTag("circle", aperture_polygon, inner_radius * math.cos(math.pi / 48), floor_raise, height)
    footprint = _regular_polygon(outer_radius, 48)
    return _finish(kind, render, collision_parts, {"inner_radius_m": inner_radius, "outer_radius_m": outer_radius, "wall_m": wall, "height_m": height, "floor_raise_m": floor_raise}, _tag(footprint, standable=True, aperture=aperture))


def _make_tube(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    return _make_round_container("tube", rng, bounds, allow_ground=True)


def _make_cup(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    return _make_round_container("cup", rng, bounds, allow_ground=False)


def _make_torus(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    object_scale = _condition_scale(bounds)
    major = float(rng.uniform(0.18, 0.45) if bounds is None else object_scale * rng.uniform(0.28, 0.55))
    minor = float(major * rng.uniform(0.18, 0.40))
    maximum = 2.0 * (major + minor)
    bounded = _bounded(maximum, object_scale, label="torus")
    major *= bounded / maximum; minor *= bounded / maximum
    render = trimesh.creation.torus(major_radius=major, minor_radius=minor, major_sections=48, minor_sections=16)
    render.apply_translation((0.0, 0.0, minor))
    footprint = _regular_polygon(major + minor, 48)
    return _finish("torus", render, (render.copy(),), {"major_radius_m": major, "minor_radius_m": minor}, _tag(footprint, standable=False))


def _make_open_bin(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    inner_w, inner_d, height, wall = _container_dimensions(rng, bounds, circular=False)
    outer_w, outer_d = inner_w + 2.0 * wall, inner_d + 2.0 * wall
    floor_raise = _sample_floor(rng, height, allow_ground=False)
    parts: list[trimesh.Trimesh] = []
    if floor_raise > 0.0:
        parts.append(_box((outer_w, outer_d, floor_raise), (0.0, 0.0, floor_raise / 2.0)))
    parts.extend(
        (
            _box((wall, outer_d, height), (-(inner_w + wall) / 2.0, 0.0, height / 2.0)),
            _box((wall, outer_d, height), ((inner_w + wall) / 2.0, 0.0, height / 2.0)),
            _box((inner_w, wall, height), (0.0, -(inner_d + wall) / 2.0, height / 2.0)),
            _box((inner_w, wall, height), (0.0, (inner_d + wall) / 2.0, height / 2.0)),
        )
    )
    render = trimesh.util.concatenate([part.copy() for part in parts])
    footprint = _rectangle(outer_w, outer_d)
    aperture = ApertureTag("rectangle", _rectangle(inner_w, inner_d), min(inner_w, inner_d) / 2.0, floor_raise, height)
    return _finish("open_bin", render, parts, {"inner_width_m": inner_w, "inner_depth_m": inner_d, "outer_width_m": outer_w, "outer_depth_m": outer_d, "wall_m": wall, "height_m": height, "floor_raise_m": floor_raise}, _tag(footprint, standable=True, aperture=aperture))


def _make_poly_bin(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    if bounds is None:
        sections = int(rng.choice((3, 4, 5, 6)))
        inner_inradius = float(rng.uniform(0.15, 0.35))
        height = float(rng.uniform(0.25, 0.60))
        wall = float(rng.uniform(0.02, 0.05))
    else:
        margin = float(rng.uniform(1.01, 1.05))
        inner_inradius = 0.5 * float(np.linalg.norm(bounds.extents)) * margin
        height = float(max(bounds.extents[2] * rng.uniform(0.72, 1.02), 0.56 * bounds.maximum_extent))
        wall = float(max(0.008, 2.0 * inner_inradius * rng.uniform(0.02, 0.04)))
        feasible = tuple(
            sections
            for sections in (3, 4, 5, 6)
            if 2.0 * (inner_inradius + wall) / math.cos(math.pi / sections)
            < math.nextafter(2.0 * bounds.maximum_extent, -math.inf)
        )
        if not feasible:
            raise ConditionalInfeasible("polygonal aperture cannot fit inside strict size-ratio envelope")
        sections = int(feasible[int(rng.integers(0, len(feasible)))])
    inner_radius = inner_inradius / math.cos(math.pi / sections)
    outer_radius = inner_radius + wall / math.cos(math.pi / sections)
    floor_raise = _sample_floor(rng, height, allow_ground=False)
    vertices_xy = np.asarray(_regular_polygon(inner_radius, sections, math.pi / sections), dtype=np.float64)
    parts: list[trimesh.Trimesh] = []
    if floor_raise > 0.0:
        bottom = trimesh.creation.cylinder(radius=outer_radius, height=floor_raise, sections=sections)
        bottom.apply_translation((0.0, 0.0, floor_raise / 2.0)); parts.append(bottom)
    for index in range(sections):
        first, second = vertices_xy[index], vertices_xy[(index + 1) % sections]
        midpoint = 0.5 * (first + second)
        direction = second - first
        length = float(np.linalg.norm(direction)) + 2.0 * wall
        angle = math.atan2(float(direction[1]), float(direction[0]))
        normal = midpoint / float(np.linalg.norm(midpoint))
        center = midpoint + normal * wall / 2.0
        part = _box((length, wall, height), (0.0, 0.0, height / 2.0))
        part.apply_transform(trimesh.transformations.rotation_matrix(angle, (0.0, 0.0, 1.0)))
        part.apply_translation((float(center[0]), float(center[1]), 0.0))
        parts.append(part)
    render = trimesh.util.concatenate([part.copy() for part in parts])
    footprint = _regular_polygon(outer_radius, sections, math.pi / sections)
    aperture_polygon = tuple(tuple(float(value) for value in row) for row in vertices_xy)
    aperture = ApertureTag("regular_polygon", aperture_polygon, inner_inradius, floor_raise, height)
    return _finish("poly_bin", render, parts, {"sections": sections, "inner_radius_m": inner_radius, "inner_inradius_m": inner_inradius, "outer_radius_m": outer_radius, "wall_m": wall, "height_m": height, "floor_raise_m": floor_raise}, _tag(footprint, standable=True, aperture=aperture))


def _make_bowl(rng: np.random.Generator, bounds: ObjectBounds | None, interaction: str | None) -> PrimitiveInstance:
    inner_x, _, height, wall = _container_dimensions(rng, bounds, circular=True)
    inner_radius = inner_x / 2.0
    outer_radius = inner_radius + wall
    floor_raise = float(max(0.015, min(0.12 * height, wall)))
    t = np.linspace(0.0, math.pi / 2.0, 20)
    outer_profile = np.column_stack((outer_radius * np.sin(t), height * (1.0 - np.cos(t))))
    inner_profile = np.column_stack((inner_radius * np.sin(t), floor_raise + (height - floor_raise) * (1.0 - np.cos(t))))[::-1]
    profile = np.vstack((outer_profile, inner_profile, outer_profile[:1]))
    render = trimesh.creation.revolve(profile, sections=48)
    # Three rings approximate the curved wall while retaining an open cavity.
    collision_parts: list[trimesh.Trimesh] = []
    bottom = trimesh.creation.cylinder(radius=max(0.15 * inner_radius, wall), height=floor_raise, sections=32)
    bottom.apply_translation((0.0, 0.0, floor_raise / 2.0)); collision_parts.append(bottom)
    for fraction in (0.30, 0.55, 0.80):
        layer_radius = inner_radius * math.sqrt(fraction)
        layer_height = floor_raise + (height - floor_raise) * fraction
        layer_wall = max(wall, inner_radius * 0.12)
        collision_parts.extend(_wall_ring_parts(layer_radius + layer_wall, layer_wall, layer_height, sections=16))
    aperture_polygon = _regular_polygon(inner_radius, 48)
    aperture = ApertureTag("bowl", aperture_polygon, inner_radius * math.cos(math.pi / 48), floor_raise, height)
    footprint = _regular_polygon(outer_radius, 48)
    return _finish("bowl", render, collision_parts, {"inner_radius_m": inner_radius, "outer_radius_m": outer_radius, "wall_m": wall, "height_m": height, "floor_raise_m": floor_raise}, _tag(footprint, standable=True, aperture=aperture))


_GENERATORS: dict[str, Callable[[np.random.Generator, ObjectBounds | None, str | None], PrimitiveInstance]] = {
    "box": _make_box,
    "plank": _make_plank,
    "cylinder": _make_cylinder,
    "cone": _make_cone,
    "sphere": _make_sphere,
    "wedge": _make_wedge,
    "tube": _make_tube,
    "torus": _make_torus,
    "cup": _make_cup,
    "open_bin": _make_open_bin,
    "poly_bin": _make_poly_bin,
    "bowl": _make_bowl,
}


def generate_primitive(
    kind: str,
    rng: np.random.Generator,
    *,
    object_bounds: ObjectBounds | None = None,
    interaction: str | None = None,
) -> PrimitiveInstance:
    """Generate one grounded scaffold; all randomness comes from ``rng``."""

    if kind not in _GENERATORS:
        raise PrimitiveContractError(f"unknown primitive kind: {kind}")
    if interaction not in {None, "stacking", "leaning", "touching", "containing", "piled"}:
        raise PrimitiveContractError(f"unknown interaction: {interaction}")
    if interaction == "containing" and kind not in CONTAINABLE_KINDS:
        raise ConditionalInfeasible(f"{kind} is not containable")
    instance = _GENERATORS[kind](rng, object_bounds, interaction)
    if object_bounds is not None:
        ratio = instance.bounds.maximum_extent / object_bounds.maximum_extent
        if not 0.5 < ratio < 2.0:
            raise ConditionalInfeasible(
                f"strict size ratio failed after generation: ratio={ratio:.9g}"
            )
    return instance


def rescale_primitive(
    instance: PrimitiveInstance,
    factor: float,
    *,
    conditioned_ratio: float | None = None,
) -> PrimitiveInstance:
    """Uniformly rescale a fresh proposal while preserving its analytic tags."""

    factor = float(factor)
    if not math.isfinite(factor) or factor <= 0.0:
        raise PrimitiveContractError("primitive scale factor must be positive and finite")
    render = instance.render_mesh.copy()
    render.apply_scale(factor)
    parts = tuple(part.copy() for part in instance.collision_parts)
    for part in parts:
        part.apply_scale(factor)

    parameters: dict[str, Any] = {}
    for key, value in instance.parameters.items():
        if key.endswith("_m") and isinstance(value, (int, float, np.integer, np.floating)):
            parameters[key] = float(value) * factor
        else:
            parameters[key] = value
    parameters["conditional_uniform_scale_factor"] = factor
    if conditioned_ratio is not None:
        parameters["conditioned_max_extent_ratio"] = float(conditioned_ratio)

    footprint = tuple(
        (float(x) * factor, float(y) * factor)
        for x, y in instance.tag.ground_footprint_xy
    )
    top_patch = instance.tag.top_patch
    if top_patch is not None:
        top_patch = TopPatch(
            tuple(
                (float(x) * factor, float(y) * factor, float(z) * factor)
                for x, y, z in top_patch.polygon_xyz
            ),
            top_patch.normal_xyz,
        )
    aperture = instance.tag.aperture
    if aperture is not None:
        aperture = ApertureTag(
            aperture.shape,
            tuple(
                (float(x) * factor, float(y) * factor)
                for x, y in aperture.polygon_xy
            ),
            aperture.inradius_m * factor,
            aperture.floor_raise_m * factor,
            aperture.rim_height_m * factor,
        )
    tag = AnalyticTag(
        instance.tag.stable_quaternion_wxyz,
        footprint,
        instance.tag.standable,
        aperture is not None,
        top_patch,
        aperture,
    )
    result = PrimitiveInstance(
        instance.kind,
        render,
        parts,
        parameters,
        tag,
        instance.static_scaffold,
    )
    result.validate()
    return result


def rescale_round_primitive(
    instance: PrimitiveInstance,
    *,
    radial_factor: float,
    height_factor: float,
) -> PrimitiveInstance:
    """Rescale a cylinder/tube radially and vertically without changing its kind.

    Mixed piled rings need both a shared outer support radius and a shared top
    height.  Uniform scaling can satisfy only one of those two constraints.
    The two supported kinds have vertical circular outer walls, so this
    axis-aligned transform preserves their analytic neighbor-contact contract.
    """

    if instance.kind not in {"cylinder", "tube"}:
        raise PrimitiveContractError(
            "round anisotropic scaling only supports cylinder and tube"
        )
    radial_factor = float(radial_factor)
    height_factor = float(height_factor)
    if (
        not math.isfinite(radial_factor)
        or not math.isfinite(height_factor)
        or radial_factor <= 0.0
        or height_factor <= 0.0
    ):
        raise PrimitiveContractError("round scale factors must be positive and finite")

    scale = np.asarray((radial_factor, radial_factor, height_factor), dtype=np.float64)
    render = instance.render_mesh.copy()
    render.apply_scale(scale)
    parts = tuple(part.copy() for part in instance.collision_parts)
    for part in parts:
        part.apply_scale(scale)

    radial_parameters = {
        "radius_m",
        "inner_radius_m",
        "outer_radius_m",
        "wall_m",
    }
    vertical_parameters = {"height_m", "floor_raise_m"}
    parameters: dict[str, Any] = {}
    for key, value in instance.parameters.items():
        if key in radial_parameters and isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            parameters[key] = float(value) * radial_factor
        elif key in vertical_parameters and isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            parameters[key] = float(value) * height_factor
        else:
            parameters[key] = value
    parameters["conditional_radial_scale_factor"] = radial_factor
    parameters["conditional_height_scale_factor"] = height_factor

    footprint = tuple(
        (float(x) * radial_factor, float(y) * radial_factor)
        for x, y in instance.tag.ground_footprint_xy
    )
    top_patch = instance.tag.top_patch
    if top_patch is not None:
        top_patch = TopPatch(
            tuple(
                (
                    float(x) * radial_factor,
                    float(y) * radial_factor,
                    float(z) * height_factor,
                )
                for x, y, z in top_patch.polygon_xyz
            ),
            top_patch.normal_xyz,
        )
    aperture = instance.tag.aperture
    if aperture is not None:
        aperture = ApertureTag(
            aperture.shape,
            tuple(
                (float(x) * radial_factor, float(y) * radial_factor)
                for x, y in aperture.polygon_xy
            ),
            aperture.inradius_m * radial_factor,
            aperture.floor_raise_m * height_factor,
            aperture.rim_height_m * height_factor,
        )
    result = PrimitiveInstance(
        instance.kind,
        render,
        parts,
        parameters,
        AnalyticTag(
            instance.tag.stable_quaternion_wxyz,
            footprint,
            instance.tag.standable,
            aperture is not None,
            top_patch,
            aperture,
        ),
        instance.static_scaffold,
    )
    result.validate()
    return result


def rescale_piled_primitive(
    instance: PrimitiveInstance,
    *,
    scale_xyz: tuple[float, float, float],
) -> PrimitiveInstance:
    """Axis-scale one convex piled scaffold while preserving its tag contract."""

    supported = {"cylinder", "tube", "cone", "wedge", "box", "sphere"}
    if instance.kind not in supported:
        raise PrimitiveContractError(
            f"piled axis scaling does not support {instance.kind}"
        )
    scale = np.asarray(scale_xyz, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0.0):
        raise PrimitiveContractError("piled scale factors must be positive and finite")
    sx, sy, sz = (float(value) for value in scale)
    if instance.kind in {"cylinder", "tube", "cone"} and not math.isclose(
        sx, sy, rel_tol=0.0, abs_tol=1e-12
    ):
        raise PrimitiveContractError("round piled primitives require equal XY scaling")

    render = instance.render_mesh.copy()
    render.apply_scale(scale)
    parts = tuple(part.copy() for part in instance.collision_parts)
    for part in parts:
        part.apply_scale(scale)

    x_parameters = {"width_m"}
    y_parameters = {"depth_m"}
    z_parameters = {"height_m", "floor_raise_m", "low_lip_height_m"}
    radial_parameters = {"radius_m", "inner_radius_m", "outer_radius_m", "wall_m"}
    parameters: dict[str, Any] = {}
    for key, value in instance.parameters.items():
        if key in x_parameters and isinstance(value, (int, float, np.integer, np.floating)):
            parameters[key] = float(value) * sx
        elif key in y_parameters and isinstance(value, (int, float, np.integer, np.floating)):
            parameters[key] = float(value) * sy
        elif key in z_parameters and isinstance(value, (int, float, np.integer, np.floating)):
            parameters[key] = float(value) * sz
        elif key in radial_parameters and isinstance(value, (int, float, np.integer, np.floating)):
            if instance.kind == "sphere" and key == "radius_m":
                parameters[key] = float(value)
            else:
                parameters[key] = float(value) * sx
        elif key == "ellipsoid_scale_xyz":
            parameters[key] = (
                np.asarray(value, dtype=np.float64) * scale
            ).tolist()
        else:
            parameters[key] = value
    if instance.kind == "wedge" and "height_m" in parameters and "depth_m" in parameters:
        parameters["slope_degrees"] = math.degrees(
            math.atan2(
                float(parameters["height_m"])
                - float(parameters.get("low_lip_height_m", 0.0)),
                float(parameters["depth_m"]),
            )
        )
    parameters["conditional_axis_scale_xyz"] = [sx, sy, sz]

    footprint = tuple(
        (float(x) * sx, float(y) * sy)
        for x, y in instance.tag.ground_footprint_xy
    )
    top_patch = instance.tag.top_patch
    if top_patch is not None:
        top_patch = TopPatch(
            tuple(
                (float(x) * sx, float(y) * sy, float(z) * sz)
                for x, y, z in top_patch.polygon_xyz
            ),
            top_patch.normal_xyz,
        )
    aperture = instance.tag.aperture
    if aperture is not None:
        if not math.isclose(sx, sy, rel_tol=0.0, abs_tol=1e-12):
            raise PrimitiveContractError("piled container aperture requires equal XY scaling")
        aperture = ApertureTag(
            aperture.shape,
            tuple(
                (float(x) * sx, float(y) * sy)
                for x, y in aperture.polygon_xy
            ),
            aperture.inradius_m * sx,
            aperture.floor_raise_m * sz,
            aperture.rim_height_m * sz,
        )
    result = PrimitiveInstance(
        instance.kind,
        render,
        parts,
        parameters,
        AnalyticTag(
            instance.tag.stable_quaternion_wxyz,
            footprint,
            instance.tag.standable,
            aperture is not None,
            top_patch,
            aperture,
        ),
        instance.static_scaffold,
    )
    result.validate()
    return result


def rescale_container_aperture_xy(
    instance: PrimitiveInstance,
    factor: float,
    *,
    conditioned_object_aperture_ratio: float,
) -> PrimitiveInstance:
    """Scale only a container's horizontal cavity geometry.

    Containment diversity is controlled by the payload/aperture ratio while
    container depth remains independently conditioned on payload height.  The
    render mesh, collision parts, and analytic aperture are transformed by the
    same XY scale, so the source-mesh gate remains authoritative.
    """

    factor = float(factor)
    target = float(conditioned_object_aperture_ratio)
    if instance.tag.aperture is None:
        raise PrimitiveContractError("horizontal aperture scaling requires a container")
    if not math.isfinite(factor) or factor <= 0.0:
        raise PrimitiveContractError("container XY scale factor must be positive and finite")
    if not math.isfinite(target) or target <= 0.0:
        raise PrimitiveContractError("conditioned aperture ratio must be positive and finite")

    transform = np.eye(4, dtype=np.float64)
    transform[0, 0] = factor
    transform[1, 1] = factor
    render = instance.render_mesh.copy()
    render.apply_transform(transform)
    parts = tuple(part.copy() for part in instance.collision_parts)
    for part in parts:
        part.apply_transform(transform)

    parameters: dict[str, Any] = {}
    for key, value in instance.parameters.items():
        horizontal_length = (
            key.endswith("_m")
            and any(token in key for token in ("radius", "width", "depth", "wall"))
        )
        if horizontal_length and isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            parameters[key] = float(value) * factor
        else:
            parameters[key] = value
    parameters["conditional_aperture_xy_scale_factor"] = factor
    parameters["conditioned_object_aperture_ratio"] = target

    footprint = tuple(
        (float(x) * factor, float(y) * factor)
        for x, y in instance.tag.ground_footprint_xy
    )
    top_patch = instance.tag.top_patch
    if top_patch is not None:
        top_patch = TopPatch(
            tuple(
                (float(x) * factor, float(y) * factor, float(z))
                for x, y, z in top_patch.polygon_xyz
            ),
            top_patch.normal_xyz,
        )
    aperture = instance.tag.aperture
    assert aperture is not None
    aperture = ApertureTag(
        aperture.shape,
        tuple(
            (float(x) * factor, float(y) * factor)
            for x, y in aperture.polygon_xy
        ),
        aperture.inradius_m * factor,
        aperture.floor_raise_m,
        aperture.rim_height_m,
    )
    result = PrimitiveInstance(
        instance.kind,
        render,
        parts,
        parameters,
        AnalyticTag(
            instance.tag.stable_quaternion_wxyz,
            footprint,
            instance.tag.standable,
            True,
            top_patch,
            aperture,
        ),
        instance.static_scaffold,
    )
    result.validate()
    return result
