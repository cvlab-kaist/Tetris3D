"""Deterministic C3 patch, stable-pose, shape, mass, and scale core."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import struct
from typing import Iterable

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from comob_v2.assets.canonical import CanonicalSolid, GRID_DENOMINATOR
from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.geometry.exact import Point3, Triangle, dominant_axis, drop_axis
from comob_v2.geometry.patches import build_surface_patches
from comob_v2.geometry.polygons import convex_hull, point_in_loop_closed


SCALE_BINS = (
    Fraction(8, 100),
    Fraction(12, 100),
    Fraction(18, 100),
    Fraction(27, 100),
    Fraction(40, 100),
    Fraction(60, 100),
    Fraction(90, 100),
    Fraction(120, 100),
)
DENSITY_KG_M3 = Fraction(500)
MIN_MASS_KG = Fraction(5, 100)
MAX_MASS_KG = Fraction(50)
STABLE_POSE_CAP = 32
COS_HALF_DEGREE_SQ = Fraction.from_float(math.cos(math.radians(0.5)) ** 2)


def _typed(prefix: str, domain: str, asset_id: str, *fields) -> str:
    return prefix + H(domain, Text(asset_id), *fields).hex()


def canonical_triangles(solid: CanonicalSolid) -> tuple[Triangle, ...]:
    denominator = Fraction(1, GRID_DENOMINATOR)
    points: tuple[Point3, ...] = tuple(
        tuple(Fraction(int(value)) * denominator for value in row)  # type: ignore[misc]
        for row in solid.vertices_int
    )
    return tuple(
        Triangle(face_id, tuple(points[int(index)] for index in face))  # type: ignore[arg-type]
        for face_id, face in enumerate(solid.faces)
    )


@dataclass(frozen=True, slots=True)
class MassProperties:
    mass_descriptor_id: str
    material_volume: Fraction
    center_of_mass: Point3
    covariance: tuple[tuple[Fraction, ...], ...]
    central_inertia_unit_density: tuple[tuple[Fraction, ...], ...]


@dataclass(frozen=True, slots=True)
class PcaDescriptor:
    pca_descriptor_id: str
    eigenvalues: tuple[float, float, float]
    major_axis: tuple[float, float, float]
    residual: float
    resolved: bool
    major_axis_in_degenerate_block: bool


@dataclass(frozen=True, slots=True)
class ShapeDescriptor:
    shape_descriptor_id: str
    minimum: Point3
    maximum: Point3
    horizontal_radius: float
    height: float
    convex_hull_to_material_volume: float


@dataclass(frozen=True, slots=True)
class PatchDescriptor:
    patch_id: str
    face_ids: tuple[int, ...]
    exact_normal_sum: Point3
    area_m2: Fraction
    normal_resultant_ratio: float
    eligible: bool


@dataclass(frozen=True, slots=True)
class OrientedPatch:
    patch_id: str
    eligible: bool
    area_m2: Fraction
    rotated_normal_sum: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class StablePoseDescriptor:
    stable_pose_id: str
    bottom_patch_id: str
    quaternion_wxyz: tuple[float, float, float, float]
    gravity_axis_object: tuple[float, float, float]
    com_height: float
    com_in_closed_bottom_hull: bool
    patches: tuple[OrientedPatch, ...]


@dataclass(frozen=True, slots=True)
class ScaleDescriptor:
    scale_bin_index: int
    rational: Fraction
    unclipped_mass_kg: Fraction
    mass_kg: Fraction
    inertia_kg_m2: tuple[tuple[float, ...], ...]
    mass_inertia_valid: bool
    global_proxy_valid: bool


@dataclass(frozen=True, slots=True)
class AssetDescriptors:
    asset_id: str
    triangles: tuple[Triangle, ...]
    mass: MassProperties
    pca: PcaDescriptor
    shape: ShapeDescriptor
    patches: tuple[PatchDescriptor, ...]
    stable_poses: tuple[StablePoseDescriptor, ...]
    scales: tuple[ScaleDescriptor, ...]


def _tetrahedral_mass(asset_id: str, triangles: Iterable[Triangle]) -> MassProperties:
    volume = Fraction()
    first = [Fraction(), Fraction(), Fraction()]
    second = [[Fraction() for _ in range(3)] for _ in range(3)]
    for triangle in triangles:
        a, b, c = triangle.vertices
        determinant = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
        tetra_volume = determinant / 6
        volume += tetra_volume
        sums = tuple(a[axis] + b[axis] + c[axis] for axis in range(3))
        for axis in range(3):
            first[axis] += tetra_volume * sums[axis] / 4
        vertices = (a, b, c)
        for row in range(3):
            for column in range(3):
                diagonal = sum((point[row] * point[column] for point in vertices), Fraction())
                second[row][column] += tetra_volume * (sums[row] * sums[column] + diagonal) / 20
    if volume <= 0:
        raise ContractError("canonical solid has nonpositive tetrahedral volume")
    center = tuple(value / volume for value in first)
    covariance = tuple(
        tuple(second[row][column] / volume - center[row] * center[column] for column in range(3))
        for row in range(3)
    )
    central_second = tuple(
        tuple(second[row][column] - volume * center[row] * center[column] for column in range(3))
        for row in range(3)
    )
    trace = sum((central_second[index][index] for index in range(3)), Fraction())
    inertia = tuple(
        tuple((trace if row == column else Fraction()) - central_second[row][column] for column in range(3))
        for row in range(3)
    )
    return MassProperties(
        _typed("mass_", "c3-mass-descriptor-v1", asset_id),
        volume,
        center,  # type: ignore[arg-type]
        covariance,
        inertia,
    )


def _jacobi(matrix: tuple[tuple[Fraction, ...], ...]) -> tuple[tuple[float, ...], np.ndarray, float]:
    values = [[float(matrix[row][column]) for column in range(3)] for row in range(3)]
    vectors = [[1.0 if row == column else 0.0 for column in range(3)] for row in range(3)]
    for _ in range(32):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = values[p][q]
            if apq == 0.0:
                continue
            angle = 0.5 * math.atan2(2.0 * apq, values[q][q] - values[p][p])
            cosine = math.cos(angle)
            sine = math.sin(angle)
            app = values[p][p]
            aqq = values[q][q]
            values[p][p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq
            values[q][q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq
            values[p][q] = values[q][p] = 0.0
            for index in range(3):
                if index in (p, q):
                    continue
                aip = values[index][p]
                aiq = values[index][q]
                values[index][p] = values[p][index] = cosine * aip - sine * aiq
                values[index][q] = values[q][index] = sine * aip + cosine * aiq
            for index in range(3):
                vip = vectors[index][p]
                viq = vectors[index][q]
                vectors[index][p] = cosine * vip - sine * viq
                vectors[index][q] = sine * vip + cosine * viq
    residual = max(abs(values[0][1]), abs(values[0][2]), abs(values[1][2]))
    order = tuple(sorted(range(3), key=lambda index: (-values[index][index], index)))
    eigenvalues = tuple(max(0.0, values[index][index]) for index in order)
    axes = np.asarray([[vectors[row][index] for row in range(3)] for index in order], dtype=np.float64)
    for index in range(3):
        axis = axes[index]
        pivot = min(
            (coordinate for coordinate in range(3) if abs(axis[coordinate]) == np.max(np.abs(axis))),
            default=0,
        )
        if axis[pivot] < 0:
            axes[index] = -axis
    return eigenvalues, axes, residual


def _pca(asset_id: str, mass: MassProperties) -> PcaDescriptor:
    eigenvalues, axes, residual = _jacobi(mass.covariance)
    limit = 1e-8 * max(abs(eigenvalues[0]), 1e-30)
    degenerate = {
        index
        for left in range(3)
        for right in range(left + 1, 3)
        if abs(eigenvalues[left] - eigenvalues[right]) <= limit
        for index in (left, right)
    }
    resolved = (
        all(math.isfinite(value) and value >= 0 for value in eigenvalues)
        and eigenvalues[1] > 0
        and residual <= 1e-12 * max(abs(eigenvalues[0]), 1e-30)
    )
    return PcaDescriptor(
        _typed("pca_", "c3-pca-descriptor-v1", asset_id),
        eigenvalues,  # type: ignore[arg-type]
        tuple(float(value) for value in axes[0]),  # type: ignore[arg-type]
        residual,
        resolved,
        0 in degenerate,
    )


def _shape(asset_id: str, solid: CanonicalSolid, mass: MassProperties) -> ShapeDescriptor:
    vertices = tuple(
        tuple(Fraction(int(value), GRID_DENOMINATOR) for value in row)
        for row in solid.vertices_int
    )
    minimum = tuple(min(point[axis] for point in vertices) for axis in range(3))
    maximum = tuple(max(point[axis] for point in vertices) for axis in range(3))
    dx = float(maximum[0] - minimum[0])
    dy = float(maximum[1] - minimum[1])
    height = float(maximum[2] - minimum[2])
    radius = 0.5 * math.sqrt(dx * dx + dy * dy)
    try:
        hull_volume = float(ConvexHull(np.asarray(vertices, dtype=np.float64)).volume)
        ratio = hull_volume / float(mass.material_volume)
    except (QhullError, ValueError, ZeroDivisionError):
        ratio = math.inf
    return ShapeDescriptor(
        _typed("shape_", "c3-shape-descriptor-v1", asset_id),
        minimum,  # type: ignore[arg-type]
        maximum,  # type: ignore[arg-type]
        radius,
        height,
        ratio,
    )


def _patches(asset_id: str, triangles: tuple[Triangle, ...]) -> tuple[PatchDescriptor, ...]:
    result = []
    for patch in build_surface_patches(triangles):
        packed = b"".join(struct.pack(">Q", face_id) for face_id in patch.face_ids)
        patch_id = _typed(
            "p_",
            "c3-surface-patch-v1",
            asset_id,
            U64(len(patch.face_ids)),
            Bytes(packed),
        )
        axis = dominant_axis(patch.exact_normal_sum)
        projected = tuple(drop_axis(point, axis) for triangle in patch.triangles for point in triangle.vertices)
        try:
            hull = convex_hull(projected)
            hull_valid = len(hull) >= 3
        except ContractError:
            hull_valid = False
        result.append(
            PatchDescriptor(
                patch_id,
                patch.face_ids,
                patch.exact_normal_sum,
                Fraction.from_float(patch.area_m2),
                patch.normal_resultant_ratio,
                patch.area_m2 >= 1e-4 and patch.normal_resultant_ratio >= 0.25 and hull_valid,
            )
        )
    return tuple(sorted(result, key=lambda item: item.patch_id.encode("utf-8")))


def _quaternion_to_down(normal: Point3) -> tuple[float, float, float, float]:
    vector = np.asarray(tuple(float(value) for value in normal), dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length <= 0:
        raise ContractError("stable-pose patch has zero normal")
    vector /= length
    target = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    dot = float(np.dot(vector, target))
    if dot >= 1.0 - 2.0**-52:
        return 1.0, 0.0, 0.0, 0.0
    if dot <= -1.0 + 2.0**-52:
        return 0.0, 1.0, 0.0, 0.0
    cross = np.cross(vector, target)
    quaternion = np.asarray((1.0 + dot, cross[0], cross[1], cross[2]), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0:
        quaternion = -quaternion
    return tuple(float(value) for value in quaternion)  # type: ignore[return-value]


def _rotation_rows(
    quaternion: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], ...]:
    """Return the frozen binary64 quaternion matrix row by row.

    Keeping each product and sum as an individual Python binary64 operation
    prevents a BLAS backend from contracting or reordering the expression used
    to persist rotated patch-normal bits.
    """

    w, x, y, z = quaternion
    xx = float(x * x)
    xy = float(x * y)
    xz = float(x * z)
    xw = float(x * w)
    yy = float(y * y)
    yz = float(y * z)
    yw = float(y * w)
    zz = float(z * z)
    zw = float(z * w)
    return (
        (
            float(1.0 - float(2.0 * float(yy + zz))),
            float(2.0 * float(xy - zw)),
            float(2.0 * float(xz + yw)),
        ),
        (
            float(2.0 * float(xy + zw)),
            float(1.0 - float(2.0 * float(xx + zz))),
            float(2.0 * float(yz - xw)),
        ),
        (
            float(2.0 * float(xz - yw)),
            float(2.0 * float(yz + xw)),
            float(1.0 - float(2.0 * float(xx + yy))),
        ),
    )


def _rotate_vector_nonfused(
    quaternion: tuple[float, float, float, float],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Apply a quaternion with fixed multiply-then-left-add evaluation."""

    rows = _rotation_rows(quaternion)
    x, y, z = (float(value) for value in vector)
    result: list[float] = []
    for row in rows:
        first = float(row[0] * x)
        second = float(row[1] * y)
        third = float(row[2] * z)
        result.append(float(float(first + second) + third))
    return result[0], result[1], result[2]


def _dot3(left: Point3, right: Point3) -> Fraction:
    return sum((left[index] * right[index] for index in range(3)), Fraction())


def _subtract3(left: Point3, right: Point3) -> Point3:
    return tuple(left[index] - right[index] for index in range(3))  # type: ignore[return-value]


def _exact_bottom_support(
    bottom: PatchDescriptor,
    vertices_by_face: dict[int, tuple[Point3, Point3, Point3]],
    all_vertices: tuple[Point3, ...],
    center_of_mass: Point3,
) -> float | None:
    """Return exact-plane COM height for one true supporting patch.

    A segmented patch is a support plane only when all of its vertices are
    exactly coplanar with its aggregate outward normal.  The complete solid
    must remain in that plane's closed inward half-space, and the COM's normal
    projection must lie in the closed contact hull on that same plane.
    """

    normal = bottom.exact_normal_sum
    normal_squared = _dot3(normal, normal)
    if normal_squared <= 0:
        return None
    patch_vertices = tuple(
        sorted(
            {
                point
                for face_id in bottom.face_ids
                for point in vertices_by_face[face_id]
            }
        )
    )
    if len(patch_vertices) < 3:
        return None
    anchor = patch_vertices[0]

    def signed_plane(point: Point3) -> Fraction:
        return _dot3(normal, _subtract3(point, anchor))

    # Non-planar 25-degree segments are not silently promoted to a plane.
    if any(signed_plane(point) != 0 for point in patch_vertices):
        return None
    # For an outward bottom normal, material belongs to the non-positive side.
    if any(signed_plane(point) > 0 for point in all_vertices):
        return None

    com_signed = signed_plane(center_of_mass)
    if com_signed > 0:
        return None
    projected_com = tuple(
        center_of_mass[index] - normal[index] * com_signed / normal_squared
        for index in range(3)
    )
    axis = dominant_axis(normal)
    try:
        hull = convex_hull(tuple(drop_axis(point, axis) for point in patch_vertices))
        inside = point_in_loop_closed(drop_axis(projected_com, axis), hull)  # type: ignore[arg-type]
    except ContractError:
        return None
    if not inside:
        return None
    height = float(-com_signed) / math.sqrt(float(normal_squared))
    return height if math.isfinite(height) and height >= 0.0 else None


def _stable_poses(
    asset_id: str,
    triangles: tuple[Triangle, ...],
    patches: tuple[PatchDescriptor, ...],
    center_of_mass: Point3,
) -> tuple[StablePoseDescriptor, ...]:
    vertices_by_face = {triangle.face_id: triangle.vertices for triangle in triangles}
    all_vertices = tuple(
        sorted({point for triangle in triangles for point in triangle.vertices})
    )
    candidates = []
    for bottom in patches:
        if not bottom.eligible:
            continue
        com_height = _exact_bottom_support(
            bottom,
            vertices_by_face,
            all_vertices,
            center_of_mass,
        )
        if com_height is None:
            continue
        quaternion = _quaternion_to_down(bottom.exact_normal_sum)
        oriented = tuple(
            OrientedPatch(
                patch.patch_id,
                patch.eligible,
                patch.area_m2,
                _rotate_vector_nonfused(
                    quaternion,
                    tuple(float(value) for value in patch.exact_normal_sum),  # type: ignore[arg-type]
                ),
            )
            for patch in patches
        )
        stable_id = _typed(
            "sp_",
            "c3-stable-pose-v1",
            asset_id,
            Text(bottom.patch_id),
            Bytes(b"".join(struct.pack(">d", value) for value in quaternion)),
        )
        normal_float = np.asarray(tuple(float(value) for value in bottom.exact_normal_sum), dtype=np.float64)
        normal_float /= np.linalg.norm(normal_float)
        candidates.append(
            (
                com_height,
                stable_id.encode("utf-8"),
                normal_float,
                StablePoseDescriptor(
                    stable_id,
                    bottom.patch_id,
                    quaternion,
                    tuple(float(-value) for value in normal_float),  # object-space gravity direction
                    com_height,
                    True,
                    oriented,
                ),
            )
        )
    retained: list[tuple[np.ndarray, StablePoseDescriptor]] = []
    for _, _, normal, candidate in sorted(candidates, key=lambda row: (row[0], row[1])):
        duplicate = False
        for previous, _ in retained:
            dot = float(np.dot(normal, previous))
            if dot >= 0 and Fraction.from_float(dot) ** 2 >= COS_HALF_DEGREE_SQ:
                duplicate = True
                break
        if not duplicate:
            retained.append((normal, candidate))
        if len(retained) == STABLE_POSE_CAP:
            break
    return tuple(candidate for _, candidate in retained)


def _scale_rows(
    mass: MassProperties,
    *,
    global_proxy_valid: bool,
) -> tuple[ScaleDescriptor, ...]:
    rows = []
    base_inertia = np.asarray(
        [[float(value) for value in row] for row in mass.central_inertia_unit_density],
        dtype=np.float64,
    )
    for index, scale in enumerate(SCALE_BINS):
        raw_mass = DENSITY_KG_M3 * mass.material_volume * scale**3
        clipped_mass = min(MAX_MASS_KG, max(MIN_MASS_KG, raw_mass))
        ratio = clipped_mass / raw_mass if raw_mass > 0 else Fraction()
        multiplier = float(DENSITY_KG_M3 * scale**5 * ratio)
        inertia = base_inertia * multiplier
        try:
            eigenvalues = np.linalg.eigvalsh(inertia)
            diagonal = tuple(float(inertia[axis, axis]) for axis in range(3))
            valid = (
                raw_mass > 0
                and np.isfinite(inertia).all()
                and np.all(eigenvalues > 0)
                and all(diagonal[axis] <= diagonal[(axis + 1) % 3] + diagonal[(axis + 2) % 3] for axis in range(3))
            )
        except np.linalg.LinAlgError:
            valid = False
        rows.append(
            ScaleDescriptor(
                index,
                scale,
                raw_mass,
                clipped_mass,
                tuple(tuple(float(value) for value in row) for row in inertia),
                valid,
                bool(global_proxy_valid),
            )
        )
    return tuple(rows)


def build_asset_descriptors(
    solid: CanonicalSolid,
    *,
    global_proxy_valid: bool = False,
) -> AssetDescriptors:
    """Build the C3.2 descriptor core; proxy validity is supplied by C3.3."""

    triangles = canonical_triangles(solid)
    mass = _tetrahedral_mass(solid.asset_id, triangles)
    expected_volume = Fraction(sum(solid.component_volume6), 6 * GRID_DENOMINATOR**3)
    if mass.material_volume != expected_volume:
        raise ContractError("tetrahedral mass volume differs from canonical solid authority")
    pca = _pca(solid.asset_id, mass)
    shape = _shape(solid.asset_id, solid, mass)
    patches = _patches(solid.asset_id, triangles)
    stable = _stable_poses(solid.asset_id, triangles, patches, mass.center_of_mass)
    scales = _scale_rows(mass, global_proxy_valid=global_proxy_valid)
    return AssetDescriptors(solid.asset_id, triangles, mass, pca, shape, patches, stable, scales)
