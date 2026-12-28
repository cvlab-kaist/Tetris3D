"""Boundary-total reducers from geometry measurements to relation predicates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math
from typing import Iterable, Sequence

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.scene import (
    STABLE_POSE_ANGLE_MAX,
    stable_pose_angle_dot_only,
)
from comob_v2.geometry.exact import Point2, Point3, Triangle
from comob_v2.geometry.patches import (
    MeshPairEvidence,
    MeshPairStatus,
    SurfacePatch,
    minimum_surface_distance,
)
from comob_v2.geometry.polygons import point_in_convex_closed, point_in_convex_erosion, round_offset_hull


GROUND_LOWER = Fraction(-1, 10_000)
GROUND_UPPER = Fraction(1, 1_000)
CONTACT_UPPER = Fraction(1, 1_000)
SUPPORT_NORMAL_Z = Fraction(642_788, 1_000_000)
LATERAL_NORMAL_Z = Fraction(1, 2)
SUPPORT_OFFSET = Fraction(5, 1_000)
STABLE_EROSION = Fraction(2, 1_000)


class Decision(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class PredicateResult:
    decision: Decision
    code: str
    measurements: tuple[tuple[str, Fraction], ...]

    @property
    def passes(self) -> bool:
        return self.decision is Decision.PASS


def _result(
    decision: Decision, code: str, **measurements: Fraction
) -> PredicateResult:
    return PredicateResult(decision, code, tuple(sorted(measurements.items())))


def ground_evidence(
    vertices: Iterable[Point3], patch_vertices: Iterable[Point3]
) -> PredicateResult:
    all_rows = tuple(vertices)
    patch_rows = tuple(patch_vertices)
    if not all_rows or not patch_rows:
        raise ContractError("GROUND needs authoritative and patch vertices")
    patch_minimum = min(point[2] for point in patch_rows)
    global_minimum = min(point[2] for point in all_rows)
    passing = (
        GROUND_LOWER <= patch_minimum <= GROUND_UPPER
        and global_minimum >= GROUND_LOWER
    )
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "ground" if passing else "ground_gap_out_of_bounds",
        ground_patch_gap=patch_minimum,
        global_vertex_min_z=global_minimum,
    )


def contact_evidence(
    geometry: MeshPairEvidence, *, patch_restricted: bool = False
) -> PredicateResult:
    distance_squared = geometry.minimum_distance.squared_distance
    measurements = {"surface_distance_squared": distance_squared}
    if geometry.status in {
        MeshPairStatus.AMBIGUOUS,
        MeshPairStatus.CANDIDATES_TRUNCATED,
    }:
        return _result(Decision.AMBIGUOUS, geometry.status.value, **measurements)
    if geometry.status in {MeshPairStatus.PROPER_CROSSING, MeshPairStatus.SOLID_OVERLAP}:
        return _result(Decision.FAIL, geometry.status.value, **measurements)
    passing = distance_squared <= CONTACT_UPPER * CONTACT_UPPER
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "patch_contact" if passing and patch_restricted else "observed_contact" if passing else "contact_gap",
        **measurements,
    )


def patch_contact_evidence(first: SurfacePatch, second: SurfacePatch) -> PredicateResult:
    if not first.triangles or not second.triangles:
        raise ContractError("patch contact needs nonempty patches")
    _, _, witness = minimum_surface_distance(first.triangles, second.triangles)
    passing = witness.squared_distance <= CONTACT_UPPER * CONTACT_UPPER
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "patch_contact" if passing else "patch_gap",
        patch_surface_distance_squared=witness.squared_distance,
    )


def support_evidence(
    provider_patch: SurfacePatch,
    receiver_com_xy: Point2,
    *,
    center_height_delta: Fraction,
    provider_extent: Fraction,
    receiver_extent: Fraction,
    contact: PredicateResult,
) -> PredicateResult:
    if contact.decision is Decision.AMBIGUOUS:
        return _result(Decision.AMBIGUOUS, "support_contact_ambiguous")
    if not contact.passes:
        return _result(Decision.FAIL, "support_without_patch_contact")
    if provider_patch.mean_normal is None or provider_patch.normal_resultant_ratio < 0.25:
        return _result(Decision.AMBIGUOUS, "patch_normal_ambiguous")
    if provider_patch.xy_hull is None:
        return _result(Decision.AMBIGUOUS, "support_footprint_degenerate")
    normal_z = Fraction.from_float(provider_patch.mean_normal[2])
    footprint = round_offset_hull(provider_patch.xy_hull, SUPPORT_OFFSET)
    com_inside = point_in_convex_closed(receiver_com_xy, footprint)
    height_threshold = Fraction(1, 20) * min(provider_extent, receiver_extent)
    passing = (
        normal_z >= SUPPORT_NORMAL_Z
        and com_inside
        and center_height_delta >= height_threshold
    )
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "support" if passing else "support_geometry",
        patch_normal_z=normal_z,
        support_com_in_footprint=Fraction(int(com_inside)),
        center_height_delta=center_height_delta,
        center_height_threshold=height_threshold,
    )


def lateral_evidence(
    normal: Sequence[float],
    *,
    vertical_overlap: Fraction,
    smaller_height: Fraction,
    contact: PredicateResult,
) -> PredicateResult:
    if len(normal) != 3 or smaller_height <= 0:
        raise ContractError("invalid lateral normal or height")
    if contact.decision is Decision.AMBIGUOUS:
        return _result(Decision.AMBIGUOUS, "lateral_contact_ambiguous")
    if not contact.passes:
        return _result(Decision.FAIL, "lateral_without_patch_contact")
    length = math.sqrt(sum(float(component) * float(component) for component in normal))
    if not math.isfinite(length) or length < 0.25:
        return _result(Decision.AMBIGUOUS, "patch_normal_ambiguous")
    normal_z = Fraction.from_float(abs(float(normal[2]) / length))
    overlap_fraction = vertical_overlap / smaller_height
    passing = normal_z <= LATERAL_NORMAL_Z and overlap_fraction >= Fraction(1, 5)
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "lateral" if passing else "lateral_geometry",
        absolute_patch_normal_z=normal_z,
        vertical_overlap_fraction=overlap_fraction,
    )


@dataclass(frozen=True, slots=True)
class StablePoseCandidate:
    stable_pose_id: str
    gravity_axis_object: tuple[float, float, float]
    support_polygon_world_xy: tuple[Point2, ...]


def stable_ground_evidence(
    ground: PredicateResult,
    *,
    final_gravity_axis_object: Sequence[float],
    stable_candidates: Iterable[StablePoseCandidate],
    com_xy: Point2,
) -> PredicateResult:
    if ground.decision is Decision.AMBIGUOUS:
        return _result(Decision.AMBIGUOUS, "stable_ground_input_ambiguous")
    if not ground.passes:
        return _result(Decision.FAIL, "stable_without_ground")
    final = tuple(float(component) for component in final_gravity_axis_object)
    if len(final) != 3 or not all(math.isfinite(component) for component in final):
        raise ContractError("invalid final gravity axis")
    if final == (0.0, 0.0, 0.0):
        return _result(Decision.AMBIGUOUS, "zero_gravity_axis")
    evaluated: list[tuple[Fraction, str, bool]] = []
    for candidate in stable_candidates:
        axis = tuple(float(component) for component in candidate.gravity_axis_object)
        if len(axis) != 3 or not all(math.isfinite(component) for component in axis):
            raise ContractError("invalid stable-pose gravity axis")
        if axis == (0.0, 0.0, 0.0):
            continue
        angle = stable_pose_angle_dot_only(final, axis)
        inside = point_in_convex_erosion(com_xy, candidate.support_polygon_world_xy, STABLE_EROSION)
        evaluated.append((angle, candidate.stable_pose_id, inside))
    if not evaluated:
        return _result(Decision.AMBIGUOUS, "no_stable_pose_candidate")
    angle, _, inside = min(evaluated, key=lambda row: (row[0], row[1]))
    passing = angle <= STABLE_POSE_ANGLE_MAX and inside
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "stable_ground" if passing else "unstable_ground",
        stable_pose_angle=angle,
        stable_pose_threshold=STABLE_POSE_ANGLE_MAX,
        stable_com_in_polygon=Fraction(int(inside)),
    )


def inclined_evidence(
    *,
    principal_axis_ratio: Fraction,
    major_axis_angle_radians: float,
    stable_ground: PredicateResult,
) -> PredicateResult:
    if not math.isfinite(major_axis_angle_radians):
        raise ContractError("major-axis angle must be finite")
    if stable_ground.decision is Decision.AMBIGUOUS:
        return _result(Decision.AMBIGUOUS, "stable_ground_ambiguous")
    angle = Fraction.from_float(major_axis_angle_radians)
    lower = Fraction.from_float(math.radians(15.0))
    upper = Fraction.from_float(math.radians(75.0))
    passing = (
        principal_axis_ratio >= Fraction(5, 4)
        and lower <= angle <= upper
        and not stable_ground.passes
    )
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "inclined" if passing else "not_inclined",
        principal_axis_ratio=principal_axis_ratio,
        major_axis_angle=angle,
    )


def lean_edge_evidence(
    *,
    reference_ground: PredicateResult,
    reference_stable: PredicateResult,
    subject_ground: PredicateResult,
    subject_inclined: PredicateResult,
    lateral: PredicateResult,
    contact_height_above_subject_min: Fraction,
    subject_height: Fraction,
) -> PredicateResult:
    if subject_height <= 0:
        raise ContractError("lean subject height must be positive")
    height_fraction = contact_height_above_subject_min / subject_height
    inputs = (
        reference_ground,
        reference_stable,
        subject_ground,
        subject_inclined,
        lateral,
    )
    if any(row.decision is Decision.AMBIGUOUS for row in inputs):
        return _result(Decision.AMBIGUOUS, "lean_input_ambiguous")
    passing = all(row.passes for row in inputs) and height_fraction >= Fraction(3, 10)
    return _result(
        Decision.PASS if passing else Decision.FAIL,
        "lean_edge" if passing else "lean_geometry",
        lean_contact_height_fraction=height_fraction,
    )
