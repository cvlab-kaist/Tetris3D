"""Canonical connected patches and authoritative mesh-pair measurements."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math
import struct
from typing import Iterable

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.bvh import CandidateLimitError, DeterministicBVH, enumerate_triangle_pairs
from comob_v2.geometry.exact import Point2, Point3, Triangle, add3, norm_squared3
from comob_v2.geometry.polygons import convex_hull
from comob_v2.geometry.triangles import (
    TriangleDistance,
    TriangleIntersectionKind,
    classify_triangle_intersection,
    triangle_distance,
)
from comob_v2.geometry.winding import WindingClassification, classify_winding


MESH_PAIR_CANDIDATE_LIMIT = 4096


C25_SQ_FLOAT = struct.unpack(">d", bytes.fromhex("3fea48dba91e0b0e"))[0]
C25_SQ = Fraction.from_float(C25_SQ_FLOAT)


def _pairwise_sum(values: tuple[float, ...]) -> float:
    if not values:
        return 0.0
    rows = values
    while len(rows) > 1:
        combined = tuple(
            rows[index] + rows[index + 1] for index in range(0, len(rows) - 1, 2)
        )
        if len(rows) % 2:
            combined += (rows[-1],)
        rows = combined
    return rows[0]


@dataclass(frozen=True, slots=True)
class SurfacePatch:
    face_ids: tuple[int, ...]
    triangles: tuple[Triangle, ...]
    exact_normal_sum: Point3
    area_m2: float
    normal_resultant_ratio: float
    mean_normal: tuple[float, float, float] | None
    xy_hull: tuple[Point2, ...] | None

    @property
    def eligible(self) -> bool:
        return (
            self.area_m2 >= 1.0e-4
            and self.normal_resultant_ratio >= 0.25
            and self.xy_hull is not None
        )


def build_surface_patches(triangles: Iterable[Triangle]) -> tuple[SurfacePatch, ...]:
    rows = tuple(sorted(triangles, key=lambda triangle: triangle.face_id))
    if not rows:
        raise ContractError("patch construction needs at least one triangle")
    if len({row.face_id for row in rows}) != len(rows):
        raise ContractError("patch face IDs must be unique")
    by_id = {row.face_id: row for row in rows}
    edge_faces: dict[tuple[Point3, Point3], list[int]] = {}
    for triangle in rows:
        for index in range(3):
            edge = tuple(sorted((triangle.vertices[index], triangle.vertices[(index + 1) % 3])))
            edge_faces.setdefault(edge, []).append(triangle.face_id)  # type: ignore[arg-type]
    adjacency = {row.face_id: set() for row in rows}
    for face_ids in edge_faces.values():
        if len(face_ids) == 2:
            left, right = face_ids
            adjacency[left].add(right)
            adjacency[right].add(left)

    seed_order = sorted(rows, key=lambda row: (-row.normal_squared, row.face_id))
    unassigned = {row.face_id for row in rows}
    groups: list[tuple[int, ...]] = []
    for seed in seed_order:
        if seed.face_id not in unassigned:
            continue
        assigned = {seed.face_id}
        unassigned.remove(seed.face_id)
        frontier = sorted(adjacency[seed.face_id])
        while frontier:
            face_id = frontier.pop(0)
            if face_id not in unassigned:
                continue
            face = by_id[face_id]
            normal_dot = sum(
                seed.normal[axis] * face.normal[axis] for axis in range(3)
            )
            if (
                normal_dot >= 0
                and normal_dot * normal_dot
                >= C25_SQ * seed.normal_squared * face.normal_squared
            ):
                unassigned.remove(face_id)
                assigned.add(face_id)
                frontier.extend(adjacency[face_id])
                frontier = sorted(set(frontier))
        groups.append(tuple(sorted(assigned)))

    result: list[SurfacePatch] = []
    for face_ids in groups:
        faces = tuple(by_id[face_id] for face_id in face_ids)
        normal_sum = tuple(
            sum((face.normal[axis] for face in faces), Fraction()) for axis in range(3)
        )
        face_norms = tuple(math.sqrt(float(face.normal_squared)) for face in faces)
        areas = tuple(0.5 * value for value in face_norms)
        area = _pairwise_sum(areas)
        denominator = _pairwise_sum(face_norms)
        numerator = math.sqrt(float(norm_squared3(normal_sum)))
        resultant = numerator / denominator if denominator else 0.0
        mean = (
            tuple(float(component) / numerator for component in normal_sum)
            if numerator
            else None
        )
        xy_points = tuple((point[0], point[1]) for face in faces for point in face.vertices)
        try:
            hull = convex_hull(xy_points)
        except ContractError:
            hull = None
        result.append(
            SurfacePatch(
                face_ids,
                faces,
                normal_sum,  # type: ignore[arg-type]
                area,
                resultant,
                mean,  # type: ignore[arg-type]
                hull,
            )
        )
    return tuple(result)


def minimum_surface_distance(
    first: Iterable[Triangle], second: Iterable[Triangle]
) -> tuple[int, int, TriangleDistance]:
    left = tuple(sorted(first, key=lambda triangle: triangle.face_id))
    right = tuple(sorted(second, key=lambda triangle: triangle.face_id))
    if not left or not right:
        raise ContractError("surface distance needs two nonempty surfaces")
    candidates = tuple(
        (triangle_a.face_id, triangle_b.face_id, triangle_distance(triangle_a, triangle_b))
        for triangle_a in left
        for triangle_b in right
    )
    exact_minimum = min(row[2].squared_distance for row in candidates)
    minimum_metres = math.sqrt(float(exact_minimum))
    tied = tuple(
        row
        for row in candidates
        if math.sqrt(float(row[2].squared_distance)) - minimum_metres <= 1.0e-12
    )
    return min(
        tied,
        key=lambda row: (
            row[0],
            row[1],
            row[2].point_a,
            row[2].point_b,
        ),
    )


class MeshPairStatus(str, Enum):
    CLEAR = "clear"
    PROPER_CROSSING = "proper_crossing"
    AMBIGUOUS = "ambiguous"
    SOLID_OVERLAP = "solid_overlap"
    CANDIDATES_TRUNCATED = "triangle_candidates_truncated"


@dataclass(frozen=True, slots=True)
class MeshPairEvidence:
    status: MeshPairStatus
    emitted_candidate_count: int
    candidate_pairs: tuple[tuple[int, int], ...]
    minimum_face_pair: tuple[int, int]
    minimum_distance: TriangleDistance

    def __post_init__(self) -> None:
        if type(self.status) is not MeshPairStatus:
            raise ContractError("mesh-pair evidence has an invalid status")
        if (
            isinstance(self.emitted_candidate_count, bool)
            or not isinstance(self.emitted_candidate_count, int)
            or not 0 <= self.emitted_candidate_count <= MESH_PAIR_CANDIDATE_LIMIT
        ):
            raise ContractError("mesh-pair evidence has an invalid candidate count")
        if self.candidate_pairs != tuple(sorted(set(self.candidate_pairs))):
            raise ContractError("mesh-pair candidates are not in strict canonical order")
        if self.status is MeshPairStatus.CANDIDATES_TRUNCATED:
            if (
                self.emitted_candidate_count != MESH_PAIR_CANDIDATE_LIMIT
                or self.candidate_pairs
            ):
                raise ContractError("truncated mesh evidence is not the exact cap outcome")
        elif (
            self.emitted_candidate_count != len(self.candidate_pairs)
            or self.emitted_candidate_count >= MESH_PAIR_CANDIDATE_LIMIT
        ):
            raise ContractError("non-truncated mesh evidence reached the frozen candidate cap")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("MeshPairEvidence is sealed")


def validate_mesh_pair(
    first: Iterable[Triangle],
    second: Iterable[Triangle],
    *,
    material_witnesses_first: Iterable[Point3] = (),
    material_witnesses_second: Iterable[Point3] = (),
) -> MeshPairEvidence:
    """Strict no-crossing/no-enclosure validation over authoritative triangles."""

    left = tuple(first)
    right = tuple(second)
    if not left or not right:
        raise ContractError("mesh-pair validation requires two nonempty surfaces")
    minimum_a, minimum_b, minimum = minimum_surface_distance(left, right)
    try:
        candidate_pairs = tuple(
            sorted(
                enumerate_triangle_pairs(
                    DeterministicBVH.build(left),
                    DeterministicBVH.build(right),
                    maximum_squared_distance=Fraction(),
                    candidate_limit=MESH_PAIR_CANDIDATE_LIMIT,
                )
            )
        )
    except CandidateLimitError:
        return MeshPairEvidence(
            MeshPairStatus.CANDIDATES_TRUNCATED,
            MESH_PAIR_CANDIDATE_LIMIT,
            (),
            (minimum_a, minimum_b),
            minimum,
        )
    by_left = {row.face_id: row for row in left}
    by_right = {row.face_id: row for row in right}
    classifications = tuple(
        classify_triangle_intersection(by_left[face_a], by_right[face_b]).kind
        for face_a, face_b in candidate_pairs
    )
    if TriangleIntersectionKind.PROPER_CROSSING in classifications:
        status = MeshPairStatus.PROPER_CROSSING
    elif TriangleIntersectionKind.EPSILON_AMBIGUOUS in classifications:
        status = MeshPairStatus.AMBIGUOUS
    else:
        status = MeshPairStatus.CLEAR
        for point in material_witnesses_first:
            if classify_winding(point, right).classification is not WindingClassification.OUTSIDE:
                status = MeshPairStatus.SOLID_OVERLAP
                break
        if status is MeshPairStatus.CLEAR:
            for point in material_witnesses_second:
                if classify_winding(point, left).classification is not WindingClassification.OUTSIDE:
                    status = MeshPairStatus.SOLID_OVERLAP
                    break
    return MeshPairEvidence(
        status,
        len(candidate_pairs),
        candidate_pairs,
        (minimum_a, minimum_b),
        minimum,
    )
