"""Deterministic generalized-winding solid membership reference."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math
from typing import Iterable

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.exact import Point3, Triangle
from comob_v2.geometry.triangles import METRIC_EPSILON_SQUARED, closest_point_on_triangle
from comob_v2.geometry.exact import distance_squared3


class WindingClassification(str, Enum):
    MATERIAL = "material"
    OUTSIDE = "outside"
    BOUNDARY_AMBIGUOUS = "boundary_ambiguous"
    WINDING_AMBIGUOUS = "winding_ambiguous"


@dataclass(frozen=True, slots=True)
class WindingResult:
    classification: WindingClassification
    winding: float | None
    minimum_surface_distance_squared: Fraction


def _pairwise_sum(values: tuple[float, ...]) -> float:
    if not values:
        return 0.0
    current = values
    while len(current) > 1:
        next_level = tuple(
            current[index] + current[index + 1]
            for index in range(0, len(current) - 1, 2)
        )
        if len(current) % 2:
            next_level += (current[-1],)
        current = next_level
    return current[0]


def _signed_solid_angle(point: Point3, triangle: Triangle) -> float:
    vectors = tuple(
        tuple(float(vertex[axis] - point[axis]) for axis in range(3))
        for vertex in triangle.vertices
    )
    a, b, c = vectors
    la = math.sqrt(sum(component * component for component in a))
    lb = math.sqrt(sum(component * component for component in b))
    lc = math.sqrt(sum(component * component for component in c))
    determinant = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    denominator = (
        la * lb * lc
        + (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) * lc
        + (b[0] * c[0] + b[1] * c[1] + b[2] * c[2]) * la
        + (c[0] * a[0] + c[1] * a[1] + c[2] * a[2]) * lb
    )
    value = 2.0 * math.atan2(determinant, denominator)
    if not math.isfinite(value):
        raise ContractError("solid-angle evaluation was non-finite")
    return value


def generalized_winding_number(point: Point3, triangles: Iterable[Triangle]) -> float:
    rows = tuple(
        sorted(
            triangles,
            key=lambda triangle: (triangle.cyclic_canonical_vertices(), triangle.face_id),
        )
    )
    if not rows:
        raise ContractError("winding query needs at least one triangle")
    angles = tuple(_signed_solid_angle(point, triangle) for triangle in rows)
    winding = _pairwise_sum(angles) / (4.0 * math.pi)
    if not math.isfinite(winding):
        raise ContractError("winding accumulation was non-finite")
    return winding


def classify_winding(point: Point3, triangles: Iterable[Triangle]) -> WindingResult:
    rows = tuple(triangles)
    if not rows:
        raise ContractError("winding query needs at least one triangle")
    distances = tuple(
        distance_squared3(point, closest_point_on_triangle(point, triangle))
        for triangle in rows
    )
    minimum = min(distances)
    if minimum <= METRIC_EPSILON_SQUARED:
        return WindingResult(WindingClassification.BOUNDARY_AMBIGUOUS, None, minimum)
    winding = generalized_winding_number(point, rows)
    if 0.75 <= winding <= 1.25:
        classification = WindingClassification.MATERIAL
    elif abs(winding) <= 0.25:
        classification = WindingClassification.OUTSIDE
    else:
        classification = WindingClassification.WINDING_AMBIGUOUS
    return WindingResult(classification, winding, minimum)
