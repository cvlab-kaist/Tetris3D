"""Exact triangle/segment/plane predicates and closed-triangle distance."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from itertools import product
from typing import Iterable, Sequence

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.exact import (
    Point2,
    Point3,
    Triangle,
    add3,
    cross3,
    distance_squared3,
    dominant_axis,
    dot3,
    drop_axis,
    norm_squared3,
    scale3,
    sub3,
)
from comob_v2.geometry.polygons import clip_convex_polygon, polygon_signed_area2


METRIC_EPSILON = Fraction(1, 100_000_000)
METRIC_EPSILON_SQUARED = METRIC_EPSILON * METRIC_EPSILON
C1_SQ = Fraction(9_996_954_135_095_479, 10_000_000_000_000_000)


class TriangleIntersectionKind(str, Enum):
    SEPARATED = "separated"
    TANGENT = "tangent"
    COPLANAR_BOUNDARY_CONTACT = "coplanar_boundary_contact"
    EPSILON_AMBIGUOUS = "epsilon_ambiguous"
    PROPER_CROSSING = "proper_crossing"


@dataclass(frozen=True, slots=True)
class TriangleIntersection:
    kind: TriangleIntersectionKind
    points: tuple[Point3, ...] = ()
    overlap_length_squared: Fraction = Fraction()
    overlap_area_squared: Fraction = Fraction()


@dataclass(frozen=True, slots=True)
class TriangleDistance:
    squared_distance: Fraction
    point_a: Point3
    point_b: Point3


def signed_plane_value(triangle: Triangle, point: Point3) -> Fraction:
    return dot3(triangle.normal, sub3(point, triangle.vertices[0]))


def segment_plane_intersection(
    start: Point3, end: Point3, plane: Triangle
) -> Point3 | None:
    """Return an exact segment-plane point, or ``None`` for no unique hit."""

    start_value = signed_plane_value(plane, start)
    end_value = signed_plane_value(plane, end)
    if start_value == end_value:
        return None
    parameter = start_value / (start_value - end_value)
    if not 0 <= parameter <= 1:
        return None
    return add3(start, scale3(sub3(end, start), parameter))


def _unique_points(points: Iterable[Point3]) -> tuple[Point3, ...]:
    return tuple(sorted(set(points)))


def _triangle_plane_section(
    triangle: Triangle, plane: Triangle
) -> tuple[tuple[Point3, ...], bool, bool]:
    """Return section points, whether it is a triangle edge, and near-plane use."""

    values = tuple(signed_plane_value(plane, point) for point in triangle.vertices)
    if all(value > 0 for value in values) or all(value < 0 for value in values):
        return (), False, False
    near = any(
        value != 0
        and value * value <= METRIC_EPSILON_SQUARED * plane.normal_squared
        for value in values
    )
    points: list[Point3] = [
        point for point, value in zip(triangle.vertices, values, strict=True) if value == 0
    ]
    for first, second in ((0, 1), (1, 2), (2, 0)):
        left = values[first]
        right = values[second]
        if left * right < 0:
            parameter = left / (left - right)
            points.append(
                add3(
                    triangle.vertices[first],
                    scale3(sub3(triangle.vertices[second], triangle.vertices[first]), parameter),
                )
            )
    return _unique_points(points), sum(value == 0 for value in values) >= 2, near


def _point_at_axis(
    points: Sequence[Point3], axis: int, coordinate: Fraction
) -> Point3:
    if len(points) == 1:
        if points[0][axis] != coordinate:
            raise ContractError("point is not on requested intersection coordinate")
        return points[0]
    first, second = min(points), max(points)
    if first[axis] == second[axis]:
        first, second = points[0], points[-1]
    denominator = second[axis] - first[axis]
    if denominator == 0:
        raise ContractError("dominant line axis unexpectedly has zero range")
    parameter = (coordinate - first[axis]) / denominator
    return add3(first, scale3(sub3(second, first), parameter))


def _lift_from_projection(point: Point2, plane: Triangle, dropped_axis: int) -> Point3:
    normal = plane.normal
    if normal[dropped_axis] == 0:
        raise ContractError("cannot lift through a zero dominant plane component")
    coordinates: list[Fraction | None] = []
    projected_index = 0
    for axis in range(3):
        if axis == dropped_axis:
            coordinates.append(None)
        else:
            coordinates.append(point[projected_index])
            projected_index += 1
    anchor = plane.vertices[0]
    residual = sum(
        (
            normal[axis] * (coordinates[axis] - anchor[axis])  # type: ignore[operator]
            for axis in range(3)
            if axis != dropped_axis
        ),
        Fraction(),
    )
    coordinates[dropped_axis] = anchor[dropped_axis] - residual / normal[dropped_axis]
    return tuple(coordinates)  # type: ignore[return-value]


def _coplanar_intersection(first: Triangle, second: Triangle) -> TriangleIntersection:
    axis = dominant_axis(first.normal)
    first_2d = tuple(drop_axis(point, axis) for point in first.vertices)
    second_2d = tuple(drop_axis(point, axis) for point in second.vertices)
    clipped = clip_convex_polygon(first_2d, second_2d)
    if not clipped:
        return TriangleIntersection(TriangleIntersectionKind.SEPARATED)
    points = _unique_points(_lift_from_projection(point, first, axis) for point in clipped)
    projected_area2 = abs(polygon_signed_area2(clipped))
    if projected_area2 == 0:
        return TriangleIntersection(TriangleIntersectionKind.TANGENT, points)

    # actual_area^2 = (projected_area2/2)^2 * |n|^2 / n_axis^2
    actual_area_squared = (
        projected_area2
        * projected_area2
        * first.normal_squared
        / (4 * first.normal[axis] * first.normal[axis])
    )
    if actual_area_squared <= METRIC_EPSILON_SQUARED * METRIC_EPSILON_SQUARED:
        return TriangleIntersection(
            TriangleIntersectionKind.EPSILON_AMBIGUOUS,
            points,
            overlap_area_squared=actual_area_squared,
        )
    normal_dot = dot3(first.normal, second.normal)
    opposed = (
        normal_dot < 0
        and normal_dot * normal_dot
        >= C1_SQ * first.normal_squared * second.normal_squared
    )
    return TriangleIntersection(
        (
            TriangleIntersectionKind.COPLANAR_BOUNDARY_CONTACT
            if opposed
            else TriangleIntersectionKind.EPSILON_AMBIGUOUS
        ),
        points,
        overlap_area_squared=actual_area_squared,
    )


def classify_triangle_intersection(
    first: Triangle, second: Triangle
) -> TriangleIntersection:
    """Classify a pair using the approved exact epsilon boundary semantics."""

    normal_cross = cross3(first.normal, second.normal)
    second_values = tuple(signed_plane_value(first, point) for point in second.vertices)
    first_values = tuple(signed_plane_value(second, point) for point in first.vertices)

    if norm_squared3(normal_cross) == 0:
        if all(value == 0 for value in second_values) and all(
            value == 0 for value in first_values
        ):
            return _coplanar_intersection(first, second)
        return TriangleIntersection(TriangleIntersectionKind.SEPARATED)

    if (
        all(value > 0 for value in second_values)
        or all(value < 0 for value in second_values)
        or all(value > 0 for value in first_values)
        or all(value < 0 for value in first_values)
    ):
        return TriangleIntersection(TriangleIntersectionKind.SEPARATED)

    first_section, first_on_edge, first_near = _triangle_plane_section(first, second)
    second_section, second_on_edge, second_near = _triangle_plane_section(second, first)
    if not first_section or not second_section:
        return TriangleIntersection(TriangleIntersectionKind.SEPARATED)

    axis = dominant_axis(normal_cross)
    first_low = min(point[axis] for point in first_section)
    first_high = max(point[axis] for point in first_section)
    second_low = min(point[axis] for point in second_section)
    second_high = max(point[axis] for point in second_section)
    low = max(first_low, second_low)
    high = min(first_high, second_high)
    if low > high:
        return TriangleIntersection(TriangleIntersectionKind.SEPARATED)

    low_point = _point_at_axis(first_section, axis, low)
    if low == high:
        if first_near or second_near:
            return TriangleIntersection(
                TriangleIntersectionKind.EPSILON_AMBIGUOUS, (low_point,)
            )
        return TriangleIntersection(TriangleIntersectionKind.TANGENT, (low_point,))
    high_point = _point_at_axis(first_section, axis, high)
    points = tuple(sorted((low_point, high_point)))
    length_squared = distance_squared3(low_point, high_point)
    if first_near or second_near:
        return TriangleIntersection(
            TriangleIntersectionKind.EPSILON_AMBIGUOUS,
            points,
            overlap_length_squared=length_squared,
        )
    if first_on_edge or second_on_edge:
        return TriangleIntersection(
            TriangleIntersectionKind.TANGENT,
            points,
            overlap_length_squared=length_squared,
        )
    if length_squared <= METRIC_EPSILON_SQUARED:
        return TriangleIntersection(
            TriangleIntersectionKind.EPSILON_AMBIGUOUS,
            points,
            overlap_length_squared=length_squared,
        )
    return TriangleIntersection(
        TriangleIntersectionKind.PROPER_CROSSING,
        points,
        overlap_length_squared=length_squared,
    )


def closest_point_on_segment(point: Point3, start: Point3, end: Point3) -> Point3:
    direction = sub3(end, start)
    denominator = norm_squared3(direction)
    if denominator == 0:
        return start
    parameter = dot3(sub3(point, start), direction) / denominator
    parameter = max(Fraction(), min(Fraction(1), parameter))
    return add3(start, scale3(direction, parameter))


def closest_point_on_triangle(point: Point3, triangle: Triangle) -> Point3:
    """Exact closed-triangle projection using Voronoi-region tests."""

    a, b, c = triangle.vertices
    ab = sub3(b, a)
    ac = sub3(c, a)
    ap = sub3(point, a)
    d1 = dot3(ab, ap)
    d2 = dot3(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a

    bp = sub3(point, b)
    d3 = dot3(ab, bp)
    d4 = dot3(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        parameter = d1 / (d1 - d3)
        return add3(a, scale3(ab, parameter))

    cp = sub3(point, c)
    d5 = dot3(ab, cp)
    d6 = dot3(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        parameter = d2 / (d2 - d6)
        return add3(a, scale3(ac, parameter))

    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        parameter = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return add3(b, scale3(sub3(c, b), parameter))

    denominator = va + vb + vc
    if denominator == 0:
        raise ContractError("degenerate triangle projection")
    v = vb / denominator
    w = vc / denominator
    return add3(a, add3(scale3(ab, v), scale3(ac, w)))


def closest_points_on_segments(
    a0: Point3, a1: Point3, b0: Point3, b1: Point3
) -> tuple[Point3, Point3]:
    """Exact constrained minimizer with lexicographic continuum tie-breaking."""

    candidates: list[tuple[Point3, Point3]] = []
    for point in (a0, a1):
        candidates.append((point, closest_point_on_segment(point, b0, b1)))
    for point in (b0, b1):
        candidates.append((closest_point_on_segment(point, a0, a1), point))

    u = sub3(a1, a0)
    v = sub3(b1, b0)
    w = sub3(a0, b0)
    aa = dot3(u, u)
    bb = dot3(u, v)
    cc = dot3(v, v)
    dd = dot3(u, w)
    ee = dot3(v, w)
    determinant = aa * cc - bb * bb
    if determinant != 0:
        s = (bb * ee - cc * dd) / determinant
        t = (aa * ee - bb * dd) / determinant
        if 0 <= s <= 1 and 0 <= t <= 1:
            candidates.append((add3(a0, scale3(u, s)), add3(b0, scale3(v, t))))
    return min(candidates, key=lambda pair: (distance_squared3(*pair), pair))


def triangle_distance(first: Triangle, second: Triangle) -> TriangleDistance:
    """Exact minimum closed-triangle distance and canonical witness pair."""

    intersection = classify_triangle_intersection(first, second)
    if intersection.kind is not TriangleIntersectionKind.SEPARATED:
        if not intersection.points:
            raise ContractError("intersecting triangles yielded no canonical witness")
        point = min(intersection.points)
        return TriangleDistance(Fraction(), point, point)

    candidates: list[tuple[Point3, Point3]] = []
    for point in first.vertices:
        candidates.append((point, closest_point_on_triangle(point, second)))
    for point in second.vertices:
        candidates.append((closest_point_on_triangle(point, first), point))
    first_edges = tuple(
        (first.vertices[index], first.vertices[(index + 1) % 3]) for index in range(3)
    )
    second_edges = tuple(
        (second.vertices[index], second.vertices[(index + 1) % 3]) for index in range(3)
    )
    candidates.extend(
        closest_points_on_segments(*edge_a, *edge_b)
        for edge_a, edge_b in product(first_edges, second_edges)
    )
    point_a, point_b = min(
        candidates, key=lambda pair: (distance_squared3(*pair), pair[0], pair[1])
    )
    return TriangleDistance(distance_squared3(point_a, point_b), point_a, point_b)
