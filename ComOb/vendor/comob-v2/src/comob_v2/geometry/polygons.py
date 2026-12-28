"""Exact 2D polygon helpers with deterministic ordering."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.exact import Point2, as_point2, orient2d


def polygon_signed_area2(polygon: Sequence[Point2]) -> Fraction:
    if len(polygon) < 3:
        return Fraction()
    return sum(
        (
            polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
            - polygon[index][1] * polygon[(index + 1) % len(polygon)][0]
            for index in range(len(polygon))
        ),
        Fraction(),
    )


def canonical_loop(points: Iterable[Point2], *, ccw: bool = True) -> tuple[Point2, ...]:
    rows = tuple(points)
    if len(rows) < 3:
        raise ContractError("polygon loop needs at least three vertices")
    if rows[0] == rows[-1]:
        rows = rows[:-1]
    if len(set(rows)) < 3 or polygon_signed_area2(rows) == 0:
        raise ContractError("polygon loop has zero area")
    is_ccw = polygon_signed_area2(rows) > 0
    if is_ccw != ccw:
        rows = tuple(reversed(rows))
    smallest = min(range(len(rows)), key=lambda index: rows[index])
    return rows[smallest:] + rows[:smallest]


def convex_hull(points: Iterable[Point2]) -> tuple[Point2, ...]:
    rows = sorted(set(points))
    if len(rows) < 3:
        raise ContractError("convex hull needs at least three unique points")

    def build(sequence: Sequence[Point2]) -> list[Point2]:
        result: list[Point2] = []
        for point in sequence:
            while len(result) >= 2 and orient2d(result[-2], result[-1], point) <= 0:
                result.pop()
            result.append(point)
        return result

    lower = build(rows)
    upper = build(tuple(reversed(rows)))
    hull = tuple(lower[:-1] + upper[:-1])
    if len(hull) < 3 or polygon_signed_area2(hull) <= 0:
        raise ContractError("convex hull is collinear")
    return hull


def point_on_segment(point: Point2, start: Point2, end: Point2) -> bool:
    return (
        orient2d(start, end, point) == 0
        and min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
        and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    )


def point_in_loop_closed(point: Point2, loop: Sequence[Point2]) -> bool:
    """Exact even/odd membership; every boundary segment is included."""

    inside = False
    for index, start in enumerate(loop):
        end = loop[(index + 1) % len(loop)]
        if point_on_segment(point, start, end):
            return True
        if (start[1] > point[1]) != (end[1] > point[1]):
            intersection_x = start[0] + (
                (point[1] - start[1]) * (end[0] - start[0]) / (end[1] - start[1])
            )
            if intersection_x == point[0]:
                return True
            if intersection_x > point[0]:
                inside = not inside
    return inside


def point_in_polygon_with_holes_closed(
    point: Point2,
    outer: Sequence[Point2],
    holes: Sequence[Sequence[Point2]] = (),
) -> bool:
    if not point_in_loop_closed(point, outer):
        return False
    for hole in holes:
        if any(point_on_segment(point, hole[i], hole[(i + 1) % len(hole)]) for i in range(len(hole))):
            return True
        if point_in_loop_closed(point, hole):
            return False
    return True


def point_in_convex_closed(point: Point2, polygon: Sequence[Point2]) -> bool:
    if len(polygon) < 3 or polygon_signed_area2(polygon) <= 0:
        raise ContractError("convex membership requires a CCW nondegenerate polygon")
    return all(
        orient2d(polygon[index], polygon[(index + 1) % len(polygon)], point) >= 0
        for index in range(len(polygon))
    )


def point_in_convex_erosion(
    point: Point2, polygon: Sequence[Point2], radius: Fraction
) -> bool:
    """Test inclusion in an exact Euclidean erosion, boundary included."""

    if radius < 0:
        raise ContractError("erosion radius may not be negative")
    if len(polygon) < 3 or polygon_signed_area2(polygon) <= 0:
        raise ContractError("erosion requires a CCW convex polygon")
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        cross = orient2d(start, end, point)
        if cross < 0:
            return False
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        if cross * cross < radius * radius * (dx * dx + dy * dy):
            return False
    return True


def round_offset_hull(
    polygon: Sequence[Point2],
    radius: Fraction,
    *,
    segments: int = 64,
) -> tuple[Point2, ...]:
    """Deterministic polygonal round-join Minkowski offset.

    The 64 unit-circle vertices are materialized as binary64 and immediately
    converted to exact dyadics, matching the reference-path numeric boundary.
    """

    if radius < 0 or segments < 4 or segments % 4:
        raise ContractError("invalid round offset parameters")
    unique = tuple(sorted(set(polygon)))
    if len(unique) < 2:
        raise ContractError("round offset needs at least two unique points")
    base = convex_hull(unique) if len(unique) >= 3 else unique
    if radius == 0:
        if len(base) < 3:
            raise ContractError("a zero-radius segment has no polygonal area")
        return base
    circle = tuple(
        (
            Fraction.from_float(math.cos(2.0 * math.pi * index / segments)),
            Fraction.from_float(math.sin(2.0 * math.pi * index / segments)),
        )
        for index in range(segments)
    )
    return convex_hull(
        (point[0] + radius * unit[0], point[1] + radius * unit[1])
        for point in base
        for unit in circle
    )


def polygon_centroid(
    outer: Sequence[Point2], holes: Sequence[Sequence[Point2]] = ()
) -> Point2:
    """Exact area centroid of a canonical outer loop minus canonical holes."""

    loops = (tuple(outer), *(tuple(hole) for hole in holes))
    weighted_x = Fraction()
    weighted_y = Fraction()
    total_cross = Fraction()
    for loop_index, loop in enumerate(loops):
        sign = 1 if loop_index == 0 else -1
        area2 = abs(polygon_signed_area2(loop))
        if area2 == 0:
            raise ContractError("opening loop has zero area")
        local_x = Fraction()
        local_y = Fraction()
        for index, start in enumerate(loop):
            end = loop[(index + 1) % len(loop)]
            cross = start[0] * end[1] - end[0] * start[1]
            local_x += (start[0] + end[0]) * cross
            local_y += (start[1] + end[1]) * cross
        orientation = 1 if polygon_signed_area2(loop) > 0 else -1
        weighted_x += sign * orientation * local_x
        weighted_y += sign * orientation * local_y
        total_cross += sign * area2
    if total_cross == 0:
        raise ContractError("opening polygon has zero signed area")
    return weighted_x / (3 * total_cross), weighted_y / (3 * total_cross)


def clip_convex_polygon(
    subject: Sequence[Point2], clip: Sequence[Point2]
) -> tuple[Point2, ...]:
    """Exact Sutherland-Hodgman clipping against a convex polygon."""

    if polygon_signed_area2(clip) == 0:
        raise ContractError("clip polygon is degenerate")
    clip_rows = tuple(clip)
    if polygon_signed_area2(clip_rows) < 0:
        clip_rows = tuple(reversed(clip_rows))
    output = list(subject)
    for index, clip_start in enumerate(clip_rows):
        clip_end = clip_rows[(index + 1) % len(clip_rows)]
        if not output:
            break
        source = output
        output = []
        previous = source[-1]
        previous_side = orient2d(clip_start, clip_end, previous)
        for current in source:
            current_side = orient2d(clip_start, clip_end, current)
            if current_side >= 0:
                if previous_side < 0:
                    denominator = previous_side - current_side
                    t = previous_side / denominator
                    output.append(
                        (
                            previous[0] + t * (current[0] - previous[0]),
                            previous[1] + t * (current[1] - previous[1]),
                        )
                    )
                output.append(current)
            elif previous_side >= 0:
                denominator = previous_side - current_side
                t = previous_side / denominator
                output.append(
                    (
                        previous[0] + t * (current[0] - previous[0]),
                        previous[1] + t * (current[1] - previous[1]),
                    )
                )
            previous = current
            previous_side = current_side
        deduplicated: list[Point2] = []
        for point in output:
            if not deduplicated or point != deduplicated[-1]:
                deduplicated.append(point)
        if len(deduplicated) > 1 and deduplicated[0] == deduplicated[-1]:
            deduplicated.pop()
        output = deduplicated
    return tuple(output)
