"""Deterministic 8,192-point containment surface sampling contract."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import math
from typing import Iterable

import numpy as np
from scipy.stats import qmc

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.exact import Point3, Triangle


CONTAINMENT_SAMPLE_COUNT = 8192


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


def canonical_sampling_triangles(triangles: Iterable[Triangle]) -> tuple[Triangle, ...]:
    """Canonicalize by cyclic rotation only, sort coordinates, remove duplicates."""

    canonical: dict[tuple[Point3, Point3, Point3], Triangle] = {}
    for triangle in triangles:
        vertices = triangle.cyclic_canonical_vertices()
        current = canonical.get(vertices)
        if current is None or triangle.face_id < current.face_id:
            canonical[vertices] = Triangle(triangle.face_id, vertices)
    rows = tuple(sorted(canonical.values(), key=lambda row: row.vertices))
    if not rows:
        raise ContractError("surface sampling needs at least one triangle")
    return rows


def _binary64_area(triangle: Triangle) -> float:
    points = tuple(tuple(float(component) for component in point) for point in triangle.vertices)
    first = tuple(points[1][axis] - points[0][axis] for axis in range(3))
    second = tuple(points[2][axis] - points[0][axis] for axis in range(3))
    cross = (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )
    area = 0.5 * math.sqrt((cross[0] * cross[0] + cross[1] * cross[1]) + cross[2] * cross[2])
    if not math.isfinite(area) or area <= 0:
        raise ContractError("surface sampling encountered a nonpositive area")
    return area


def containment_surface_samples(
    asset_id: str, triangles: Iterable[Triangle]
) -> tuple[Point3, ...]:
    rows = canonical_sampling_triangles(triangles)
    areas = tuple(_binary64_area(row) for row in rows)
    total = _pairwise_sum(areas)
    cumulative: list[float] = []
    running = 0.0
    for area in areas:
        running = running + area
        cumulative.append(running / total)
    cumulative[-1] = 1.0
    seed_bytes = hashlib.sha256(
        b"containment-surface-v1" + asset_id.encode("utf-8")
    ).digest()[:4]
    seed = int.from_bytes(seed_bytes, "big")
    sobol = qmc.Sobol(d=3, scramble=True, seed=seed)
    coordinates = sobol.random_base2(m=13)
    if coordinates.shape != (CONTAINMENT_SAMPLE_COUNT, 3):
        raise ContractError("Sobol sampler returned the wrong shape")
    result: list[Point3] = []
    for selector, first_coordinate, second_coordinate in coordinates:
        triangle_index = int(np.searchsorted(cumulative, selector, side="left"))
        triangle_index = min(triangle_index, len(rows) - 1)
        triangle = rows[triangle_index]
        root = math.sqrt(first_coordinate)
        weights = (1.0 - root, root * (1.0 - second_coordinate), root * second_coordinate)
        point_float = tuple(
            (weights[0] * float(triangle.vertices[0][axis])
             + weights[1] * float(triangle.vertices[1][axis]))
            + weights[2] * float(triangle.vertices[2][axis])
            for axis in range(3)
        )
        if not all(math.isfinite(value) for value in point_float):
            raise ContractError("surface sampling produced a non-finite point")
        result.append(tuple(Fraction.from_float(value) for value in point_float))  # type: ignore[arg-type]
    return tuple(result)
