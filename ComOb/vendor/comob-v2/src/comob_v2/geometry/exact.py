"""Exact dyadic/rational primitives for the reference geometry routines.

World-space coordinates arrive as finite IEEE-754 binary64 values.  Converting
them with :meth:`fractions.Fraction.from_float` preserves their exact dyadic
value; all subsequent topology and threshold decisions use rational arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Sequence, TypeAlias

from comob_v2.contracts.errors import ContractError


ScalarInput: TypeAlias = int | float | Fraction
Point2: TypeAlias = tuple[Fraction, Fraction]
Point3: TypeAlias = tuple[Fraction, Fraction, Fraction]


def as_fraction(value: ScalarInput) -> Fraction:
    """Return one finite scalar as an exact rational.

    Booleans are rejected even though ``bool`` subclasses ``int``.  Decimal
    text is intentionally not accepted on this geometry boundary.
    """

    if isinstance(value, bool):
        raise ContractError("geometry scalars may not be booleans")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("geometry scalars must be finite")
        return Fraction.from_float(value)
    raise ContractError("geometry scalar must be int, float, or Fraction")


def as_point2(value: Sequence[ScalarInput]) -> Point2:
    if len(value) != 2:
        raise ContractError("a 2D point must have exactly two components")
    return (as_fraction(value[0]), as_fraction(value[1]))


def as_point3(value: Sequence[ScalarInput]) -> Point3:
    if len(value) != 3:
        raise ContractError("a 3D point must have exactly three components")
    return (as_fraction(value[0]), as_fraction(value[1]), as_fraction(value[2]))


def add3(left: Point3, right: Point3) -> Point3:
    return tuple(a + b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def sub3(left: Point3, right: Point3) -> Point3:
    return tuple(a - b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def scale3(vector: Point3, scalar: Fraction) -> Point3:
    return tuple(component * scalar for component in vector)  # type: ignore[return-value]


def dot3(left: Point3, right: Point3) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction())


def cross3(left: Point3, right: Point3) -> Point3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def norm_squared3(vector: Point3) -> Fraction:
    return dot3(vector, vector)


def distance_squared3(left: Point3, right: Point3) -> Fraction:
    return norm_squared3(sub3(left, right))


def midpoint3(left: Point3, right: Point3) -> Point3:
    return scale3(add3(left, right), Fraction(1, 2))


def orient2d(a: Point2, b: Point2, c: Point2) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def orient3d(a: Point3, b: Point3, c: Point3, d: Point3) -> Fraction:
    """Exact signed tetrahedral determinant ``det(b-a,c-a,d-a)``."""

    return dot3(cross3(sub3(b, a), sub3(c, a)), sub3(d, a))


def triangle_normal(vertices: tuple[Point3, Point3, Point3]) -> Point3:
    return cross3(sub3(vertices[1], vertices[0]), sub3(vertices[2], vertices[0]))


def dominant_axis(vector: Point3) -> int:
    """Largest absolute component with the approved X/Y/Z tie order."""

    magnitudes = tuple(abs(component) for component in vector)
    maximum = max(magnitudes)
    return next(index for index, value in enumerate(magnitudes) if value == maximum)


def drop_axis(point: Point3, axis: int) -> Point2:
    if axis not in (0, 1, 2):
        raise ContractError("drop axis must be X, Y, or Z")
    return tuple(point[index] for index in range(3) if index != axis)  # type: ignore[return-value]


def materialize_world_point(
    matrix_row_major: Sequence[float], point: Sequence[float]
) -> Point3:
    """Materialize a point with the contract's written binary64 operation order.

    Python's individual ``*`` and ``+`` operations round to binary64 on the
    supported CPython build.  Calls to ``sum``/BLAS and fused operations are
    deliberately avoided.
    """

    if len(matrix_row_major) != 16 or len(point) != 3:
        raise ContractError("world materialization requires a 4x4 matrix and vec3")
    matrix = tuple(float(value) for value in matrix_row_major)
    source = tuple(float(value) for value in point)
    if not all(math.isfinite(value) for value in (*matrix, *source)):
        raise ContractError("world materialization inputs must be finite")
    output: list[Fraction] = []
    for row in range(3):
        base = 4 * row
        p0 = matrix[base] * source[0]
        p1 = matrix[base + 1] * source[1]
        p2 = matrix[base + 2] * source[2]
        value = ((p0 + p1) + p2) + matrix[base + 3]
        if not math.isfinite(value):
            raise ContractError("world materialization produced a non-finite value")
        output.append(Fraction.from_float(value))
    return tuple(output)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class AABB:
    minimum: Point3
    maximum: Point3

    def __post_init__(self) -> None:
        if any(low > high for low, high in zip(self.minimum, self.maximum, strict=True)):
            raise ContractError("AABB minimum exceeds maximum")

    @classmethod
    def from_points(cls, points: Iterable[Point3]) -> "AABB":
        rows = tuple(points)
        if not rows:
            raise ContractError("cannot build an AABB from no points")
        return cls(
            tuple(min(point[axis] for point in rows) for axis in range(3)),  # type: ignore[arg-type]
            tuple(max(point[axis] for point in rows) for axis in range(3)),  # type: ignore[arg-type]
        )

    @classmethod
    def union(cls, boxes: Iterable["AABB"]) -> "AABB":
        rows = tuple(boxes)
        if not rows:
            raise ContractError("cannot union no AABBs")
        return cls(
            tuple(min(box.minimum[axis] for box in rows) for axis in range(3)),  # type: ignore[arg-type]
            tuple(max(box.maximum[axis] for box in rows) for axis in range(3)),  # type: ignore[arg-type]
        )

    def squared_distance(self, other: "AABB") -> Fraction:
        result = Fraction()
        for axis in range(3):
            if self.maximum[axis] < other.minimum[axis]:
                delta = other.minimum[axis] - self.maximum[axis]
            elif other.maximum[axis] < self.minimum[axis]:
                delta = self.minimum[axis] - other.maximum[axis]
            else:
                delta = Fraction()
            result += delta * delta
        return result


@dataclass(frozen=True, slots=True)
class Triangle:
    face_id: int
    vertices: tuple[Point3, Point3, Point3]

    def __post_init__(self) -> None:
        if isinstance(self.face_id, bool) or not isinstance(self.face_id, int) or self.face_id < 0:
            raise ContractError("triangle face_id must be a nonnegative integer")
        if len(self.vertices) != 3:
            raise ContractError("triangle must have exactly three vertices")
        if norm_squared3(self.normal) == 0:
            raise ContractError("degenerate triangle")

    @classmethod
    def from_values(
        cls, face_id: int, vertices: Sequence[Sequence[ScalarInput]]
    ) -> "Triangle":
        if len(vertices) != 3:
            raise ContractError("triangle must have exactly three vertices")
        converted = tuple(as_point3(point) for point in vertices)
        return cls(face_id, converted)  # type: ignore[arg-type]

    @property
    def normal(self) -> Point3:
        return triangle_normal(self.vertices)

    @property
    def normal_squared(self) -> Fraction:
        return norm_squared3(self.normal)

    @property
    def centroid(self) -> Point3:
        return tuple(
            sum((point[axis] for point in self.vertices), Fraction()) / 3
            for axis in range(3)
        )  # type: ignore[return-value]

    @property
    def aabb(self) -> AABB:
        return AABB.from_points(self.vertices)

    def cyclic_canonical_vertices(self) -> tuple[Point3, Point3, Point3]:
        rotations = tuple(
            self.vertices[offset:] + self.vertices[:offset] for offset in range(3)
        )
        return min(rotations)
