"""Frozen units and explicit row-major transform conventions."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from comob_v2.contracts.errors import ContractError

LENGTH_UNIT = "metre"
MASS_UNIT = "kilogram"
ANGLE_UNIT = "radian"
QUATERNION_ORDER = "wxyz"
MATRIX_LAYOUT = "row-major-column-vector"
WORLD_FRAME = "right-handed-z-up"


def _finite(value: float, label: str) -> float:
    if not isinstance(value, float) or not math.isfinite(value):
        raise ContractError(f"{label} must be finite binary64")
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        raise ContractError(f"{label} cannot be negative zero")
    return value


def validate_units(*, length: str, mass: str, angle: str) -> None:
    expected = (LENGTH_UNIT, MASS_UNIT, ANGLE_UNIT)
    if (length, mass, angle) != expected:
        raise ContractError(f"unit mismatch: expected {expected!r}")


def validate_matrix(matrix: Sequence[float]) -> tuple[float, ...]:
    if len(matrix) != 16:
        raise ContractError("world transform must contain 16 row-major values")
    result = tuple(_finite(value, f"matrix[{index}]") for index, value in enumerate(matrix))
    if result[12:] != (0.0, 0.0, 0.0, 1.0):
        raise ContractError("world transform must have affine row [0,0,0,1]")
    return result


def transform_point(matrix: Sequence[float], point: Sequence[float]) -> tuple[float, float, float]:
    m = validate_matrix(matrix)
    if len(point) != 3:
        raise ContractError("point must have three coordinates")
    x, y, z = (_finite(value, f"point[{index}]") for index, value in enumerate(point))
    output: list[float] = []
    for row in range(3):
        offset = 4 * row
        p0 = m[offset] * x
        p1 = m[offset + 1] * y
        p2 = m[offset + 2] * z
        value = ((p0 + p1) + p2) + m[offset + 3]
        output.append(_finite(float(value), f"transformed[{row}]"))
    return output[0], output[1], output[2]


def compose_affine(left: Sequence[float], right: Sequence[float]) -> tuple[float, ...]:
    a = validate_matrix(left)
    b = validate_matrix(right)
    result: list[float] = []
    for row in range(4):
        for column in range(4):
            p0 = a[4 * row] * b[column]
            p1 = a[4 * row + 1] * b[4 + column]
            p2 = a[4 * row + 2] * b[8 + column]
            p3 = a[4 * row + 3] * b[12 + column]
            result.append(_finite(float(((p0 + p1) + p2) + p3), "composed matrix"))
    return validate_matrix(result)


def quaternion_wxyz_to_matrix(quaternion: Iterable[float], translation: Iterable[float]) -> tuple[float, ...]:
    q = tuple(quaternion)
    t = tuple(translation)
    if len(q) != 4 or len(t) != 3:
        raise ContractError("quaternion/translation arity mismatch")
    w, x, y, z = (_finite(value, f"quaternion[{index}]") for index, value in enumerate(q))
    tx, ty, tz = (_finite(value, f"translation[{index}]") for index, value in enumerate(t))
    norm_sq = ((w * w + x * x) + y * y) + z * z
    if not math.isclose(norm_sq, 1.0, rel_tol=0.0, abs_tol=2.0**-48):
        raise ContractError("quaternion must be unit length")
    matrix = (
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        tx,
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        ty,
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
        tz,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    return validate_matrix(tuple(float(value) for value in matrix))

