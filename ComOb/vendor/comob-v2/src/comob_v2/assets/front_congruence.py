"""Fixed-correspondence 3D-FRONT repeated-UUID congruence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import sqrt

import numpy as np

from comob_v2.assets.canonical import AssetRejected
from comob_v2.contracts.errors import CanonicalizationError


ANCHOR_RATIO = 1e-6
MAX_NORMALIZED_RESIDUAL = 2e-6
RMS_NORMALIZED_RESIDUAL = 5e-7


@dataclass(frozen=True, slots=True)
class FrontOccurrence:
    key: str
    layout_hash: str
    positions: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise CanonicalizationError("3D-FRONT occurrence key must be nonempty")
        if (
            not isinstance(self.layout_hash, str)
            or len(self.layout_hash) != 64
            or any(character not in "0123456789abcdef" for character in self.layout_hash)
        ):
            raise CanonicalizationError("3D-FRONT layout hash must be lowercase SHA-256")
        positions = np.ascontiguousarray(self.positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) < 4:
            raise CanonicalizationError("3D-FRONT positions must have shape (N,3), N>=4")
        if not np.isfinite(positions).all():
            raise CanonicalizationError("3D-FRONT positions must be finite")
        positions.setflags(write=False)
        object.__setattr__(self, "positions", positions)


@dataclass(frozen=True, slots=True)
class FrontAlignment:
    occurrence_key: str
    scale: float
    rotation: tuple[float, ...]
    translation: tuple[float, float, float]
    maximum_normalized_residual: float
    rms_normalized_residual: float
    aligned_positions_sha256: str


@dataclass(frozen=True, slots=True)
class FrontCongruenceResult:
    representative_key: str
    anchor_indices: tuple[int, int, int, int]
    alignments: tuple[FrontAlignment, ...]


def _reject(message: str) -> None:
    raise AssetRejected("front_identity_inconsistent", message)


def _extent(positions: np.ndarray) -> float:
    value = float(np.max(np.ptp(positions, axis=0)))
    if not np.isfinite(value) or value <= 0.0:
        _reject("3D-FRONT occurrence has zero extent")
    return value


def _anchors(positions: np.ndarray) -> tuple[int, int, int, int]:
    extent = _extent(positions)
    threshold = ANCHOR_RATIO * extent
    first = 0
    delta = positions - positions[first]
    distance2 = np.einsum("ij,ij->i", delta, delta)
    distance2[first] = -1.0
    second = int(np.argmax(distance2))
    if distance2[second] < threshold * threshold:
        _reject("3D-FRONT occurrence has no second anchor")
    direction = positions[second] - positions[first]
    direction2 = float(np.dot(direction, direction))
    cross = np.cross(delta, direction)
    line_distance2 = np.einsum("ij,ij->i", cross, cross) / direction2
    line_distance2[first] = -1.0
    line_distance2[second] = -1.0
    third = int(np.argmax(line_distance2))
    if line_distance2[third] < threshold * threshold:
        _reject("3D-FRONT occurrence has no non-collinear anchor")
    plane_normal = np.cross(direction, positions[third] - positions[first])
    normal2 = float(np.dot(plane_normal, plane_normal))
    plane_distance2 = np.square(delta @ plane_normal) / normal2
    plane_distance2[first] = -1.0
    plane_distance2[second] = -1.0
    plane_distance2[third] = -1.0
    fourth = int(np.argmax(plane_distance2))
    if plane_distance2[fourth] < threshold * threshold:
        _reject("3D-FRONT occurrence has no handedness witness")
    return first, second, third, fourth


def _frame(positions: np.ndarray, anchors: tuple[int, int, int, int]) -> np.ndarray:
    first, second, third, _ = anchors
    axis_x = positions[second] - positions[first]
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = positions[third] - positions[first]
    axis_y = axis_y - float(np.dot(axis_y, axis_x)) * axis_x
    axis_y = axis_y / np.linalg.norm(axis_y)
    axis_z = np.cross(axis_x, axis_y)
    axis_z = axis_z / np.linalg.norm(axis_z)
    return np.column_stack((axis_x, axis_y, axis_z))


def _alignment(
    representative: FrontOccurrence,
    occurrence: FrontOccurrence,
    anchors: tuple[int, int, int, int],
) -> FrontAlignment:
    ref = representative.positions
    dst = occurrence.positions
    ref_frame = _frame(ref, anchors)
    dst_frame = _frame(dst, anchors)
    first, second, _, witness = anchors
    reference_distance = float(np.linalg.norm(ref[second] - ref[first]))
    destination_distance = float(np.linalg.norm(dst[second] - dst[first]))
    scale = destination_distance / reference_distance
    if not np.isfinite(scale) or scale <= 0.0:
        _reject("3D-FRONT similarity has invalid scale")
    rotation = dst_frame @ ref_frame.T
    determinant = float(np.linalg.det(rotation))
    if not np.isfinite(determinant) or determinant <= 0.0:
        _reject("3D-FRONT similarity is not a proper rotation")
    ref_side = float(np.dot(ref[witness] - ref[first], ref_frame[:, 2]))
    dst_side = float(np.dot(dst[witness] - dst[first], dst_frame[:, 2]))
    if ref_side == 0.0 or dst_side == 0.0 or (ref_side > 0.0) != (dst_side > 0.0):
        _reject("3D-FRONT handedness witness changed side")
    translation = dst[first] - scale * (rotation @ ref[first])
    predicted = scale * (ref @ rotation.T) + translation
    residual = predicted - dst
    destination_extent = _extent(dst)
    maximum = float(np.max(np.abs(residual))) / destination_extent
    rms = sqrt(float(np.mean(np.sum(residual * residual, axis=1)))) / destination_extent
    if maximum > MAX_NORMALIZED_RESIDUAL or rms > RMS_NORMALIZED_RESIDUAL:
        _reject("3D-FRONT corresponding vertices exceed residual thresholds")
    aligned = ((dst - translation) @ rotation) / scale
    quantization = ANCHOR_RATIO * _extent(ref)
    aligned_integer = np.rint(aligned / quantization).astype("<i8")
    aligned_hash = hashlib.sha256(aligned_integer.tobytes(order="C")).hexdigest()
    return FrontAlignment(
        occurrence_key=occurrence.key,
        scale=scale,
        rotation=tuple(float(value) for value in rotation.reshape(-1)),
        translation=tuple(float(value) for value in translation),
        maximum_normalized_residual=maximum,
        rms_normalized_residual=rms,
        aligned_positions_sha256=aligned_hash,
    )


def front_anchor_indices(representative: FrontOccurrence) -> tuple[int, int, int, int]:
    """Choose well-conditioned, fixed-correspondence anchors for one group."""

    return _anchors(representative.positions)


def align_front_occurrence(
    representative: FrontOccurrence,
    occurrence: FrontOccurrence,
    anchors: tuple[int, int, int, int],
) -> FrontAlignment:
    """Verify one occurrence against an already chosen representative.

    This bounded pair API lets the full UUID inventory stream large repeated
    groups without retaining every decoded position array at once.
    """

    if occurrence.layout_hash != representative.layout_hash:
        _reject("3D-FRONT occurrence layouts differ")
    if occurrence.positions.shape != representative.positions.shape:
        _reject("3D-FRONT fixed vertex correspondence is incomplete")
    if (
        len(anchors) != 4
        or len(set(anchors)) != 4
        or any(isinstance(index, bool) or not isinstance(index, int) for index in anchors)
        or any(index < 0 or index >= len(representative.positions) for index in anchors)
    ):
        raise CanonicalizationError("3D-FRONT anchor indices are invalid")
    return _alignment(representative, occurrence, anchors)


def verify_front_congruence(occurrences: list[FrontOccurrence] | tuple[FrontOccurrence, ...]) -> FrontCongruenceResult:
    """Verify one UUID group and choose its deterministic representative."""

    rows = tuple(sorted(occurrences, key=lambda item: item.key.encode("utf-8")))
    if not rows:
        _reject("3D-FRONT UUID group is empty")
    if len({row.key for row in rows}) != len(rows):
        _reject("3D-FRONT occurrence keys are not unique")
    representative = rows[0]
    if any(row.layout_hash != representative.layout_hash for row in rows):
        _reject("3D-FRONT occurrence layouts differ")
    if any(row.positions.shape != representative.positions.shape for row in rows):
        _reject("3D-FRONT fixed vertex correspondence is incomplete")
    anchors = front_anchor_indices(representative)
    alignments = tuple(align_front_occurrence(representative, row, anchors) for row in rows)
    return FrontCongruenceResult(representative.key, anchors, alignments)
