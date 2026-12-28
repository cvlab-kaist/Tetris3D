"""Requested-label-independent reduction of settled physical evidence.

The proposal category is deliberately absent from this module.  It converts
the same quiet-window observations into the same relation graph regardless of
which sampler produced the pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
import struct
from typing import Any, Iterable

import numpy as np

from comob_v2.contracts.errors import ContractError
from comob_v2.interactions.relations import NodeRelations, PairRelations, SceneRelations


CONTACT_FRACTION_MIN = 0.80
GROUND_FRACTION_MIN = 0.80
LATERAL_FRACTION_MIN = 0.20
SUPPORT_WEIGHT_FRACTION_MIN = 0.20
QUIET_LINEAR_SPEED_MAX = 0.01
QUIET_ANGULAR_SPEED_MAX = 0.05
STABLE_POSE_DRIFT_DEGREES_MAX = 12.0
INCLINED_DEGREES_MIN = 10.0
COUNTERFACTUAL_FALL_DEGREES_MIN = 12.0
COUNTERFACTUAL_DROP_M_MIN = 0.03
PENETRATION_TOLERANCE_M = 0.001
CAVITY_RIM_TOLERANCE = 0.02


def _finite_tuple(values: Iterable[float], length: int, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != length or not all(math.isfinite(value) for value in result):
        raise ContractError(f"{name} must contain {length} finite values")
    return result


@dataclass(frozen=True, slots=True)
class ObjectObservation:
    object_id: str
    center_xyz: tuple[float, float, float]
    position_xyz: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    scale_m: float
    mass_kg: float
    ground_contact_fraction: float
    isolated_stable: bool
    stable_pose_drift_degrees: float
    maximum_linear_speed_m_s: float
    maximum_angular_speed_rad_s: float
    proxy_vertices_world: tuple[tuple[float, float, float], ...]
    cavity_witnesses: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.object_id.startswith("obj_"):
            raise ContractError("object observation needs a canonical object ID")
        _finite_tuple(self.center_xyz, 3, "object center")
        _finite_tuple(self.position_xyz, 3, "object position")
        quaternion = _finite_tuple(self.quaternion_wxyz, 4, "object quaternion")
        if abs(sum(value * value for value in quaternion) - 1.0) > 1e-4:
            raise ContractError("object quaternion is not normalized")
        numeric = (
            self.scale_m,
            self.mass_kg,
            self.ground_contact_fraction,
            self.stable_pose_drift_degrees,
            self.maximum_linear_speed_m_s,
            self.maximum_angular_speed_rad_s,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ContractError("object observation contains a non-finite scalar")
        if self.scale_m <= 0.0 or self.mass_kg <= 0.0:
            raise ContractError("object observation scale and mass must be positive")
        if not 0.0 <= self.ground_contact_fraction <= 1.0:
            raise ContractError("ground contact fraction must be in [0, 1]")
        if not self.proxy_vertices_world:
            raise ContractError("object observation has no proxy vertices")
        for vertex in self.proxy_vertices_world:
            _finite_tuple(vertex, 3, "proxy vertex")


@dataclass(frozen=True, slots=True)
class PairObservation:
    source: str
    target: str
    contact_fraction: float
    lateral_contact_fraction: float
    minimum_distance_m: float
    mean_contact_z_m: float
    support_force_source_to_target_n: float = 0.0
    support_force_target_to_source_n: float = 0.0

    def __post_init__(self) -> None:
        if self.source.encode("utf-8") >= self.target.encode("utf-8"):
            raise ContractError("pair observation endpoints are not canonical")
        values = (
            self.contact_fraction,
            self.lateral_contact_fraction,
            self.minimum_distance_m,
            self.mean_contact_z_m,
            self.support_force_source_to_target_n,
            self.support_force_target_to_source_n,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ContractError("pair observation contains a non-finite scalar")
        if not 0.0 <= self.contact_fraction <= 1.0:
            raise ContractError("pair contact fraction must be in [0, 1]")
        if not 0.0 <= self.lateral_contact_fraction <= 1.0:
            raise ContractError("lateral contact fraction must be in [0, 1]")
        if self.support_force_source_to_target_n < 0.0 or self.support_force_target_to_source_n < 0.0:
            raise ContractError("directed support force cannot be negative")

    def support_force(self, source: str, target: str) -> float:
        if (source, target) == (self.source, self.target):
            return self.support_force_source_to_target_n
        if (source, target) == (self.target, self.source):
            return self.support_force_target_to_source_n
        raise ContractError("support-force lookup uses the wrong pair")


@dataclass(frozen=True, slots=True)
class CounterfactualObservation:
    reference: str
    subject: str
    orientation_change_degrees: float
    center_drop_m: float
    lost_ground_contact: bool

    def __post_init__(self) -> None:
        if self.reference == self.subject:
            raise ContractError("counterfactual endpoints must differ")
        if not math.isfinite(self.orientation_change_degrees) or not math.isfinite(self.center_drop_m):
            raise ContractError("counterfactual result contains a non-finite scalar")
        if self.orientation_change_degrees < 0.0 or self.center_drop_m < 0.0:
            raise ContractError("counterfactual change magnitudes cannot be negative")

    @property
    def fell(self) -> bool:
        return (
            self.orientation_change_degrees >= COUNTERFACTUAL_FALL_DEGREES_MIN
            or self.center_drop_m >= COUNTERFACTUAL_DROP_M_MIN
            or self.lost_ground_contact
        )


def _rotation_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _f64_bits(value: str) -> float:
    try:
        result = struct.unpack(">d", bytes.fromhex(value))[0]
    except (ValueError, struct.error, TypeError) as exc:
        raise ContractError("cavity witness contains invalid binary64 evidence") from exc
    if not math.isfinite(result):
        raise ContractError("cavity witness contains non-finite evidence")
    return result


def _opening_mask(value: str) -> np.ndarray:
    try:
        packed = np.frombuffer(bytes.fromhex(value), dtype=np.uint8)
    except (ValueError, TypeError) as exc:
        raise ContractError("cavity witness opening mask is invalid") from exc
    bits = np.unpackbits(packed, bitorder="little")
    if len(bits) != 64 * 64:
        raise ContractError("cavity witness opening mask has the wrong size")
    return bits.reshape(64, 64).astype(bool)


def _payload_in_cavity_frame(
    container: ObjectObservation,
    payload: ObjectObservation,
    witness: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    frame = witness.get("frame")
    if not isinstance(frame, dict) or frame.get("label") != "canonical_pos_z":
        raise ContractError("redesign containment requires a canonical +Z cavity frame")
    basis_values = frame.get("basis_f64_be_bits")
    minimum_values = frame.get("minimum_f64_be_bits")
    if not isinstance(basis_values, list) or not isinstance(minimum_values, list):
        raise ContractError("cavity witness frame is incomplete")
    basis = np.asarray([_f64_bits(value) for value in basis_values]).reshape(3, 3)
    minimum = np.asarray([_f64_bits(value) for value in minimum_values])
    extent = _f64_bits(frame.get("extent_f64_be_bits"))
    if extent <= 0.0:
        raise ContractError("cavity frame extent must be positive")
    world = np.asarray(payload.proxy_vertices_world, dtype=np.float64)
    position = np.asarray(container.position_xyz, dtype=np.float64)
    rotation = _rotation_matrix(container.quaternion_wxyz)
    local = ((world - position) @ rotation) / container.scale_m
    frame_coordinates = (local @ basis.T - minimum) / extent
    floor = _f64_bits(witness.get("floor_f64_be_bits"))
    spill = _f64_bits(witness.get("spill_f64_be_bits"))
    return frame_coordinates, _opening_mask(witness.get("opening_mask_hex")), floor, spill


def _footprint_overlap(points: np.ndarray, opening: np.ndarray) -> tuple[bool, bool]:
    minimum = np.min(points[:, :2], axis=0)
    maximum = np.max(points[:, :2], axis=0)
    low = np.maximum(np.floor(minimum * 64).astype(int), 0)
    high = np.minimum(np.floor(maximum * 64).astype(int), 63)
    if np.any(low > high):
        return False, False
    overlap = bool(np.any(opening[low[1] : high[1] + 1, low[0] : high[0] + 1]))
    center = np.mean(points[:, :2], axis=0)
    cell = np.floor(center * 64).astype(int)
    center_inside = bool(
        0 <= cell[0] < 64 and 0 <= cell[1] < 64 and opening[cell[1], cell[0]]
    )
    return overlap, center_inside


def _cavity_relation(
    container: ObjectObservation,
    payload: ObjectObservation,
    pair: PairObservation,
) -> tuple[bool, bool]:
    if pair.contact_fraction < CONTACT_FRACTION_MIN:
        return False, False
    if pair.support_force(container.object_id, payload.object_id) < (
        SUPPORT_WEIGHT_FRACTION_MIN * payload.mass_kg * 9.81
    ):
        return False, False
    for witness in container.cavity_witnesses:
        points, opening, floor, spill = _payload_in_cavity_frame(
            container, payload, witness
        )
        depth = spill - floor
        diameter = 2 * _f64_bits(witness["aperture_inradius_f64_be_bits"])
        if depth < .06 or depth / max(diameter, 1e-12) < .20:
            continue
        minimum_z = float(np.min(points[:, 2]))
        maximum_z = float(np.max(points[:, 2]))
        penetration = spill - minimum_z
        if penetration < max(.02, .15 * depth) or minimum_z < floor - CAVITY_RIM_TOLERANCE:
            continue
        cells = np.floor(points[:, :2] * 64).astype(int)
        valid = np.all((cells >= 0) & (cells < 64), axis=1)
        inside = np.zeros(len(points), dtype=bool)
        inside[valid] = opening[cells[valid, 1], cells[valid, 0]]
        below = (points[:, 2] < spill - .01) & (points[:, 2] >= floor - CAVITY_RIM_TOLERANCE)
        # Some material must actually enter the opening. AABB overlap or a
        # tall object standing on a shallow tray is insufficient. Above-rim
        # material may extend sideways; no upright/full-fit requirement.
        if np.mean(below & inside) < .08 or np.mean(inside[below]) < .75:
            continue
        if maximum_z <= spill + CAVITY_RIM_TOLERANCE and np.mean(inside) >= .90:
            return True, False
        if maximum_z > spill + CAVITY_RIM_TOLERANCE:
            return False, True
    return False, False


def reduce_relations(
    objects: Iterable[ObjectObservation],
    pairs: Iterable[PairObservation],
    counterfactuals: Iterable[CounterfactualObservation] = (),
) -> SceneRelations:
    """Reduce quiet-window evidence without accepting proposal intent."""

    object_rows = tuple(sorted(objects, key=lambda row: row.object_id.encode("utf-8")))
    if not 2 <= len(object_rows) <= 5:
        raise ContractError("relation reduction requires 2--5 objects")
    if len({row.object_id for row in object_rows}) != len(object_rows):
        raise ContractError("relation reduction object IDs must be unique")
    object_map = {row.object_id: row for row in object_rows}
    expected = tuple(combinations(object_map, 2))
    pair_map = {(row.source, row.target): row for row in pairs}
    if tuple(sorted(pair_map)) != expected or len(pair_map) != len(expected):
        raise ContractError("relation reduction needs every pair exactly once")
    for row in pair_map.values():
        if row.minimum_distance_m < -PENETRATION_TOLERANCE_M:
            raise ContractError(
                f"object_penetration:{row.source}:{row.target}:"
                f"distance={row.minimum_distance_m:.9g}"
            )
    for row in object_rows:
        if (
            row.maximum_linear_speed_m_s > QUIET_LINEAR_SPEED_MAX
            or row.maximum_angular_speed_rad_s > QUIET_ANGULAR_SPEED_MAX
        ):
            raise ContractError(
                f"scene_not_quiet:{row.object_id}:"
                f"linear={row.maximum_linear_speed_m_s:.9g}:"
                f"angular={row.maximum_angular_speed_rad_s:.9g}"
            )

    ground = {
        row.object_id: row.ground_contact_fraction >= GROUND_FRACTION_MIN
        for row in object_rows
    }
    stable = {
        row.object_id: (
            ground[row.object_id]
            and row.isolated_stable
            and row.stable_pose_drift_degrees <= STABLE_POSE_DRIFT_DEGREES_MAX
        )
        for row in object_rows
    }
    inclined = {
        row.object_id: (
            ground[row.object_id]
            and not stable[row.object_id]
            and row.stable_pose_drift_degrees >= INCLINED_DEGREES_MIN
        )
        for row in object_rows
    }

    counterfactual_map = {
        (row.reference, row.subject): row
        for row in counterfactuals
        if row.reference in object_map and row.subject in object_map
    }
    lean_edges: set[tuple[str, str]] = set()
    if len(object_rows) == 2:
        left, right = object_map
        observation = pair_map[(left, right)]
        if (
            observation.contact_fraction >= CONTACT_FRACTION_MIN
            and observation.lateral_contact_fraction >= LATERAL_FRACTION_MIN
        ):
            candidates = []
            for reference, subject in ((left, right), (right, left)):
                counterfactual = counterfactual_map.get((reference, subject))
                if (
                    counterfactual is not None
                    and counterfactual.fell
                    and stable[reference]
                    and ground[subject]
                    and inclined[subject]
                ):
                    candidates.append((reference, subject))
            if len(candidates) == 1:
                lean_edges.add(candidates[0])

    relation_pairs: list[PairRelations] = []
    for left, right in expected:
        observation = pair_map[(left, right)]
        observed = observation.contact_fraction >= CONTACT_FRACTION_MIN
        support_lr = observed and observation.support_force(left, right) >= (
            SUPPORT_WEIGHT_FRACTION_MIN * object_map[right].mass_kg * 9.81
        )
        support_rl = observed and observation.support_force(right, left) >= (
            SUPPORT_WEIGHT_FRACTION_MIN * object_map[left].mass_kg * 9.81
        )
        if support_lr and support_rl:
            raise ContractError("support_direction_ambiguous")

        full_lr, rim_lr = _cavity_relation(object_map[left], object_map[right], observation)
        full_rl, rim_rl = _cavity_relation(object_map[right], object_map[left], observation)
        lean_lr = (left, right) in lean_edges
        lean_rl = (right, left) in lean_edges
        if lean_lr or lean_rl:
            support_lr = support_rl = False
        lateral = (
            observed
            and not support_lr
            and not support_rl
            and observation.lateral_contact_fraction >= LATERAL_FRACTION_MIN
        )
        ordinary = any(
            (
                lateral,
                support_lr,
                support_rl,
                lean_lr,
                lean_rl,
                full_lr,
                full_rl,
                rim_lr,
                rim_rl,
            )
        )
        relation_pairs.append(
            PairRelations(
                left,
                right,
                observed_contact=observed,
                lateral=lateral,
                oblique=observed and not ordinary,
                support_source_to_target=support_lr,
                support_target_to_source=support_rl,
                lean_source_to_target=lean_lr,
                lean_target_to_source=lean_rl,
                full_contains_source_to_target=full_lr,
                full_contains_target_to_source=full_rl,
                rim_held_source_to_target=rim_lr,
                rim_held_target_to_source=rim_rl,
            )
        )

    nodes = tuple(
        NodeRelations(
            row.object_id,
            ground[row.object_id],
            stable[row.object_id],
            inclined[row.object_id],
        )
        for row in object_rows
    )
    return SceneRelations.build(nodes, relation_pairs)
