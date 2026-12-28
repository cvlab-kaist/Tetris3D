"""Exact FULL_CONTAINS/RIM_HELD runtime authority and quiet-force reducer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import cmp_to_key
from itertools import combinations
import math
from typing import Final, Iterable, Sequence

from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.rational import Rational, encode_signed_big_rational
from comob_v2.contracts.scene import rim_set_id_from_faces
from comob_v2.geometry.bvh import CandidateLimitError, DeterministicBVH, enumerate_triangle_pairs
from comob_v2.geometry.authority import MeshSnapshotAuthority
from comob_v2.geometry.cavity import GridCavityAuthority
from comob_v2.geometry.exact import (
    Point2,
    Point3,
    Triangle,
    as_fraction,
    as_point3,
    distance_squared3,
    midpoint3,
    norm_squared3,
    sub3,
)
from comob_v2.geometry.polygons import (
    canonical_loop,
    point_in_convex_closed,
    point_in_convex_erosion,
    point_in_loop_closed,
    point_on_segment,
    polygon_centroid,
    polygon_signed_area2,
    round_offset_hull,
)
from comob_v2.geometry.triangles import (
    closest_point_on_segment,
    closest_point_on_triangle,
    closest_points_on_segments,
    segment_plane_intersection,
    triangle_distance,
)
from comob_v2.interactions.evidence import Decision, PredicateResult


SAMPLE_COUNT = 8192
FLOOR_OFFSET = Fraction(-1, 10_000)
OPENING_EROSION = Fraction(1, 1_000)
WITNESS_DISTANCE_SQUARED = Fraction(1, 1_000_000)
WITNESS_HULL_OFFSET = Fraction(5, 1_000)
RIM_CANDIDATE_LIMIT = 16_384


def _validate_typed_digest_id(value: str, prefix: str, label: str) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith(prefix)
        or len(value) != len(prefix) + 64
    ):
        raise ContractError(f"invalid {label}")
    suffix = value[len(prefix) :]
    try:
        bytes.fromhex(suffix)
    except ValueError as exc:
        raise ContractError(f"invalid {label}") from exc
    if suffix != suffix.lower():
        raise ContractError(f"invalid {label}")


def _canonical_face_ids(values: Iterable[int], label: str) -> tuple[int, ...]:
    rows = tuple(values)
    if (
        not rows
        or tuple(sorted(set(rows))) != rows
        or any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**64 for value in rows)
    ):
        raise ContractError(f"{label} must be nonempty canonical uint64 IDs")
    return rows


class CountOutcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class CountBand:
    fail_max: int
    ambiguous_min: int
    ambiguous_max: int
    pass_min: int

    def __post_init__(self) -> None:
        if not (
            self.fail_max + 1 == self.ambiguous_min
            and self.ambiguous_min <= self.ambiguous_max
            and self.ambiguous_max + 1 == self.pass_min
        ):
            raise ContractError("count band must be gap-free and ordered")

    def classify(self, count: int) -> CountOutcome:
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= SAMPLE_COUNT:
            raise ContractError("surface-sample count must be in 0..8192")
        if count <= self.fail_max:
            return CountOutcome.FAIL
        if count <= self.ambiguous_max:
            return CountOutcome.AMBIGUOUS
        return CountOutcome.PASS


FULL_LATERAL_BAND = CountBand(7331, 7332, 7413, 7414)
FULL_BELOW_BAND = CountBand(6512, 6513, 6594, 6595)
RIM_BELOW_BAND = CountBand(778, 779, 860, 861)
RIM_ABOVE_BAND = CountBand(778, 779, 860, 861)
RIM_APERTURE_BAND = CountBand(1597, 1598, 1679, 1680)


def _point_segment_distance_squared_2d(point: Point2, start: Point2, end: Point2) -> Fraction:
    direction = (end[0] - start[0], end[1] - start[1])
    denominator = direction[0] * direction[0] + direction[1] * direction[1]
    if denominator == 0:
        delta = (point[0] - start[0], point[1] - start[1])
        return delta[0] * delta[0] + delta[1] * delta[1]
    parameter = (
        (point[0] - start[0]) * direction[0]
        + (point[1] - start[1]) * direction[1]
    ) / denominator
    parameter = max(Fraction(), min(Fraction(1), parameter))
    closest = (start[0] + parameter * direction[0], start[1] + parameter * direction[1])
    delta = (point[0] - closest[0], point[1] - closest[1])
    return delta[0] * delta[0] + delta[1] * delta[1]


@dataclass(frozen=True, slots=True)
class OpeningAuthority:
    cavity_id: str
    container_mesh: MeshSnapshotAuthority
    rim_set_id: str
    outer_loop: tuple[Point2, ...]
    hole_loops: tuple[tuple[Point2, ...], ...]
    floor_z: Fraction
    rim_z: Fraction
    opening_inradius: Fraction
    floor_face_ids: tuple[int, ...]
    wall_face_ids: tuple[int, ...]
    rim_face_ids: tuple[int, ...]
    collision_proxy_rim_eligible: bool = True

    def __post_init__(self) -> None:
        if type(self.container_mesh) is not MeshSnapshotAuthority:
            raise ContractError("opening authority needs a sealed container mesh snapshot")
        self.container_mesh.assert_valid()
        _validate_typed_digest_id(self.cavity_id, "c_", "cavity ID")
        _validate_typed_digest_id(self.rim_set_id, "r_", "rim-set ID")
        outer = canonical_loop(self.outer_loop, ccw=True)
        holes = tuple(
            sorted(
                (canonical_loop(loop, ccw=False) for loop in self.hole_loops),
                key=lambda loop: (polygon_signed_area2(loop), loop),
            )
        )
        if outer != self.outer_loop or holes != self.hole_loops:
            raise ContractError("opening loops are not in canonical orientation/order")
        object.__setattr__(self, "outer_loop", outer)
        object.__setattr__(self, "hole_loops", holes)
        object.__setattr__(self, "floor_z", as_fraction(self.floor_z))
        object.__setattr__(self, "rim_z", as_fraction(self.rim_z))
        object.__setattr__(self, "opening_inradius", as_fraction(self.opening_inradius))
        if self.rim_z <= self.floor_z or self.opening_inradius <= 0:
            raise ContractError("cavity height and inradius must be positive")
        for name, face_ids in (
            ("floor", self.floor_face_ids),
            ("wall", self.wall_face_ids),
            ("rim", self.rim_face_ids),
        ):
            object.__setattr__(
                self,
                f"{name}_face_ids",
                _canonical_face_ids(face_ids, f"cavity {name} face set"),
            )
        if type(self.collision_proxy_rim_eligible) is not bool:
            raise ContractError("collision-proxy rim eligibility must be boolean")
        if self.rim_set_id != rim_set_id_from_faces(
            asset_id=self.container_asset_id,
            cavity_id=self.cavity_id,
            face_ids=self.rim_face_ids,
        ):
            raise ContractError("rim-set ID does not bind the complete rim face set")
        complete_faces = set(self.container_mesh.face_ids)
        if any(
            not set(face_ids).issubset(complete_faces)
            for face_ids in (
                self.floor_face_ids,
                self.wall_face_ids,
                self.rim_face_ids,
            )
        ):
            raise ContractError("cavity role face set is outside the pinned container mesh")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("OpeningAuthority is sealed")

    @property
    def container_asset_id(self) -> str:
        return self.container_mesh.asset_id

    @property
    def floor_triangles(self) -> tuple[Triangle, ...]:
        return self.container_mesh.selected_triangles(self.floor_face_ids)

    @property
    def wall_triangles(self) -> tuple[Triangle, ...]:
        return self.container_mesh.selected_triangles(self.wall_face_ids)

    @property
    def rim_triangles(self) -> tuple[Triangle, ...]:
        return self.container_mesh.selected_triangles(self.rim_face_ids)

    @property
    def centroid(self) -> Point2:
        return polygon_centroid(self.outer_loop, self.hole_loops)

    @property
    def binding_hash(self) -> str:
        loops = (self.outer_loop,) + self.hole_loops
        loop_bytes = b"".join(
            len(loop).to_bytes(8, "big")
            + b"".join(_rational_point_bytes((*point, Fraction())) for point in loop)
            for loop in loops
        )
        face_bytes = b"".join(
            len(face_ids).to_bytes(8, "big")
            + b"".join(face_id.to_bytes(8, "big") for face_id in face_ids)
            for face_ids in (
                self.floor_face_ids,
                self.wall_face_ids,
                self.rim_face_ids,
            )
        )
        return "o_" + H(
            "opening-authority-binding-v1",
            Text(self.container_asset_id),
            Text(self.container_mesh.digest),
            Text(self.cavity_id),
            Text(self.rim_set_id),
            Bytes(loop_bytes),
            Bytes(_rational_point_bytes((Fraction(), Fraction(), self.floor_z))),
            Bytes(_rational_point_bytes((Fraction(), Fraction(), self.rim_z))),
            Bytes(
                encode_signed_big_rational(
                    Rational.from_fraction(self.opening_inradius)
                )
            ),
            Bytes(face_bytes),
            U64(int(self.collision_proxy_rim_eligible)),
        ).hex()

    def contains_closed(self, point: Point2) -> bool:
        if not point_in_loop_closed(point, self.outer_loop):
            return False
        for hole in self.hole_loops:
            if any(point_on_segment(point, hole[i], hole[(i + 1) % len(hole)]) for i in range(len(hole))):
                return True
            if point_in_loop_closed(point, hole):
                return False
        return True

    def contains_eroded(self, point: Point2, radius: Fraction = OPENING_EROSION) -> bool:
        if radius < 0 or not self.contains_closed(point):
            return False
        outer_distance = min(
            _point_segment_distance_squared_2d(
                point,
                self.outer_loop[index],
                self.outer_loop[(index + 1) % len(self.outer_loop)],
            )
            for index in range(len(self.outer_loop))
        )
        if outer_distance < radius * radius:
            return False
        for hole in self.hole_loops:
            if min(
                _point_segment_distance_squared_2d(point, hole[index], hole[(index + 1) % len(hole)])
                for index in range(len(hole))
            ) < radius * radius:
                return False
        return True


@dataclass(frozen=True, slots=True)
class ContainmentCounts:
    lateral_count: int
    below_count: int
    above_count: int
    aperture_count: int
    minimum_sample_z: Fraction

    def __post_init__(self) -> None:
        for count in (
            self.lateral_count,
            self.below_count,
            self.above_count,
            self.aperture_count,
        ):
            if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= SAMPLE_COUNT:
                raise ContractError("containment counts must be integers in 0..8192")


def count_containment_samples(
    samples: Iterable[Point3], descriptor: OpeningAuthority
) -> ContainmentCounts:
    """Reduce the complete 8,192-point surface set using exact comparisons."""

    rows = tuple(samples)
    if len(rows) != SAMPLE_COUNT:
        raise ContractError("containment evidence requires exactly 8192 surface samples")
    below_height = descriptor.rim_z - Fraction(1, 1_000)
    above_height = descriptor.rim_z + Fraction(1, 1_000)
    inside = tuple(descriptor.contains_closed((point[0], point[1])) for point in rows)
    return ContainmentCounts(
        lateral_count=sum(inside),
        below_count=sum(point[2] <= below_height for point in rows),
        above_count=sum(point[2] >= above_height for point in rows),
        # Together with independent below/above gates this proves that material
        # occupies the mouth's un-eroded XY aperture while spanning the plane.
        aperture_count=sum(inside),
        minimum_sample_z=min(point[2] for point in rows),
    )


def _predicate_result(decision: Decision, code: str, rows: dict[str, Fraction]) -> PredicateResult:
    return PredicateResult(decision, code, tuple(sorted(rows.items())))


def full_contains_evidence(
    descriptor: OpeningAuthority,
    *,
    payload_center_xy: Point2,
    counts: ContainmentCounts,
    cavity_patch_contact: PredicateResult,
    no_crossing: bool,
    no_solid_overlap: bool,
) -> PredicateResult:
    lateral = FULL_LATERAL_BAND.classify(counts.lateral_count)
    below = FULL_BELOW_BAND.classify(counts.below_count)
    rows = {
        "lateral_count": Fraction(counts.lateral_count),
        "below_count": Fraction(counts.below_count),
        "minimum_sample_z": counts.minimum_sample_z,
    }
    if CountOutcome.AMBIGUOUS in {lateral, below}:
        return _predicate_result(Decision.AMBIGUOUS, "containment_mode_ambiguous", rows)
    if cavity_patch_contact.decision is Decision.AMBIGUOUS:
        return _predicate_result(Decision.AMBIGUOUS, "containment_patch_ambiguous", rows)
    above_floor = counts.minimum_sample_z >= descriptor.floor_z + FLOOR_OFFSET
    passing = (
        descriptor.collision_proxy_rim_eligible
        and lateral is CountOutcome.PASS
        and below is CountOutcome.PASS
        and descriptor.contains_eroded(payload_center_xy)
        and above_floor
        and cavity_patch_contact.passes
        and no_crossing
        and no_solid_overlap
    )
    return _predicate_result(
        Decision.PASS if passing else Decision.FAIL,
        "full_contains" if passing else "full_contains_failed",
        rows,
    )


def _rational_point_bytes(point: Point3) -> bytes:
    return b"".join(
        encode_signed_big_rational(Rational.from_fraction(component)) for component in point
    )


def rim_witness_id(
    *,
    container_asset_id: str,
    payload_asset_id: str,
    cavity_id: str,
    rim_set_id: str,
    rim_face_id: int,
    payload_face_id: int,
    rim_point: Point3,
    payload_point: Point3,
) -> str:
    digest = H(
        "rim-contact-witness-v1",
        Text(container_asset_id),
        Text(payload_asset_id),
        Bytes(bytes.fromhex(cavity_id[2:])),
        Bytes(bytes.fromhex(rim_set_id[2:])),
        U64(rim_face_id),
        U64(payload_face_id),
        Bytes(_rational_point_bytes(rim_point)),
        Bytes(_rational_point_bytes(payload_point)),
    )
    return "w_" + digest.hex()


@dataclass(frozen=True, slots=True)
class RimWitness:
    witness_id: str
    rim_face_id: int
    payload_face_id: int
    rim_point: Point3
    payload_point: Point3
    squared_distance: Fraction

    def __post_init__(self) -> None:
        _validate_typed_digest_id(self.witness_id, "w_", "rim witness ID")
        for face_id in (self.rim_face_id, self.payload_face_id):
            if isinstance(face_id, bool) or not isinstance(face_id, int) or not 0 <= face_id < 2**64:
                raise ContractError("rim witness face ID is outside uint64")
        object.__setattr__(self, "rim_point", as_point3(self.rim_point))
        object.__setattr__(self, "payload_point", as_point3(self.payload_point))
        object.__setattr__(self, "squared_distance", as_fraction(self.squared_distance))
        if self.squared_distance != distance_squared3(self.rim_point, self.payload_point):
            raise ContractError("rim witness distance does not match its exact points")

    @property
    def midpoint(self) -> Point3:
        return midpoint3(self.rim_point, self.payload_point)


def _ray(witness: RimWitness, centroid: Point2) -> Point2:
    midpoint = witness.midpoint
    return midpoint[0] - centroid[0], midpoint[1] - centroid[1]


def _dot2(left: Point2, right: Point2) -> Fraction:
    return left[0] * right[0] + left[1] * right[1]


def _norm2(left: Point2) -> Fraction:
    return _dot2(left, left)


def _compare_normalized_dot(
    left_dot: Fraction,
    left_a: Fraction,
    left_b: Fraction,
    right_dot: Fraction,
    right_a: Fraction,
    right_b: Fraction,
) -> int:
    """Compare two normalized cosines exactly without square roots."""

    left_sign = -1 if left_dot < 0 else 1 if left_dot > 0 else 0
    right_sign = -1 if right_dot < 0 else 1 if right_dot > 0 else 0
    if left_sign != right_sign:
        return -1 if left_sign < right_sign else 1
    if left_sign == 0:
        return 0
    left_magnitude = left_dot * left_dot * right_a * right_b
    right_magnitude = right_dot * right_dot * left_a * left_b
    if left_magnitude == right_magnitude:
        return 0
    if left_sign < 0:
        return -1 if left_magnitude > right_magnitude else 1
    return -1 if left_magnitude < right_magnitude else 1


def _compare_witness_pairs(
    left: tuple[RimWitness, RimWitness],
    right: tuple[RimWitness, RimWitness],
    centroid: Point2,
) -> int:
    left_rays = (_ray(left[0], centroid), _ray(left[1], centroid))
    right_rays = (_ray(right[0], centroid), _ray(right[1], centroid))
    comparison = _compare_normalized_dot(
        _dot2(*left_rays),
        _norm2(left_rays[0]),
        _norm2(left_rays[1]),
        _dot2(*right_rays),
        _norm2(right_rays[0]),
        _norm2(right_rays[1]),
    )
    if comparison:
        return comparison
    left_ids = tuple(sorted((left[0].witness_id, left[1].witness_id)))
    right_ids = tuple(sorted((right[0].witness_id, right[1].witness_id)))
    return -1 if left_ids < right_ids else 1 if left_ids > right_ids else 0


@dataclass(frozen=True, slots=True)
class RimGeometryEvidence:
    opening: OpeningAuthority
    payload_mesh: MeshSnapshotAuthority
    payload_com_xy: Point2
    decision: Decision
    code: str
    emitted_candidate_count: int
    retained_witnesses: tuple[RimWitness, ...]
    selected_pair: tuple[RimWitness, RimWitness] | None
    com_in_witness_hull: bool

    def __post_init__(self) -> None:
        if (
            type(self.opening) is not OpeningAuthority
            or type(self.payload_mesh) is not MeshSnapshotAuthority
        ):
            raise ContractError("rim geometry needs sealed opening and payload mesh authorities")
        self.opening.container_mesh.assert_valid()
        self.payload_mesh.assert_valid()
        if len(self.payload_com_xy) != 2:
            raise ContractError("rim geometry needs two-dimensional opening and COM points")
        object.__setattr__(
            self,
            "payload_com_xy",
            tuple(as_fraction(value) for value in self.payload_com_xy),
        )
        if type(self.decision) is not Decision or not isinstance(self.code, str) or not self.code:
            raise ContractError("rim geometry needs a canonical decision and code")
        if type(self.com_in_witness_hull) is not bool:
            raise ContractError("rim geometry COM-in-hull flag must be boolean")
        if (
            isinstance(self.emitted_candidate_count, bool)
            or not isinstance(self.emitted_candidate_count, int)
            or not 0 <= self.emitted_candidate_count <= RIM_CANDIDATE_LIMIT
        ):
            raise ContractError("invalid emitted rim candidate count")
        if not isinstance(self.retained_witnesses, tuple) or any(
            type(witness) is not RimWitness for witness in self.retained_witnesses
        ):
            raise ContractError("retained rim witnesses must be a closed typed tuple")
        if len(self.retained_witnesses) > self.emitted_candidate_count:
            raise ContractError("retained rim witnesses exceed the complete candidate universe")
        if self.selected_pair is not None and (
            not isinstance(self.selected_pair, tuple)
            or len(self.selected_pair) != 2
            or any(type(witness) is not RimWitness for witness in self.selected_pair)
            or self.selected_pair[0] == self.selected_pair[1]
        ):
            raise ContractError("selected rim pair must contain two distinct typed witnesses")
        expected = _derive_rim_geometry(
            opening=self.opening,
            payload_mesh=self.payload_mesh,
            payload_com_xy=self.payload_com_xy,
        )
        observed = (
            self.decision,
            self.code,
            self.emitted_candidate_count,
            self.retained_witnesses,
            self.selected_pair,
            self.com_in_witness_hull,
        )
        if observed != expected:
            raise ContractError(
                "rim geometry evidence does not equal its complete authoritative mesh reduction"
            )

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("RimGeometryEvidence is sealed")

    @property
    def container_asset_id(self) -> str:
        return self.opening.container_asset_id

    @property
    def payload_asset_id(self) -> str:
        return self.payload_mesh.asset_id

    @property
    def cavity_id(self) -> str:
        return self.opening.cavity_id

    @property
    def rim_set_id(self) -> str:
        return self.opening.rim_set_id

    @property
    def opening_authority_hash(self) -> str:
        return self.opening.binding_hash

    @property
    def rim_face_ids(self) -> tuple[int, ...]:
        return self.opening.rim_face_ids

    @property
    def payload_face_ids(self) -> tuple[int, ...]:
        return self.payload_mesh.face_ids

    @property
    def opening_centroid(self) -> Point2:
        return self.opening.centroid

    @property
    def opening_inradius(self) -> Fraction:
        return self.opening.opening_inradius

    @property
    def selected_witness_ids(self) -> tuple[str, str] | None:
        if self.selected_pair is None:
            return None
        return self.selected_pair[0].witness_id, self.selected_pair[1].witness_id

    @property
    def binding_hash(self) -> str:
        selected = self.selected_witness_ids or ("", "")
        face_bytes = b"".join(face_id.to_bytes(8, "big") for face_id in self.rim_face_ids)
        payload_face_bytes = b"".join(
            face_id.to_bytes(8, "big") for face_id in self.payload_face_ids
        )
        retained_hashes = b"".join(
            bytes.fromhex(witness.witness_id[2:]) for witness in self.retained_witnesses
        )
        return "g_" + H(
            "rim-geometry-evidence-binding-v1",
            Text(self.container_asset_id),
            Text(self.payload_asset_id),
            Text(self.cavity_id),
            Text(self.rim_set_id),
            Text(self.opening_authority_hash),
            Text(self.opening.container_mesh.digest),
            Text(self.payload_mesh.digest),
            Bytes(face_bytes),
            Bytes(payload_face_bytes),
            Bytes(_rational_point_bytes((*self.opening_centroid, Fraction()))),
            Bytes(encode_signed_big_rational(Rational.from_fraction(self.opening_inradius))),
            Bytes(_rational_point_bytes((*self.payload_com_xy, Fraction()))),
            U64(self.emitted_candidate_count),
            Bytes(retained_hashes),
            Text(selected[0]),
            Text(selected[1]),
            Text(self.decision.value),
            Text(self.code),
        ).hex()


def _derive_rim_geometry(
    *,
    opening: OpeningAuthority,
    payload_mesh: MeshSnapshotAuthority,
    payload_com_xy: Point2,
) -> tuple[
    Decision,
    str,
    int,
    tuple[RimWitness, ...],
    tuple[RimWitness, RimWitness] | None,
    bool,
]:
    """Reduce only the complete triangle universes owned by the two authorities."""

    opening.container_mesh.assert_valid()
    payload_mesh.assert_valid()
    rim = opening.rim_triangles
    payload = payload_mesh.triangles
    opening_centroid = opening.centroid
    opening_inradius = opening.opening_inradius
    try:
        candidates = enumerate_triangle_pairs(
            DeterministicBVH.build(rim),
            DeterministicBVH.build(payload),
            maximum_squared_distance=WITNESS_DISTANCE_SQUARED,
            candidate_limit=RIM_CANDIDATE_LIMIT,
        )
    except CandidateLimitError:
        return (
            Decision.AMBIGUOUS,
            "rim_contact_candidates_truncated",
            RIM_CANDIDATE_LIMIT,
            (),
            None,
            False,
        )
    rim_by_id = {row.face_id: row for row in rim}
    payload_by_id = {row.face_id: row for row in payload}
    raw: list[RimWitness] = []
    for rim_face_id, payload_face_id in candidates:
        witness = triangle_distance(rim_by_id[rim_face_id], payload_by_id[payload_face_id])
        if witness.squared_distance <= WITNESS_DISTANCE_SQUARED:
            witness_id = rim_witness_id(
                container_asset_id=opening.container_asset_id,
                payload_asset_id=payload_mesh.asset_id,
                cavity_id=opening.cavity_id,
                rim_set_id=opening.rim_set_id,
                rim_face_id=rim_face_id,
                payload_face_id=payload_face_id,
                rim_point=witness.point_a,
                payload_point=witness.point_b,
            )
            raw.append(
                RimWitness(
                    witness_id,
                    rim_face_id,
                    payload_face_id,
                    witness.point_a,
                    witness.point_b,
                    witness.squared_distance,
                )
            )
    by_midpoint: dict[Point3, RimWitness] = {}
    for witness in raw:
        current = by_midpoint.get(witness.midpoint)
        if current is None or witness.witness_id < current.witness_id:
            by_midpoint[witness.midpoint] = witness
    retained = tuple(sorted(by_midpoint.values(), key=lambda row: row.witness_id))
    nonzero = tuple(row for row in retained if _norm2(_ray(row, opening_centroid)) > 0)
    if len(nonzero) < 2:
        return (
            Decision.FAIL,
            "insufficient_nonzero_rim_witnesses",
            len(candidates),
            retained,
            None,
            False,
        )
    pairs = tuple(combinations(nonzero, 2))
    selected = min(pairs, key=cmp_to_key(lambda left, right: _compare_witness_pairs(left, right, opening_centroid)))
    rays = (_ray(selected[0], opening_centroid), _ray(selected[1], opening_centroid))
    dot = _dot2(*rays)
    separation = distance_squared3(selected[0].midpoint, selected[1].midpoint)
    required = max(Fraction(4, 1_000_000), opening_inradius * opening_inradius / 16)
    try:
        witness_hull = round_offset_hull(
            tuple((row.midpoint[0], row.midpoint[1]) for row in nonzero),
            WITNESS_HULL_OFFSET,
        )
        com_inside = point_in_convex_closed(payload_com_xy, witness_hull)
    except ContractError:
        com_inside = False
    passing = dot <= 0 and separation >= required and com_inside
    return (
        Decision.PASS if passing else Decision.FAIL,
        "rim_geometry" if passing else "rim_opposition_or_support_failed",
        len(candidates),
        retained,
        selected,
        com_inside,
    )


def enumerate_rim_witnesses(
    *,
    descriptor: OpeningAuthority,
    payload_mesh: MeshSnapshotAuthority,
    payload_com_xy: Point2,
) -> RimGeometryEvidence:
    """Exhaust the frozen rim candidate universe and bind it to one opening."""

    if type(descriptor) is not OpeningAuthority:
        raise ContractError("rim enumeration needs a typed opening authority")
    if type(payload_mesh) is not MeshSnapshotAuthority:
        raise ContractError("rim enumeration needs a sealed payload mesh snapshot")
    if len(payload_com_xy) != 2:
        raise ContractError("rim enumeration needs a two-dimensional payload COM")
    canonical_com = tuple(as_fraction(value) for value in payload_com_xy)
    derived = _derive_rim_geometry(
        opening=descriptor,
        payload_mesh=payload_mesh,
        payload_com_xy=canonical_com,  # type: ignore[arg-type]
    )
    return RimGeometryEvidence(
        descriptor,
        payload_mesh,
        canonical_com,  # type: ignore[arg-type]
        *derived,
    )


@dataclass(frozen=True, slots=True)
class RoleTriangle:
    role: str
    triangle: Triangle

    def __post_init__(self) -> None:
        if self.role not in {"rim", "floor", "wall"}:
            raise ContractError("cavity surface role must be rim, floor, or wall")
        if type(self.triangle) is not Triangle:
            raise ContractError("cavity role surface must be a typed triangle")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("RoleTriangle is sealed")


@dataclass(frozen=True, slots=True)
class QuietContact:
    step: int
    container_geom_id: int
    payload_geom_id: int
    contact_ordinal: int
    point: Point3
    force_world_z: Fraction

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, int) or not 0 <= self.step < 100:
            raise ContractError("quiet contact step must be in 0..99")
        for name, value in (
            ("container geom ID", self.container_geom_id),
            ("payload geom ID", self.payload_geom_id),
            ("contact ordinal", self.contact_ordinal),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**64:
                raise ContractError(f"quiet contact {name} is outside uint64")
        object.__setattr__(self, "point", as_point3(self.point))
        object.__setattr__(self, "force_world_z", as_fraction(self.force_world_z))

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("QuietContact is sealed")

    @property
    def contact_id(self) -> str:
        return "q_" + H(
            "quiet-contact-v1",
            U64(self.step),
            U64(self.container_geom_id),
            U64(self.payload_geom_id),
            U64(self.contact_ordinal),
            Bytes(_rational_point_bytes(self.point)),
            Bytes(
                encode_signed_big_rational(
                    Rational.from_fraction(self.force_world_z)
                )
            ),
        ).hex()


def _canonical_quiet_steps(
    steps: Iterable[Iterable[QuietContact]],
) -> tuple[tuple[QuietContact, ...], ...]:
    rows = tuple(tuple(step) for step in steps)
    if len(rows) != 100:
        raise ContractError("quiet window requires exactly 100 explicit steps")
    seen_ids: set[str] = set()
    for step, contacts in enumerate(rows):
        if any(type(contact) is not QuietContact for contact in contacts):
            raise ContractError("quiet window step must be a typed contact tuple")
        source_keys = tuple(
            (
                contact.container_geom_id,
                contact.payload_geom_id,
                contact.contact_ordinal,
            )
            for contact in contacts
        )
        if source_keys != tuple(sorted(set(source_keys))):
            raise ContractError("quiet contacts are not in strict source-key order")
        if any(contact.step != step for contact in contacts):
            raise ContractError("quiet contact is stored under the wrong step")
        ids = {contact.contact_id for contact in contacts}
        if seen_ids.intersection(ids):
            raise ContractError("quiet contact identity is duplicated across the window")
        seen_ids.update(ids)
    if not seen_ids:
        raise ContractError("quiet window contact population may not be empty")
    return rows


def quiet_window_digest(
    *,
    opening: OpeningAuthority,
    payload_mesh: MeshSnapshotAuthority,
    run_id: str,
    final_replay_id: str,
    quiet_window_start_step: int,
    steps: Iterable[Iterable[QuietContact]],
) -> str:
    """Commit one admitted replay's complete explicit 100-step population."""

    if type(opening) is not OpeningAuthority or type(payload_mesh) is not MeshSnapshotAuthority:
        raise ContractError("quiet window digest needs sealed mesh authorities")
    _validate_typed_digest_id(run_id, "run_", "run ID")
    _validate_typed_digest_id(final_replay_id, "replay_", "final replay ID")
    if (
        isinstance(quiet_window_start_step, bool)
        or not isinstance(quiet_window_start_step, int)
        or not 0 <= quiet_window_start_step < 2**64 - 99
    ):
        raise ContractError("quiet window start step is outside uint64")
    rows = _canonical_quiet_steps(steps)
    population = b"".join(
        U64(quiet_window_start_step + step).encode()
        + U64(len(contacts)).encode()
        + b"".join(
            U64(contact.container_geom_id).encode()
            + U64(contact.payload_geom_id).encode()
            + U64(contact.contact_ordinal).encode()
            + bytes.fromhex(contact.contact_id[2:])
            for contact in contacts
        )
        for step, contacts in enumerate(rows)
    )
    return "qw_" + H(
        "quiet-window-authority-v1",
        Text(run_id),
        Text(final_replay_id),
        Text(opening.binding_hash),
        Text(opening.container_mesh.digest),
        Text(payload_mesh.asset_id),
        Text(payload_mesh.digest),
        U64(quiet_window_start_step),
        U64(100),
        Bytes(population),
    ).hex()


_QUIET_WINDOW_AUTHORITY_SEAL: Final[object] = object()


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class QuietWindowAuthority:
    """Owned complete quiet window admitted against a replay-pinned digest."""

    _opening: OpeningAuthority
    _payload_mesh: MeshSnapshotAuthority
    _run_id: str
    _final_replay_id: str
    _quiet_window_start_step: int
    _steps: tuple[tuple[QuietContact, ...], ...]
    _expected_digest: str
    _seal: object

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("QuietWindowAuthority is sealed")

    @classmethod
    def verify(
        cls,
        *,
        opening: OpeningAuthority,
        payload_mesh: MeshSnapshotAuthority,
        run_id: str,
        final_replay_id: str,
        quiet_window_start_step: int,
        steps: Iterable[Iterable[QuietContact]],
        expected_digest: str,
    ) -> "QuietWindowAuthority":
        if cls is not QuietWindowAuthority:
            raise ContractError("quiet window factory requires the exact sealed type")
        _validate_typed_digest_id(expected_digest, "qw_", "quiet window digest")
        rows = _canonical_quiet_steps(steps)
        actual = quiet_window_digest(
            opening=opening,
            payload_mesh=payload_mesh,
            run_id=run_id,
            final_replay_id=final_replay_id,
            quiet_window_start_step=quiet_window_start_step,
            steps=rows,
        )
        if actual != expected_digest:
            raise IntegrityError("quiet window differs from the replay-pinned population")
        instance = object.__new__(QuietWindowAuthority)
        object.__setattr__(instance, "_opening", opening)
        object.__setattr__(instance, "_payload_mesh", payload_mesh)
        object.__setattr__(instance, "_run_id", run_id)
        object.__setattr__(instance, "_final_replay_id", final_replay_id)
        object.__setattr__(instance, "_quiet_window_start_step", quiet_window_start_step)
        object.__setattr__(instance, "_steps", rows)
        object.__setattr__(instance, "_expected_digest", expected_digest)
        object.__setattr__(instance, "_seal", _QUIET_WINDOW_AUTHORITY_SEAL)
        QuietWindowAuthority._assert_sealed(instance)
        return instance

    @staticmethod
    def _assert_sealed(authority: "QuietWindowAuthority") -> None:
        if type(authority) is not QuietWindowAuthority:
            raise ContractError("quiet window requires the exact sealed authority type")
        try:
            values = (
                authority._opening,
                authority._payload_mesh,
                authority._run_id,
                authority._final_replay_id,
                authority._quiet_window_start_step,
                authority._steps,
                authority._expected_digest,
                authority._seal,
            )
        except AttributeError as exc:
            raise ContractError("quiet window authority is incompletely initialized") from exc
        opening, payload, run_id, replay_id, start, steps, expected, seal = values
        if seal is not _QUIET_WINDOW_AUTHORITY_SEAL:
            raise ContractError("quiet window authority seal mismatch")
        if type(opening) is not OpeningAuthority or type(payload) is not MeshSnapshotAuthority:
            raise ContractError("quiet window mesh authority types are invalid")
        _validate_typed_digest_id(expected, "qw_", "quiet window digest")
        canonical = _canonical_quiet_steps(steps)
        if type(steps) is not tuple or canonical != steps:
            raise ContractError("quiet window population is not canonical and immutable")
        actual = quiet_window_digest(
            opening=opening,
            payload_mesh=payload,
            run_id=run_id,
            final_replay_id=replay_id,
            quiet_window_start_step=start,
            steps=steps,
        )
        if actual != expected:
            raise IntegrityError("owned quiet window no longer matches its pinned digest")

    def assert_valid(self) -> None:
        QuietWindowAuthority._assert_sealed(self)

    @property
    def opening(self) -> OpeningAuthority:
        self.assert_valid()
        return self._opening

    @property
    def payload_mesh(self) -> MeshSnapshotAuthority:
        self.assert_valid()
        return self._payload_mesh

    @property
    def run_id(self) -> str:
        self.assert_valid()
        return self._run_id

    @property
    def final_replay_id(self) -> str:
        self.assert_valid()
        return self._final_replay_id

    @property
    def quiet_window_start_step(self) -> int:
        self.assert_valid()
        return self._quiet_window_start_step

    @property
    def steps(self) -> tuple[tuple[QuietContact, ...], ...]:
        self.assert_valid()
        return self._steps

    @property
    def contacts(self) -> tuple[QuietContact, ...]:
        return tuple(contact for step in self.steps for contact in step)

    @property
    def digest(self) -> str:
        self.assert_valid()
        return self._expected_digest


@dataclass(frozen=True, slots=True)
class MappedQuietContact:
    contact_id: str
    step: int
    mapped_role: str
    face_id: int
    squared_distance: Fraction
    sector: str | None
    upward_impulse: Fraction

    def __post_init__(self) -> None:
        _validate_typed_digest_id(self.contact_id, "q_", "quiet contact ID")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or not 0 <= self.step < 100:
            raise ContractError("mapped quiet contact step must be in 0..99")
        if self.mapped_role not in {"rim", "floor", "wall", "unrelated"}:
            raise ContractError("mapped quiet contact has an unknown role")
        if isinstance(self.face_id, bool) or not isinstance(self.face_id, int) or not 0 <= self.face_id < 2**64:
            raise ContractError("mapped quiet contact face ID is outside uint64")
        object.__setattr__(self, "squared_distance", as_fraction(self.squared_distance))
        object.__setattr__(self, "upward_impulse", as_fraction(self.upward_impulse))
        if self.squared_distance < 0 or self.upward_impulse < 0:
            raise ContractError("mapped contact distances and impulses may not be negative")
        if self.sector not in {None, "sector_a", "sector_b"}:
            raise ContractError("mapped rim sector is invalid")
        if self.mapped_role != "rim" and self.sector is not None:
            raise ContractError("only a rim contact may carry a witness sector")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("MappedQuietContact is sealed")


@dataclass(frozen=True, slots=True)
class RimForceEvidence:
    opening: OpeningAuthority
    geometry: RimGeometryEvidence
    quiet_window: QuietWindowAuthority
    container_scale: Fraction
    payload_mass_binary64: float
    cavity_floor_distance: Fraction
    decision: Decision
    code: str
    rim_total: Fraction
    sector_a: Fraction
    sector_b: Fraction
    floor_total: Fraction
    gravity_impulse: Fraction
    mapped_contacts: tuple[MappedQuietContact, ...]

    def __post_init__(self) -> None:
        if (
            type(self.opening) is not OpeningAuthority
            or type(self.geometry) is not RimGeometryEvidence
            or type(self.quiet_window) is not QuietWindowAuthority
        ):
            raise ContractError("rim force evidence needs closed typed authorities")
        self.quiet_window.assert_valid()
        if self.geometry.decision is not Decision.PASS or self.geometry.selected_pair is None:
            raise ContractError("rim force evidence requires passing bound geometry")
        if (
            self.geometry.opening_authority_hash != self.opening.binding_hash
            or self.geometry.container_asset_id != self.opening.container_asset_id
            or self.geometry.cavity_id != self.opening.cavity_id
            or self.geometry.rim_set_id != self.opening.rim_set_id
            or self.geometry.rim_face_ids != self.opening.rim_face_ids
            or self.geometry.opening_centroid != self.opening.centroid
            or self.geometry.opening_inradius != self.opening.opening_inradius
            or self.quiet_window.opening.binding_hash != self.opening.binding_hash
            or self.quiet_window.payload_mesh.asset_id
            != self.geometry.payload_mesh.asset_id
            or self.quiet_window.payload_mesh.digest
            != self.geometry.payload_mesh.digest
        ):
            raise ContractError(
                "rim force inputs are bound to another opening, payload, or replay window"
            )
        object.__setattr__(self, "container_scale", as_fraction(self.container_scale))
        object.__setattr__(
            self, "cavity_floor_distance", as_fraction(self.cavity_floor_distance)
        )
        if self.container_scale <= 0:
            raise ContractError("container scale must be positive")
        if (
            type(self.payload_mass_binary64) is not float
            or not math.isfinite(self.payload_mass_binary64)
            or self.payload_mass_binary64 <= 0
        ):
            raise ContractError("payload mass must be positive finite binary64")
        for name in (
            "rim_total",
            "sector_a",
            "sector_b",
            "floor_total",
            "gravity_impulse",
        ):
            object.__setattr__(self, name, as_fraction(getattr(self, name)))
        if type(self.decision) is not Decision or not isinstance(self.code, str) or not self.code:
            raise ContractError("rim force evidence needs a canonical decision and code")
        if not isinstance(self.mapped_contacts, tuple) or any(
            type(row) is not MappedQuietContact for row in self.mapped_contacts
        ):
            raise ContractError("mapped quiet contacts must be a closed typed tuple")
        expected = _derive_rim_forces(
            quiet_window=self.quiet_window,
            role_triangles=self.role_triangles,
            selected_pair=self.geometry.selected_pair,
            opening_centroid=self.opening.centroid,
            container_scale=self.container_scale,
            payload_mass_binary64=self.payload_mass_binary64,
            cavity_floor_distance=self.cavity_floor_distance,
        )
        observed = (
            self.decision,
            self.code,
            self.rim_total,
            self.sector_a,
            self.sector_b,
            self.floor_total,
            self.gravity_impulse,
            self.mapped_contacts,
        )
        if observed != expected:
            raise ContractError("rim force evidence is not derived from its bound quiet window")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("RimForceEvidence is sealed")

    @property
    def container_asset_id(self) -> str:
        return self.opening.container_asset_id

    @property
    def payload_asset_id(self) -> str:
        return self.geometry.payload_asset_id

    @property
    def cavity_id(self) -> str:
        return self.opening.cavity_id

    @property
    def rim_set_id(self) -> str:
        return self.opening.rim_set_id

    @property
    def selected_witness_ids(self) -> tuple[str, str]:
        selected = self.geometry.selected_witness_ids
        if selected is None:  # guarded by __post_init__; keeps the property total.
            raise ContractError("rim force evidence lacks a selected pair")
        return selected

    @property
    def run_id(self) -> str:
        return self.quiet_window.run_id

    @property
    def final_replay_id(self) -> str:
        return self.quiet_window.final_replay_id

    @property
    def quiet_window_digest(self) -> str:
        return self.quiet_window.digest

    @property
    def role_triangles(self) -> tuple[RoleTriangle, ...]:
        return _role_triangles_from_opening(self.opening)


def _role_triangles_from_opening(
    opening: OpeningAuthority,
) -> tuple[RoleTriangle, ...]:
    return tuple(
        RoleTriangle(role, triangle)
        for role, triangles in (
            ("rim", opening.rim_triangles),
            ("floor", opening.floor_triangles),
            ("wall", opening.wall_triangles),
        )
        for triangle in triangles
    )


def select_rim_contact_sector(
    contact_ray: Point2,
    pair: tuple[RimWitness, RimWitness],
    centroid: Point2,
) -> str | None:
    if _norm2(contact_ray) == 0:
        return None
    rays = (_ray(pair[0], centroid), _ray(pair[1], centroid))
    comparison = _compare_normalized_dot(
        _dot2(contact_ray, rays[0]),
        _norm2(contact_ray),
        _norm2(rays[0]),
        _dot2(contact_ray, rays[1]),
        _norm2(contact_ray),
        _norm2(rays[1]),
    )
    if comparison > 0:
        return "sector_a"
    if comparison < 0:
        return "sector_b"
    winner = min(pair[0].witness_id, pair[1].witness_id)
    return "sector_a" if winner == pair[0].witness_id else "sector_b"


def _derive_rim_forces(
    *,
    quiet_window: QuietWindowAuthority,
    role_triangles: tuple[RoleTriangle, ...],
    selected_pair: tuple[RimWitness, RimWitness],
    opening_centroid: Point2,
    container_scale: Fraction,
    payload_mass_binary64: float,
    cavity_floor_distance: Fraction,
) -> tuple[
    Decision,
    str,
    Fraction,
    Fraction,
    Fraction,
    Fraction,
    Fraction,
    tuple[MappedQuietContact, ...],
]:
    role_order = {"rim": 0, "floor": 1, "wall": 2}
    time_step = Fraction(1, 500)
    mapping_limit_squared = (container_scale * Fraction(5, 1_000)) ** 2
    mapped: list[MappedQuietContact] = []
    rim_total = Fraction()
    sector_totals = {"sector_a": Fraction(), "sector_b": Fraction()}
    floor_total = Fraction()
    for contact in quiet_window.contacts:
        choices = []
        for surface in role_triangles:
            point = closest_point_on_triangle(contact.point, surface.triangle)
            choices.append(
                (
                    distance_squared3(contact.point, point),
                    role_order[surface.role],
                    surface.triangle.face_id,
                    point,
                    surface,
                )
            )
        distance, _, face_id, _, surface = min(choices)
        impulse = max(Fraction(), contact.force_world_z) * time_step
        mapped_role = surface.role
        sector: str | None = None
        if mapped_role == "rim":
            if distance <= mapping_limit_squared:
                contact_ray = (
                    contact.point[0] - opening_centroid[0],
                    contact.point[1] - opening_centroid[1],
                )
                sector = select_rim_contact_sector(
                    contact_ray, selected_pair, opening_centroid
                )
                if sector is not None:
                    rim_total += impulse
                    sector_totals[sector] += impulse
            else:
                mapped_role = "unrelated"
        elif mapped_role == "floor":
            floor_total += impulse
        mapped.append(
            MappedQuietContact(
                contact.contact_id,
                contact.step,
                mapped_role,
                face_id,
                distance,
                sector,
                impulse,
            )
        )
    mass = Fraction.from_float(payload_mass_binary64)
    gravity_impulse = mass * Fraction(981, 100) * Fraction(1, 5)
    passing = (
        rim_total >= Fraction(9, 10) * gravity_impulse
        and sector_totals["sector_a"] >= Fraction(1, 20) * gravity_impulse
        and sector_totals["sector_b"] >= Fraction(1, 20) * gravity_impulse
        and cavity_floor_distance > Fraction(1, 1_000)
        and floor_total <= Fraction(1, 100) * gravity_impulse
    )
    return (
        Decision.PASS if passing else Decision.FAIL,
        "rim_force" if passing else "rim_load_or_floor_clearance_failed",
        rim_total,
        sector_totals["sector_a"],
        sector_totals["sector_b"],
        floor_total,
        gravity_impulse,
        tuple(mapped),
    )


def reduce_rim_forces(
    *,
    quiet_window: QuietWindowAuthority,
    descriptor: OpeningAuthority,
    geometry: RimGeometryEvidence,
    container_scale: Fraction,
    payload_mass_binary64: float,
    cavity_floor_distance: Fraction,
) -> RimForceEvidence:
    if (
        type(quiet_window) is not QuietWindowAuthority
        or type(descriptor) is not OpeningAuthority
        or type(geometry) is not RimGeometryEvidence
    ):
        raise ContractError("rim force reducer needs typed bound authorities")
    quiet_window.assert_valid()
    if geometry.decision is not Decision.PASS or geometry.selected_pair is None:
        raise ContractError("rim force reducer requires passing geometry with a selected pair")
    if (
        geometry.opening_authority_hash != descriptor.binding_hash
        or geometry.container_asset_id != descriptor.container_asset_id
        or geometry.cavity_id != descriptor.cavity_id
        or geometry.rim_set_id != descriptor.rim_set_id
        or geometry.rim_face_ids != descriptor.rim_face_ids
        or geometry.payload_mesh.asset_id != quiet_window.payload_mesh.asset_id
        or geometry.payload_mesh.digest != quiet_window.payload_mesh.digest
        or quiet_window.opening.binding_hash != descriptor.binding_hash
    ):
        raise ContractError(
            "rim force reducer inputs belong to another opening, payload, or replay window"
        )
    surfaces = _role_triangles_from_opening(descriptor)
    scale = as_fraction(container_scale)
    floor_distance = as_fraction(cavity_floor_distance)
    if scale <= 0:
        raise ContractError("container scale must be positive")
    if (
        type(payload_mass_binary64) is not float
        or not math.isfinite(payload_mass_binary64)
        or payload_mass_binary64 <= 0
    ):
        raise ContractError("payload mass must be positive finite binary64")
    derived = _derive_rim_forces(
        quiet_window=quiet_window,
        role_triangles=surfaces,
        selected_pair=geometry.selected_pair,
        opening_centroid=descriptor.centroid,
        container_scale=scale,
        payload_mass_binary64=payload_mass_binary64,
        cavity_floor_distance=floor_distance,
    )
    return RimForceEvidence(
        descriptor,
        geometry,
        quiet_window,
        scale,
        payload_mass_binary64,
        floor_distance,
        *derived,
    )


def rim_held_evidence(
    descriptor: OpeningAuthority,
    *,
    payload_mesh: MeshSnapshotAuthority,
    payload_com_xy: Point2,
    counts: ContainmentCounts,
    container_stable_ground: bool,
    payload_ground: bool,
    geometry: RimGeometryEvidence,
    forces: RimForceEvidence | None,
    no_crossing: bool,
    no_solid_overlap: bool,
) -> PredicateResult:
    if (
        type(descriptor) is not OpeningAuthority
        or type(payload_mesh) is not MeshSnapshotAuthority
        or type(geometry) is not RimGeometryEvidence
    ):
        raise ContractError(
            "rim-held composition needs sealed opening, payload, and geometry authorities"
        )
    payload_mesh.assert_valid()
    payload_com_xy = tuple(as_fraction(value) for value in payload_com_xy)  # type: ignore[assignment]
    if (
        geometry.container_asset_id != descriptor.container_asset_id
        or geometry.payload_asset_id != payload_mesh.asset_id
        or geometry.payload_mesh.digest != payload_mesh.digest
        or geometry.cavity_id != descriptor.cavity_id
        or geometry.rim_set_id != descriptor.rim_set_id
        or geometry.opening_authority_hash != descriptor.binding_hash
        or geometry.rim_face_ids != descriptor.rim_face_ids
        or geometry.opening_centroid != descriptor.centroid
        or geometry.opening_inradius != descriptor.opening_inradius
        or geometry.payload_com_xy != payload_com_xy
    ):
        raise ContractError("rim geometry evidence is bound to another authority or payload")
    if geometry.decision is Decision.PASS:
        if (
            type(forces) is not RimForceEvidence
            or forces.opening.binding_hash != descriptor.binding_hash
            or forces.geometry.binding_hash != geometry.binding_hash
            or forces.container_asset_id != descriptor.container_asset_id
            or forces.payload_asset_id != payload_mesh.asset_id
            or forces.quiet_window.payload_mesh.digest != payload_mesh.digest
            or forces.quiet_window.opening.binding_hash != descriptor.binding_hash
            or forces.cavity_id != descriptor.cavity_id
            or forces.rim_set_id != descriptor.rim_set_id
            or forces.selected_witness_ids != geometry.selected_witness_ids
        ):
            raise ContractError("rim force evidence is bound to another geometry authority")
    elif forces is not None:
        raise ContractError("non-passing rim geometry may not carry force evidence")
    if type(container_stable_ground) is not bool or type(payload_ground) is not bool:
        raise ContractError("rim-held ground predicates must be boolean")
    if type(no_crossing) is not bool or type(no_solid_overlap) is not bool:
        raise ContractError("rim-held mesh predicates must be boolean")
    count_outcomes = (
        RIM_BELOW_BAND.classify(counts.below_count),
        RIM_ABOVE_BAND.classify(counts.above_count),
        RIM_APERTURE_BAND.classify(counts.aperture_count),
    )
    rows = {
        "below_count": Fraction(counts.below_count),
        "above_count": Fraction(counts.above_count),
        "aperture_count": Fraction(counts.aperture_count),
        "minimum_sample_z": counts.minimum_sample_z,
    }
    if CountOutcome.AMBIGUOUS in count_outcomes:
        return _predicate_result(Decision.AMBIGUOUS, "rim_count_ambiguous", rows)
    if geometry.decision is Decision.AMBIGUOUS:
        return _predicate_result(Decision.AMBIGUOUS, geometry.code, rows)
    above_floor = counts.minimum_sample_z >= descriptor.floor_z + FLOOR_OFFSET
    passing = (
        descriptor.collision_proxy_rim_eligible
        and all(outcome is CountOutcome.PASS for outcome in count_outcomes)
        and container_stable_ground
        and not payload_ground
        and descriptor.contains_eroded(payload_com_xy)
        and above_floor
        and geometry.decision is Decision.PASS
        and geometry.com_in_witness_hull
        and forces is not None
        and forces.decision is Decision.PASS
        and no_crossing
        and no_solid_overlap
    )
    return _predicate_result(
        Decision.PASS if passing else Decision.FAIL,
        "rim_held" if passing else "rim_held_failed",
        rows,
    )


class CavityMode(str, Enum):
    INSIDE = "inside"
    RIM_HELD = "rim_held"


@dataclass(frozen=True, slots=True)
class CavityEvaluation:
    cavity_id: str
    full_contains: PredicateResult
    rim_held: PredicateResult | None

    def __post_init__(self) -> None:
        _validate_typed_digest_id(self.cavity_id, "c_", "cavity ID")
        if type(self.full_contains) is not PredicateResult or (
            self.rim_held is not None and type(self.rim_held) is not PredicateResult
        ):
            raise ContractError("cavity evaluation needs typed predicate evidence")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("CavityEvaluation is sealed")


@dataclass(frozen=True, slots=True)
class CavityResolution:
    decision: Decision
    code: str
    cavity_id: str | None
    mode: CavityMode | None


def resolve_cavity_engagement(
    evaluations: Iterable[CavityEvaluation],
    *,
    eligible_cavity_ids: Iterable[str],
) -> CavityResolution:
    """Evaluate all descriptors with full-mode priority and no ambiguous fallthrough."""

    eligible = tuple(eligible_cavity_ids)
    for cavity_id in eligible:
        _validate_typed_digest_id(cavity_id, "c_", "eligible cavity ID")
    if len(set(eligible)) != len(eligible):
        raise ContractError("eligible cavity descriptor IDs contain duplicates")
    raw_rows = tuple(evaluations)
    if any(type(row) is not CavityEvaluation for row in raw_rows):
        raise ContractError("cavity resolution needs typed evaluation rows")
    evaluated_ids = tuple(row.cavity_id for row in raw_rows)
    if len(set(evaluated_ids)) != len(evaluated_ids):
        raise ContractError("cavity evaluation rows contain duplicate descriptor IDs")
    if set(evaluated_ids) != set(eligible):
        raise ContractError("cavity evaluation set is not the complete eligible descriptor set")
    rows = tuple(sorted(raw_rows, key=lambda row: row.cavity_id))
    if not rows:
        return CavityResolution(Decision.FAIL, "no_cavity_match", None, None)
    matches: list[tuple[str, CavityMode]] = []
    for row in rows:
        if row.full_contains.decision is Decision.AMBIGUOUS:
            return CavityResolution(Decision.AMBIGUOUS, "containment_mode_ambiguous", None, None)
        if row.full_contains.passes:
            matches.append((row.cavity_id, CavityMode.INSIDE))
            continue
        if row.rim_held is None:
            continue
        if row.rim_held.decision is Decision.AMBIGUOUS:
            return CavityResolution(Decision.AMBIGUOUS, row.rim_held.code, None, None)
        if row.rim_held.passes:
            matches.append((row.cavity_id, CavityMode.RIM_HELD))
    if not matches:
        return CavityResolution(Decision.FAIL, "no_cavity_match", None, None)
    if len(matches) > 1:
        return CavityResolution(Decision.AMBIGUOUS, "multiple_cavity_match", None, None)
    cavity_id, mode = matches[0]
    return CavityResolution(Decision.PASS, "cavity_engaged", cavity_id, mode)


def triangle_segment_distance_squared(
    triangle: Triangle, start: Point3, end: Point3
) -> Fraction:
    candidates: list[tuple[Point3, Point3]] = [
        (closest_point_on_triangle(start, triangle), start),
        (closest_point_on_triangle(end, triangle), end),
    ]
    for vertex in triangle.vertices:
        candidates.append((vertex, closest_point_on_segment(vertex, start, end)))
    for index in range(3):
        candidates.append(
            closest_points_on_segments(
                triangle.vertices[index],
                triangle.vertices[(index + 1) % 3],
                start,
                end,
            )
        )
    intersection = segment_plane_intersection(start, end, triangle)
    if intersection is not None and closest_point_on_triangle(intersection, triangle) == intersection:
        candidates.append((intersection, intersection))
    return min(distance_squared3(left, right) for left, right in candidates)


def select_rim_faces(
    boundary_candidates: Iterable[Triangle],
    opening_segments_xy: Iterable[tuple[Point2, Point2]],
    *,
    spill_z: Fraction,
    fine_pitch: Fraction,
) -> tuple[int, ...]:
    if fine_pitch <= 0:
        raise ContractError("fine cavity pitch must be positive")
    segments = tuple(
        (
            (start[0], start[1], spill_z),
            (end[0], end[1], spill_z),
        )
        for start, end in opening_segments_xy
    )
    if not segments:
        raise ContractError("rim selection needs opening segments")
    candidates = tuple(boundary_candidates)
    selected = tuple(
        sorted(
            triangle.face_id
            for triangle in candidates
            if min(
                triangle_segment_distance_squared(triangle, start, end)
                for start, end in segments
            )
            <= fine_pitch * fine_pitch
        )
    )
    if not selected:
        raise ContractError("rim face authority is empty")
    by_id = {triangle.face_id: triangle for triangle in candidates}
    selected_triangles = tuple(by_id[face_id] for face_id in selected)
    normal_sum = tuple(
        sum((triangle.normal[axis] for triangle in selected_triangles), Fraction())
        for axis in range(3)
    )
    numerator = math.sqrt(float(sum(component * component for component in normal_sum)))
    denominator = sum(math.sqrt(float(triangle.normal_squared)) for triangle in selected_triangles)
    if denominator == 0 or numerator / denominator < 0.25:
        raise ContractError("rim face normal resultant is below 0.25")
    return selected


def select_grid_rim_faces(
    authority: GridCavityAuthority,
    boundary_candidates: Iterable[Triangle],
) -> tuple[int, ...]:
    """Resolve the complete grid boundary authority into its exact rim set."""

    if type(authority) is not GridCavityAuthority:
        raise ContractError("grid rim selection needs a typed cavity authority")
    candidates = tuple(sorted(boundary_candidates, key=lambda row: row.face_id))
    if tuple(row.face_id for row in candidates) != authority.boundary_face_ids:
        raise ContractError("rim candidates do not equal the complete grid boundary face set")
    segments = tuple(
        (loop[index], loop[(index + 1) % len(loop)])
        for loop in authority.opening_loops
        for index in range(len(loop))
    )
    return select_rim_faces(
        candidates,
        segments,
        spill_z=authority.spill_z,
        fine_pitch=authority.grid_pitch,
    )
