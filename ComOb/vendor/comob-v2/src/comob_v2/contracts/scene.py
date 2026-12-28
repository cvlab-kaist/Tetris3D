"""Semantic validation for cache-backed canonical scene recipes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cmp_to_key
from fractions import Fraction
import hashlib
import math
import struct
from types import MappingProxyType
from typing import Any, Final

from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.identifiers import patch_digest, stable_pose_digest
from comob_v2.contracts.rational import Rational, encode_signed_big_rational
from comob_v2.contracts.scale import ExtentSource, validate_relative_scale_evidence
from comob_v2.contracts.schemas import validate_record
from comob_v2.geometry.polygons import convex_hull, point_in_convex_erosion
from comob_v2.interactions.classifier import matching_primary_predicates
from comob_v2.interactions.relations import NodeRelations, PairRelations, SceneRelations


RELATION_BIT_EVIDENCE: Final[dict[str, tuple[str, str]]] = {
    "support_source_to_target": ("support", "source_to_target"),
    "support_target_to_source": ("support", "target_to_source"),
    "lateral": ("lateral", "undirected"),
    "oblique": ("oblique", "undirected"),
    "lean_edge_source_to_target": ("lean_edge", "source_to_target"),
    "lean_edge_target_to_source": ("lean_edge", "target_to_source"),
    "full_contains_source_to_target": ("full_contains", "source_to_target"),
    "full_contains_target_to_source": ("full_contains", "target_to_source"),
    "rim_held_source_to_target": ("rim_held", "source_to_target"),
    "rim_held_target_to_source": ("rim_held", "target_to_source"),
}

# Slice A freezes the evidence interface; Slice B will compute these values.
# Keys are (metric, optional component). A passing decision carries the exact
# complete set. A fail/ambiguous decision may stop at a decisive subset, but
# may never introduce a metric outside its predicate contract.
PREDICATE_METRIC_KEYS: Final[dict[str, frozenset[tuple[str, str | None]]]] = {
    "ground": frozenset({("ground_patch_gap", None), ("global_vertex_min_z", None)}),
    "observed_contact": frozenset({
        ("whole_surface_distance", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
        ("triangle_candidate_count", None),
    }),
    "support": frozenset({
        ("patch_surface_distance", None),
        ("patch_normal_z", None),
        ("support_com_in_footprint", None),
        ("center_height_delta", None),
        ("extent_height_fraction", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
    }),
    "lateral": frozenset({
        ("patch_surface_distance", None),
        ("patch_normal_z", None),
        ("lateral_vertical_overlap_fraction", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
    }),
    "oblique": frozenset({
        ("whole_surface_distance", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
    }),
    "lean_edge": frozenset({
        ("patch_surface_distance", None),
        ("stable_pose_angle", None),
        ("stable_com_in_polygon", None),
        ("principal_axis_ratio", None),
        ("major_axis_angle", None),
        ("lean_contact_height_fraction", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
    }),
    "full_contains": frozenset({
        ("cavity_lateral_fraction", None),
        ("cavity_below_rim_fraction", None),
        ("all_above_floor_clearance", None),
        ("patch_surface_distance", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
        ("triangle_candidate_count", None),
    }),
    "rim_held": frozenset({
        ("rim_aperture_fraction", None),
        ("rim_below_fraction", None),
        ("rim_above_fraction", None),
        ("all_above_floor_clearance", None),
        ("rim_sector_separation", None),
        ("rim_witness_distance_squared", None),
        ("rim_opposing_witness_separation_squared", None),
        ("rim_load_share", "total"),
        ("rim_load_share", "sector_a"),
        ("rim_load_share", "sector_b"),
        ("floor_load_share", None),
        ("rim_support_com_in_hull", None),
        ("rim_com_in_opening", None),
        ("cavity_floor_distance", None),
        ("quiet_steps", None),
        ("no_crossing", None),
        ("no_solid_overlap", None),
        ("triangle_candidate_count", None),
    }),
}

PREDICATE_WITNESS_KINDS: Final[dict[str, frozenset[str]]] = {
    "ground": frozenset({"ground_gap"}),
    "observed_contact": frozenset({"minimum_distance", "no_crossing", "no_solid_overlap"}),
    "support": frozenset({"contact", "support", "no_crossing", "no_solid_overlap"}),
    "lateral": frozenset({"contact", "no_crossing", "no_solid_overlap"}),
    "oblique": frozenset({"contact", "no_crossing", "no_solid_overlap"}),
    "lean_edge": frozenset({"contact", "support", "no_crossing", "no_solid_overlap"}),
    "full_contains": frozenset({"containment", "contact", "no_crossing", "no_solid_overlap"}),
    # Rim contacts live in rim_held_raw.candidate_witnesses.  Keeping the
    # complete (up to 16,383-row) enumeration outside this generic 64-row
    # support-witness array prevents a producer-selected contact subset.
    "rim_held": frozenset({"support", "no_crossing", "no_solid_overlap"}),
}

METRIC_UNITS: Final[dict[str, str]] = {
    "whole_surface_distance": "metre",
    "patch_surface_distance": "metre",
    "ground_patch_gap": "metre",
    "global_vertex_min_z": "metre",
    "patch_normal_z": "ratio",
    "support_com_in_footprint": "boolean",
    "center_height_delta": "metre",
    "extent_height_fraction": "ratio",
    "lateral_vertical_overlap_fraction": "ratio",
    "stable_pose_angle": "radian",
    "stable_com_in_polygon": "boolean",
    "principal_axis_ratio": "ratio",
    "major_axis_angle": "radian",
    "lean_contact_height_fraction": "ratio",
    "cavity_lateral_fraction": "ratio",
    "cavity_below_rim_fraction": "ratio",
    "all_above_floor_clearance": "metre",
    "rim_aperture_fraction": "ratio",
    "rim_below_fraction": "ratio",
    "rim_above_fraction": "ratio",
    "rim_sector_separation": "metre_squared",
    "rim_witness_distance_squared": "metre_squared",
    "rim_opposing_witness_separation_squared": "metre_squared",
    "rim_load_share": "ratio",
    "floor_load_share": "ratio",
    "rim_support_com_in_hull": "boolean",
    "rim_com_in_opening": "boolean",
    "cavity_floor_distance": "metre",
    "quiet_steps": "count",
    "no_crossing": "boolean",
    "no_solid_overlap": "boolean",
    "triangle_candidate_count": "count",
}

# comparator, threshold, and whether the threshold is exact (False means the
# serialized scene-specific threshold may be stricter but never weaker).
RIM_PASS_MEASUREMENT_RULES: Final[
    dict[tuple[str, str | None], tuple[str, Fraction, bool]]
] = {
    ("rim_aperture_fraction", None): ("ge", Fraction(1680, 8192), True),
    ("rim_below_fraction", None): ("ge", Fraction(861, 8192), True),
    ("rim_above_fraction", None): ("ge", Fraction(861, 8192), True),
    ("all_above_floor_clearance", None): ("ge", Fraction(-1, 10_000), True),
    ("rim_sector_separation", None): ("le", Fraction(0, 1), True),
    ("rim_witness_distance_squared", None): ("le", Fraction(1, 1_000_000), True),
    ("rim_opposing_witness_separation_squared", None): ("ge", Fraction(1, 250_000), False),
    ("rim_load_share", "total"): ("ge", Fraction(9, 10), True),
    ("rim_load_share", "sector_a"): ("ge", Fraction(1, 20), True),
    ("rim_load_share", "sector_b"): ("ge", Fraction(1, 20), True),
    ("floor_load_share", None): ("le", Fraction(1, 100), True),
    ("rim_support_com_in_hull", None): ("eq", Fraction(1, 1), True),
    ("rim_com_in_opening", None): ("eq", Fraction(1, 1), True),
    ("cavity_floor_distance", None): ("gt", Fraction(1, 1000), True),
    ("quiet_steps", None): ("eq", Fraction(100, 1), True),
    ("no_crossing", None): ("eq", Fraction(1, 1), True),
    ("no_solid_overlap", None): ("eq", Fraction(1, 1), True),
    ("triangle_candidate_count", None): ("lt", Fraction(16_384, 1), True),
}

STABLE_POSE_ANGLE_MAX: Final[Fraction] = Fraction.from_float(math.radians(10.0))
INCLINED_ANGLE_MIN: Final[Fraction] = Fraction.from_float(math.radians(15.0))
INCLINED_ANGLE_MAX: Final[Fraction] = Fraction.from_float(math.radians(75.0))
ACUTE_ANGLE_MAX: Final[Fraction] = Fraction.from_float(math.pi / 2.0)

STABLE_NODE_THRESHOLDS: Final[dict[str, Fraction | bool]] = {
    "ground_lower_m": Fraction(-1, 10_000),
    "ground_upper_m": Fraction(1, 1_000),
    "global_vertex_lower_m": Fraction(-1, 10_000),
    "stable_pose_angle_max_radian": STABLE_POSE_ANGLE_MAX,
    "stable_com_required": True,
}

INCLINED_NODE_THRESHOLDS: Final[dict[str, Fraction | bool]] = {
    "principal_axis_ratio_min": Fraction(5, 4),
    "major_axis_angle_min_radian": INCLINED_ANGLE_MIN,
    "major_axis_angle_max_radian": INCLINED_ANGLE_MAX,
    "requires_not_stable_ground": True,
}


def _comparison_holds(value: Fraction, comparator: str, threshold: Fraction) -> bool:
    return {
        "lt": value < threshold,
        "le": value <= threshold,
        "eq": value == threshold,
        "ge": value >= threshold,
        "gt": value > threshold,
    }[comparator]


def _rational_vector(value: list[Mapping[str, Any]]) -> tuple[Fraction, ...]:
    return tuple(Rational.from_json(component).as_fraction() for component in value)


def _rational_vector_bytes(value: list[Mapping[str, Any]]) -> bytes:
    return b"".join(
        encode_signed_big_rational(Rational.from_json(component))
        for component in value
    )


def rim_contact_witness_id(
    *,
    container_asset_id: str,
    payload_asset_id: str,
    cavity_id: str,
    rim_set_id: str,
    rim_triangle_id: int,
    payload_triangle_id: int,
    rim_point_m: list[Mapping[str, Any]],
    payload_point_m: list[Mapping[str, Any]],
) -> str:
    """Return the amendment's exact geometry-bound rim witness ID."""

    digest = H(
        "rim-contact-witness-v1",
        Text(container_asset_id),
        Text(payload_asset_id),
        Bytes(bytes.fromhex(cavity_id[2:])),
        Bytes(bytes.fromhex(rim_set_id[2:])),
        U64(rim_triangle_id),
        U64(payload_triangle_id),
        Bytes(_rational_vector_bytes(rim_point_m)),
        Bytes(_rational_vector_bytes(payload_point_m)),
    )
    return "w_" + digest.hex()


def rim_set_id_from_faces(
    *,
    asset_id: str,
    cavity_id: str,
    face_ids: list[int] | tuple[int, ...],
) -> str:
    """Return the approved digest of one cavity's complete ordered rim set."""

    encoded_face_ids: list[bytes] = []
    for face_id in face_ids:
        # Reuse the contract integer guard, while the digest payload itself is
        # the specified untagged concatenation of uint64_be(face_id) values.
        U64(face_id).encode()
        encoded_face_ids.append(face_id.to_bytes(8, "big"))
    digest = H(
        "cavity-rim-set-v1",
        Text(asset_id),
        Bytes(bytes.fromhex(cavity_id[2:])),
        U64(len(face_ids)),
        Bytes(b"".join(encoded_face_ids)),
    )
    return "r_" + digest.hex()


def mapped_contact_id(contact: Mapping[str, Any]) -> str:
    body = dict(contact)
    if "contact_id" not in body:
        raise ContractError("mapped contact has no contact_id field")
    body.pop("contact_id")
    return "mc_" + H("rim-mapped-contact-v1", Bytes(canonical_dumps(body))).hex()


def rim_candidate_authority_hash(authority: Mapping[str, Any]) -> str:
    """Content address one externally resolved Slice-B rim authority."""

    return hashlib.sha256(canonical_dumps(dict(authority))).hexdigest()


def rim_object_pose_hash(object_row: Mapping[str, Any]) -> str:
    pose = {
        key: object_row[key]
        for key in (
            "object_id", "asset_id", "scale", "world_transform_row_major",
            "collision_recipe_hash",
        )
    }
    return H("rim-object-world-pose-v1", Bytes(canonical_dumps(pose))).hex()


def rim_enumeration_input_hash(
    *,
    container: Mapping[str, Any],
    payload: Mapping[str, Any],
    container_faces_hash: str,
    payload_faces_hash: str,
    cavity_id: str,
    rim_set_id: str,
) -> str:
    return H(
        "rim-paired-aabb-input-v1",
        Text(container["asset_id"]),
        Text(payload["asset_id"]),
        Text(container_faces_hash),
        Text(payload_faces_hash),
        Text(rim_object_pose_hash(container)),
        Text(rim_object_pose_hash(payload)),
        Text(cavity_id),
        Text(rim_set_id),
    ).hex()


def rim_contact_input_hash(mapped_contacts: list[Mapping[str, Any]]) -> str:
    """Hash the quiet-contact inputs independently of closest-face outputs."""

    inputs = [
        {
            key: contact[key]
            for key in ("step", "contact_point_m", "upward_impulse_ns")
        }
        for contact in mapped_contacts
    ]
    return H("rim-quiet-contact-input-v1", Bytes(canonical_dumps(inputs))).hex()


def _squared_distance(first: tuple[Fraction, ...], second: tuple[Fraction, ...]) -> Fraction:
    return sum((left - right) ** 2 for left, right in zip(first, second, strict=True))


def _polar_compare(
    first: tuple[Fraction, Fraction], second: tuple[Fraction, Fraction]
) -> int:
    """Exact CCW direction order starting at the positive X axis."""

    def half(ray: tuple[Fraction, Fraction]) -> int:
        return 0 if ray[1] > 0 or (ray[1] == 0 and ray[0] >= 0) else 1

    first_half = half(first)
    second_half = half(second)
    if first_half != second_half:
        return -1 if first_half < second_half else 1
    cross = first[0] * second[1] - first[1] * second[0]
    if cross:
        return -1 if cross > 0 else 1
    return 0


def _opposing_rank(
    first_id: str,
    second_id: str,
    first_ray: tuple[Fraction, Fraction],
    second_ray: tuple[Fraction, Fraction],
) -> tuple[tuple[int, Fraction, str, str], Fraction]:
    pair = tuple(sorted((first_id, second_id)))
    dot = first_ray[0] * second_ray[0] + first_ray[1] * second_ray[1]
    first_norm = first_ray[0] ** 2 + first_ray[1] ** 2
    second_norm = second_ray[0] ** 2 + second_ray[1] ** 2
    magnitude = dot * dot / (first_norm * second_norm)
    if dot < 0:
        return (0, -magnitude, pair[0], pair[1]), dot
    if dot == 0:
        return (1, Fraction(0), pair[0], pair[1]), dot
    return (2, magnitude, pair[0], pair[1]), dot


def _select_opposing_pair(
    witness_midpoints: Mapping[str, tuple[Fraction, Fraction, Fraction]],
    opening_centroid: tuple[Fraction, Fraction],
) -> tuple[tuple[str, str], Fraction, Fraction]:
    midpoint_to_id: dict[tuple[Fraction, Fraction, Fraction], str] = {}
    for witness_id, midpoint in witness_midpoints.items():
        prior = midpoint_to_id.get(midpoint)
        if prior is not None:
            raise ContractError("coincident rim witness midpoints were not digest-deduplicated")
        midpoint_to_id[midpoint] = witness_id
    rays: dict[str, tuple[Fraction, Fraction]] = {
        witness_id: (midpoint[0] - opening_centroid[0], midpoint[1] - opening_centroid[1])
        for witness_id, midpoint in witness_midpoints.items()
    }
    nonzero_ids = sorted(
        witness_id for witness_id, ray in rays.items()
        if ray != (Fraction(0), Fraction(0))
    )
    if len(nonzero_ids) < 2:
        raise ContractError("rim witness set has fewer than two nonzero opening-centroid rays")

    ordered_ids = sorted(
        nonzero_ids,
        key=cmp_to_key(
            lambda first, second: _polar_compare(rays[first], rays[second])
            or ((first > second) - (first < second))
        ),
    )
    groups: list[tuple[tuple[Fraction, Fraction], list[str]]] = []
    for witness_id in ordered_ids:
        ray = rays[witness_id]
        if groups and _polar_compare(groups[-1][0], ray) == 0:
            groups[-1][1].append(witness_id)
        else:
            groups.append((ray, [witness_id]))

    def lower_bound(target: tuple[Fraction, Fraction]) -> int:
        low, high = 0, len(groups)
        while low < high:
            middle = (low + high) // 2
            if _polar_compare(groups[middle][0], target) < 0:
                low = middle + 1
            else:
                high = middle
        return low

    best: tuple[tuple[int, Fraction, str, str], tuple[str, str], Fraction] | None = None
    for group_index, (first_ray, first_ids) in enumerate(groups):
        opposite = (-first_ray[0], -first_ray[1])
        insertion = lower_bound(opposite)
        for second_index in {(insertion - 1) % len(groups), insertion % len(groups)}:
            second_ray, second_ids = groups[second_index]
            if second_index == group_index:
                if len(first_ids) < 2:
                    continue
                first_id, second_id = first_ids[:2]
            else:
                first_id, second_id = first_ids[0], second_ids[0]
            rank, dot = _opposing_rank(
                first_id, second_id, rays[first_id], rays[second_id]
            )
            pair = (rank[2], rank[3])
            candidate = (rank, pair, dot)
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        raise ContractError("rim witness set cannot form a distinct pair")
    _, pair, dot = best
    separation = _squared_distance(
        witness_midpoints[pair[0]][:2], witness_midpoints[pair[1]][:2]
    )
    return pair, dot, separation


_ROUND64_COSINE: Final[tuple[Fraction, ...]] = tuple(
    Fraction(value)
    for value in (
        "1", "0.9951847266721969", "0.9807852804032304",
        "0.9569403357322088", "0.9238795325112867",
        "0.8819212643483550", "0.8314696123025452",
        "0.7730104533627370", "0.7071067811865476",
        "0.6343932841636455", "0.5555702330196023",
        "0.4713967368259978", "0.38268343236508984",
        "0.29028467725446233", "0.19509032201612833",
        "0.09801714032956077", "0",
    )
)


def _round64_offset_vertices() -> tuple[tuple[Fraction, Fraction], ...]:
    """Frozen exact-decimal 64-segment round join at radius 0.005 m."""

    radius = Fraction(1, 200)
    vertices: list[tuple[Fraction, Fraction]] = []
    for index in range(64):
        quadrant, step = divmod(index, 16)
        cosine = _ROUND64_COSINE[step]
        sine = _ROUND64_COSINE[16 - step]
        direction = (
            (cosine, sine),
            (-sine, cosine),
            (-cosine, -sine),
            (sine, -cosine),
        )[quadrant]
        vertices.append((radius * direction[0], radius * direction[1]))
    return tuple(vertices)


_ROUND64_OFFSET: Final[tuple[tuple[Fraction, Fraction], ...]] = _round64_offset_vertices()


def _cross2(
    first: tuple[Fraction, Fraction], second: tuple[Fraction, Fraction]
) -> Fraction:
    return first[0] * second[1] - first[1] * second[0]


def _convex_hull(
    points: list[tuple[Fraction, Fraction]],
) -> list[tuple[Fraction, Fraction]]:
    ordered = sorted(set(points))
    if len(ordered) <= 1:
        return ordered

    def turn(
        origin: tuple[Fraction, Fraction],
        first: tuple[Fraction, Fraction],
        second: tuple[Fraction, Fraction],
    ) -> Fraction:
        return _cross2(
            (first[0] - origin[0], first[1] - origin[1]),
            (second[0] - origin[0], second[1] - origin[1]),
        )

    lower: list[tuple[Fraction, Fraction]] = []
    for point in ordered:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[Fraction, Fraction]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _inside_round64_offset(
    point: tuple[Fraction, Fraction],
    hull: list[tuple[Fraction, Fraction]],
) -> bool:
    """Exact membership in hull + the frozen 64-gon 0.005 m offset."""

    if len(hull) < 2:
        return False
    # Facet normals of a 2-D Minkowski sum are the union of the operand
    # facet normals.  Testing both exact half-plane families avoids an
    # O(len(hull)*64) materialized point cloud and also handles a 2-point hull.
    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        edge = (end[0] - start[0], end[1] - start[1])
        observed = _cross2(edge, (point[0] - start[0], point[1] - start[1]))
        lower = min(_cross2(edge, offset) for offset in _ROUND64_OFFSET)
        if observed < lower:
            return False
    for index, start in enumerate(_ROUND64_OFFSET):
        end = _ROUND64_OFFSET[(index + 1) % len(_ROUND64_OFFSET)]
        edge = (end[0] - start[0], end[1] - start[1])
        observed = _cross2(edge, (point[0] - start[0], point[1] - start[1]))
        lower = min(_cross2(edge, hull_point) for hull_point in hull)
        if observed < lower:
            return False
    return True


def _select_contact_sector(
    contact_point: tuple[Fraction, Fraction, Fraction],
    opening_centroid: tuple[Fraction, Fraction],
    selected_pair: tuple[str, str],
    witness_midpoints: Mapping[str, tuple[Fraction, Fraction, Fraction]],
) -> str:
    """Assign a rim contact by the exact greater-normalized-cosine rule."""

    contact_ray = (
        contact_point[0] - opening_centroid[0],
        contact_point[1] - opening_centroid[1],
    )
    if contact_ray == (Fraction(0), Fraction(0)):
        raise ContractError("rim-mapped contact has a zero opening-centroid ray")
    contact_norm = contact_ray[0] ** 2 + contact_ray[1] ** 2
    candidates: list[tuple[str, Fraction, Fraction]] = []
    for witness_id in selected_pair:
        midpoint = witness_midpoints[witness_id]
        witness_ray = (
            midpoint[0] - opening_centroid[0],
            midpoint[1] - opening_centroid[1],
        )
        dot = contact_ray[0] * witness_ray[0] + contact_ray[1] * witness_ray[1]
        witness_norm = witness_ray[0] ** 2 + witness_ray[1] ** 2
        candidates.append((witness_id, dot, contact_norm * witness_norm))

    (first_id, first_dot, first_norm), (second_id, second_dot, second_norm) = candidates
    first_sign = (first_dot > 0) - (first_dot < 0)
    second_sign = (second_dot > 0) - (second_dot < 0)
    if first_sign != second_sign:
        winner = first_id if first_sign > second_sign else second_id
    elif first_sign == 0:
        winner = min(first_id, second_id)
    else:
        left = first_dot * first_dot * second_norm
        right = second_dot * second_dot * first_norm
        if left == right:
            winner = min(first_id, second_id)
        elif first_sign > 0:
            winner = first_id if left > right else second_id
        else:
            winner = first_id if left < right else second_id
    return "sector_a" if winner == selected_pair[0] else "sector_b"


def _measurement_values(evidence: Mapping[str, Any]) -> dict[tuple[str, str | None], Fraction]:
    return {
        (row["metric"], row.get("component")): Rational.from_json(row["value"]).as_fraction()
        for row in evidence["measurements"]
    }


def _resolve_rim_candidate_authority(
    *,
    raw: Mapping[str, Any],
    evidence: Mapping[str, Any],
    container_id: str,
    payload_id: str,
    container: Mapping[str, Any],
    payload: Mapping[str, Any],
    authoritative_cache: Mapping[str, Mapping[str, Any]],
    rim_candidate_authorities: Mapping[tuple[str, str], Mapping[str, Any]] | None,
) -> dict[str, list[int]]:
    authority_hash = raw["candidate_authority_hash"]
    container_cache = authoritative_cache[container["asset_id"]]
    payload_cache = authoritative_cache[payload["asset_id"]]
    expected_input_hash = rim_enumeration_input_hash(
        container=container,
        payload=payload,
        container_faces_hash=container_cache["authoritative_faces_hash"],
        payload_faces_hash=payload_cache["authoritative_faces_hash"],
        cavity_id=evidence["cavity_id"],
        rim_set_id=evidence["rim_set_id"],
    )
    expected_contact_input_hash = rim_contact_input_hash(raw["mapped_contacts"])
    if (
        rim_candidate_authorities is None
        or (expected_input_hash, expected_contact_input_hash)
        not in rim_candidate_authorities
    ):
        raise IntegrityError("unresolved authoritative paired-AABB candidate result")
    authority = rim_candidate_authorities[
        (expected_input_hash, expected_contact_input_hash)
    ]
    validate_record(authority, expected_schema="rim-candidate-authority-v1")
    if rim_candidate_authority_hash(authority) != authority_hash:
        raise IntegrityError("scene-selected rim authority differs from the resolver result")
    authority_binding = (
        authority["container_object_id"], authority["payload_object_id"],
        authority["container_asset_id"], authority["payload_asset_id"],
        authority["container_faces_hash"], authority["payload_faces_hash"],
        authority["container_pose_hash"], authority["payload_pose_hash"],
        authority["cavity_id"], authority["rim_set_id"],
        authority["enumeration_input_hash"], authority["contact_input_hash"],
    )
    expected_binding = (
        container_id, payload_id, container["asset_id"], payload["asset_id"],
        container_cache["authoritative_faces_hash"],
        payload_cache["authoritative_faces_hash"],
        rim_object_pose_hash(container), rim_object_pose_hash(payload),
        evidence["cavity_id"], evidence["rim_set_id"], expected_input_hash,
        expected_contact_input_hash,
    )
    if authority_binding != expected_binding:
        raise IntegrityError("rim candidate authority is bound to different geometry/pose/cavity")
    if authority["candidate_enumeration_status"] != "EXHAUSTED":
        raise ContractError("paired-AABB candidate enumeration reached the fail-closed 16384 cap")
    if (
        authority["emitted_candidate_count"] != len(authority["candidate_witnesses"])
        or authority["emitted_candidate_count"] >= 16_384
    ):
        raise IntegrityError("exhausted rim authority has an invalid emitted candidate count")
    if canonical_dumps(authority["candidate_witnesses"]) != canonical_dumps(
        raw["candidate_witnesses"]
    ):
        raise IntegrityError("scene candidate rows do not equal the resolved paired-AABB universe")
    if canonical_dumps(authority["mapped_contacts"]) != canonical_dumps(raw["mapped_contacts"]):
        raise IntegrityError("scene contact mapping does not equal the resolved closest-face authority")

    role_faces = {
        "rim": authority["rim_face_ids"],
        "floor": authority["floor_face_ids"],
        "wall": authority["wall_face_ids"],
    }
    for role, face_ids in role_faces.items():
        if not face_ids:
            raise ContractError(f"selected cavity {role} face authority is empty")
        if face_ids != sorted(face_ids) or len(face_ids) != len(set(face_ids)):
            raise ContractError(f"{role} face authority is not strict canonical order")
    expected_rim_set_id = rim_set_id_from_faces(
        asset_id=container["asset_id"],
        cavity_id=evidence["cavity_id"],
        face_ids=authority["rim_face_ids"],
    )
    if evidence["rim_set_id"] != expected_rim_set_id:
        raise IntegrityError("rim set ID does not bind the resolved ordered rim face set")
    role_face_sets = {
        role: set(face_ids) for role, face_ids in role_faces.items()
    }
    role_order = ("rim", "floor", "wall")
    prior_contact_key: tuple[int, str] | None = None
    for contact in authority["mapped_contacts"]:
        key = (contact["step"], contact["contact_id"])
        if prior_contact_key is not None and key <= prior_contact_key:
            raise ContractError("mapped contact authority is not in strict step/ID order")
        prior_contact_key = key
        mapped_triangle_id = contact["mapped_triangle_id"]
        if mapped_triangle_id not in role_face_sets[contact["mapped_role"]]:
            raise IntegrityError("closest-face mapping triangle is outside its resolved cavity role")
        # Role sets are independently constructed and may overlap.  If one
        # authoritative face belongs to multiple roles, its distance and face
        # ID tie exactly, so the approved rim/floor/wall role order decides.
        expected_role = next(
            role for role in role_order
            if mapped_triangle_id in role_face_sets[role]
        )
        if contact["mapped_role"] != expected_role:
            raise IntegrityError("closest-face mapping violates rim/floor/wall role order")
    return role_faces


def _validate_rim_held_raw(
    edge: Mapping[str, Any],
    evidence: Mapping[str, Any],
    object_rows: Mapping[str, Mapping[str, Any]],
    authoritative_cache: Mapping[str, Mapping[str, Any]],
    rim_candidate_authorities: Mapping[tuple[str, str], Mapping[str, Any]] | None,
) -> None:
    raw = evidence["rim_held_raw"]
    direction = evidence["direction"]
    if direction == "source_to_target":
        container_id, payload_id = edge["source"], edge["target"]
    else:
        container_id, payload_id = edge["target"], edge["source"]
    container = object_rows[container_id]
    payload = object_rows[payload_id]
    role_faces = _resolve_rim_candidate_authority(
        raw=raw,
        evidence=evidence,
        container_id=container_id,
        payload_id=payload_id,
        container=container,
        payload=payload,
        authoritative_cache=authoritative_cache,
        rim_candidate_authorities=rim_candidate_authorities,
    )

    # The raw array is the exhausted paired-AABB candidate queue, in exact
    # triangle-pair order.  Every downstream contact fact comes from this one
    # universe; generic triangle_witnesses is intentionally not consulted.
    candidate_by_id: dict[str, Mapping[str, Any]] = {}
    qualifying: dict[
        str, tuple[tuple[Fraction, Fraction, Fraction], Fraction]
    ] = {}
    midpoint_winner: dict[tuple[Fraction, Fraction, Fraction], str] = {}
    prior_pair: tuple[int, int] | None = None
    for witness in raw["candidate_witnesses"]:
        triangle_pair = (witness["rim_triangle_id"], witness["payload_triangle_id"])
        if prior_pair is not None and triangle_pair <= prior_pair:
            raise ContractError("rim candidate enumeration is not in strict triangle-pair order")
        prior_pair = triangle_pair
        rim_point = _rational_vector(witness["rim_point_m"])
        payload_point = _rational_vector(witness["payload_point_m"])
        distance = _squared_distance(rim_point, payload_point)
        stored_distance = Rational.from_json(witness["squared_distance_m2"]).as_fraction()
        if stored_distance != distance:
            raise IntegrityError("rim candidate stored squared distance does not match its exact points")
        expected_id = rim_contact_witness_id(
            container_asset_id=container["asset_id"],
            payload_asset_id=payload["asset_id"],
            cavity_id=evidence["cavity_id"],
            rim_set_id=evidence["rim_set_id"],
            rim_triangle_id=witness["rim_triangle_id"],
            payload_triangle_id=witness["payload_triangle_id"],
            rim_point_m=witness["rim_point_m"],
            payload_point_m=witness["payload_point_m"],
        )
        if witness["witness_id"] != expected_id:
            raise IntegrityError("rim candidate ID does not bind its assets/cavity/triangles/points")
        if expected_id in candidate_by_id:
            raise ContractError("duplicate rim candidate witness ID")
        candidate_by_id[expected_id] = witness
        if witness["rim_triangle_id"] not in role_faces["rim"]:
            raise IntegrityError("paired-AABB candidate uses a face outside the selected rim set")
        if distance <= Fraction(1, 1_000_000):
            midpoint = tuple(
                (left + right) / 2
                for left, right in zip(rim_point, payload_point, strict=True)
            )
            qualifying[expected_id] = (midpoint, distance)
            prior = midpoint_winner.get(midpoint)
            if prior is None or expected_id < prior:
                midpoint_winner[midpoint] = expected_id

    if raw["triangle_candidate_count"] != len(raw["candidate_witnesses"]):
        raise IntegrityError("triangle candidate count does not equal the complete enumeration length")
    retained_ids = sorted(midpoint_winner.values())
    if raw["retained_witness_ids"] != retained_ids:
        raise IntegrityError("retained rim witness IDs do not equal exact distance/dedup derivation")
    witness_midpoints = {
        witness_id: qualifying[witness_id][0] for witness_id in retained_ids
    }
    distances = [qualifying[witness_id][1] for witness_id in retained_ids]

    centroid = _rational_vector(raw["opening_centroid_xy_m"])
    selected_pair, selected_dot, selected_separation = _select_opposing_pair(
        witness_midpoints, (centroid[0], centroid[1])
    )
    stored_pair = raw["selected_opposing_pair"]
    if (stored_pair["sector_a_witness_id"], stored_pair["sector_b_witness_id"]) != selected_pair:
        raise IntegrityError("selected opposing rim pair is not the exact minimum-cosine witness pair")
    stored_separation = Rational.from_json(stored_pair["separation_squared_m2"]).as_fraction()
    if stored_separation != selected_separation:
        raise IntegrityError("selected rim-pair separation does not match witness midpoints")
    inradius = Rational.from_json(raw["opening_inradius_m"], positive=True).as_fraction()
    dynamic_separation_threshold = max(Fraction(1, 250_000), (inradius / 4) ** 2)
    if selected_dot > 0 or selected_separation < dynamic_separation_threshold:
        raise ContractError("selected rim witnesses are not a qualifying opposing pair")

    nonzero_xy = [
        midpoint[:2]
        for midpoint in witness_midpoints.values()
        if midpoint[:2] != (centroid[0], centroid[1])
    ]
    hull = _convex_hull(nonzero_xy)
    if len(set(nonzero_xy)) < 2 or len(hull) < 2:
        raise ContractError("rim witness XY hull has fewer than two unique nonzero points")
    payload_com = _rational_vector(raw["payload_com_xy_m"])
    computed_com_in_hull = _inside_round64_offset(
        (payload_com[0], payload_com[1]), hull
    )
    if raw["com_in_witness_hull"] is not computed_com_in_hull:
        raise IntegrityError("rim COM-in-hull flag is not derived from the complete retained universe")
    if not computed_com_in_hull:
        raise ContractError("payload COM is outside the retained-witness hull offset")

    values = _measurement_values(evidence)
    sample_counts = raw["sample_counts"]
    count_metrics = {
        ("rim_below_fraction", None): sample_counts["below_count"],
        ("rim_above_fraction", None): sample_counts["above_count"],
        ("rim_aperture_fraction", None): sample_counts["aperture_count"],
    }
    for key, count in count_metrics.items():
        if values[key] != Fraction(count, 8192):
            raise IntegrityError("rim fraction is not the exact serialized 8192-sample count")
    if sample_counts["below_count"] + sample_counts["above_count"] > 8192:
        raise ContractError("disjoint below/above rim sample counts exceed the 8192 samples")
    if (
        sample_counts["below_count"] < 861
        or sample_counts["above_count"] < 861
        or sample_counts["aperture_count"] < 1680
    ):
        raise ContractError("passing rim evidence has a nonpassing exact sample count")
    if values[("rim_witness_distance_squared", None)] != max(distances):
        raise IntegrityError("rim distance aggregate does not equal the exact witness distances")
    if values[("rim_sector_separation", None)] != selected_dot:
        raise IntegrityError("rim sector aggregate does not equal the selected witness-ray dot product")
    if values[("rim_opposing_witness_separation_squared", None)] != selected_separation:
        raise IntegrityError("rim separation aggregate does not equal the selected witness pair")
    separation_row = next(
        row for row in evidence["measurements"]
        if row["metric"] == "rim_opposing_witness_separation_squared"
    )
    if Rational.from_json(separation_row["threshold"]).as_fraction() != dynamic_separation_threshold:
        raise IntegrityError("rim separation threshold is not max(0.002^2,(opening_inradius/4)^2)")

    raw_metric_values = {
        ("all_above_floor_clearance", None): Rational.from_json(raw["minimum_floor_clearance_m"]).as_fraction(),
        ("cavity_floor_distance", None): Rational.from_json(raw["cavity_floor_distance_m"]).as_fraction(),
        ("rim_support_com_in_hull", None): Fraction(int(raw["com_in_witness_hull"]), 1),
        ("rim_com_in_opening", None): Fraction(int(raw["com_in_opening"]), 1),
        ("triangle_candidate_count", None): Fraction(len(raw["candidate_witnesses"]), 1),
        ("no_crossing", None): Fraction(int(raw["no_crossing"]), 1),
        ("no_solid_overlap", None): Fraction(int(raw["no_solid_overlap"]), 1),
        ("quiet_steps", None): Fraction(raw["quiet_steps"], 1),
    }
    for key, raw_value in raw_metric_values.items():
        if values[key] != raw_value:
            raise IntegrityError(f"rim aggregate does not equal raw field: {key[0]}")

    payload_mass = Rational.from_json(raw["payload_mass_kg"], positive=True).as_fraction()
    if payload_mass != Fraction.from_float(payload["mass_kg"]):
        raise IntegrityError("rim load audit mass does not equal the exact payload binary64 mass")
    weight_impulse = payload_mass * Fraction(981, 100) * Fraction(1, 5)
    selected_witness_for_sector = {
        "sector_a": selected_pair[0],
        "sector_b": selected_pair[1],
    }
    rim_impulses = {"sector_a": Fraction(0), "sector_b": Fraction(0)}
    floor_impulse = Fraction(0)
    container_scale = Rational.from_json(container["scale"], positive=True).as_fraction()
    rim_mapping_limit = (container_scale * Fraction(1, 200)) ** 2
    contact_ids: set[str] = set()
    for contact in raw["mapped_contacts"]:
        if contact["contact_id"] != mapped_contact_id(contact):
            raise IntegrityError("mapped contact ID does not bind its exact impulse row")
        if contact["contact_id"] in contact_ids:
            raise ContractError("duplicate mapped contact ID")
        contact_ids.add(contact["contact_id"])
        impulse = Rational.from_json(contact["upward_impulse_ns"]).as_fraction()
        mapping_distance = Rational.from_json(contact["mapping_distance_squared_m2"]).as_fraction()
        if impulse < 0 or mapping_distance < 0:
            raise ContractError("mapped contact impulse/distance cannot be negative")
        contact_point = _rational_vector(contact["contact_point_m"])
        mapped_surface_point = _rational_vector(contact["mapped_surface_point_m"])
        if mapping_distance != _squared_distance(contact_point, mapped_surface_point):
            raise IntegrityError("mapped-contact distance does not match its exact points")
        if contact["mapped_role"] == "rim":
            sector = contact["sector"]
            expected_sector = _select_contact_sector(
                contact_point,
                (centroid[0], centroid[1]),
                selected_pair,
                witness_midpoints,
            )
            if sector != expected_sector:
                raise IntegrityError("rim mapped-contact sector is not its exact cosine assignment")
            if contact["mapped_witness_id"] != selected_witness_for_sector[sector]:
                raise IntegrityError("rim mapped contact is assigned to the wrong selected witness sector")
            if contact["mapped_triangle_id"] not in role_faces["rim"]:
                raise IntegrityError("rim mapped contact triangle is outside the selected rim set")
            if mapping_distance > rim_mapping_limit:
                raise ContractError("rim mapped contact exceeds the scale-bound mapping distance")
            rim_impulses[sector] += impulse
        elif contact["mapped_role"] == "floor":
            floor_impulse += impulse
    if any(value <= 0 for value in rim_impulses.values()):
        raise ContractError("both selected rim sectors require positive mapped-contact impulse rows")
    total_rim_impulse = sum(rim_impulses.values(), Fraction(0))
    expected_load_values = {
        ("rim_load_share", "total"): total_rim_impulse / weight_impulse,
        ("rim_load_share", "sector_a"): rim_impulses["sector_a"] / weight_impulse,
        ("rim_load_share", "sector_b"): rim_impulses["sector_b"] / weight_impulse,
        ("floor_load_share", None): floor_impulse / weight_impulse,
    }
    for key, expected_value in expected_load_values.items():
        if values[key] != expected_value:
            raise IntegrityError("rim/floor load aggregate does not equal mapped-contact impulses")


def predicate_witness_hash(evidence: Mapping[str, Any]) -> str:
    """Hash one typed predicate witness without its stored digest."""

    body = dict(evidence)
    if "witness_hash" not in body:
        raise ContractError("predicate evidence has no witness_hash field")
    body.pop("witness_hash")
    return H("relation-predicate-witness-v1", Bytes(canonical_dumps(body))).hex()


def edge_evidence_hash(edge: Mapping[str, Any]) -> str:
    """Hash an observed/ground edge without its stored digest."""

    body = dict(edge)
    if "evidence_hash" not in body:
        raise ContractError("relation edge has no evidence_hash field")
    body.pop("evidence_hash")
    return H("scene-relation-evidence-v1", Bytes(canonical_dumps(body))).hex()


def node_object_pose_hash(object_row: Mapping[str, Any]) -> str:
    """Bind node predicates to the exact final object pose and scale."""

    pose = {
        key: object_row[key]
        for key in (
            "object_id",
            "asset_id",
            "scale",
            "world_transform_row_major",
            "collision_recipe_hash",
        )
    }
    return H("node-predicate-object-pose-v1", Bytes(canonical_dumps(pose))).hex()


def node_predicate_row_hash(row: Mapping[str, Any]) -> str:
    body = dict(row)
    if "row_hash" not in body:
        raise ContractError("node predicate row has no row_hash field")
    body.pop("row_hash")
    return H("node-predicate-evidence-v1", Bytes(canonical_dumps(body))).hex()


def node_evidence_aggregate_hash(rows: list[Mapping[str, Any]]) -> str:
    return H("scene-node-predicate-evidence-v1", Bytes(canonical_dumps(rows))).hex()


def float64_bits(value: float) -> str:
    """Return the authoritative big-endian binary64 representation."""

    value = float(value)
    if not math.isfinite(value):
        raise ContractError("descriptor binary64 value must be finite")
    return struct.pack(">d", value).hex()


def _float64_from_bits(value: str) -> float:
    decoded = struct.unpack(">d", bytes.fromhex(value))[0]
    if not math.isfinite(decoded):
        raise ContractError("descriptor binary64 bits decode to a non-finite value")
    return decoded


def _fraction_from_f64_bits(value: str) -> Fraction:
    return Fraction.from_float(_float64_from_bits(value))


def stable_pose_candidate_hash(candidate: Mapping[str, Any]) -> str:
    body = dict(candidate)
    if "candidate_hash" not in body:
        raise ContractError("stable-pose candidate has no candidate_hash field")
    body.pop("candidate_hash")
    return H("stable-pose-candidate-authority-v1", Bytes(canonical_dumps(body))).hex()


def stable_pose_set_authority_hash(authority: Mapping[str, Any]) -> str:
    body = {
        "asset_id": authority["asset_id"],
        "asset_contract_hash": authority["asset_contract_hash"],
        "geometry_digest": authority["geometry_digest"],
        "authoritative_vertices_hash": authority["authoritative_vertices_hash"],
        "authoritative_faces_hash": authority["authoritative_faces_hash"],
        "stable_set_status": authority["stable_set_status"],
        "stable_candidates": authority["stable_candidates"],
    }
    return H("stable-pose-set-authority-v1", Bytes(canonical_dumps(body))).hex()


def pca_descriptor_authority_hash(
    authority: Mapping[str, Any], descriptor: Mapping[str, Any] | None = None
) -> str:
    descriptor = authority["pca_descriptor"] if descriptor is None else descriptor
    body = dict(descriptor)
    if "descriptor_hash" not in body:
        raise ContractError("PCA descriptor has no descriptor_hash field")
    body.pop("descriptor_hash")
    framed = {
        "asset_id": authority["asset_id"],
        "asset_contract_hash": authority["asset_contract_hash"],
        "geometry_digest": authority["geometry_digest"],
        "authoritative_vertices_hash": authority["authoritative_vertices_hash"],
        "authoritative_faces_hash": authority["authoritative_faces_hash"],
        "descriptor": body,
    }
    return H("pca-descriptor-authority-v1", Bytes(canonical_dumps(framed))).hex()


def node_descriptor_authority_hash(authority: Mapping[str, Any]) -> str:
    body = dict(authority)
    if "authority_hash" not in body:
        raise ContractError("node descriptor authority has no authority_hash field")
    body.pop("authority_hash")
    return H("node-descriptor-authority-v1", Bytes(canonical_dumps(body))).hex()


def cache_entry_hash(entry: Mapping[str, Any]) -> str:
    """Content-address the complete closed cache entry except its digest."""

    body = dict(entry)
    if "entry_hash" not in body:
        raise ContractError("cache entry has no entry_hash field")
    body.pop("entry_hash")
    return H("cache-entry-v1", Bytes(canonical_dumps(body))).hex()


def verified_cache_entries_hash(rows: list[Mapping[str, Any]]) -> str:
    return H("verified-cache-membership-v1", Bytes(canonical_dumps(rows))).hex()


def verified_cache_root_hash(record: Mapping[str, Any]) -> str:
    body = dict(record)
    if "cache_root_hash" not in body:
        raise ContractError("verified cache context has no cache_root_hash field")
    body.pop("cache_root_hash")
    return H("verified-cache-root-v1", Bytes(canonical_dumps(body))).hex()


def _canonical_mapping_snapshot(
    value: Mapping[str, Any], *, label: str
) -> tuple[bytes, dict[str, Any]]:
    """Read a caller mapping once and detach it through strict canonical JSON."""

    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a mapping")
    encoded = canonical_dumps(dict(value))
    decoded = strict_loads(encoded, require_canonical=True)
    if type(decoded) is not dict:
        raise ContractError(f"{label} canonical snapshot is not an object")
    return encoded, decoded


def _canonical_cache_entries_snapshot(
    entries: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, bytes], dict[str, dict[str, Any]]]:
    """Take exactly one value snapshot for every key exposed by a cache mapping."""

    if not isinstance(entries, Mapping):
        raise ContractError("verified cache entries must be a mapping")
    keys: list[str] = []
    for key in iter(entries):
        if type(key) is not str:
            raise ContractError("verified cache entry key must be text")
        keys.append(key)
    if not keys:
        raise ContractError("verified cache context may not be empty")
    if len(set(keys)) != len(keys):
        raise ContractError("verified cache mapping yielded duplicate keys")

    encoded_entries: dict[str, bytes] = {}
    decoded_entries: dict[str, dict[str, Any]] = {}
    for asset_id in sorted(keys, key=lambda value: value.encode("utf-8")):
        encoded, decoded = _canonical_mapping_snapshot(
            entries[asset_id], label=f"cache entry {asset_id}"
        )
        encoded_entries[asset_id] = encoded
        decoded_entries[asset_id] = decoded
    return encoded_entries, decoded_entries


def _validate_verified_cache_snapshot(
    record: Mapping[str, Any],
    entries: Mapping[str, Mapping[str, Any]],
    *,
    expected_cache_root_hash: str,
) -> list[dict[str, str]]:
    """Validate one already detached record/entry snapshot as a closed unit."""

    validate_record(record, expected_schema="verified-cache-context-v1")
    if record["cache_root_hash"] != expected_cache_root_hash:
        raise IntegrityError(
            "verified cache root differs from the calling semantic context"
        )
    if record["cache_root_hash"] != verified_cache_root_hash(record):
        raise IntegrityError("verified cache root hash mismatch")

    expected_membership: list[dict[str, str]] = []
    for asset_id in sorted(entries, key=lambda value: value.encode("utf-8")):
        entry = entries[asset_id]
        validate_cache_entry_identity(entry)
        if entry["asset_id"] != asset_id:
            raise IntegrityError("verified cache key and entry asset IDs disagree")
        if entry["asset_contract_hash"] != record["asset_contract_hash"]:
            raise IntegrityError("verified cache entry uses a different asset contract")
        expected_membership.append(
            {"asset_id": asset_id, "entry_hash": entry["entry_hash"]}
        )
    if record["entries"] != expected_membership:
        raise IntegrityError("verified cache membership differs from supplied entries")
    if record["entries_hash"] != verified_cache_entries_hash(expected_membership):
        raise IntegrityError("verified cache membership hash mismatch")
    return expected_membership


def build_verified_cache_context_record(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    source_snapshot_hash: str,
    catalog_hash: str,
    environment_lock_hash: str,
    asset_contract_hash: str,
    geometry_contract_hash: str,
) -> dict[str, Any]:
    """Build the typed membership/root record later pinned by semantic context."""

    if not entries:
        raise ContractError("verified cache context may not be empty")
    membership: list[dict[str, str]] = []
    for asset_id in sorted(entries, key=lambda value: value.encode("utf-8")):
        entry = entries[asset_id]
        validate_cache_entry_identity(entry)
        if entry["asset_id"] != asset_id:
            raise IntegrityError("verified cache key and entry asset IDs disagree")
        if entry["asset_contract_hash"] != asset_contract_hash:
            raise IntegrityError("cache entry uses a different asset contract")
        membership.append({"asset_id": asset_id, "entry_hash": entry["entry_hash"]})
    record: dict[str, Any] = {
        "schema": "verified-cache-context-v1",
        "status": "VERIFIED",
        "source_snapshot_hash": source_snapshot_hash,
        "catalog_hash": catalog_hash,
        "environment_lock_hash": environment_lock_hash,
        "asset_contract_hash": asset_contract_hash,
        "geometry_contract_hash": geometry_contract_hash,
        "entries": membership,
        "entries_hash": verified_cache_entries_hash(membership),
        "cache_root_hash": "0" * 64,
    }
    record["cache_root_hash"] = verified_cache_root_hash(record)
    validate_record(record, expected_schema="verified-cache-context-v1")
    return record


_VERIFIED_CACHE_CONTEXT_SEAL: Final[object] = object()


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class VerifiedCacheContext(Mapping[str, Mapping[str, Any]]):
    """Sealed, owned cache snapshot admitted against one externally pinned root."""

    _record_bytes: bytes
    _entry_bytes: Mapping[str, bytes]
    _membership: Mapping[str, str]
    _expected_cache_root_hash: str
    _seal: object

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("VerifiedCacheContext is sealed and cannot be subclassed")

    @classmethod
    def verify(
        cls,
        record: Mapping[str, Any],
        entries: Mapping[str, Mapping[str, Any]],
        *,
        expected_cache_root_hash: str,
    ) -> "VerifiedCacheContext":
        if cls is not VerifiedCacheContext:
            raise ContractError("verified cache factory requires the exact sealed context type")
        if type(expected_cache_root_hash) is not str:
            raise ContractError("expected cache root hash must be text")

        record_bytes, record_snapshot = _canonical_mapping_snapshot(
            record, label="verified cache record"
        )
        entry_bytes, entry_snapshots = _canonical_cache_entries_snapshot(entries)
        membership = _validate_verified_cache_snapshot(
            record_snapshot,
            entry_snapshots,
            expected_cache_root_hash=expected_cache_root_hash,
        )

        instance = object.__new__(VerifiedCacheContext)
        object.__setattr__(instance, "_record_bytes", record_bytes)
        object.__setattr__(
            instance, "_entry_bytes", MappingProxyType(dict(entry_bytes))
        )
        object.__setattr__(
            instance,
            "_membership",
            MappingProxyType(
                {row["asset_id"]: row["entry_hash"] for row in membership}
            ),
        )
        object.__setattr__(
            instance, "_expected_cache_root_hash", expected_cache_root_hash
        )
        object.__setattr__(instance, "_seal", _VERIFIED_CACHE_CONTEXT_SEAL)
        VerifiedCacheContext._assert_sealed(instance)
        return instance

    @staticmethod
    def _assert_sealed(context: "VerifiedCacheContext") -> None:
        if type(context) is not VerifiedCacheContext:
            raise ContractError("cache authority requires the exact sealed context type")
        try:
            record_bytes = context._record_bytes
            entry_bytes = context._entry_bytes
            membership = context._membership
            expected_root = context._expected_cache_root_hash
            seal = context._seal
        except AttributeError as exc:
            raise ContractError("verified cache context is not completely initialized") from exc
        if seal is not _VERIFIED_CACHE_CONTEXT_SEAL:
            raise ContractError("verified cache context seal mismatch")
        if type(record_bytes) is not bytes:
            raise ContractError("verified cache record snapshot is not immutable bytes")
        if type(entry_bytes) is not MappingProxyType:
            raise ContractError("verified cache entry snapshot is not immutable")
        if type(membership) is not MappingProxyType:
            raise ContractError("verified cache membership snapshot is not immutable")
        if type(expected_root) is not str:
            raise ContractError("verified cache expected root is not immutable text")
        if any(type(key) is not str or type(value) is not bytes for key, value in entry_bytes.items()):
            raise ContractError("verified cache entry snapshot has invalid key/value types")
        if any(type(key) is not str or type(value) is not str for key, value in membership.items()):
            raise ContractError("verified cache membership snapshot has invalid key/value types")

    @staticmethod
    def _record_snapshot(context: "VerifiedCacheContext") -> dict[str, Any]:
        VerifiedCacheContext._assert_sealed(context)
        decoded = strict_loads(context._record_bytes, require_canonical=True)
        if type(decoded) is not dict:
            raise ContractError("verified cache record snapshot is not an object")
        return decoded

    @staticmethod
    def _verified_entry_snapshot(
        context: "VerifiedCacheContext", asset_id: str
    ) -> dict[str, Any]:
        VerifiedCacheContext._assert_sealed(context)
        try:
            encoded = context._entry_bytes[asset_id]
            expected_entry_hash = context._membership[asset_id]
        except KeyError as exc:
            raise KeyError(asset_id) from exc
        decoded = strict_loads(encoded, require_canonical=True)
        if type(decoded) is not dict:
            raise ContractError("verified cache entry snapshot is not an object")
        validate_cache_entry_identity(decoded)
        if decoded["asset_id"] != asset_id:
            raise IntegrityError("verified cache snapshot key and entry asset IDs disagree")
        if decoded["entry_hash"] != expected_entry_hash:
            raise IntegrityError("consumed cache entry is outside pinned membership")
        return decoded

    @property
    def record(self) -> Mapping[str, Any]:
        return VerifiedCacheContext._record_snapshot(self)

    @property
    def cache_root_hash(self) -> str:
        return VerifiedCacheContext._record_snapshot(self)["cache_root_hash"]

    def __getitem__(self, key: str) -> Mapping[str, Any]:
        return VerifiedCacheContext._verified_entry_snapshot(self, key)

    def __iter__(self):
        VerifiedCacheContext._assert_sealed(self)
        return iter(self._entry_bytes)

    def __len__(self) -> int:
        VerifiedCacheContext._assert_sealed(self)
        return len(self._entry_bytes)

    def assert_valid(self) -> None:
        VerifiedCacheContext._assert_sealed(self)
        record = VerifiedCacheContext._record_snapshot(self)
        entries = {
            asset_id: VerifiedCacheContext._verified_entry_snapshot(self, asset_id)
            for asset_id in self._entry_bytes
        }
        membership = _validate_verified_cache_snapshot(
            record,
            entries,
            expected_cache_root_hash=self._expected_cache_root_hash,
        )
        expected_map = {
            row["asset_id"]: row["entry_hash"] for row in membership
        }
        if dict(self._membership) != expected_map:
            raise IntegrityError("owned cache membership snapshot mismatch")


def stable_pose_node_authority_hash(cache_entry: Mapping[str, Any]) -> str:
    return stable_pose_set_authority_hash(cache_entry["node_descriptor_authority"])


def principal_axis_node_authority_hash(cache_entry: Mapping[str, Any]) -> str:
    authority = cache_entry["node_descriptor_authority"]
    return pca_descriptor_authority_hash(authority)


def _decode_f64_vector(values: list[str]) -> tuple[float, ...]:
    return tuple(_float64_from_bits(value) for value in values)


def _validate_node_descriptor_authority(
    cache_entry: Mapping[str, Any],
) -> Mapping[str, Any]:
    authority = cache_entry["node_descriptor_authority"]
    for field in (
        "asset_id",
        "asset_contract_hash",
        "geometry_digest",
        "authoritative_vertices_hash",
        "authoritative_faces_hash",
    ):
        if authority[field] != cache_entry[field]:
            raise IntegrityError(f"node descriptor authority {field} mismatch")
    if authority["authority_hash"] != node_descriptor_authority_hash(authority):
        raise IntegrityError("node descriptor authority hash mismatch")
    if cache_entry["node_descriptor_authority_hash"] != authority["authority_hash"]:
        raise IntegrityError("cache entry does not bind its node descriptor authority")

    candidates = authority["stable_candidates"]
    if [candidate["selection_rank"] for candidate in candidates] != list(
        range(len(candidates))
    ):
        raise ContractError("stable-pose candidates must use contiguous selection ranks")
    stable_ids: set[str] = set()
    expected_set_status = "resolved"
    for candidate in candidates:
        if candidate["candidate_hash"] != stable_pose_candidate_hash(candidate):
            raise IntegrityError("stable-pose candidate hash mismatch")
        faces = candidate["patch_face_ids"]
        if faces != sorted(faces):
            raise ContractError("stable-pose patch face IDs are not canonical")
        expected_patch = patch_digest(
            authority["asset_id"],
            bytes.fromhex(authority["asset_contract_hash"]),
            faces,
        )
        if candidate["patch_id"] != "p_" + expected_patch.hex():
            raise IntegrityError("stable-pose candidate patch ID mismatch")
        expected_stable = stable_pose_digest(authority["asset_id"], expected_patch)
        if candidate["stable_pose_id"] != "sp_" + expected_stable.hex():
            raise IntegrityError("stable-pose candidate ID mismatch")
        if candidate["stable_pose_id"] in stable_ids:
            raise ContractError("stable-pose authority contains a duplicate candidate ID")
        stable_ids.add(candidate["stable_pose_id"])
        quaternion = _decode_f64_vector(candidate["quaternion_wxyz_f64_bits"])
        gravity_axis = _decode_f64_vector(candidate["gravity_axis_object_f64_bits"])
        support = tuple(
            _decode_f64_vector(point)
            for point in candidate["support_polygon_object_m_f64_bits"]
        )
        _decode_f64_vector(candidate["com_object_m_f64_bits"])
        if sum(value * value for value in quaternion) == 0:
            raise ContractError("stable-pose quaternion is zero")
        if sum(value * value for value in gravity_axis) == 0:
            raise ContractError("stable-pose gravity axis is zero")
        w_value, x_value, y_value, z_value = quaternion
        quaternion_gravity_axis = (
            2.0 * (x_value * z_value - w_value * y_value),
            2.0 * (y_value * z_value + w_value * x_value),
            1.0 - 2.0 * (x_value * x_value + y_value * y_value),
        )
        if tuple(float64_bits(value) for value in quaternion_gravity_axis) != tuple(
            candidate["gravity_axis_object_f64_bits"]
        ):
            raise IntegrityError(
                "stable-pose gravity axis contradicts its cached quaternion"
            )
        if len(set(support)) < 3:
            raise ContractError("stable-pose support polygon has fewer than three points")
        if candidate["candidate_status"] != "resolved":
            expected_set_status = "ambiguous"
    if authority["stable_set_status"] != expected_set_status:
        raise ContractError("stable-pose set status contradicts its candidates")
    if authority["stable_candidates_hash"] != stable_pose_set_authority_hash(authority):
        raise IntegrityError("stable-pose set authority hash mismatch")

    descriptor = authority["pca_descriptor"]
    if descriptor["descriptor_hash"] != pca_descriptor_authority_hash(
        authority, descriptor
    ):
        raise IntegrityError("PCA descriptor hash mismatch")
    if authority["pca_descriptor_hash"] != descriptor["descriptor_hash"]:
        raise IntegrityError("node descriptor authority does not bind its PCA descriptor")
    eigenvalues = _decode_f64_vector(descriptor["eigenvalues_f64_bits"])
    if any(value < 0 for value in eigenvalues) or tuple(sorted(eigenvalues, reverse=True)) != eigenvalues:
        raise ContractError("PCA eigenvalues must be finite, nonnegative, and descending")
    if eigenvalues[1] <= 0:
        raise ContractError("PCA second eigenvalue must be positive")
    major_axis = _decode_f64_vector(descriptor["major_axis_object_f64_bits"])
    if sum(value * value for value in major_axis) == 0:
        raise ContractError("PCA major axis is zero")
    residual = _float64_from_bits(descriptor["jacobi_residual_f64_bits"])
    if residual < 0:
        raise ContractError("PCA Jacobi residual may not be negative")
    degeneracy_limit = 1e-8 * max(abs(eigenvalues[0]), 1e-30)
    degenerate_indices = sorted(
        {
            index
            for left in range(3)
            for right in range(left + 1, 3)
            if abs(eigenvalues[left] - eigenvalues[right]) <= degeneracy_limit
            for index in (left, right)
        }
    )
    if descriptor["degenerate_axis_indices"] != degenerate_indices:
        raise ContractError("PCA degeneracy witness contradicts eigenvalues")
    if not descriptor["jacobi_converged"] or residual > 1e-12 * max(
        abs(eigenvalues[0]), 1e-30
    ):
        expected_pca_status = "ambiguous"
    elif degenerate_indices:
        expected_pca_status = "degenerate"
    else:
        expected_pca_status = "resolved"
    if descriptor["descriptor_status"] != expected_pca_status:
        raise ContractError("PCA descriptor status contradicts its witnesses")
    return authority


def _world_linear(object_row: Mapping[str, Any]) -> tuple[Fraction, ...]:
    matrix = tuple(Fraction.from_float(float(value)) for value in object_row["world_transform_row_major"])
    if not all(math.isfinite(float(value)) for value in object_row["world_transform_row_major"]):
        raise ContractError("world transform contains a non-finite value")
    return matrix


def _world_point(
    point: tuple[Fraction, Fraction, Fraction],
    matrix: tuple[Fraction, ...],
    scale: Fraction,
) -> tuple[Fraction, Fraction, Fraction]:
    scaled = tuple(component * scale for component in point)
    return tuple(
        sum(matrix[4 * row + column] * scaled[column] for column in range(3))
        + matrix[4 * row + 3]
        for row in range(3)
    )


def _world_vector(
    vector: tuple[float, float, float], matrix: tuple[Fraction, ...]
) -> tuple[float, float, float]:
    return tuple(
        sum(float(matrix[4 * row + column]) * vector[column] for column in range(3))
        for row in range(3)
    )


def _angle_between(first: tuple[float, ...], second: tuple[float, ...], *, acute: bool) -> Fraction:
    first_norm = math.sqrt(sum(value * value for value in first))
    second_norm = math.sqrt(sum(value * value for value in second))
    if first_norm == 0 or second_norm == 0:
        raise ContractError("descriptor angle uses a zero vector")
    cosine = sum(left * right for left, right in zip(first, second, strict=True)) / (
        first_norm * second_norm
    )
    if acute:
        cosine = abs(cosine)
    angle = math.acos(max(-1.0, min(1.0, cosine)))
    return Fraction.from_float(angle)


def stable_pose_angle_dot_only(
    final_gravity_axis_object: tuple[float, float, float],
    candidate_gravity_axis_object: tuple[float, float, float],
) -> Fraction:
    """Approved binary64 program: acos(clip(dot(R^T z, R_k^T z)))."""

    dot = (
        final_gravity_axis_object[0] * candidate_gravity_axis_object[0]
        + final_gravity_axis_object[1] * candidate_gravity_axis_object[1]
        + final_gravity_axis_object[2] * candidate_gravity_axis_object[2]
    )
    return Fraction.from_float(math.acos(max(-1.0, min(1.0, dot))))


def stable_ground_decision(
    *,
    ground_passes: bool,
    pose_status: str,
    stable_pose_angle: Fraction,
    stable_com_in_polygon: bool,
) -> str:
    if not ground_passes:
        return "fail"
    if pose_status == "ambiguous":
        return "ambiguous"
    return (
        "pass"
        if stable_pose_angle <= STABLE_POSE_ANGLE_MAX and stable_com_in_polygon
        else "fail"
    )


def _resolved_node_descriptor_measurements(
    object_row: Mapping[str, Any], cache_entry: Mapping[str, Any]
) -> dict[str, Any]:
    authority = _validate_node_descriptor_authority(cache_entry)
    matrix = _world_linear(object_row)
    final_gravity_axis = (
        float(matrix[8]),
        float(matrix[9]),
        float(matrix[10]),
    )
    evaluated: list[tuple[Fraction, str, Mapping[str, Any]]] = []
    for candidate in authority["stable_candidates"]:
        gravity_axis = _decode_f64_vector(candidate["gravity_axis_object_f64_bits"])
        angle = stable_pose_angle_dot_only(final_gravity_axis, gravity_axis)
        evaluated.append((angle, candidate["stable_pose_id"], candidate))
    stable_angle, stable_pose_id, selected = min(
        evaluated, key=lambda row: (row[0], row[1])
    )
    scale = Rational.from_json(object_row["scale"], positive=True).as_fraction()
    support_points = tuple(
        tuple(_fraction_from_f64_bits(value) for value in point)
        for point in selected["support_polygon_object_m_f64_bits"]
    )
    support_world = tuple(_world_point(point, matrix, scale)[:2] for point in support_points)
    try:
        support_hull = convex_hull(support_world)
    except ContractError as exc:
        raise ContractError("stable-pose support polygon is degenerate in final world pose") from exc
    com_object = tuple(
        _fraction_from_f64_bits(value) for value in selected["com_object_m_f64_bits"]
    )
    com_world = _world_point(com_object, matrix, scale)
    com_inside = point_in_convex_erosion(
        com_world[:2], support_hull, Fraction(2, 1_000)
    )

    descriptor = authority["pca_descriptor"]
    eigenvalues = tuple(
        _fraction_from_f64_bits(value) for value in descriptor["eigenvalues_f64_bits"]
    )
    ratio = eigenvalues[0] / eigenvalues[1]
    major_axis_object = _decode_f64_vector(descriptor["major_axis_object_f64_bits"])
    major_axis_world = _world_vector(major_axis_object, matrix)
    major_angle = _angle_between(major_axis_world, (0.0, 0.0, 1.0), acute=True)
    pca_status = (
        "resolved" if descriptor["descriptor_status"] == "resolved" else "ambiguous"
    )
    return {
        "cache_entry_hash": cache_entry["entry_hash"],
        "node_descriptor_authority_hash": authority["authority_hash"],
        "stable_pose_authority_hash": authority["stable_candidates_hash"],
        "stable_pose_id": stable_pose_id,
        "stable_candidate_hash": selected["candidate_hash"],
        "pose_status": authority["stable_set_status"],
        "stable_pose_angle": stable_angle,
        "stable_com_in_polygon": com_inside,
        "principal_axis_authority_hash": authority["pca_descriptor_hash"],
        "axis_status": pca_status,
        "principal_axis_ratio": ratio,
        "major_axis_angle": major_angle,
    }


def _validate_frozen_thresholds(
    supplied: Mapping[str, Any], expected: Mapping[str, Fraction | bool]
) -> None:
    if set(supplied) != set(expected):
        raise ContractError("node predicate thresholds have the wrong fields")
    for key, expected_value in expected.items():
        actual = supplied[key]
        if isinstance(expected_value, bool):
            if actual is not expected_value:
                raise ContractError("node predicate boolean threshold differs from contract")
        elif Rational.from_json(actual).as_fraction() != expected_value:
            raise ContractError("node predicate numeric threshold differs from contract")


def _ground_edge_measurements(edge: Mapping[str, Any]) -> dict[str, Fraction]:
    evidence = edge["predicate_evidence"][0]
    return {
        row["metric"]: Rational.from_json(row["value"]).as_fraction()
        for row in evidence["measurements"]
    }


def _threshold_json(values: Mapping[str, Fraction | bool]) -> dict[str, Any]:
    return {
        key: value
        if isinstance(value, bool)
        else {"num": value.numerator, "den": value.denominator}
        for key, value in values.items()
    }


def build_node_predicate_evidence(
    objects: list[Mapping[str, Any]],
    ground_edges: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    authoritative_cache: VerifiedCacheContext,
) -> tuple[list[dict[str, Any]], str]:
    """Reduce content-resolved cache descriptors into canonical scene rows."""

    if type(authoritative_cache) is not VerifiedCacheContext:
        raise ContractError("node evidence builder requires a verified cache context")
    VerifiedCacheContext._assert_sealed(authoritative_cache)
    ground_by_target = {edge["target"]: edge for edge in ground_edges}
    if len(ground_by_target) != len(ground_edges):
        raise ContractError("node evidence builder received duplicate ground edges")
    rows: list[dict[str, Any]] = []
    for object_row in objects:
        object_id = object_row["object_id"]
        try:
            cache_entry = VerifiedCacheContext._verified_entry_snapshot(
                authoritative_cache, object_row["asset_id"]
            )
        except KeyError as exc:
            raise IntegrityError("node evidence builder lacks an authoritative cache entry") from exc
        validate_cache_entry_identity(cache_entry)
        resolved = _resolved_node_descriptor_measurements(object_row, cache_entry)
        ground_edge = ground_by_target.get(object_id)
        if ground_edge is None:
            patch_gap = Fraction(1, 100)
            global_minimum = Fraction(0)
        else:
            ground_values = _ground_edge_measurements(ground_edge)
            patch_gap = ground_values["ground_patch_gap"]
            global_minimum = ground_values["global_vertex_min_z"]
        ground_passes = (
            Fraction(-1, 10_000) <= patch_gap <= Fraction(1, 1_000)
            and global_minimum >= Fraction(-1, 10_000)
        )
        stable_decision = stable_ground_decision(
            ground_passes=ground_passes,
            pose_status=resolved["pose_status"],
            stable_pose_angle=resolved["stable_pose_angle"],
            stable_com_in_polygon=resolved["stable_com_in_polygon"],
        )
        stable: dict[str, Any] = {
            "object_id": object_id,
            "predicate": "stable_ground",
            "decision": stable_decision,
            "threshold_version": "interaction-contract-v1",
            "dependencies": {
                "object_pose_hash": node_object_pose_hash(object_row),
                "ground_edge_hash": ground_edge["evidence_hash"] if ground_edge else None,
                "cache_entry_hash": resolved["cache_entry_hash"],
                "node_descriptor_authority_hash": resolved[
                    "node_descriptor_authority_hash"
                ],
                "stable_pose_id": resolved["stable_pose_id"],
                "stable_candidate_hash": resolved["stable_candidate_hash"],
                "stable_pose_authority_hash": resolved[
                    "stable_pose_authority_hash"
                ],
                "pose_status": resolved["pose_status"],
            },
            "measurements": {
                "ground_patch_gap": {"num": patch_gap.numerator, "den": patch_gap.denominator},
                "global_vertex_min_z": {
                    "num": global_minimum.numerator,
                    "den": global_minimum.denominator,
                },
                "stable_pose_angle": {
                    "num": resolved["stable_pose_angle"].numerator,
                    "den": resolved["stable_pose_angle"].denominator,
                },
                "stable_com_in_polygon": resolved["stable_com_in_polygon"],
            },
            "thresholds": _threshold_json(STABLE_NODE_THRESHOLDS),
            "row_hash": "0" * 64,
        }
        stable["row_hash"] = node_predicate_row_hash(stable)

        if stable_decision == "ambiguous" or resolved["axis_status"] != "resolved":
            inclined_decision = "ambiguous"
        elif (
            resolved["principal_axis_ratio"] >= Fraction(5, 4)
            and INCLINED_ANGLE_MIN
            <= resolved["major_axis_angle"]
            <= INCLINED_ANGLE_MAX
            and stable_decision != "pass"
        ):
            inclined_decision = "pass"
        else:
            inclined_decision = "fail"
        inclined: dict[str, Any] = {
            "object_id": object_id,
            "predicate": "inclined",
            "decision": inclined_decision,
            "threshold_version": "interaction-contract-v1",
            "dependencies": {
                "object_pose_hash": node_object_pose_hash(object_row),
                "stable_ground_row_hash": stable["row_hash"],
                "cache_entry_hash": resolved["cache_entry_hash"],
                "node_descriptor_authority_hash": resolved[
                    "node_descriptor_authority_hash"
                ],
                "principal_axis_authority_hash": resolved[
                    "principal_axis_authority_hash"
                ],
                "axis_status": resolved["axis_status"],
            },
            "measurements": {
                "principal_axis_ratio": {
                    "num": resolved["principal_axis_ratio"].numerator,
                    "den": resolved["principal_axis_ratio"].denominator,
                },
                "major_axis_angle": {
                    "num": resolved["major_axis_angle"].numerator,
                    "den": resolved["major_axis_angle"].denominator,
                },
            },
            "thresholds": _threshold_json(INCLINED_NODE_THRESHOLDS),
            "row_hash": "0" * 64,
        }
        inclined["row_hash"] = node_predicate_row_hash(inclined)
        rows.extend((stable, inclined))
    return rows, node_evidence_aggregate_hash(rows)


def _validate_node_predicate_evidence(
    graph: Mapping[str, Any],
    object_rows: Mapping[str, Mapping[str, Any]],
    ground_edges: Mapping[str, Mapping[str, Any]],
    authoritative_cache: Mapping[str, Mapping[str, Any]],
) -> tuple[NodeRelations, ...]:
    rows = graph["node_predicate_evidence"]
    expected_order = [
        (object_id, predicate)
        for object_id in object_rows
        for predicate in ("stable_ground", "inclined")
    ]
    actual_order = [(row["object_id"], row["predicate"]) for row in rows]
    if actual_order != expected_order:
        raise ContractError(
            "node predicate rows must be complete object-ID/stable_ground/inclined order"
        )
    if graph["node_evidence_hash"] != node_evidence_aggregate_hash(rows):
        raise IntegrityError("node predicate aggregate hash mismatch")

    resolved_by_object = {
        object_id: _resolved_node_descriptor_measurements(
            object_row, authoritative_cache[object_row["asset_id"]]
        )
        for object_id, object_row in object_rows.items()
    }
    decisions: dict[tuple[str, str], str] = {}
    for row in rows:
        if row["row_hash"] != node_predicate_row_hash(row):
            raise IntegrityError("node predicate row hash mismatch")
        object_id = row["object_id"]
        if row["dependencies"]["object_pose_hash"] != node_object_pose_hash(
            object_rows[object_id]
        ):
            raise IntegrityError("node predicate object-pose dependency mismatch")
        object_row = object_rows[object_id]
        cache_entry = authoritative_cache[object_row["asset_id"]]
        resolved = resolved_by_object[object_id]
        dependencies = row["dependencies"]
        if dependencies["cache_entry_hash"] != cache_entry["entry_hash"]:
            raise IntegrityError("node row does not bind the verified cache entry")
        if dependencies["node_descriptor_authority_hash"] != resolved[
            "node_descriptor_authority_hash"
        ]:
            raise IntegrityError("node row does not bind the resolved descriptor authority")
        decisions[(object_id, row["predicate"])] = row["decision"]

        if row["predicate"] == "stable_ground":
            if dependencies["stable_pose_authority_hash"] != (
                stable_pose_node_authority_hash(cache_entry)
            ):
                raise IntegrityError("STABLE_GROUND cache authority dependency mismatch")
            if dependencies["stable_pose_id"] != resolved["stable_pose_id"]:
                raise IntegrityError("STABLE_GROUND selected candidate ID mismatch")
            if dependencies["stable_candidate_hash"] != resolved[
                "stable_candidate_hash"
            ]:
                raise IntegrityError("STABLE_GROUND selected candidate hash mismatch")
            if dependencies["pose_status"] != resolved["pose_status"]:
                raise IntegrityError("STABLE_GROUND pose status authority mismatch")
            _validate_frozen_thresholds(row["thresholds"], STABLE_NODE_THRESHOLDS)
            measurements = row["measurements"]
            patch_gap = Rational.from_json(measurements["ground_patch_gap"]).as_fraction()
            global_minimum = Rational.from_json(
                measurements["global_vertex_min_z"]
            ).as_fraction()
            pose_angle = Rational.from_json(measurements["stable_pose_angle"]).as_fraction()
            if pose_angle < 0:
                raise ContractError("stable pose angle may not be negative")
            if (
                pose_angle != resolved["stable_pose_angle"]
                or measurements["stable_com_in_polygon"]
                is not resolved["stable_com_in_polygon"]
            ):
                raise IntegrityError("STABLE_GROUND measurement authority mismatch")
            ground_passes = (
                Fraction(-1, 10_000) <= patch_gap <= Fraction(1, 1_000)
                and global_minimum >= Fraction(-1, 10_000)
            )
            ground_edge = ground_edges.get(object_id)
            dependency_hash = row["dependencies"]["ground_edge_hash"]
            if ground_passes:
                if ground_edge is None or dependency_hash != ground_edge["evidence_hash"]:
                    raise IntegrityError(
                        "passing node ground dependency lacks the matching ground edge"
                    )
                edge_measurements = _ground_edge_measurements(ground_edge)
                if edge_measurements != {
                    "ground_patch_gap": patch_gap,
                    "global_vertex_min_z": global_minimum,
                }:
                    raise IntegrityError(
                        "node ground measurements differ from ground-edge evidence"
                    )
            elif ground_edge is not None or dependency_hash is not None:
                raise IntegrityError("failed node ground dependency contradicts scene ground edges")

            expected_decision = stable_ground_decision(
                ground_passes=ground_passes,
                pose_status=dependencies["pose_status"],
                stable_pose_angle=pose_angle,
                stable_com_in_polygon=measurements["stable_com_in_polygon"],
            )
            if row["decision"] != expected_decision:
                raise ContractError("STABLE_GROUND decision contradicts complete measurements")
            continue

        _validate_frozen_thresholds(row["thresholds"], INCLINED_NODE_THRESHOLDS)
        if dependencies["principal_axis_authority_hash"] != (
            principal_axis_node_authority_hash(cache_entry)
        ):
            raise IntegrityError("INCLINED cache authority dependency mismatch")
        if dependencies["axis_status"] != resolved["axis_status"]:
            raise IntegrityError("INCLINED axis status authority mismatch")
        stable_row = rows[actual_order.index((object_id, "stable_ground"))]
        if dependencies["stable_ground_row_hash"] != stable_row["row_hash"]:
            raise IntegrityError("INCLINED dependency does not bind its STABLE_GROUND row")
        measurements = row["measurements"]
        ratio = Rational.from_json(measurements["principal_axis_ratio"]).as_fraction()
        angle = Rational.from_json(measurements["major_axis_angle"]).as_fraction()
        if ratio < 1 or not 0 <= angle <= ACUTE_ANGLE_MAX:
            raise ContractError("inclined measurements violate authoritative shape domains")
        if (
            ratio != resolved["principal_axis_ratio"]
            or angle != resolved["major_axis_angle"]
        ):
            raise IntegrityError("INCLINED measurement authority mismatch")
        stable_decision = decisions[(object_id, "stable_ground")]
        if stable_decision == "ambiguous" or dependencies["axis_status"] == "ambiguous":
            expected_decision = "ambiguous"
        elif (
            ratio >= Fraction(5, 4)
            and INCLINED_ANGLE_MIN <= angle <= INCLINED_ANGLE_MAX
            and stable_decision != "pass"
        ):
            expected_decision = "pass"
        else:
            expected_decision = "fail"
        if row["decision"] != expected_decision:
            raise ContractError("INCLINED decision contradicts complete measurements")

    if "ambiguous" in decisions.values():
        raise ContractError("node_predicate_ambiguous")
    return tuple(
        NodeRelations(
            object_id,
            object_id in ground_edges,
            decisions[(object_id, "stable_ground")] == "pass",
            decisions[(object_id, "inclined")] == "pass",
        )
        for object_id in object_rows
    )


def _complete_scene_relations(
    node_rows: tuple[NodeRelations, ...],
    observed_edges: Mapping[tuple[str, str], Mapping[str, Any]],
) -> SceneRelations:
    pair_rows: list[PairRelations] = []
    object_ids = tuple(row.object_id for row in node_rows)
    for left_index, source in enumerate(object_ids):
        for target in object_ids[left_index + 1 :]:
            edge = observed_edges.get((source, target))
            if edge is None:
                pair_rows.append(PairRelations(source, target))
                continue
            bits = edge["relation_bits"]
            pair_rows.append(
                PairRelations(
                    source,
                    target,
                    observed_contact=True,
                    lateral=bits["lateral"],
                    oblique=bits["oblique"],
                    support_source_to_target=bits["support_source_to_target"],
                    support_target_to_source=bits["support_target_to_source"],
                    lean_source_to_target=bits["lean_edge_source_to_target"],
                    lean_target_to_source=bits["lean_edge_target_to_source"],
                    full_contains_source_to_target=bits[
                        "full_contains_source_to_target"
                    ],
                    full_contains_target_to_source=bits[
                        "full_contains_target_to_source"
                    ],
                    rim_held_source_to_target=bits["rim_held_source_to_target"],
                    rim_held_target_to_source=bits["rim_held_target_to_source"],
                )
            )
    return SceneRelations(tuple(node_rows), tuple(pair_rows))


def _validate_primary_roles(
    primary: str,
    object_rows: Mapping[str, Mapping[str, Any]],
    relations: SceneRelations,
) -> None:
    by_role: dict[str, str] = {}
    for object_id, row in object_rows.items():
        role = row["role"]
        if role in by_role:
            raise ContractError("primary role names must be unique")
        by_role[role] = object_id
    arity = len(object_rows)
    if primary == "touching":
        if set(by_role) != {"left", "right"}:
            raise ContractError("touching roles must be exactly left/right")
    elif primary == "leaning":
        if set(by_role) != {"reference", "subject"} or not relations.pair(
            by_role["reference"], by_role["subject"]
        ).lean(by_role["reference"], by_role["subject"]):
            raise ContractError("leaning roles do not match the directed lean edge")
    elif primary == "stacking":
        expected = {f"level_{index}" for index in range(arity)}
        if set(by_role) != expected:
            raise ContractError("stacking roles must be contiguous level_0..level_n")
        order = tuple(by_role[f"level_{index}"] for index in range(arity))
        if any(
            not relations.pair(source, target).support(source, target)
            for source, target in zip(order[:-1], order[1:], strict=True)
        ):
            raise ContractError("stacking roles do not match the support path")
    elif primary == "containing":
        expected = {"container", *(f"payload_{index}" for index in range(arity - 1))}
        if set(by_role) != expected:
            raise ContractError("containing roles must be one container and contiguous payloads")
        container = by_role["container"]
        if any(
            not relations.pair(container, by_role[f"payload_{index}"]).cavity_engaged(
                container, by_role[f"payload_{index}"]
            )
            for index in range(arity - 1)
        ):
            raise ContractError("containing roles do not match cavity engagement")
    elif primary == "piled":
        if set(by_role) != {f"member_{index}" for index in range(arity)}:
            raise ContractError("piled roles must be contiguous member_0..member_n")
    else:
        raise ContractError("unknown primary interaction")


def validate_cache_entry_identity(entry: Mapping[str, Any]) -> None:
    """Enforce Round-3's one authoritative geometry-derived asset ID."""

    validate_record(entry, expected_schema="cache-entry-v1")
    if entry["entry_hash"] != cache_entry_hash(entry):
        raise IntegrityError("cache entry content hash mismatch")
    expected = "a_" + entry["geometry_digest"]
    if entry["asset_id"] != expected:
        raise IntegrityError("cache asset_id is not a_ + geometry_digest")
    _validate_node_descriptor_authority(entry)


def _validate_predicate_evidence(
    edge: Mapping[str, Any],
    object_rows: Mapping[str, Mapping[str, Any]],
    authoritative_cache: Mapping[str, Mapping[str, Any]],
    rim_candidate_authorities: Mapping[tuple[str, str], Mapping[str, Any]] | None,
) -> dict[tuple[str, str], str]:
    decisions: dict[tuple[str, str], str] = {}
    allowed_objects = {edge["source"], edge["target"]}
    for evidence in edge["predicate_evidence"]:
        key = (evidence["predicate"], evidence["direction"])
        if key in decisions:
            raise ContractError("duplicate predicate/direction evidence on relation edge")
        decisions[key] = evidence["decision"]
        if evidence["witness_hash"] != predicate_witness_hash(evidence):
            raise IntegrityError("predicate witness hash mismatch")
        if any(patch["object_id"] not in allowed_objects for patch in evidence["patches"]):
            raise ContractError("predicate patch references an object outside its edge")

        predicate = evidence["predicate"]
        decision = evidence["decision"]
        metric_keys = [(row["metric"], row.get("component")) for row in evidence["measurements"]]
        if len(metric_keys) != len(set(metric_keys)):
            raise ContractError("predicate evidence has duplicate metric/component rows")
        supplied_metrics = frozenset(metric_keys)
        allowed_metrics = PREDICATE_METRIC_KEYS[predicate]
        if decision == "pass" and supplied_metrics != allowed_metrics:
            raise ContractError(f"passing {predicate} evidence does not contain its closed metric set")
        if decision != "pass" and not supplied_metrics.issubset(allowed_metrics):
            raise ContractError(f"nonpassing {predicate} evidence contains a foreign metric")
        for measurement in evidence["measurements"]:
            if measurement["unit"] != METRIC_UNITS[measurement["metric"]]:
                raise ContractError("predicate measurement uses the wrong metric unit")
            value = Rational.from_json(measurement["value"]).as_fraction()
            threshold = Rational.from_json(measurement["threshold"]).as_fraction()
            if measurement["outcome"] == "pass" and not _comparison_holds(
                value, measurement["comparator"], threshold
            ):
                raise ContractError("passing measurement contradicts its value/comparator/threshold")
        if predicate == "rim_held" and decision == "pass":
            for measurement in evidence["measurements"]:
                measurement_key = (measurement["metric"], measurement.get("component"))
                comparator, frozen_threshold, exact = RIM_PASS_MEASUREMENT_RULES[measurement_key]
                actual_threshold = Rational.from_json(measurement["threshold"]).as_fraction()
                if measurement["comparator"] != comparator:
                    raise ContractError("rim_held measurement comparator differs from the frozen contract")
                if (exact and actual_threshold != frozen_threshold) or (
                    not exact and actual_threshold < frozen_threshold
                ):
                    raise ContractError("rim_held measurement threshold weakens the frozen contract")
        outcomes = {row["outcome"] for row in evidence["measurements"]}
        if decision == "pass" and outcomes != {"pass"}:
            raise ContractError("passing predicate evidence must have only passing measurements")
        if decision == "fail" and "fail" not in outcomes:
            raise ContractError("failed predicate evidence requires a failing measurement")
        if decision == "ambiguous" and "ambiguous" not in outcomes:
            raise ContractError("ambiguous predicate evidence requires an ambiguous measurement")

        witness_rows = evidence["triangle_witnesses"]
        witness_kinds = frozenset(row["kind"] for row in witness_rows)
        allowed_witnesses = PREDICATE_WITNESS_KINDS[predicate]
        if decision == "pass" and witness_kinds != allowed_witnesses:
            raise ContractError(f"passing {predicate} evidence does not contain its closed witness-kind set")
        if decision != "pass" and not witness_kinds.issubset(allowed_witnesses):
            raise ContractError(f"nonpassing {predicate} evidence contains a foreign witness kind")
        if len({canonical_dumps(dict(row)) for row in witness_rows}) != len(witness_rows):
            raise ContractError("predicate evidence contains duplicate triangle witnesses")
        cavity_fields = {"cavity_id", "rim_set_id", "mode"}
        supplied_cavity_fields = cavity_fields & set(evidence)
        if predicate in {"full_contains", "rim_held"} and decision == "pass":
            if supplied_cavity_fields != cavity_fields:
                raise ContractError("passing cavity evidence requires cavity/rim/mode identity")
            expected_mode = "inside" if predicate == "full_contains" else "rim_held"
            if evidence["mode"] != expected_mode:
                raise ContractError("cavity predicate mode does not match its predicate")
        elif supplied_cavity_fields:
            raise ContractError("nonpassing or non-cavity evidence cannot claim selected cavity identity")
        if predicate == "rim_held" and decision == "pass":
            if "rim_held_raw" not in evidence:
                raise ContractError("passing rim_held evidence requires its exact raw evidence block")
            _validate_rim_held_raw(
                edge,
                evidence,
                object_rows,
                authoritative_cache,
                rim_candidate_authorities,
            )
        elif "rim_held_raw" in evidence:
            raise ContractError("only passing rim_held evidence may carry a rim raw block")
    return decisions


def _validate_ground_edge(
    edge: Mapping[str, Any],
    object_rows: Mapping[str, Mapping[str, Any]],
    authoritative_cache: Mapping[str, Mapping[str, Any]],
    rim_candidate_authorities: Mapping[tuple[str, str], Mapping[str, Any]] | None,
) -> None:
    decisions = _validate_predicate_evidence(
        edge, object_rows, authoritative_cache, rim_candidate_authorities
    )
    if decisions != {("ground", "source_to_target"): "pass"}:
        raise ContractError("ground edge requires exactly one passing directed ground witness")
    if edge["evidence_hash"] != edge_evidence_hash(edge):
        raise IntegrityError("ground edge evidence hash mismatch")


def _validate_observed_edge(
    edge: Mapping[str, Any],
    object_rows: Mapping[str, Mapping[str, Any]],
    authoritative_cache: Mapping[str, Mapping[str, Any]],
    rim_candidate_authorities: Mapping[tuple[str, str], Mapping[str, Any]] | None,
) -> None:
    source = edge["source"]
    target = edge["target"]
    if source.encode("utf-8") >= target.encode("utf-8"):
        raise ContractError("observed-contact endpoints must be in canonical node-ID order")

    bits = edge["relation_bits"]
    ordinary_positive = any(
        bits[name]
        for name in RELATION_BIT_EVIDENCE
        if name != "oblique"
    )
    if bits["oblique"] == ordinary_positive:
        raise ContractError("oblique must hold exactly when no directed/lateral/cavity label holds")
    for direction in ("source_to_target", "target_to_source"):
        if bits[f"full_contains_{direction}"] and bits[f"rim_held_{direction}"]:
            raise ContractError("full_contains and rim_held are mutually exclusive per direction")

    expected_keys = [("observed_contact", "undirected"), *RELATION_BIT_EVIDENCE.values()]
    decisions = _validate_predicate_evidence(
        edge, object_rows, authoritative_cache, rim_candidate_authorities
    )
    if list(decisions) != expected_keys:
        raise ContractError("predicate evidence rows do not cover every relation bit in canonical order")
    if decisions[("observed_contact", "undirected")] != "pass":
        raise ContractError("observed-contact edge requires passing observed-contact evidence")
    for bit_name, evidence_key in RELATION_BIT_EVIDENCE.items():
        decision = decisions[evidence_key]
        if bits[bit_name] != (decision == "pass"):
            raise ContractError("predicate decisions do not equal the complete relation bitset")
    if edge["evidence_hash"] != edge_evidence_hash(edge):
        raise IntegrityError("observed-contact edge evidence hash mismatch")


def validate_scene_recipe(
    scene: Mapping[str, Any],
    authoritative_cache: VerifiedCacheContext,
    *,
    rim_candidate_authorities: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
) -> bytes:
    """Validate schema, exact cache identity, scale evidence, and relation witnesses.

    ``RIM_HELD`` is deliberately independent of ``FULL_CONTAINS`` here: a
    rim-held payload may straddle the opening and needs no full-enclosure bit.
    Its positive bit still requires selected cavity/rim IDs and typed witnesses.
    """

    if type(authoritative_cache) is not VerifiedCacheContext:
        raise ContractError("scene validation requires a verified cache context")
    VerifiedCacheContext._assert_sealed(authoritative_cache)
    cache_record = VerifiedCacheContext._record_snapshot(authoritative_cache)
    encoded = validate_record(scene, expected_schema="scene-recipe-v1")
    if scene["cache_root_hash"] != cache_record["cache_root_hash"]:
        raise IntegrityError("scene cache root differs from the verified cache context")
    if scene["catalog_sha256"] != cache_record["catalog_hash"]:
        raise IntegrityError("scene catalog differs from the verified cache context")
    objects = scene["objects"]
    object_ids = [row["object_id"] for row in objects]
    object_rows = {row["object_id"]: row for row in objects}
    if object_ids != sorted(object_ids, key=lambda value: value.encode("utf-8")):
        raise ContractError("scene objects must use canonical object-ID order")
    if len(set(object_ids)) != len(object_ids):
        raise ContractError("scene object IDs must be unique")
    if scene["scene_graph"]["nodes"] != object_ids:
        raise ContractError("scene graph nodes must exactly equal canonical object IDs")

    extents: list[ExtentSource] = []
    asset_ids: list[str] = []
    cache_entries: dict[str, Mapping[str, Any]] = {}
    for row in objects:
        asset_id = row["asset_id"]
        try:
            cache_entry = VerifiedCacheContext._verified_entry_snapshot(
                authoritative_cache, asset_id
            )
        except KeyError as exc:
            raise IntegrityError(f"scene references unknown authoritative asset: {asset_id}") from exc
        validate_cache_entry_identity(cache_entry)
        if cache_entry["asset_id"] != asset_id:
            raise IntegrityError("authoritative cache key/record/scene asset IDs disagree")
        if row["scale_bin"] not in cache_entry["scale_bins"]:
            raise ContractError("scene scale bin is not eligible in the authoritative cache entry")
        extents.append(
            ExtentSource(
                row["object_id"],
                cache_entry["intrinsic_max_span"],
                Rational.from_json(row["scale"], positive=True),
            )
        )
        asset_ids.append(asset_id)
        cache_entries[asset_id] = cache_entry
    if len(set(asset_ids)) != len(asset_ids):
        raise ContractError("assets must be distinct within a scene")

    stored_scale = {
        "objects": [
            {
                "object_id": row["object_id"],
                "intrinsic_scaled_extent": row["intrinsic_scaled_extent"],
            }
            for row in objects
        ],
        "relative_scale": scene["relative_scale"],
    }
    validate_relative_scale_evidence(extents, stored_scale)

    graph = scene["scene_graph"]
    seen_ground: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    ground_edges: dict[str, Mapping[str, Any]] = {}
    observed_edges: dict[tuple[str, str], Mapping[str, Any]] = {}
    for edge in graph["edges"]:
        if edge["relation"] == "ground":
            if edge["target"] not in object_ids or edge["target"] in seen_ground:
                raise ContractError("ground edge has an unknown or duplicate target")
            seen_ground.add(edge["target"])
            ground_edges[edge["target"]] = edge
            _validate_ground_edge(
                edge, object_rows, cache_entries, rim_candidate_authorities
            )
            continue
        pair = (edge["source"], edge["target"])
        if edge["source"] not in object_ids or edge["target"] not in object_ids:
            raise ContractError("observed-contact edge references an unknown object")
        if pair in seen_pairs:
            raise ContractError("duplicate observed-contact edge")
        seen_pairs.add(pair)
        observed_edges[pair] = edge
        _validate_observed_edge(
            edge, object_rows, cache_entries, rim_candidate_authorities
        )

    node_relations = _validate_node_predicate_evidence(
        graph, object_rows, ground_edges, cache_entries
    )
    final_relations = _complete_scene_relations(node_relations, observed_edges)
    matches = matching_primary_predicates(final_relations)
    stored_matches = tuple(scene["validation"]["matching_primary_predicates"])
    if stored_matches != matches:
        raise IntegrityError(
            "stored matching-primary summary differs from independent classifier"
        )
    if matches != (scene["primary_interaction"],):
        if not matches:
            raise ContractError("interaction_unclassified")
        if len(matches) > 1:
            raise ContractError("interaction_ambiguous")
        raise ContractError("requested_interaction_collapsed")
    _validate_primary_roles(scene["primary_interaction"], object_rows, final_relations)
    return encoded
