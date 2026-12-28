"""Topology-agnostic general-rigid identity and envelope evidence."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import math
import struct
from typing import Any

import numpy as np

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


GENERAL_ROLE_CONTRACT_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "tags"
    / "general-role-contract-v1.json"
)
GRID_DENOMINATOR = 1_000_000_000
MINIMUM_AXIS_SPAN = 1_000_000
SCALE_BINS = (
    Fraction(8, 100),
    Fraction(12, 100),
    Fraction(18, 100),
    Fraction(27, 100),
    Fraction(40, 100),
    Fraction(60, 100),
    Fraction(90, 100),
    Fraction(120, 100),
)
DENSITY_KG_M3 = Fraction(500, 1)
GENERAL_TRELLIS_DECODER_CONTRACT = "general-base-pose-triangles-v1"
SURFACE_FINGERPRINT_ROWS = 65_536
SURFACE_FINGERPRINT_CHUNK = 262_144


@dataclass(frozen=True, slots=True)
class GeneralSurface:
    """One topology-tolerant referenced surface shared by general taggers."""

    vertices_int: np.ndarray
    faces: np.ndarray
    spans: tuple[int, int, int]
    surface_equivalence_id: str
    referenced_vertex_count: int
    retained_face_count: int
    detector_face_indices: np.ndarray
    detector_face_hashes: np.ndarray


def _fraction_record(value: Fraction) -> dict[str, int]:
    return {"den": value.denominator, "num": value.numerator}


def load_general_role_contract(path: Path = GENERAL_ROLE_CONTRACT_PATH) -> dict[str, Any]:
    """Load the compact versioned role contract and reject semantic drift."""

    payload = path.read_bytes()
    if not payload.endswith(b"\n") or payload.endswith(b"\n\n"):
        raise IntegrityError("general role contract must end in exactly one LF")
    try:
        record = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise IntegrityError("general role contract is not valid JSON") from exc
    if canonical_dumps(record) + b"\n" != payload:
        raise IntegrityError("general role contract is not canonical JSON")
    if (
        record.get("schema") != "general-role-contract-v1"
        or record.get("tag") != "general_rigid"
        or record.get("version") != 1
        or record.get("normalized_envelope", {}).get("grid_denominator")
        != GRID_DENOMINATOR
        or record.get("normalized_envelope", {}).get("minimum_axis_span")
        != {"den": 1000, "num": 1}
        or record.get("density_kg_m3") != {"den": 1, "num": 500}
        or record.get("general_asset_identity")
        != {
            "front_fields": ["front_group_id", "decoder_id"],
            "hash_domain": "general-source-asset-v1",
            "source_and_surface_identity_separation": True,
            "trellis_fields": [
                "verified_geometry_payload_digest",
                "route_suffix",
                "general_decoder_contract_id",
            ],
            "trellis_geometry_decoder_contract": GENERAL_TRELLIS_DECODER_CONTRACT,
        }
        or record.get("geometry_gate")
        != {
            "requires": [
                "finite_referenced_vertices",
                "triangle_indices_in_range",
                "referenced_nondegenerate_triangles",
                "nonzero_referenced_aabb_extent",
            ],
            "topology_requirements": [],
        }
        or record.get("surface_equivalence")
        != {
            "algorithm": "bounded_bottom_k_unique_vertex_and_triangle_hashes",
            "duplicate_faces": "ignored",
            "grid_denominator": GRID_DENOMINATOR,
            "hash_domain": "general-surface-equivalence-v1",
            "hash_lanes": 2,
            "maximum_rows_per_channel": SURFACE_FINGERPRINT_ROWS,
            "orientation": "ignored_by_triangle_vertex_sort",
            "scale": "maximum_extent_to_grid",
            "translation": "aabb_center",
            "unreferenced_vertices": "discarded",
        }
        or record.get("strict_enrichment_limits")
        != {"faces": 200_000, "nodes": 128, "vertices": 200_000}
        or record.get("category_roles")
        != {
            "containing": {
                "container": {
                    "all_of": ["cavity_simulation_ready"],
                    "any_of": ["cavity_container", "surface_cavity_candidate"],
                },
                "payload": {"all_of": ["general_rigid"], "any_of": []},
            },
            "leaning": {
                "reference": {"all_of": ["general_rigid"], "any_of": []},
                "subject": {
                    "all_of": ["general_rigid", "lean_subject"],
                    "any_of": [],
                },
            },
            "piled": {
                "member": {"all_of": ["general_rigid"], "any_of": []}
            },
            "stacking": {
                "base": {"all_of": ["general_rigid"], "any_of": []},
                "upper": {"all_of": ["general_rigid"], "any_of": []},
            },
            "touching": {
                "member": {"all_of": ["general_rigid"], "any_of": []}
            },
        }
        or tuple(
            Fraction(row["num"], row["den"])
            for row in record.get("scale_bins_m", ())
        )
        != SCALE_BINS
    ):
        raise IntegrityError("general role contract constants differ from v1")
    return record


def general_asset_id(
    *, kind: str, primary_identity: str, decoder_id: str
) -> str:
    """Content-address one general source asset without topology semantics."""

    if kind not in {"trellis", "front"}:
        raise ContractError("unknown general asset kind")
    for value, label in (
        (primary_identity, "primary identity"),
        (decoder_id, "decoder ID"),
    ):
        if not isinstance(value, str) or not value:
            raise ContractError(f"general asset {label} is empty")
        value.encode("utf-8", "strict")
    return "a_" + H(
        "general-source-asset-v1",
        Text(kind),
        Text(primary_identity),
        Text(decoder_id),
    ).hex()


def general_envelope_id(asset_id: str, spans: tuple[int, int, int]) -> str:
    """Hash one exact normalized AABB under its source-asset authority."""

    if (
        not isinstance(asset_id, str)
        or not asset_id.startswith("a_")
        or len(spans) != 3
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not MINIMUM_AXIS_SPAN <= value <= GRID_DENOMINATOR
            for value in spans
        )
        or max(spans) != GRID_DENOMINATOR
    ):
        raise ContractError("general envelope identity input is invalid")
    return "env_" + H(
        "general-rigid-envelope-v1",
        Text(asset_id),
        Bytes(struct.pack(">QQQ", *spans)),
    ).hex()


def _nondegenerate_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return a bounded-memory exact source-space nondegenerate mask."""

    result = np.empty(len(faces), dtype=bool)
    chunk_size = 262_144
    for start in range(0, len(faces), chunk_size):
        stop = min(len(faces), start + chunk_size)
        chunk = faces[start:stop]
        a = vertices[chunk[:, 0]]
        b = vertices[chunk[:, 1]]
        c = vertices[chunk[:, 2]]
        distinct = (
            (chunk[:, 0] != chunk[:, 1])
            & (chunk[:, 0] != chunk[:, 2])
            & (chunk[:, 1] != chunk[:, 2])
        )
        cross = np.cross(b - a, c - a)
        result[start:stop] = distinct & np.any(cross != 0.0, axis=1)
    return result


def _grid_nondegenerate_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    result = np.empty(len(faces), dtype=bool)
    chunk_size = 262_144
    for start in range(0, len(faces), chunk_size):
        stop = min(len(faces), start + chunk_size)
        chunk = faces[start:stop]
        a = vertices[chunk[:, 0]]
        b = vertices[chunk[:, 1]]
        c = vertices[chunk[:, 2]]
        cross = np.cross(b - a, c - a)
        result[start:stop] = np.any(cross != 0, axis=1)
    return result


def _unique_rows(rows: np.ndarray) -> np.ndarray:
    if not len(rows):
        return rows.copy()
    order = np.lexsort(
        tuple(rows[:, index] for index in range(rows.shape[1] - 1, -1, -1))
    )
    ordered = rows[order]
    retained = np.empty(len(ordered), dtype=bool)
    retained[0] = True
    retained[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    return np.ascontiguousarray(ordered[retained])


def _mix_u64(values: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 finalizer used only inside the bounded fingerprint."""

    with np.errstate(over="ignore"):
        result = values + np.uint64(0x9E3779B97F4A7C15)
        result = (result ^ (result >> np.uint64(30))) * np.uint64(
            0xBF58476D1CE4E5B9
        )
        result = (result ^ (result >> np.uint64(27))) * np.uint64(
            0x94D049BB133111EB
        )
    return result ^ (result >> np.uint64(31))


def _hash_integer_rows(rows: np.ndarray, seed: int) -> np.ndarray:
    values = np.ascontiguousarray(rows, dtype="<i8").view("<u8")
    result = np.full(len(values), np.uint64(seed), dtype="<u8")
    for index in range(values.shape[1]):
        result = _mix_u64(result ^ _mix_u64(values[:, index]))
    return result


def _bottom_unique_hash_rows(
    current: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    candidates = rows if not len(current) else np.concatenate((current, rows), axis=0)
    unique = _unique_rows(candidates)
    return unique[:SURFACE_FINGERPRINT_ROWS]


def _coordinate_hash_rows(rows: np.ndarray, domain_seed: int) -> np.ndarray:
    return np.column_stack(
        (
            _hash_integer_rows(rows, domain_seed),
            _hash_integer_rows(rows, domain_seed ^ 0xD6E8FEB86659FD93),
        )
    ).astype("<u8", copy=False)


def _sort_triangle_vertices(coordinates: np.ndarray) -> None:
    """In-place three-element lexicographic sorting network per triangle."""

    for left_index, right_index in ((0, 1), (1, 2), (0, 1)):
        left = coordinates[:, left_index]
        right = coordinates[:, right_index]
        swap = (
            (left[:, 0] > right[:, 0])
            | ((left[:, 0] == right[:, 0]) & (left[:, 1] > right[:, 1]))
            | (
                (left[:, 0] == right[:, 0])
                & (left[:, 1] == right[:, 1])
                & (left[:, 2] > right[:, 2])
            )
        )
        if np.any(swap):
            temporary = left[swap].copy()
            left[swap] = right[swap]
            right[swap] = temporary


def _bottom_unique_hash_rows_with_indices(
    current_rows: np.ndarray,
    current_indices: np.ndarray,
    rows: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the same bottom-k rows as the fingerprint plus one source witness."""

    if len(current_rows):
        rows = np.concatenate((current_rows, rows), axis=0)
        indices = np.concatenate((current_indices, indices), axis=0)
    order = np.lexsort((indices, rows[:, 1], rows[:, 0]))
    ordered_rows = rows[order]
    ordered_indices = indices[order]
    retained = np.empty(len(ordered_rows), dtype=bool)
    retained[0] = True
    retained[1:] = np.any(ordered_rows[1:] != ordered_rows[:-1], axis=1)
    retained_rows = ordered_rows[retained][:SURFACE_FINGERPRINT_ROWS]
    retained_indices = ordered_indices[retained][:SURFACE_FINGERPRINT_ROWS]
    return (
        np.ascontiguousarray(retained_rows, dtype="<u8"),
        np.ascontiguousarray(retained_indices, dtype="<u8"),
    )


def _surface_equivalence_id(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[str, np.ndarray, np.ndarray]:
    """Bounded bottom-k fingerprint of the normalized referenced surface.

    Every input row participates in candidate selection, but at most 65,536
    unique 128-bit coordinate hashes and triangle hashes enter the final SHA-256.
    This makes identical reordered/winding-reversed/duplicate encodings converge
    without an unbounded whole-mesh sort.
    """

    vertex_bottom = np.empty((0, 2), dtype="<u8")
    for start in range(0, len(vertices), SURFACE_FINGERPRINT_CHUNK):
        rows = vertices[start : start + SURFACE_FINGERPRINT_CHUNK]
        vertex_bottom = _bottom_unique_hash_rows(
            vertex_bottom,
            _coordinate_hash_rows(rows, 0x243F6A8885A308D3),
        )

    face_bottom = np.empty((0, 2), dtype="<u8")
    face_indices = np.empty((0,), dtype="<u8")
    for start in range(0, len(faces), SURFACE_FINGERPRINT_CHUNK):
        chunk = faces[start : start + SURFACE_FINGERPRINT_CHUNK]
        coordinates = np.ascontiguousarray(vertices[chunk], dtype="<i8")
        _sort_triangle_vertices(coordinates)
        flattened = coordinates.reshape((-1, 9))
        hashes = _coordinate_hash_rows(flattened, 0x13198A2E03707344)
        face_bottom, face_indices = _bottom_unique_hash_rows_with_indices(
            face_bottom,
            face_indices,
            hashes,
            np.arange(start, start + len(chunk), dtype="<u8"),
        )
    digest = H(
        "general-surface-equivalence-v1",
        Bytes(struct.pack(">QQQ", 2, GRID_DENOMINATOR, SURFACE_FINGERPRINT_ROWS)),
        U64(len(vertex_bottom)),
        Bytes(vertex_bottom.tobytes(order="C")),
        U64(len(face_bottom)),
        Bytes(face_bottom.tobytes(order="C")),
    )
    return "s_" + digest.hex(), face_indices, face_bottom


def _canonical_surface(vertices: np.ndarray, faces: np.ndarray) -> GeneralSurface:
    """Canonicalize only referenced triangles; impose no topology rule."""

    # A repeated-index face cannot contribute area regardless of the values in
    # its vertex rows.  Remove it before the finite gate so an otherwise
    # unreferenced NaN/far-away padding row cannot reject or resize the object.
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 0] != faces[:, 2])
        & (faces[:, 1] != faces[:, 2])
    )
    candidate_faces = faces if np.all(distinct) else faces[distinct]
    if not len(candidate_faces):
        raise ContractError("general surface has no nondegenerate triangles")
    referenced = np.unique(candidate_faces.reshape(-1))
    if not np.isfinite(vertices[referenced]).all():
        raise ContractError("general surface referenced vertices are non-finite")
    nondegenerate = _nondegenerate_faces(vertices, candidate_faces)
    active_faces = (
        candidate_faces if np.all(nondegenerate) else candidate_faces[nondegenerate]
    )
    if not len(active_faces):
        raise ContractError("general surface has no nondegenerate triangles")
    if len(active_faces) != len(candidate_faces):
        referenced = np.unique(active_faces.reshape(-1))

    while True:
        all_source_vertices_referenced = (
            len(referenced) == len(vertices)
            and referenced[0] == 0
            and referenced[-1] == len(vertices) - 1
        )
        if all_source_vertices_referenced:
            surface_vertices = vertices
            surface_faces = active_faces
        else:
            surface_vertices = vertices[referenced]
            source_to_surface = np.empty(len(vertices), dtype="<u4")
            source_to_surface[referenced] = np.arange(len(referenced), dtype="<u4")
            surface_faces = source_to_surface[active_faces]
        minimum = np.min(surface_vertices, axis=0)
        maximum = np.max(surface_vertices, axis=0)
        center = (minimum + maximum) * 0.5
        extent = float(np.max(maximum - minimum))
        if not math.isfinite(extent) or extent <= 0.0:
            raise ContractError("general referenced surface has zero extent")
        scaled = (surface_vertices - center) * (GRID_DENOMINATOR / extent)
        if not np.isfinite(scaled).all():
            raise ContractError("general normalized surface is non-finite")
        grid_vertices = np.ascontiguousarray(
            np.rint(scaled).astype(np.int64), dtype="<i8"
        )
        remapped = np.ascontiguousarray(surface_faces, dtype="<u4")
        retained = _grid_nondegenerate_faces(grid_vertices, remapped)
        if np.all(retained):
            break
        active_faces = active_faces[retained]
        if not len(active_faces):
            raise ContractError("general surface collapses on the normalized grid")
        referenced = np.unique(active_faces.reshape(-1))

    grid_vertices = np.ascontiguousarray(grid_vertices, dtype="<i8")
    remapped = np.ascontiguousarray(remapped, dtype="<u4")
    spans_array = np.ptp(grid_vertices, axis=0)
    surface_equivalence_id, detector_face_indices, detector_face_hashes = (
        _surface_equivalence_id(grid_vertices, remapped)
    )
    for array in (
        grid_vertices,
        remapped,
        detector_face_indices,
        detector_face_hashes,
    ):
        array.setflags(write=False)
    return GeneralSurface(
        vertices_int=grid_vertices,
        faces=remapped,
        spans=tuple(int(value) for value in spans_array),
        surface_equivalence_id=surface_equivalence_id,
        referenced_vertex_count=len(referenced),
        retained_face_count=len(active_faces),
        detector_face_indices=detector_face_indices,
        detector_face_hashes=detector_face_hashes,
    )


def build_general_rigid_bundle(
    asset_id: str, vertices: np.ndarray, faces: np.ndarray
) -> tuple[dict[str, Any], GeneralSurface]:
    """Build general-rigid evidence and retain its exact normalized surface."""

    raw_vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces, dtype=np.int64)
    if raw_vertices.ndim != 2 or raw_vertices.shape[1:] != (3,) or not len(raw_vertices):
        raise ContractError("general surface has no vertices")
    if raw_faces.ndim != 2 or raw_faces.shape[1:] != (3,) or not len(raw_faces):
        raise ContractError("general surface has no triangles")
    if np.any(raw_faces < 0) or np.any(raw_faces >= len(raw_vertices)):
        raise ContractError("general surface face index is out of range")
    surface = _canonical_surface(raw_vertices, raw_faces)
    spans = np.maximum(
        np.asarray(surface.spans, dtype=np.int64), MINIMUM_AXIS_SPAN
    ).astype(np.int64)
    if int(np.max(spans)) != GRID_DENOMINATOR:
        raise ContractError("general normalized envelope lost its unit maximum extent")
    span_tuple = tuple(int(value) for value in spans)
    envelope_id = general_envelope_id(asset_id, span_tuple)
    normalized_dimensions = tuple(
        Fraction(int(value), GRID_DENOMINATOR) for value in spans
    )
    volume = math.prod(normalized_dimensions)
    scale_rows: list[dict[str, Any]] = []
    for scale_bin_index, scale in enumerate(SCALE_BINS):
        dimensions = tuple(value * scale for value in normalized_dimensions)
        mass = DENSITY_KG_M3 * volume * scale**3
        inertia = (
            mass * (dimensions[1] ** 2 + dimensions[2] ** 2) / 12,
            mass * (dimensions[0] ** 2 + dimensions[2] ** 2) / 12,
            mass * (dimensions[0] ** 2 + dimensions[1] ** 2) / 12,
        )
        if mass <= 0 or any(value <= 0 for value in inertia):
            raise ContractError("general envelope mass/inertia is not positive")
        scale_rows.append(
            {
                "eligible": True,
                "inertia_diagonal_kg_m2": [
                    _fraction_record(value) for value in inertia
                ],
                "mass_kg": _fraction_record(mass),
                "scale_bin_index": scale_bin_index,
            }
        )
    evidence = {
        "asset_id": asset_id,
        "density_kg_m3": _fraction_record(DENSITY_KG_M3),
        "decoded_face_count": len(raw_faces),
        "decoded_vertex_count": len(raw_vertices),
        "eligible": True,
        "envelope_id": envelope_id,
        "normalized_extent_xyz": [
            _fraction_record(value) for value in normalized_dimensions
        ],
        "scale_rows": scale_rows,
        "schema": "general-rigid-evidence-v1",
        "referenced_vertex_count": surface.referenced_vertex_count,
        "retained_face_count": surface.retained_face_count,
        "surface_equivalence_id": surface.surface_equivalence_id,
        "surface_fingerprint_face_truncated": (
            surface.retained_face_count > SURFACE_FINGERPRINT_ROWS
        ),
        "surface_fingerprint_max_rows_per_channel": SURFACE_FINGERPRINT_ROWS,
        "surface_fingerprint_vertex_truncated": (
            surface.referenced_vertex_count > SURFACE_FINGERPRINT_ROWS
        ),
        "tag": "general_rigid",
    }
    return evidence, surface


def build_general_rigid_evidence(
    asset_id: str, vertices: np.ndarray, faces: np.ndarray
) -> dict[str, Any]:
    """Build exact normalized AABB mass/inertia evidence without topology tests."""

    return build_general_rigid_bundle(asset_id, vertices, faces)[0]


def general_contract_sha256(path: Path = GENERAL_ROLE_CONTRACT_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


__all__ = [
    "GENERAL_ROLE_CONTRACT_PATH",
    "GENERAL_TRELLIS_DECODER_CONTRACT",
    "GeneralSurface",
    "build_general_rigid_bundle",
    "build_general_rigid_evidence",
    "general_asset_id",
    "general_contract_sha256",
    "general_envelope_id",
    "load_general_role_contract",
]
