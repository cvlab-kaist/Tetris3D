"""Versioned compact bounded-cache contract and v2-compatible materializer."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np

from .contract import (
    SURFACE_FIELD_WIDTH,
    SurfaceFieldSpec,
    canonical_dropped_face_payload,
    coords_to_cell_centers,
)


BOUNDED_FIELD_CONTRACT_SCHEMA = "pixal3d_slat_surface_field_contract_v3"
BOUNDED_CACHE_CUTOFF_CELLS = 10.0
BOUNDED_CACHE_SIDECAR_SCHEMA = "pixal3d_slat_surface_field_sidecar_v4"


class BoundedSurfaceFieldCacheError(RuntimeError):
    """Raised when bounded cache bytes cannot be joined or materialized."""


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def bounded_field_contract() -> dict[str, Any]:
    """Return the tau-independent geometry cache meaning."""
    return {
        "schema_version": BOUNDED_FIELD_CONTRACT_SCHEMA,
        "cache_cutoff_cells": BOUNDED_CACHE_CUTOFF_CELLS,
        "supported_model_tau_cells": {"lower_exclusive": 0.0, "upper_inclusive": 10.0},
        "runtime_grid_resolution": 64,
        "authoritative_payload": {
            "distance": "winner_distance2_float64_target_local",
            "offset": "nearest_surface_minus_target_query_float64",
            "normal": "winner_raw_winding_or_contract_orientation_float64",
            "winner": ["distance2", "source_ordinal", "original_face_index"],
        },
        "invalid_model_row": [1.0] + [0.0] * 9,
        "cutoff_boundary": "distance_cells<=cache_cutoff_cells",
    }


def bounded_field_contract_digest() -> str:
    return hashlib.sha256(_canonical_json_bytes(bounded_field_contract())).hexdigest()


def bounded_cache_hit_mask(
    winner_distance2: np.ndarray,
    *,
    runtime_grid_resolution: int = 64,
    cache_cutoff_cells: float = BOUNDED_CACHE_CUTOFF_CELLS,
) -> np.ndarray:
    """Evaluate the fixed cache boundary in its normative squared domain.

    Taking a square root first is not equivalent at the one-ULP seam above
    ``10**2 / 64**2``.  Geometry and validation therefore both use the exact
    power-of-two multiplication ``d2 * 4096 <= 100``.
    """
    values = np.asarray(winner_distance2)
    if (
        values.dtype != np.float64
        or values.ndim != 1
        or int(runtime_grid_resolution) != 64
        or float(cache_cutoff_cells) != BOUNDED_CACHE_CUTOFF_CELLS
        or not np.isfinite(values).all()
    ):
        raise BoundedSurfaceFieldCacheError("cache cutoff inputs differ")
    runtime2 = np.float64(runtime_grid_resolution * runtime_grid_resolution)
    cutoff2 = np.float64(cache_cutoff_cells * cache_cutoff_cells)
    return np.ascontiguousarray(
        (values >= np.float64(0.0)) & (values * runtime2 <= cutoff2)
    )


@dataclass(frozen=True)
class ValidatedBoundedSurfaceField:
    """Immutable own-copy of one compact pair cache."""

    row_count: int
    runtime_grid_resolution: int
    cache_cutoff_cells: float
    normal_orientation: str
    allow_empty_context: bool
    source_ids: tuple[str, ...]
    source_triangle_inventory: tuple[dict[str, Any], ...]
    row_index: np.ndarray
    winner_distance2: np.ndarray
    winner_offsets: np.ndarray
    winner_normals: np.ndarray
    source_indices: np.ndarray
    face_indices: np.ndarray
    payload_sha256: str


def _require_array(
    value: np.ndarray,
    *,
    name: str,
    dtype: np.dtype,
    shape: tuple[int, ...],
) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.dtype(dtype)
        or value.shape != shape
        or not value.flags.c_contiguous
    ):
        raise BoundedSurfaceFieldCacheError(
            f"{name} must be contiguous {np.dtype(dtype)} {shape}"
        )
    return value


def _validate_source_inventory(
    source_ids: Sequence[str],
    inventory: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...], tuple[set[int], ...]]:
    ids = tuple(source_ids)
    encoded: list[bytes] = []
    for source_id in ids:
        if (
            not isinstance(source_id, str)
            or not source_id
            or "\x00" in source_id
            or unicodedata.normalize("NFC", source_id) != source_id
        ):
            raise BoundedSurfaceFieldCacheError("source ID is not canonical text")
        encoded.append(source_id.encode("utf-8"))
    if encoded != sorted(encoded) or len(set(ids)) != len(ids):
        raise BoundedSurfaceFieldCacheError("source IDs are not unique UTF-8 order")
    if len(inventory) != len(ids):
        raise BoundedSurfaceFieldCacheError("source inventory length differs")
    expected_keys = {
        "source_id",
        "total_face_count",
        "valid_face_count",
        "dropped_face_count",
        "dropped_faces",
        "dropped_face_reason_sha256",
    }
    canonical: list[dict[str, Any]] = []
    dropped_sets: list[set[int]] = []
    for ordinal, raw in enumerate(inventory):
        if not isinstance(raw, Mapping) or set(raw) != expected_keys:
            raise BoundedSurfaceFieldCacheError("source inventory schema differs")
        if raw["source_id"] != ids[ordinal]:
            raise BoundedSurfaceFieldCacheError("source inventory order differs")
        total = int(raw["total_face_count"])
        valid = int(raw["valid_face_count"])
        dropped_count = int(raw["dropped_face_count"])
        if total <= 0 or valid <= 0 or total != valid + dropped_count:
            raise BoundedSurfaceFieldCacheError("source face counts are invalid")
        dropped = raw["dropped_faces"]
        if not isinstance(dropped, list) or len(dropped) != dropped_count:
            raise BoundedSurfaceFieldCacheError("dropped-face count differs")
        previous = -1
        normalized_dropped: list[dict[str, Any]] = []
        for item in dropped:
            if not isinstance(item, Mapping) or set(item) != {"face_index", "reason"}:
                raise BoundedSurfaceFieldCacheError("dropped-face schema differs")
            face_index = int(item["face_index"])
            reason = str(item["reason"])
            if face_index <= previous or face_index < 0 or face_index >= total or not reason:
                raise BoundedSurfaceFieldCacheError("dropped-face entry is invalid")
            previous = face_index
            normalized_dropped.append({"face_index": face_index, "reason": reason})
        canonical_dropped, reason_payload = canonical_dropped_face_payload(
            normalized_dropped,
            total_face_count=total,
        )
        digest = str(raw["dropped_face_reason_sha256"])
        if len(digest) != 64:
            raise BoundedSurfaceFieldCacheError("dropped-face digest is malformed")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise BoundedSurfaceFieldCacheError(
                "dropped-face digest is malformed"
            ) from exc
        if (
            canonical_dropped != normalized_dropped
            or hashlib.sha256(reason_payload).hexdigest() != digest
        ):
            raise BoundedSurfaceFieldCacheError(
                "dropped-face payload/digest differs"
            )
        canonical.append(
            {
                "source_id": ids[ordinal],
                "total_face_count": total,
                "valid_face_count": valid,
                "dropped_face_count": dropped_count,
                "dropped_faces": normalized_dropped,
                "dropped_face_reason_sha256": digest,
            }
        )
        dropped_sets.append({item["face_index"] for item in normalized_dropped})
    return ids, tuple(canonical), tuple(dropped_sets)


def validate_bounded_surface_field(
    *,
    row_count: int,
    runtime_grid_resolution: int,
    cache_cutoff_cells: float,
    normal_orientation: str,
    allow_empty_context: bool,
    source_ids: Sequence[str],
    source_triangle_inventory: Sequence[Mapping[str, Any]],
    row_index: np.ndarray,
    winner_distance2: np.ndarray,
    winner_offsets: np.ndarray,
    winner_normals: np.ndarray,
    source_indices: np.ndarray,
    face_indices: np.ndarray,
) -> ValidatedBoundedSurfaceField:
    """Validate compact hit arrays and return immutable own-copies."""
    rows = int(row_count)
    runtime = int(runtime_grid_resolution)
    if rows < 0 or runtime != 64 or float(cache_cutoff_cells) != 10.0:
        raise BoundedSurfaceFieldCacheError("bounded cache row/R/cutoff differs")
    if normal_orientation not in {"raw_winding", "canonical_unoriented"}:
        raise BoundedSurfaceFieldCacheError("normal orientation is unsupported")
    canonical_ids, canonical_inventory, dropped_sets = _validate_source_inventory(
        source_ids, source_triangle_inventory
    )
    if not canonical_ids and not bool(allow_empty_context):
        raise BoundedSurfaceFieldCacheError("empty context was not explicitly allowed")
    if canonical_ids and bool(allow_empty_context):
        raise BoundedSurfaceFieldCacheError("nonempty context cannot claim empty mode")

    if not isinstance(row_index, np.ndarray) or row_index.ndim != 1:
        raise BoundedSurfaceFieldCacheError("row_index must be a 1-D ndarray")
    hit_count = int(row_index.shape[0])
    indices = _require_array(
        row_index, name="row_index", dtype=np.int64, shape=(hit_count,)
    )
    distance2 = _require_array(
        winner_distance2,
        name="winner_distance2",
        dtype=np.float64,
        shape=(hit_count,),
    )
    offsets = _require_array(
        winner_offsets,
        name="winner_offsets",
        dtype=np.float64,
        shape=(hit_count, 3),
    )
    normals = _require_array(
        winner_normals,
        name="winner_normals",
        dtype=np.float64,
        shape=(hit_count, 3),
    )
    sources = _require_array(
        source_indices,
        name="source_indices",
        dtype=np.int32,
        shape=(hit_count,),
    )
    faces = _require_array(
        face_indices, name="face_indices", dtype=np.int64, shape=(hit_count,)
    )
    if hit_count and (
        int(indices[0]) < 0
        or int(indices[-1]) >= rows
        or np.any(indices[1:] <= indices[:-1])
    ):
        raise BoundedSurfaceFieldCacheError("hit row_index is not strict/in-range")
    if not canonical_ids and hit_count:
        raise BoundedSurfaceFieldCacheError("empty context cannot contain hits")
    if not (
        np.isfinite(distance2).all()
        and np.isfinite(offsets).all()
        and np.isfinite(normals).all()
        and np.all(distance2 >= 0.0)
    ):
        raise BoundedSurfaceFieldCacheError("winner numerics are invalid")
    if any(
        np.signbit(array[array == 0.0]).any()
        for array in (distance2, offsets, normals)
    ):
        raise BoundedSurfaceFieldCacheError("winner zeros must be canonical +0")
    recomputed = np.ascontiguousarray(
        (
            offsets[:, 0] * offsets[:, 0]
            + offsets[:, 1] * offsets[:, 1]
        )
        + offsets[:, 2] * offsets[:, 2],
        dtype=np.float64,
    )
    if not np.array_equal(recomputed, distance2):
        raise BoundedSurfaceFieldCacheError("winner offset/distance2 disagree")
    if hit_count:
        normal_length = np.linalg.norm(normals, axis=1)
        if not np.allclose(
            normal_length, 1.0, rtol=0.0, atol=4 * np.finfo(np.float64).eps
        ):
            raise BoundedSurfaceFieldCacheError("winner normal is not unit length")
        if np.any(sources < 0) or np.any(sources >= len(canonical_ids)) or np.any(faces < 0):
            raise BoundedSurfaceFieldCacheError("winner attribution is out of range")
        totals = np.asarray(
            [canonical_inventory[int(value)]["total_face_count"] for value in sources],
            dtype=np.int64,
        )
        if np.any(faces >= totals):
            raise BoundedSurfaceFieldCacheError("winner face exceeds inventory")
        for source_ordinal, dropped in enumerate(dropped_sets):
            if dropped:
                selected = sources == source_ordinal
                if selected.any() and np.isin(
                    faces[selected], np.fromiter(dropped, dtype=np.int64)
                ).any():
                    raise BoundedSurfaceFieldCacheError("winner references dropped face")
        if not bool(
            bounded_cache_hit_mask(
                distance2,
                runtime_grid_resolution=runtime,
                cache_cutoff_cells=cache_cutoff_cells,
            ).all()
        ):
            raise BoundedSurfaceFieldCacheError("cache contains a hit beyond cutoff")
        if normal_orientation == "canonical_unoriented":
            dominant = np.argmax(np.abs(normals), axis=1)
            if np.any(normals[np.arange(hit_count), dominant] < 0.0):
                raise BoundedSurfaceFieldCacheError("normal sign is not canonical")

    digest = hashlib.sha256()
    digest.update(
        _canonical_json_bytes(
            {
                "schema_version": BOUNDED_CACHE_SIDECAR_SCHEMA,
                "row_count": rows,
                "runtime_grid_resolution": runtime,
                "cache_cutoff_cells": float(cache_cutoff_cells),
                "normal_orientation": normal_orientation,
                "allow_empty_context": bool(allow_empty_context),
                "source_ids": list(canonical_ids),
                "source_triangle_inventory": list(canonical_inventory),
            }
        )
    )
    for name, array in (
        ("row_index", indices),
        ("winner_distance2", distance2),
        ("winner_offsets", offsets),
        ("winner_normals", normals),
        ("source_indices", sources),
        ("face_indices", faces),
    ):
        digest.update(name.encode("ascii") + b"|")
        digest.update(array.dtype.str.encode("ascii") + b"|")
        digest.update(",".join(map(str, array.shape)).encode("ascii") + b"|")
        digest.update(array.tobytes(order="C"))
    return ValidatedBoundedSurfaceField(
        row_count=rows,
        runtime_grid_resolution=runtime,
        cache_cutoff_cells=float(cache_cutoff_cells),
        normal_orientation=normal_orientation,
        allow_empty_context=bool(allow_empty_context),
        source_ids=canonical_ids,
        source_triangle_inventory=canonical_inventory,
        row_index=indices.copy(),
        winner_distance2=distance2.copy(),
        winner_offsets=offsets.copy(),
        winner_normals=normals.copy(),
        source_indices=sources.copy(),
        face_indices=faces.copy(),
        payload_sha256=digest.hexdigest(),
    )


def materialize_bounded_surface_field(
    *,
    coords: np.ndarray,
    cache: ValidatedBoundedSurfaceField,
    spec: SurfaceFieldSpec,
) -> np.ndarray:
    """Materialize the exact v2 10-D total function for one selected tau."""
    if not isinstance(cache, ValidatedBoundedSurfaceField):
        raise BoundedSurfaceFieldCacheError("cache was not validated")
    if not isinstance(spec, SurfaceFieldSpec):
        raise BoundedSurfaceFieldCacheError("materializer spec is invalid")
    runtime = cache.runtime_grid_resolution
    if (
        runtime not in spec.allowed_runtime_grid_resolutions
        or spec.normal_orientation != cache.normal_orientation
        or not (0.0 < float(spec.tau_cells) <= cache.cache_cutoff_cells)
    ):
        raise BoundedSurfaceFieldCacheError("selected materializer spec is incompatible")
    coords_array = np.ascontiguousarray(coords)
    centers = coords_to_cell_centers(coords_array, runtime)
    if coords_array.shape[0] != cache.row_count:
        raise BoundedSurfaceFieldCacheError("coords/cache row count differs")
    del centers
    features = np.zeros((cache.row_count, SURFACE_FIELD_WIDTH), dtype=np.float32)
    features[:, 0] = np.float32(1.0)
    runtime64 = np.float64(runtime)
    tau = np.float64(spec.tau_cells)
    for compact_row, target_row in enumerate(cache.row_index):
        distance2 = np.float64(cache.winner_distance2[compact_row])
        distance_local = np.float64(math.sqrt(float(distance2)))
        distance_cells = distance_local * runtime64
        if distance_cells > tau:
            continue
        offset = cache.winner_offsets[compact_row]
        normal = cache.winner_normals[compact_row]
        row = int(target_row)
        features[row, 0] = (
            np.float32(min(float(distance_cells / tau), 1.0))
            if spec.use_distance
            else np.float32(0.0)
        )
        if spec.use_direction and distance2 != 0.0:
            features[row, 1:4] = (offset / distance_local).astype(np.float32)
        if spec.use_normal:
            features[row, 4:7] = normal.astype(np.float32)
            if spec.use_projected_distance:
                projected = abs(float(np.dot(offset * runtime64, normal)))
                features[row, 7] = np.float32(min(projected / float(tau), 1.0))
            features[row, 8] = np.float32(1.0)
        features[row, 9] = np.float32(1.0)
    features[features == 0.0] = np.float32(0.0)
    if not np.isfinite(features).all():
        raise BoundedSurfaceFieldCacheError("materialized descriptor is non-finite")
    invalid = features[:, 9] == 0.0
    sentinel = np.zeros((int(invalid.sum()), SURFACE_FIELD_WIDTH), dtype=np.float32)
    sentinel[:, 0] = np.float32(1.0)
    if not np.array_equal(features[invalid], sentinel):
        raise BoundedSurfaceFieldCacheError("invalid rows violate v2 sentinel bytes")
    return np.ascontiguousarray(features)


def materializer_identity(spec: SurfaceFieldSpec) -> dict[str, Any]:
    if not isinstance(spec, SurfaceFieldSpec):
        raise BoundedSurfaceFieldCacheError("materializer spec is invalid")
    payload = {
        "schema_version": "pixal3d_slat_surface_field_materializer_v1",
        "bounded_field_contract_digest": bounded_field_contract_digest(),
        "selected_model_tau_cells": float(spec.tau_cells),
        "surface_field_spec_digest": spec.digest_hex,
    }
    return {
        **payload,
        "identity_sha256": hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
    }


__all__ = [
    "BOUNDED_CACHE_CUTOFF_CELLS",
    "BOUNDED_CACHE_SIDECAR_SCHEMA",
    "BOUNDED_FIELD_CONTRACT_SCHEMA",
    "BoundedSurfaceFieldCacheError",
    "ValidatedBoundedSurfaceField",
    "bounded_cache_hit_mask",
    "bounded_field_contract",
    "bounded_field_contract_digest",
    "materialize_bounded_surface_field",
    "materializer_identity",
    "validate_bounded_surface_field",
]
