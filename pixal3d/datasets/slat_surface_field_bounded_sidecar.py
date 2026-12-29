"""Deterministic scene shards for compact bounded Shape-SLat surface fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import unicodedata
import zipfile

import numpy as np

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from ..modules.slat_surface_field.bounded_cache import (
    BOUNDED_CACHE_SIDECAR_SCHEMA,
    BoundedSurfaceFieldCacheError,
    ValidatedBoundedSurfaceField,
    _canonical_json_bytes,
    bounded_cache_hit_mask,
    bounded_field_contract_digest,
    validate_bounded_surface_field,
)
from ..modules.slat_surface_field.bounded_runtime_identity import (
    bounded_query_runtime_identity_digest,
    validate_bounded_query_runtime_identity,
)
from .slat_surface_field_sidecar import array_payload_sha256, canonical_json_bytes


BOUNDED_SCENE_SHARD_SCHEMA = "pixal3d_slat_surface_field_scene_shard_v1"
BOUNDED_SCENE_RECEIPT_SCHEMA = "pixal3d_slat_surface_field_scene_receipt_v1"
BOUNDED_ROOT_INDEX_SCHEMA = "pixal3d_slat_surface_field_root_index_v3"
BOUNDED_DISTANCE2_ARITHMETIC_COMPATIBILITY = (
    "authenticated-four-ulp-and-cutoff-equivalent-v1"
)
SCENE_ARRAY_NAMES = (
    "metadata_utf8",
    "pair_offsets",
    "row_index",
    "winner_distance2",
    "winner_offsets",
    "winner_normals",
    "source_indices",
    "face_indices",
)


class BoundedSurfaceFieldSidecarError(RuntimeError):
    """Raised when a scene shard is stale, ambiguous, or non-deterministic."""


def _validate_bounded_surface_field_arithmetic_compatible(
    **kwargs: Any,
) -> ValidatedBoundedSurfaceField:
    """Bridge only a bounded CPU reduction-order difference.

    The caller must still compare the returned payload digest with the
    authenticated sidecar row. All structural/numeric checks remain strict;
    only a <=4 ULP squared-norm difference is accepted, and only when it
    cannot change the fixed 10-cell cache membership decision.
    """

    try:
        return validate_bounded_surface_field(**kwargs)
    except BoundedSurfaceFieldCacheError as exc:
        if str(exc) != "winner offset/distance2 disagree":
            raise

    stored_distance2 = kwargs.get("winner_distance2")
    offsets = kwargs.get("winner_offsets")
    if not isinstance(offsets, np.ndarray) or offsets.dtype != np.float64:
        raise BoundedSurfaceFieldCacheError(
            "winner offset schema differs during arithmetic compatibility"
        )
    current_distance2 = np.ascontiguousarray(
        (
            offsets[:, 0] * offsets[:, 0]
            + offsets[:, 1] * offsets[:, 1]
        )
        + offsets[:, 2] * offsets[:, 2],
        dtype=np.float64,
    )
    if (
        not isinstance(stored_distance2, np.ndarray)
        or stored_distance2.dtype != np.float64
        or stored_distance2.shape != current_distance2.shape
        or not stored_distance2.flags.c_contiguous
        or not np.isfinite(stored_distance2).all()
        or bool((stored_distance2 < 0.0).any())
    ):
        raise BoundedSurfaceFieldCacheError(
            "stored winner distance schema or numerics differ"
        )

    stored_bits = stored_distance2.view(np.uint64)
    current_bits = current_distance2.view(np.uint64)
    ulp_distance = np.maximum(stored_bits, current_bits) - np.minimum(
        stored_bits, current_bits
    )
    max_ulp_distance = int(ulp_distance.max()) if ulp_distance.size else 0
    if max_ulp_distance > 4:
        raise BoundedSurfaceFieldCacheError(
            "winner offset/distance2 exceeds four-ULP compatibility bound"
        )
    stored_hits = bounded_cache_hit_mask(
        stored_distance2,
        runtime_grid_resolution=int(kwargs["runtime_grid_resolution"]),
        cache_cutoff_cells=float(kwargs["cache_cutoff_cells"]),
    )
    current_hits = bounded_cache_hit_mask(
        current_distance2,
        runtime_grid_resolution=int(kwargs["runtime_grid_resolution"]),
        cache_cutoff_cells=float(kwargs["cache_cutoff_cells"]),
    )
    if not np.array_equal(stored_hits, current_hits):
        raise BoundedSurfaceFieldCacheError(
            "compatible arithmetic changes the bounded-cache hit decision"
        )

    current_kwargs = dict(kwargs)
    current_kwargs["winner_distance2"] = current_distance2
    validated = validate_bounded_surface_field(**current_kwargs)
    digest = hashlib.sha256()
    digest.update(
        _canonical_json_bytes(
            {
                "schema_version": BOUNDED_CACHE_SIDECAR_SCHEMA,
                "row_count": validated.row_count,
                "runtime_grid_resolution": (
                    validated.runtime_grid_resolution
                ),
                "cache_cutoff_cells": validated.cache_cutoff_cells,
                "normal_orientation": validated.normal_orientation,
                "allow_empty_context": validated.allow_empty_context,
                "source_ids": list(validated.source_ids),
                "source_triangle_inventory": list(
                    validated.source_triangle_inventory
                ),
            }
        )
    )
    for name, array in (
        ("row_index", validated.row_index),
        ("winner_distance2", stored_distance2),
        ("winner_offsets", validated.winner_offsets),
        ("winner_normals", validated.winner_normals),
        ("source_indices", validated.source_indices),
        ("face_indices", validated.face_indices),
    ):
        digest.update(name.encode("ascii") + b"|")
        digest.update(array.dtype.str.encode("ascii") + b"|")
        digest.update(",".join(map(str, array.shape)).encode("ascii") + b"|")
        digest.update(array.tobytes(order="C"))
    return replace(
        validated,
        winner_distance2=np.ascontiguousarray(
            stored_distance2.copy(), dtype=np.float64
        ),
        payload_sha256=digest.hexdigest(),
    )


def _canonical_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise BoundedSurfaceFieldSidecarError(f"{label} is not canonical text")
    text = value
    if (
        not text
        or "\x00" in text
        or unicodedata.normalize("NFC", text) != text
    ):
        raise BoundedSurfaceFieldSidecarError(f"{label} is not canonical text")
    return text


def _safe_filename(value: Any, *, label: str) -> str:
    text = _canonical_text(value, label=label)
    if text in {".", ".."} or Path(text).name != text:
        raise BoundedSurfaceFieldSidecarError(f"{label} is not one safe filename")
    return text


def _sha256(value: Any, *, label: str) -> str:
    digest = str(value)
    if len(digest) != 64:
        raise BoundedSurfaceFieldSidecarError(f"{label} is not SHA-256")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise BoundedSurfaceFieldSidecarError(f"{label} is not SHA-256") from exc
    return digest


@dataclass(frozen=True, order=True)
class BoundedPairLogicalKey:
    """Exact sparse-row join key carried by both scene shard and root index."""

    dataset_name: str
    scene_id: str
    target_id: str
    view_idx: int
    pipeline_stage_id: str
    runtime_grid_resolution: int

    def __post_init__(self) -> None:
        for name in ("dataset_name", "scene_id", "target_id", "pipeline_stage_id"):
            _canonical_text(getattr(self, name), label=name)
        if int(self.view_idx) < 0 or int(self.runtime_grid_resolution) != 64:
            raise BoundedSurfaceFieldSidecarError("logical key view/runtime differs")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "BoundedPairLogicalKey":
        if not isinstance(value, Mapping) or set(value) != {
            "dataset_name",
            "scene_id",
            "target_id",
            "view_idx",
            "pipeline_stage_id",
            "runtime_grid_resolution",
        }:
            raise BoundedSurfaceFieldSidecarError("logical key schema differs")
        return cls(
            dataset_name=str(value["dataset_name"]),
            scene_id=str(value["scene_id"]),
            target_id=str(value["target_id"]),
            view_idx=int(value["view_idx"]),
            pipeline_stage_id=str(value["pipeline_stage_id"]),
            runtime_grid_resolution=int(value["runtime_grid_resolution"]),
        )

    def canonical_string(self) -> str:
        return json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )


@dataclass(frozen=True)
class BoundedPairArtifact:
    """One validated compact pair plus every pre-scatter identity."""

    logical_key: BoundedPairLogicalKey
    pair_key: str
    latent_file_identity: Mapping[str, Any]
    latent_coords_sha256: str
    latent_payload_sha256: str
    target_transform_sha256: str
    context_closure_sha256: str
    source_payload_sha256: str
    cache: ValidatedBoundedSurfaceField
    operational_stats: Mapping[str, Any]


def scene_directory_name(scene_id: str) -> str:
    """Return a collision-resistant safe component for one canonical scene ID."""
    canonical = _canonical_text(scene_id, label="scene_id")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", canonical).strip(".-")
    if not stem:
        stem = "scene"
    return f"{stem[:120]}-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]}"


def _validate_file_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "path",
        "size_bytes",
        "sha256",
        "st_dev",
    }:
        raise BoundedSurfaceFieldSidecarError("latent file identity schema differs")
    path = str(value["path"])
    if not Path(path).is_absolute() or "\x00" in path:
        raise BoundedSurfaceFieldSidecarError("latent file path is not absolute")
    size = int(value["size_bytes"])
    device = int(value["st_dev"])
    if size <= 0 or device < 0:
        raise BoundedSurfaceFieldSidecarError("latent file identity numbers differ")
    return {
        "path": path,
        "size_bytes": size,
        "sha256": _sha256(value["sha256"], label="latent file SHA-256"),
        "st_dev": device,
    }


def _npy_bytes(array: np.ndarray) -> bytes:
    handle = io.BytesIO()
    np.lib.format.write_array(
        handle,
        np.ascontiguousarray(array),
        version=(2, 0),
        allow_pickle=False,
    )
    return handle.getvalue()


def deterministic_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Serialize fixed-order ZIP_STORED NPY members with stable metadata."""
    if tuple(arrays) != SCENE_ARRAY_NAMES:
        raise BoundedSurfaceFieldSidecarError("scene array order/schema differs")
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name in SCENE_ARRAY_NAMES:
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, _npy_bytes(arrays[name]))
    return output.getvalue()


def _artifact_metadata(
    artifact: BoundedPairArtifact,
    *,
    pair_ordinal: int,
    hit_start: int,
    hit_end: int,
) -> dict[str, Any]:
    if not isinstance(artifact.logical_key, BoundedPairLogicalKey) or not isinstance(
        artifact.cache, ValidatedBoundedSurfaceField
    ):
        raise BoundedSurfaceFieldSidecarError("pair artifact was not validated")
    cache = artifact.cache
    if artifact.logical_key.runtime_grid_resolution != cache.runtime_grid_resolution:
        raise BoundedSurfaceFieldSidecarError("logical/cache runtime differs")
    return {
        "pair_ordinal": int(pair_ordinal),
        "logical_key": asdict(artifact.logical_key),
        "pair_key": _canonical_text(artifact.pair_key, label="pair_key"),
        "row_count": int(cache.row_count),
        "hit_start": int(hit_start),
        "hit_end": int(hit_end),
        "normal_orientation": cache.normal_orientation,
        "allow_empty_context": bool(cache.allow_empty_context),
        "source_ids": list(cache.source_ids),
        "source_triangle_inventory": list(cache.source_triangle_inventory),
        "source_payload_sha256": _sha256(
            artifact.source_payload_sha256, label="source payload SHA-256"
        ),
        "cache_payload_sha256": cache.payload_sha256,
        "latent_file_identity": _validate_file_identity(
            artifact.latent_file_identity
        ),
        "latent_coords_sha256": _sha256(
            artifact.latent_coords_sha256, label="latent coords SHA-256"
        ),
        "latent_payload_sha256": _sha256(
            artifact.latent_payload_sha256, label="latent payload SHA-256"
        ),
        "target_transform_sha256": _sha256(
            artifact.target_transform_sha256, label="target transform SHA-256"
        ),
        "context_closure_sha256": _sha256(
            artifact.context_closure_sha256, label="context closure SHA-256"
        ),
    }


def estimate_scene_shard_upper_bound(
    *,
    row_counts: Sequence[int],
    referenced_mesh_bytes: int,
) -> int:
    """Conservative pre-compute reservation for an uncompressed scene shard."""
    rows = sum(int(value) for value in row_counts)
    if rows < 0 or int(referenced_mesh_bytes) < 0:
        raise BoundedSurfaceFieldSidecarError("scene reservation inputs are invalid")
    return int(rows * 80 + int(referenced_mesh_bytes) * 16 + len(row_counts) * 65536 + 16 * 1024**2)


def write_bounded_scene_shard(
    *,
    output_path: str | os.PathLike[str],
    scene_id: str,
    artifacts: Sequence[BoundedPairArtifact],
    query_runtime_identity_digest: str,
) -> dict[str, Any]:
    """Write deterministic shard then manifest-last scene receipt."""
    path = Path(output_path)
    if path.suffix != ".npz" or not artifacts:
        raise BoundedSurfaceFieldSidecarError("scene shard path/artifacts differ")
    canonical_scene = _canonical_text(scene_id, label="scene_id")
    runtime_digest = _sha256(
        query_runtime_identity_digest, label="query runtime identity SHA-256"
    )
    ordered = sorted(artifacts, key=lambda value: value.logical_key.canonical_string())
    if any(value.logical_key.scene_id != canonical_scene for value in ordered):
        raise BoundedSurfaceFieldSidecarError("scene shard contains another scene")
    keys = [value.logical_key.canonical_string() for value in ordered]
    if len(set(keys)) != len(keys):
        raise BoundedSurfaceFieldSidecarError("scene shard has duplicate pair key")

    offsets = [0]
    metadata = []
    for ordinal, artifact in enumerate(ordered):
        start = offsets[-1]
        end = start + int(artifact.cache.row_index.size)
        offsets.append(end)
        metadata.append(
            _artifact_metadata(
                artifact,
                pair_ordinal=ordinal,
                hit_start=start,
                hit_end=end,
            )
        )
    metadata_root = {
        "schema_version": BOUNDED_SCENE_SHARD_SCHEMA,
        "sidecar_schema_version": BOUNDED_CACHE_SIDECAR_SCHEMA,
        "scene_id": canonical_scene,
        "bounded_field_contract_digest": bounded_field_contract_digest(),
        "query_runtime_identity_digest": runtime_digest,
        "pair_count": len(ordered),
        "pairs": metadata,
    }
    metadata_payload = canonical_json_bytes(metadata_root)

    def concatenate(name: str, dtype: np.dtype, width: int | None = None) -> np.ndarray:
        values = [np.asarray(getattr(value.cache, name), dtype=dtype) for value in ordered]
        if values:
            result = np.concatenate(values, axis=0)
        else:
            result = np.empty((0, width), dtype=dtype) if width else np.empty(0, dtype=dtype)
        return np.ascontiguousarray(result, dtype=dtype)

    arrays = {
        "metadata_utf8": np.frombuffer(metadata_payload, dtype=np.uint8).copy(),
        "pair_offsets": np.asarray(offsets, dtype=np.int64),
        "row_index": concatenate("row_index", np.int64),
        "winner_distance2": concatenate("winner_distance2", np.float64),
        "winner_offsets": concatenate("winner_offsets", np.float64, 3),
        "winner_normals": concatenate("winner_normals", np.float64, 3),
        "source_indices": concatenate("source_indices", np.int32),
        "face_indices": concatenate("face_indices", np.int64),
    }
    payload_digest = array_payload_sha256(*(arrays[name] for name in SCENE_ARRAY_NAMES))
    shard_payload = deterministic_npz_bytes(arrays)
    atomic_write_bytes_noreplace(path, shard_payload)
    snapshot = read_stable_regular_file(path)
    if snapshot.payload != shard_payload:
        raise BoundedSurfaceFieldSidecarError("published scene shard bytes differ")
    receipt_body = {
        "schema_version": BOUNDED_SCENE_RECEIPT_SCHEMA,
        "scene_id": canonical_scene,
        "scene_shard": {
            "name": path.name,
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
        },
        "semantic_payload_sha256": payload_digest,
        "pair_count": len(ordered),
        "ordered_logical_keys": keys,
        "bounded_field_contract_digest": bounded_field_contract_digest(),
        "query_runtime_identity_digest": runtime_digest,
    }
    receipt_payload = canonical_json_bytes(receipt_body)
    receipt_path = path.with_suffix(".receipt.json")
    atomic_write_bytes_noreplace(receipt_path, receipt_payload)
    return {
        **receipt_body,
        "receipt": {
            "name": receipt_path.name,
            "size_bytes": len(receipt_payload),
            "sha256": hashlib.sha256(receipt_payload).hexdigest(),
        },
        "entries": [
            {
                "logical_key": row["logical_key"],
                "pair_key": row["pair_key"],
                "pair_ordinal": row["pair_ordinal"],
                "cache_payload_sha256": row["cache_payload_sha256"],
                "latent_coords_sha256": row["latent_coords_sha256"],
                "latent_payload_sha256": row["latent_payload_sha256"],
                "target_transform_sha256": row["target_transform_sha256"],
                "context_closure_sha256": row["context_closure_sha256"],
            }
            for row in metadata
        ],
    }


def _load_scene_arrays(path: Path, expected_sha256: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    snapshot = read_stable_regular_file(path)
    if snapshot.sha256 != _sha256(expected_sha256, label="scene shard SHA-256"):
        raise BoundedSurfaceFieldSidecarError("scene shard SHA-256 differs")
    with np.load(io.BytesIO(snapshot.payload), allow_pickle=False) as archive:
        if tuple(archive.files) != SCENE_ARRAY_NAMES:
            raise BoundedSurfaceFieldSidecarError("scene shard member order differs")
        arrays = {name: np.ascontiguousarray(archive[name]) for name in archive.files}
    try:
        metadata = json.loads(arrays["metadata_utf8"].tobytes().decode("utf-8"))
    except Exception as exc:
        raise BoundedSurfaceFieldSidecarError("scene metadata cannot be decoded") from exc
    if not isinstance(metadata, Mapping) or metadata.get("schema_version") != BOUNDED_SCENE_SHARD_SCHEMA:
        raise BoundedSurfaceFieldSidecarError("scene metadata schema differs")
    if canonical_json_bytes(dict(metadata)) != arrays["metadata_utf8"].tobytes():
        raise BoundedSurfaceFieldSidecarError("scene metadata is not canonical")
    pair_count = int(metadata.get("pair_count", -1))
    offsets = arrays["pair_offsets"]
    hit_lengths = {
        int(arrays[name].shape[0])
        for name in SCENE_ARRAY_NAMES
        if name not in {"metadata_utf8", "pair_offsets"}
    }
    if (
        arrays["metadata_utf8"].dtype != np.uint8
        or offsets.dtype != np.int64
        or offsets.shape != (pair_count + 1,)
        or not len(hit_lengths) == 1
        or int(offsets[0]) != 0
        or int(offsets[-1]) != next(iter(hit_lengths))
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise BoundedSurfaceFieldSidecarError("scene concatenated array layout differs")
    return arrays, dict(metadata)


def load_bounded_scene_receipt(
    *,
    scene_path: str | os.PathLike[str],
    receipt_path: str | os.PathLike[str],
    expected_scene_id: str,
    expected_query_runtime_identity_digest: str,
) -> dict[str, Any]:
    """Re-hash one completed scene and reconstruct its trusted root rows."""
    shard_path = Path(scene_path)
    completion_path = Path(receipt_path)
    snapshot = read_stable_regular_file(completion_path)
    try:
        receipt = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise BoundedSurfaceFieldSidecarError(
            "scene completion receipt cannot be decoded"
        ) from exc
    expected_keys = {
        "schema_version",
        "scene_id",
        "scene_shard",
        "semantic_payload_sha256",
        "pair_count",
        "ordered_logical_keys",
        "bounded_field_contract_digest",
        "query_runtime_identity_digest",
    }
    if (
        not isinstance(receipt, Mapping)
        or set(receipt) != expected_keys
        or receipt.get("schema_version") != BOUNDED_SCENE_RECEIPT_SCHEMA
        or canonical_json_bytes(dict(receipt)) != snapshot.payload
    ):
        raise BoundedSurfaceFieldSidecarError("scene completion receipt differs")
    scene_id = _canonical_text(expected_scene_id, label="expected scene_id")
    runtime_digest = _sha256(
        expected_query_runtime_identity_digest,
        label="expected query runtime identity SHA-256",
    )
    shard_identity = receipt.get("scene_shard")
    if (
        receipt.get("scene_id") != scene_id
        or receipt.get("bounded_field_contract_digest")
        != bounded_field_contract_digest()
        or receipt.get("query_runtime_identity_digest") != runtime_digest
        or not isinstance(shard_identity, Mapping)
        or set(shard_identity) != {"name", "size_bytes", "sha256"}
        or shard_identity.get("name") != shard_path.name
        or int(shard_identity.get("size_bytes", -1)) <= 0
    ):
        raise BoundedSurfaceFieldSidecarError("scene receipt identity differs")
    arrays, metadata = _load_scene_arrays(
        shard_path,
        _sha256(shard_identity["sha256"], label="scene shard SHA-256"),
    )
    if shard_path.stat().st_size != int(shard_identity["size_bytes"]):
        raise BoundedSurfaceFieldSidecarError("scene shard byte size differs")
    pair_count = int(receipt.get("pair_count", -1))
    pairs = metadata.get("pairs")
    if (
        metadata.get("scene_id") != scene_id
        or metadata.get("bounded_field_contract_digest")
        != bounded_field_contract_digest()
        or metadata.get("query_runtime_identity_digest") != runtime_digest
        or int(metadata.get("pair_count", -1)) != pair_count
        or not isinstance(pairs, list)
        or len(pairs) != pair_count
    ):
        raise BoundedSurfaceFieldSidecarError("scene shard metadata differs")
    semantic_payload = array_payload_sha256(
        *(arrays[name] for name in SCENE_ARRAY_NAMES)
    )
    if receipt.get("semantic_payload_sha256") != semantic_payload:
        raise BoundedSurfaceFieldSidecarError("scene semantic payload differs")
    ordered_keys = [
        BoundedPairLogicalKey.from_mapping(row["logical_key"]).canonical_string()
        for row in pairs
    ]
    if receipt.get("ordered_logical_keys") != ordered_keys:
        raise BoundedSurfaceFieldSidecarError("scene logical-key order differs")
    expected_pair_keys = {
        "pair_ordinal",
        "logical_key",
        "pair_key",
        "row_count",
        "hit_start",
        "hit_end",
        "normal_orientation",
        "allow_empty_context",
        "source_ids",
        "source_triangle_inventory",
        "source_payload_sha256",
        "cache_payload_sha256",
        "latent_file_identity",
        "latent_coords_sha256",
        "latent_payload_sha256",
        "target_transform_sha256",
        "context_closure_sha256",
    }
    offsets = arrays["pair_offsets"]
    entries = []
    for ordinal, row in enumerate(pairs):
        if (
            not isinstance(row, Mapping)
            or set(row) != expected_pair_keys
            or int(row.get("pair_ordinal", -1)) != ordinal
        ):
            raise BoundedSurfaceFieldSidecarError("scene pair ordinal differs")
        start, end = map(int, offsets[ordinal : ordinal + 2])
        if (
            int(row["hit_start"]) != start
            or int(row["hit_end"]) != end
            or not (0 <= start <= end)
        ):
            raise BoundedSurfaceFieldSidecarError("scene pair hit slice differs")
        _validate_file_identity(row["latent_file_identity"])
        _sha256(row["source_payload_sha256"], label="source payload SHA-256")
        for key in (
            "cache_payload_sha256",
            "latent_coords_sha256",
            "latent_payload_sha256",
            "target_transform_sha256",
            "context_closure_sha256",
        ):
            _sha256(row[key], label=key)
        cache = validate_bounded_surface_field(
            row_count=int(row["row_count"]),
            runtime_grid_resolution=64,
            cache_cutoff_cells=10.0,
            normal_orientation=str(row["normal_orientation"]),
            allow_empty_context=bool(row["allow_empty_context"]),
            source_ids=row["source_ids"],
            source_triangle_inventory=row["source_triangle_inventory"],
            row_index=np.ascontiguousarray(arrays["row_index"][start:end]),
            winner_distance2=np.ascontiguousarray(
                arrays["winner_distance2"][start:end]
            ),
            winner_offsets=np.ascontiguousarray(arrays["winner_offsets"][start:end]),
            winner_normals=np.ascontiguousarray(arrays["winner_normals"][start:end]),
            source_indices=np.ascontiguousarray(arrays["source_indices"][start:end]),
            face_indices=np.ascontiguousarray(arrays["face_indices"][start:end]),
        )
        if cache.payload_sha256 != row["cache_payload_sha256"]:
            raise BoundedSurfaceFieldSidecarError("scene pair cache digest differs")
        entries.append(
            {
                "logical_key": row["logical_key"],
                "pair_key": row["pair_key"],
                "pair_ordinal": ordinal,
                "cache_payload_sha256": row["cache_payload_sha256"],
                "latent_coords_sha256": row["latent_coords_sha256"],
                "latent_payload_sha256": row["latent_payload_sha256"],
                "target_transform_sha256": row["target_transform_sha256"],
                "context_closure_sha256": row["context_closure_sha256"],
            }
        )
    return {
        **dict(receipt),
        "receipt": {
            "name": completion_path.name,
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
        },
        "entries": entries,
    }


def recover_bounded_scene_receipt(
    *,
    scene_path: str | os.PathLike[str],
    expected_scene_id: str,
    expected_query_runtime_identity_digest: str,
) -> dict[str, Any]:
    """Publish a missing receipt for a fully validated immutable scene shard.

    This is the only supported recovery for a crash between shard publication
    and manifest-last receipt publication.  An existing receipt is never
    replaced or rewritten.
    """
    shard_path = Path(scene_path)
    receipt_path = shard_path.with_suffix(".receipt.json")
    if receipt_path.exists():
        raise BoundedSurfaceFieldSidecarError(
            "scene receipt already exists; recovery refuses replacement"
        )
    snapshot = read_stable_regular_file(shard_path)
    arrays, metadata = _load_scene_arrays(shard_path, snapshot.sha256)
    scene_id = _canonical_text(expected_scene_id, label="expected scene_id")
    runtime_digest = _sha256(
        expected_query_runtime_identity_digest,
        label="expected query runtime identity SHA-256",
    )
    pairs = metadata.get("pairs")
    if (
        metadata.get("scene_id") != scene_id
        or metadata.get("bounded_field_contract_digest")
        != bounded_field_contract_digest()
        or metadata.get("query_runtime_identity_digest") != runtime_digest
        or not isinstance(pairs, list)
        or int(metadata.get("pair_count", -1)) != len(pairs)
    ):
        raise BoundedSurfaceFieldSidecarError(
            "orphan scene shard metadata differs from expected run"
        )
    ordered_keys = [
        BoundedPairLogicalKey.from_mapping(row["logical_key"]).canonical_string()
        for row in pairs
    ]
    body = {
        "schema_version": BOUNDED_SCENE_RECEIPT_SCHEMA,
        "scene_id": scene_id,
        "scene_shard": {
            "name": shard_path.name,
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
        },
        "semantic_payload_sha256": array_payload_sha256(
            *(arrays[name] for name in SCENE_ARRAY_NAMES)
        ),
        "pair_count": len(pairs),
        "ordered_logical_keys": ordered_keys,
        "bounded_field_contract_digest": bounded_field_contract_digest(),
        "query_runtime_identity_digest": runtime_digest,
    }
    atomic_write_bytes_noreplace(receipt_path, canonical_json_bytes(body))
    return load_bounded_scene_receipt(
        scene_path=shard_path,
        receipt_path=receipt_path,
        expected_scene_id=scene_id,
        expected_query_runtime_identity_digest=runtime_digest,
    )


def load_bounded_scene_arrays_for_join(
    *,
    scene_path: str | os.PathLike[str],
    scene_sha256: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return one descriptor-stable decoded scene for metadata-join reuse."""

    return _load_scene_arrays(Path(scene_path), scene_sha256)


def load_bounded_pair_from_loaded_scene(
    *,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    pair_ordinal: int,
    expected_logical_key: BoundedPairLogicalKey,
    expected_pair_key: str,
    expected_query_runtime_identity_digest: str,
    expected_latent_file_identity: Mapping[str, Any],
    expected_latent_coords_sha256: str,
    expected_latent_payload_sha256: str,
    expected_target_transform_sha256: str,
    expected_context_closure_sha256: str,
    allow_latent_file_relocation: bool = False,
    allow_distance2_arithmetic_compatibility: bool = False,
) -> tuple[ValidatedBoundedSurfaceField, int, int]:
    """Validate one pair from an already descriptor-stable scene snapshot."""

    if not isinstance(allow_distance2_arithmetic_compatibility, bool):
        raise TypeError(
            "allow_distance2_arithmetic_compatibility must be bool"
        )

    runtime_digest = _sha256(
        expected_query_runtime_identity_digest,
        label="expected query runtime identity SHA-256",
    )
    if (
        metadata.get("bounded_field_contract_digest")
        != bounded_field_contract_digest()
        or metadata.get("query_runtime_identity_digest") != runtime_digest
        or metadata.get("scene_id") != expected_logical_key.scene_id
    ):
        raise BoundedSurfaceFieldSidecarError("scene cache/runtime identity differs")
    pairs = metadata.get("pairs")
    ordinal = int(pair_ordinal)
    if not isinstance(pairs, list) or ordinal < 0 or ordinal >= len(pairs):
        raise BoundedSurfaceFieldSidecarError("pair ordinal is out of range")
    row = pairs[ordinal]
    expected_latent_identity = _validate_file_identity(
        expected_latent_file_identity
    )
    stored_latent_identity = row.get("latent_file_identity")
    if allow_latent_file_relocation:
        if not isinstance(stored_latent_identity, Mapping):
            raise BoundedSurfaceFieldSidecarError(
                "pair sparse-row latent identity is malformed"
            )
        latent_identity_matches = all(
            stored_latent_identity.get(name) == expected_latent_identity[name]
            for name in ("size_bytes", "sha256")
        )
    else:
        latent_identity_matches = (
            stored_latent_identity == expected_latent_identity
        )
    if (
        BoundedPairLogicalKey.from_mapping(row["logical_key"]) != expected_logical_key
        or row.get("pair_key") != expected_pair_key
        or not latent_identity_matches
        or row.get("latent_coords_sha256") != expected_latent_coords_sha256
        or row.get("latent_payload_sha256") != expected_latent_payload_sha256
        or row.get("target_transform_sha256") != expected_target_transform_sha256
        or row.get("context_closure_sha256") != expected_context_closure_sha256
    ):
        raise BoundedSurfaceFieldSidecarError("pair sparse-row join identity differs")
    pair_offsets = arrays["pair_offsets"]
    if pair_offsets.dtype != np.int64 or pair_offsets.shape != (len(pairs) + 1,):
        raise BoundedSurfaceFieldSidecarError("pair offsets schema differs")
    start, end = map(int, pair_offsets[ordinal : ordinal + 2])
    if start != int(row["hit_start"]) or end != int(row["hit_end"]) or not (0 <= start <= end):
        raise BoundedSurfaceFieldSidecarError("pair hit slice differs")
    validator = (
        _validate_bounded_surface_field_arithmetic_compatible
        if allow_distance2_arithmetic_compatibility
        else validate_bounded_surface_field
    )
    cache = validator(
        row_count=int(row["row_count"]),
        runtime_grid_resolution=expected_logical_key.runtime_grid_resolution,
        cache_cutoff_cells=10.0,
        normal_orientation=str(row["normal_orientation"]),
        allow_empty_context=bool(row["allow_empty_context"]),
        source_ids=row["source_ids"],
        source_triangle_inventory=row["source_triangle_inventory"],
        row_index=np.ascontiguousarray(arrays["row_index"][start:end]),
        winner_distance2=np.ascontiguousarray(arrays["winner_distance2"][start:end]),
        winner_offsets=np.ascontiguousarray(arrays["winner_offsets"][start:end]),
        winner_normals=np.ascontiguousarray(arrays["winner_normals"][start:end]),
        source_indices=np.ascontiguousarray(arrays["source_indices"][start:end]),
        face_indices=np.ascontiguousarray(arrays["face_indices"][start:end]),
    )
    if cache.payload_sha256 != row.get("cache_payload_sha256"):
        raise BoundedSurfaceFieldSidecarError("pair cache payload digest differs")
    return cache, start, end


def load_bounded_pair_from_scene(
    *,
    scene_path: str | os.PathLike[str],
    scene_sha256: str,
    pair_ordinal: int,
    expected_logical_key: BoundedPairLogicalKey,
    expected_pair_key: str,
    expected_query_runtime_identity_digest: str,
    expected_latent_file_identity: Mapping[str, Any],
    expected_latent_coords_sha256: str,
    expected_latent_payload_sha256: str,
    expected_target_transform_sha256: str,
    expected_context_closure_sha256: str,
    allow_latent_file_relocation: bool = False,
    allow_distance2_arithmetic_compatibility: bool = False,
) -> ValidatedBoundedSurfaceField:
    """Load one pair only after all pre-scatter join identities match."""
    arrays, metadata = load_bounded_scene_arrays_for_join(
        scene_path=scene_path,
        scene_sha256=scene_sha256,
    )
    cache, _, _ = load_bounded_pair_from_loaded_scene(
        arrays=arrays,
        metadata=metadata,
        pair_ordinal=pair_ordinal,
        expected_logical_key=expected_logical_key,
        expected_pair_key=expected_pair_key,
        expected_query_runtime_identity_digest=(
            expected_query_runtime_identity_digest
        ),
        expected_latent_file_identity=expected_latent_file_identity,
        expected_latent_coords_sha256=expected_latent_coords_sha256,
        expected_latent_payload_sha256=expected_latent_payload_sha256,
        expected_target_transform_sha256=expected_target_transform_sha256,
        expected_context_closure_sha256=expected_context_closure_sha256,
        allow_latent_file_relocation=allow_latent_file_relocation,
        allow_distance2_arithmetic_compatibility=(
            allow_distance2_arithmetic_compatibility
        ),
    )
    return cache


def write_bounded_root_index(
    *,
    output_path: str | os.PathLike[str],
    scene_receipts: Sequence[Mapping[str, Any]],
    query_runtime_identity: Mapping[str, Any],
    query_runtime_identity_digest: str,
    corpus_closure_sha256: str,
) -> dict[str, Any]:
    """Publish the deterministic root completion marker last."""
    path = Path(output_path)
    if path.name != "index.json" or not scene_receipts:
        raise BoundedSurfaceFieldSidecarError("root index path/receipts differ")
    runtime_identity = validate_bounded_query_runtime_identity(
        query_runtime_identity
    )
    runtime_digest = _sha256(
        query_runtime_identity_digest, label="query runtime identity SHA-256"
    )
    if bounded_query_runtime_identity_digest(runtime_identity) != runtime_digest:
        raise BoundedSurfaceFieldSidecarError(
            "query runtime identity payload/digest differs"
        )
    entries = []
    scenes = []
    seen_scene_ids: set[str] = set()
    for claimed in sorted(
        scene_receipts,
        key=lambda value: str(value["scene_id"]).encode("utf-8"),
    ):
        claimed_scene_id = _canonical_text(claimed["scene_id"], label="scene_id")
        if claimed_scene_id in seen_scene_ids:
            raise BoundedSurfaceFieldSidecarError("root index has duplicate scene IDs")
        seen_scene_ids.add(claimed_scene_id)
        claimed_directory = scene_directory_name(claimed_scene_id)
        claimed_shard = claimed.get("scene_shard")
        claimed_receipt = claimed.get("receipt")
        if (
            not isinstance(claimed_shard, Mapping)
            or not isinstance(claimed_receipt, Mapping)
            or not isinstance(claimed_shard.get("name"), str)
            or not isinstance(claimed_receipt.get("name"), str)
        ):
            raise BoundedSurfaceFieldSidecarError(
                "claimed scene publication schema differs"
            )
        shard_name = _safe_filename(
            claimed_shard["name"], label="claimed scene shard name"
        )
        receipt_name = _safe_filename(
            claimed_receipt["name"], label="claimed scene receipt name"
        )
        scene = load_bounded_scene_receipt(
            scene_path=path.parent / claimed_directory / shard_name,
            receipt_path=path.parent / claimed_directory / receipt_name,
            expected_scene_id=claimed_scene_id,
            expected_query_runtime_identity_digest=runtime_digest,
        )
        scene_id = _canonical_text(scene["scene_id"], label="scene_id")
        relative_dir = scene_directory_name(scene_id)
        scene_row = {
            "scene_id": scene_id,
            "relative_directory": relative_dir,
            "scene_shard": scene["scene_shard"],
            "receipt": scene["receipt"],
            "semantic_payload_sha256": scene["semantic_payload_sha256"],
            "pair_count": int(scene["pair_count"]),
        }
        scenes.append(scene_row)
        for entry in scene["entries"]:
            entries.append(
                {
                    **entry,
                    "scene_id": scene_id,
                    "relative_scene_shard": f"{relative_dir}/{scene['scene_shard']['name']}",
                    "scene_shard_sha256": scene["scene_shard"]["sha256"],
                }
            )
    entries.sort(
        key=lambda value: BoundedPairLogicalKey.from_mapping(
            value["logical_key"]
        ).canonical_string()
    )
    keys = [
        BoundedPairLogicalKey.from_mapping(value["logical_key"]).canonical_string()
        for value in entries
    ]
    if len(keys) != len(set(keys)):
        raise BoundedSurfaceFieldSidecarError("root index has duplicate logical keys")
    semantic = {
        "schema_version": BOUNDED_ROOT_INDEX_SCHEMA,
        "bounded_field_contract_digest": bounded_field_contract_digest(),
        "query_runtime_identity": runtime_identity,
        "query_runtime_identity_digest": runtime_digest,
        "corpus_closure_sha256": _sha256(
            corpus_closure_sha256, label="corpus closure SHA-256"
        ),
        "scene_count": len(scenes),
        "pair_count": len(entries),
        "scenes": scenes,
        "entries": entries,
    }
    semantic_digest = hashlib.sha256(canonical_json_bytes(semantic)).hexdigest()
    root = {**semantic, "semantic_root_sha256": semantic_digest}
    payload = canonical_json_bytes(root)
    atomic_write_bytes_noreplace(path, payload)
    return root


__all__ = [
    "BOUNDED_DISTANCE2_ARITHMETIC_COMPATIBILITY",
    "BOUNDED_ROOT_INDEX_SCHEMA",
    "BOUNDED_SCENE_RECEIPT_SCHEMA",
    "BOUNDED_SCENE_SHARD_SCHEMA",
    "BoundedPairArtifact",
    "BoundedPairLogicalKey",
    "BoundedSurfaceFieldSidecarError",
    "deterministic_npz_bytes",
    "estimate_scene_shard_upper_bound",
    "load_bounded_pair_from_scene",
    "load_bounded_pair_from_loaded_scene",
    "load_bounded_scene_arrays_for_join",
    "load_bounded_scene_receipt",
    "recover_bounded_scene_receipt",
    "scene_directory_name",
    "write_bounded_root_index",
    "write_bounded_scene_shard",
]
