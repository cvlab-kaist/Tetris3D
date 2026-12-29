"""Opt-in live inference adapter for the existing exact 10-cell SLat query."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import threading
import time
from typing import Callable, Sequence

import numpy as np

from ..modules.slat_surface_field.bounded_cache import (
    materialize_bounded_surface_field,
    validate_bounded_surface_field,
)
from ..modules.slat_surface_field.contract import SurfaceFieldSpec, coords_to_cell_centers
from ..utils.slat_surface_field_bounded_geometry import build_bounded_surface_field
from ..utils.slat_surface_field_geometry import SurfaceFieldBuildResult, SurfaceSourceMesh
from ..utils.slat_surface_field_numba_geometry import (
    MAX_COMPILED_AABB_TESTS,
    build_bounded_surface_field_numba,
)


BACKEND = "inference_bounded10_exact_v1"


@dataclass(frozen=True)
class BoundedInferenceSurfaceField(SurfaceFieldBuildResult):
    """Model-compatible field with an explicit bounded winner-audit scope."""

    inference_audit: dict


def build_bounded_inference_field(
    *,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    coords: np.ndarray,
    runtime_grid_resolution: int,
    spec: SurfaceFieldSpec,
    allow_empty_context: bool = False,
    progress: Callable[[str], None] | None = None,
    max_compiled_aabb_tests: int = MAX_COMPILED_AABB_TESTS,
) -> BoundedInferenceSurfaceField:
    """Reuse bounded pruning and the authoritative descriptor materializer."""
    if runtime_grid_resolution != 64 or not (0 < spec.tau_cells <= 10):
        raise ValueError("bounded inference requires R64 and model tau <= 10")
    if runtime_grid_resolution not in spec.allowed_runtime_grid_resolutions:
        raise ValueError("runtime grid is outside the model field contract")
    source_list = tuple(sources)
    coords_array = np.ascontiguousarray(coords)
    face_count = sum(len(source.faces) for source in source_list)
    projected_tests = len(coords_array) * face_count
    bucket = projected_tests > max_compiled_aabb_tests
    engine = "spatial_bucket_exact_v1" if bucket else "numba_bounded_exact_v1"
    started = time.monotonic()
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(15):
            progress(f"{engine}: {time.monotonic()-started:.1f}s elapsed; "
                     "preparing/querying (row progress unavailable)")

    thread = None
    if progress is not None:
        progress(f"{engine}: {len(coords_array)} rows / {face_count} faces; "
                 "cutoff=10 R64 cells; geometry unchanged")
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
    try:
        builder = build_bounded_surface_field if bucket else build_bounded_surface_field_numba
        kwargs = dict(target_id=target_id, target_local_to_world=target_local_to_world,
            sources=source_list, coords=coords_array, runtime_grid_resolution=64,
            normal_orientation=spec.normal_orientation, allow_empty_context=allow_empty_context)
        if not bucket:
            kwargs["max_compiled_aabb_tests"] = max_compiled_aabb_tests
        compact = builder(**kwargs)
        cache = validate_bounded_surface_field(
            row_count=compact.row_count, runtime_grid_resolution=64,
            cache_cutoff_cells=10., normal_orientation=spec.normal_orientation,
            allow_empty_context=compact.allow_empty_context, source_ids=compact.source_ids,
            source_triangle_inventory=compact.source_triangle_inventory,
            row_index=compact.row_index, winner_distance2=compact.winner_distance2,
            winner_offsets=compact.winner_offsets, winner_normals=compact.winner_normals,
            source_indices=compact.source_indices, face_indices=compact.face_indices)
        features = materialize_bounded_surface_field(coords=coords_array, cache=cache, spec=spec)
    finally:
        stop.set()
        if thread is not None:
            thread.join()

    n = len(coords_array)
    rows = compact.row_index
    nearest_exists = np.zeros(n, np.uint8)
    source_indices = np.full(n, -1, np.int32)
    if compact.face_indices.size and compact.face_indices.max() > np.iinfo(np.int32).max:
        raise ValueError("face index exceeds the live legacy int32 audit ABI")
    face_indices = np.full(n, -1, np.int32)
    distance2 = np.full(n, -1., np.float64)
    offsets = np.zeros((n, 3), np.float64)
    normals = np.zeros((n, 3), np.float64)
    nearest = np.zeros((n, 3), np.float32)
    nearest_exists[rows] = 1
    source_indices[rows] = compact.source_indices
    face_indices[rows] = compact.face_indices
    distance2[rows] = compact.winner_distance2
    offsets[rows] = compact.winner_offsets
    normals[rows] = compact.winner_normals
    nearest[rows] = (coords_to_cell_centers(coords_array, 64)[rows] + compact.winner_offsets).astype(np.float32)
    nearest[nearest == 0] = 0
    identity = dict(backend=BACKEND, engine=engine, cutoff_cells=10., runtime_grid_resolution=64,
        winner_policy="float64 (distance2, source ordinal, original face index)",
        winner_audit_scope="distance <= 10 R64 cells; outside winners are unqueried, not empty geometry")
    identity_digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    audit = {**identity, "model_tau_cells": spec.tau_cells,
        "elapsed_seconds": time.monotonic() - started, "input_face_count": face_count,
        "query_count": n, "stats": asdict(compact.stats),
        "model_valid_rows": int((features[:, 9] == 1).sum()),
        "geometry_modified": False}
    if progress is not None:
        progress(f"done in {audit['elapsed_seconds']:.2f}s; "
                 f"exact triangle tests={compact.stats.scalar_test_count}, "
                 f"model valid={audit['model_valid_rows']}/{n}")
    return BoundedInferenceSurfaceField(
        coords=coords_array.copy(), features=features, source_indices=source_indices,
        face_indices=face_indices, nearest_points=nearest, nearest_exists=nearest_exists,
        winner_distance2=distance2, winner_offsets=offsets, winner_normals=normals,
        runtime_grid_resolution=64, contract_digest=spec.digest_hex,
        source_ids=compact.source_ids, source_triangle_inventory=compact.source_triangle_inventory,
        source_payload_sha256=compact.source_payload_sha256, query_runtime_identity=identity,
        query_runtime_identity_digest=identity_digest, inference_audit=audit)
