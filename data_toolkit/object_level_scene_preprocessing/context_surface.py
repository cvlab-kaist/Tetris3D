"""Deterministic context-mesh surface/normal quantization on the target R16."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes

from .contracts import (
    CONTEXT_SURFACE_SCHEMA,
    FLATTEN_ORDER,
    LATTICE_RESOLUTION,
    SURFACE_SEMANTICS,
    ContextSurfaceInput,
    ObjectLevelPreprocessError,
    array_set_identity,
    canonical_array,
    canonical_metadata_identity,
    deterministic_npz_bytes,
    require_nonnegative_finite_number,
    require_sha256,
    sha256_bytes,
)


def _validate_affine(value: np.ndarray, *, label: str) -> np.ndarray:
    transform = canonical_array(value, "<f8", label=label)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ObjectLevelPreprocessError(f"{label} must be finite <f8 [4,4]")
    if not np.array_equal(transform[3], np.asarray([0.0, 0.0, 0.0, 1.0])):
        raise ObjectLevelPreprocessError(f"{label} must be an affine transform")
    return transform


def _validate_input_metadata(surface: ContextSurfaceInput) -> None:
    if (
        isinstance(surface.instance_id, bool)
        or not isinstance(surface.instance_id, (int, np.integer))
    ):
        raise ObjectLevelPreprocessError("context instance_id must be an integer")
    sampler = dict(surface.sampler_identity)
    required_sampler = {"provider_id", "provider_receipt_sha256"}
    if not required_sampler.issubset(sampler):
        raise ObjectLevelPreprocessError(
            "sampler_identity requires provider_id and provider_receipt_sha256"
        )
    if not isinstance(sampler["provider_id"], str) or not sampler["provider_id"]:
        raise ObjectLevelPreprocessError("sampler provider_id must be non-empty")
    require_sha256(
        sampler["provider_receipt_sha256"],
        label="sampler provider receipt",
    )
    canonical_metadata_identity(sampler)

    frame = dict(surface.frame_unit_provenance)
    required_frame = {
        "source_frame",
        "source_unit_to_world_scale",
        "source_to_world_sha256",
    }
    if not required_frame.issubset(frame):
        raise ObjectLevelPreprocessError(
            "frame_unit_provenance lacks frame/unit/transform identity"
        )
    if not isinstance(frame["source_frame"], str) or not frame["source_frame"]:
        raise ObjectLevelPreprocessError("source_frame must be non-empty")
    scale = frame["source_unit_to_world_scale"]
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float, np.integer, np.floating))
        or not math.isfinite(float(scale))
        or float(scale) <= 0.0
    ):
        raise ObjectLevelPreprocessError(
            "source_unit_to_world_scale must be finite and positive"
        )
    require_sha256(frame["source_to_world_sha256"], label="source-to-world sha256")
    canonical_metadata_identity(frame)

    if surface.topology_status not in {"unknown", "provider-verified-v1"}:
        raise ObjectLevelPreprocessError("unsupported topology_status")
    if surface.topology_status == "unknown":
        if surface.topology_evidence is not None:
            raise ObjectLevelPreprocessError(
                "unknown topology must not carry fabricated evidence"
            )
    else:
        if not isinstance(surface.topology_evidence, Mapping):
            raise ObjectLevelPreprocessError(
                "verified topology requires provider evidence"
            )
        evidence = dict(surface.topology_evidence)
        if "provider_receipt_sha256" not in evidence:
            raise ObjectLevelPreprocessError(
                "topology evidence lacks provider_receipt_sha256"
            )
        require_sha256(
            evidence["provider_receipt_sha256"],
            label="topology provider receipt",
        )
        canonical_metadata_identity(evidence)


@dataclass(frozen=True)
class ContextSurfaceRecord:
    """One instance's sorted sparse surface record and immutable receipt."""

    instance_id: int
    voxel_indices: np.ndarray
    nearest_distance_cells: np.ndarray
    normals_local: np.ndarray
    normal_valid: np.ndarray
    receipt: Mapping[str, Any]

    def __post_init__(self) -> None:
        count = len(np.asarray(self.voxel_indices))
        specifications = {
            "voxel_indices": ((count,), np.dtype("<u2")),
            "nearest_distance_cells": ((count,), np.dtype("<f4")),
            "normals_local": ((count, 3), np.dtype("<f4")),
            "normal_valid": ((count,), np.dtype("u1")),
        }
        for name, (shape, dtype) in specifications.items():
            array = np.asarray(getattr(self, name))
            if array.shape != shape or array.dtype != dtype:
                raise ObjectLevelPreprocessError(
                    f"{name} must be {dtype.str} {list(shape)}"
                )
            array = np.ascontiguousarray(array).copy()
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if count and not np.all(np.diff(np.asarray(self.voxel_indices)) > 0):
            raise ObjectLevelPreprocessError("surface voxel indices must be unique/sorted")
        if count and int(np.asarray(self.voxel_indices)[-1]) >= LATTICE_RESOLUTION ** 3:
            raise ObjectLevelPreprocessError("surface voxel index is outside R16")
        distances = np.asarray(self.nearest_distance_cells)
        if not np.isfinite(distances).all() or (distances < 0.0).any():
            raise ObjectLevelPreprocessError(
                "nearest_distance_cells must be finite and non-negative"
            )
        valid_u8 = np.asarray(self.normal_valid)
        if not np.isin(valid_u8, np.asarray([0, 1], dtype=np.uint8)).all():
            raise ObjectLevelPreprocessError("normal_valid must contain only 0/1")
        invalid = valid_u8 == 0
        valid_normals = np.asarray(self.normals_local)[valid_u8 == 1]
        if not np.isfinite(valid_normals).all():
            raise ObjectLevelPreprocessError("valid sparse normals must be finite")
        if valid_normals.size and not np.allclose(
            np.linalg.norm(valid_normals, axis=1),
            np.ones(len(valid_normals), dtype=np.float32),
            rtol=0.0,
            atol=2e-6,
        ):
            raise ObjectLevelPreprocessError("valid sparse normals must be unit length")
        if invalid.any() and not np.array_equal(
            np.asarray(self.normals_local)[invalid],
            np.zeros((int(invalid.sum()), 3), dtype=np.float32),
        ):
            raise ObjectLevelPreprocessError("invalid normals require exact zero sentinel")
        if not isinstance(self.receipt, Mapping):
            raise ObjectLevelPreprocessError("surface receipt must be a mapping")

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "voxel_indices": np.array(self.voxel_indices, copy=True),
            "nearest_distance_cells": np.array(
                self.nearest_distance_cells,
                copy=True,
            ),
            "normals_local": np.array(self.normals_local, copy=True),
            "normal_valid": np.array(self.normal_valid, copy=True),
        }

    @property
    def payload_bytes(self) -> bytes:
        return deterministic_npz_bytes(self.arrays())

    @property
    def payload_sha256(self) -> str:
        return sha256_bytes(self.payload_bytes)

    @property
    def receipt_bytes(self) -> bytes:
        return canonical_json_bytes(dict(self.receipt)) + b"\n"

    @property
    def receipt_sha256(self) -> str:
        value = self.receipt.get("receipt_sha256")
        if not isinstance(value, str):
            raise ObjectLevelPreprocessError("surface receipt lacks self-hash")
        return value

    @property
    def receipt_payload_sha256(self) -> str:
        """Hash the serialized JSON artifact including its self-hash and LF."""
        return sha256_bytes(self.receipt_bytes)

    def extension_join_identity(self, parent_join: Mapping[str, Any]) -> str:
        """Bind this sparse payload to caller-provided parent SHA references."""
        canonical_metadata_identity(parent_join)
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "parent_join": dict(parent_join),
                    "instance_id": int(self.instance_id),
                    "payload_sha256": self.payload_sha256,
                    "receipt_sha256": self.receipt_sha256,
                }
            )
        )


def voxelize_context_surface(
    surface: ContextSurfaceInput,
    *,
    world_to_local: np.ndarray,
    local_to_world: np.ndarray,
    surface_boundary_tolerance_local: float,
) -> ContextSurfaceRecord:
    """Map one full context surface to deterministic target-local R16 nodes.

    ``surface_boundary_tolerance_local`` deliberately has no default: changing
    it changes which physical surface samples are accepted by the target cube.
    """
    if not isinstance(surface, ContextSurfaceInput):
        raise TypeError("surface must be ContextSurfaceInput")
    _validate_input_metadata(surface)
    tolerance = require_nonnegative_finite_number(
        surface_boundary_tolerance_local,
        label="surface_boundary_tolerance_local",
    )
    world_to_local_f64 = _validate_affine(world_to_local, label="world_to_local")
    local_to_world_f64 = _validate_affine(local_to_world, label="local_to_world")
    inverse_error = np.max(
        np.abs(world_to_local_f64 @ local_to_world_f64 - np.eye(4, dtype=np.float64))
    )
    if inverse_error > 1e-9:
        raise ObjectLevelPreprocessError("world/local transforms are not inverses")

    points = canonical_array(surface.points_world, "<f8", label="points_world")
    normals = canonical_array(surface.normals_world, "<f8", label="normals_world")
    stable_ids = canonical_array(
        surface.stable_sample_id,
        "<u8",
        label="stable_sample_id",
    )
    normal_valid_raw = np.asarray(surface.normal_valid)
    if normal_valid_raw.dtype != np.bool_:
        raise ObjectLevelPreprocessError("normal_valid must be bool")
    normal_valid = np.ascontiguousarray(normal_valid_raw)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 1:
        raise ObjectLevelPreprocessError("points_world must be non-empty [N,3]")
    if normals.shape != points.shape:
        raise ObjectLevelPreprocessError("normals_world shape must match points_world")
    if stable_ids.shape != (len(points),) or normal_valid.shape != (len(points),):
        raise ObjectLevelPreprocessError("surface row arrays have mismatched lengths")
    if not np.isfinite(points).all():
        raise ObjectLevelPreprocessError("points_world must be finite")
    if len(np.unique(stable_ids)) != len(stable_ids):
        raise ObjectLevelPreprocessError("stable_sample_id must be unique per instance")

    valid_normals = normals[normal_valid]
    if valid_normals.size:
        lengths = np.linalg.norm(valid_normals, axis=1)
        if not np.isfinite(valid_normals).all() or not np.isfinite(lengths).all():
            raise ObjectLevelPreprocessError("valid normals must be finite")
        if (lengths <= 0.0).any():
            raise ObjectLevelPreprocessError("valid normals must be non-zero")
    normals_canonical = normals.copy()
    normals_canonical[~normal_valid] = 0.0

    order = np.argsort(stable_ids, kind="stable")
    points = np.ascontiguousarray(points[order], dtype="<f8")
    normals_canonical = np.ascontiguousarray(normals_canonical[order], dtype="<f8")
    normal_valid = np.ascontiguousarray(normal_valid[order])
    stable_ids = np.ascontiguousarray(stable_ids[order], dtype="<u8")
    semantic_arrays = {
        "points_world": points,
        "normals_world": normals_canonical,
        "normal_valid": normal_valid.astype(np.uint8),
        "stable_sample_id": stable_ids,
    }
    semantic_input = array_set_identity(semantic_arrays)

    point_h = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)],
        axis=1,
    )
    local = (point_h @ world_to_local_f64.T)[:, :3]
    lower = -0.5 - tolerance
    upper = 0.5 + tolerance
    accepted = ((local >= lower) & (local <= upper)).all(axis=1)
    accepted_indices = np.flatnonzero(accepted)

    transformed_normals = np.zeros_like(normals_canonical)
    if normal_valid.any():
        transformed = normals_canonical[normal_valid] @ local_to_world_f64[:3, :3]
        lengths = np.linalg.norm(transformed, axis=1)
        if not np.isfinite(transformed).all() or (lengths <= 0.0).any():
            raise ObjectLevelPreprocessError(
                "world-to-local normal transform produced an invalid vector"
            )
        transformed_normals[normal_valid] = transformed / lengths[:, None]

    winners: dict[int, tuple[float, int, np.ndarray, bool]] = {}
    resolution_minus_one = float(LATTICE_RESOLUTION - 1)
    for row in accepted_indices.tolist():
        u = (local[row] + 0.5) * resolution_minus_one
        u = np.clip(u, 0.0, resolution_minus_one)
        xyz = np.floor(u + 0.5).astype(np.int64)
        flat = int(
            (xyz[0] * LATTICE_RESOLUTION + xyz[1]) * LATTICE_RESOLUTION
            + xyz[2]
        )
        node_local = -0.5 + xyz.astype(np.float64) / resolution_minus_one
        distance = float(np.linalg.norm(local[row] - node_local) * resolution_minus_one)
        stable_id = int(stable_ids[row])
        previous = winners.get(flat)
        if (
            previous is None
            or distance < previous[0]
            or (distance == previous[0] and stable_id < previous[1])
        ):
            winners[flat] = (
                distance,
                stable_id,
                transformed_normals[row].copy(),
                bool(normal_valid[row]),
            )

    flats = sorted(winners)
    voxel_indices = np.asarray(flats, dtype="<u2")
    distances = np.asarray([winners[index][0] for index in flats], dtype="<f4")
    normals_local = np.asarray(
        [winners[index][2] for index in flats],
        dtype="<f4",
    ).reshape(len(flats), 3)
    output_normal_valid = np.asarray(
        [winners[index][3] for index in flats],
        dtype=np.uint8,
    )
    normals_local[output_normal_valid == 0] = 0.0
    output_arrays = {
        "voxel_indices": voxel_indices,
        "nearest_distance_cells": distances,
        "normals_local": normals_local,
        "normal_valid": output_normal_valid,
    }
    payload = deterministic_npz_bytes(output_arrays)

    base_receipt: dict[str, Any] = {
        "schema_version": CONTEXT_SURFACE_SCHEMA,
        "semantics": SURFACE_SEMANTICS,
        "instance_id": int(surface.instance_id),
        "grid_resolution": LATTICE_RESOLUTION,
        "flatten_order": FLATTEN_ORDER,
        "lattice_sampling": "endpoint-aligned-nearest-v1",
        "half_tie_policy": "toward-larger-index-v1",
        "surface_boundary_tolerance_local": tolerance,
        "distance_unit": "endpoint-cell-euclidean-v1",
        "semantic_input_array_set": semantic_input,
        "source_mesh_artifact": surface.source_mesh_artifact.to_dict(),
        "sampler_identity": dict(surface.sampler_identity),
        "frame_unit_provenance": dict(surface.frame_unit_provenance),
        "topology_status": surface.topology_status,
        "topology_evidence": (
            dict(surface.topology_evidence)
            if surface.topology_evidence is not None
            else None
        ),
        "world_to_local": array_set_identity(
            {"world_to_local": world_to_local_f64}
        ),
        "local_to_world": array_set_identity(
            {"local_to_world": local_to_world_f64}
        ),
        "provider_valid_input_count": int(len(points)),
        "accepted_input_count": int(accepted.sum()),
        "dropped_input_count": int((~accepted).sum()),
        "dropped_input_ratio": float((~accepted).sum() / len(points)),
        "sparse_voxel_count": int(len(flats)),
        "payload_array_set": array_set_identity(output_arrays),
        "payload_sha256": sha256_bytes(payload),
    }
    base_receipt["receipt_sha256"] = sha256_bytes(
        canonical_json_bytes(base_receipt)
    )
    return ContextSurfaceRecord(
        instance_id=int(surface.instance_id),
        voxel_indices=voxel_indices,
        nearest_distance_cells=distances,
        normals_local=normals_local,
        normal_valid=output_normal_valid,
        receipt=base_receipt,
    )
