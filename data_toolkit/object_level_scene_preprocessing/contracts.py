"""Sealed schemas and deterministic serialization for preprocessing Stage 2."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from pixal3d.utils.adaptive_scene_conditioning_contract import (
    canonical_json_bytes,
)


DEVELOPMENT_WORK_ITEM_SCHEMA = (
    "object-level-scene-preprocess-development-work-item-v1"
)
DEPTH_EVIDENCE_SCHEMA = "object-level-depth-evidence-v1"
CONTEXT_SURFACE_SCHEMA = "object-level-context-surface-v1"
TARGET_CONTAINMENT_SCHEMA = "object-level-target-containment-audit-v1"
DEVELOPMENT_PUBLICATION_TIER = "development-only-v1"
SURFACE_SEMANTICS = "surface-only-v1"
LATTICE_RESOLUTION = 16
FLATTEN_ORDER = "xyz-z-fastest-v1"
DEPTH_DISTANCE_MODE = "signed_camera_ray_v1"
DEPTH_MATERIALIZER = "parent-depth-mask-materializer-v1"


class ObjectLevelPreprocessError(ValueError):
    """Raised when an unsealed or ambiguous preprocessing value is observed."""


class ProductionCapabilityUnavailable(ObjectLevelPreprocessError):
    pass


def sha256_bytes(payload: bytes) -> str:
    """Return a lowercase SHA-256 digest."""
    return hashlib.sha256(payload).hexdigest()


def require_sha256(value: object, *, label: str) -> str:
    """Validate and return one lowercase SHA-256 string."""
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ObjectLevelPreprocessError(f"{label} must be lowercase SHA-256")
    return value


def require_nonnegative_finite_number(value: object, *, label: str) -> float:
    """Reject bool, NaN, infinity, and negative numeric policy values."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ObjectLevelPreprocessError(
            f"{label} must be a finite non-negative number"
        )
    return float(value)


def canonical_array(value: np.ndarray, dtype: str, *, label: str) -> np.ndarray:
    """Return a C-contiguous exact-dtype array without silently casting input."""
    array = np.asarray(value)
    expected = np.dtype(dtype)
    if array.dtype != expected:
        raise ObjectLevelPreprocessError(
            f"{label} must have dtype {expected.str}, got {array.dtype.str}"
        )
    return np.ascontiguousarray(array)


def array_identity(value: np.ndarray) -> dict[str, Any]:
    """Build a shape/dtype-aware identity for one canonical NumPy array."""
    array = np.ascontiguousarray(np.asarray(value))
    header = canonical_json_bytes(
        {"dtype": array.dtype.str, "shape": list(array.shape)}
    )
    digest = sha256_bytes(header + b"\0" + array.tobytes(order="C"))
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "sha256": digest,
    }


def array_set_identity(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Build an ordered identity whose meaning is independent of dict order."""
    if not arrays or any(not isinstance(name, str) or not name for name in arrays):
        raise ObjectLevelPreprocessError("array set must have non-empty string keys")
    members = {name: array_identity(arrays[name]) for name in sorted(arrays)}
    return {
        "members": members,
        "sha256": sha256_bytes(canonical_json_bytes(members)),
    }


def deterministic_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Serialize arrays as byte-stable NPZ using fixed ZIP metadata.

    ``numpy.savez`` embeds current timestamps in ZIP members.  Fixed metadata is
    required because surface input row permutations must produce identical
    payload bytes, not merely equivalent decoded arrays.
    """
    if not arrays:
        raise ObjectLevelPreprocessError("cannot serialize an empty array set")
    output = io.BytesIO()
    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for name in sorted(arrays):
            if not isinstance(name, str) or not name or "/" in name or "\\" in name:
                raise ObjectLevelPreprocessError(f"invalid NPZ member name: {name!r}")
            array = np.ascontiguousarray(np.asarray(arrays[name]))
            if array.dtype.hasobject:
                raise ObjectLevelPreprocessError("object arrays are forbidden")
            member = io.BytesIO()
            np.save(member, array, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            archive.writestr(info, member.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    return output.getvalue()


def decode_npz_snapshot(payload: bytes) -> dict[str, np.ndarray]:
    """Decode the exact already-verified byte snapshot with pickle disabled."""
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            return {
                name: np.ascontiguousarray(np.asarray(archive[name]))
                for name in archive.files
            }
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ObjectLevelPreprocessError("failed to decode NPZ snapshot") from exc


@dataclass(frozen=True)
class ArtifactReference:
    """Immutable logical reference to one source artifact."""

    path: str
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ObjectLevelPreprocessError("artifact path must be non-empty")
        require_sha256(self.sha256, label="artifact sha256")

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class ContextSurfaceInput:
    """One adapter-normalized context instance sampled in world coordinates."""

    instance_id: int
    points_world: np.ndarray
    normals_world: np.ndarray
    normal_valid: np.ndarray
    stable_sample_id: np.ndarray
    source_mesh_artifact: ArtifactReference
    sampler_identity: Mapping[str, Any]
    frame_unit_provenance: Mapping[str, Any]
    topology_status: str
    topology_evidence: Mapping[str, Any] | None


@dataclass(frozen=True)
class TargetContainmentInput:
    """Exact decoded target mesh used only by the pre-encoder containment gate."""

    vertices_object: np.ndarray
    faces: np.ndarray
    object_to_world: np.ndarray
    source_mesh_artifact: ArtifactReference
    decoder_identity: Mapping[str, Any]


def canonical_metadata_identity(value: Mapping[str, Any]) -> str:
    """Hash a JSON-compatible mapping, translating encoding errors to contract errors."""
    if not isinstance(value, Mapping):
        raise ObjectLevelPreprocessError("metadata identity must be a mapping")
    try:
        return sha256_bytes(canonical_json_bytes(dict(value)))
    except (TypeError, ValueError) as exc:
        raise ObjectLevelPreprocessError(
            "metadata identity must be finite JSON-compatible data"
        ) from exc
