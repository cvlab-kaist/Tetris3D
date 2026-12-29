"""COMOB Stage-2 sparse-structure dataset with on-the-fly DINO images.

The preferred path enumerates ``comob-pair-index-minimal-v1`` JSONL shards
without a corpus-wide joined seal.  The older
``pixal3d-comob-ss-training-index-v1`` contract remains available for existing
runs.  Both paths preserve COMOB target-specific cameras, variable view counts,
per-view intrinsics, scene normalization, and the analytic virtual floor.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import stat
import sys
import time
import warnings
from array import array
from bisect import bisect_right
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from data_toolkit.scene_object_training_pairs.comob_ss_training_index import (
    ALLOWED_SPLITS,
    COMOB_SS_INDEX_SCHEMA,
    COMOB_SS_RECORD_SCHEMA,
    RAW_SOURCE_PAYLOAD_IDENTITY_POLICY,
)
from data_toolkit.scene_object_training_pairs.bulk_preprocess import _decode_depth
from data_toolkit.scene_object_training_pairs.exact_depth_sidecar import (
    EXACT_DEPTH_OBJECT_SCHEMA,
    EXACT_DEPTH_ROOM_SCHEMA,
    EXACT_DEPTH_RUN_SCHEMA,
    FLATTEN_ORDER as EXACT_DEPTH_FLATTEN_ORDER,
    SPLAT_POLICY as EXACT_DEPTH_SPLAT_POLICY,
)

from ..amodal_robustness_v1.record_index import (
    PinnedRecordIndex,
    PinnedRecordIndexError,
    load_pinned_record_index,
)
from ..amodal_robustness_v1.config import SyntheticOcclusionSpec
from ..amodal_robustness_v1.primitive_occlusion import (
    PrimitiveCenterSidecar,
    SyntheticMaskResult,
    generate_front_assumed_synthetic_mask,
)
from .comob_simulation_relations import (
    ComobSimulationRelationError,
    ComobSimulationRelationIndex,
    PHYSICAL_RELATION_NAMES,
    PHYSICAL_RELATION_ONTO,
)
from ..exact_depth_floor_v1 import geometry as exact_geometry
from ..exact_depth_floor_v1.config import ExactDepthFloorSpec
from ..exact_depth_floor_v1.geometry import (
    ExactSurfaceField,
    build_exact_surface_field,
    target_contacts_floor,
)
from ..inference.atomic_io import read_stable_regular_file
from ..utils.fixed_grid_complete_partial import composite_complete_rgb
from ..utils.fixed_grid_occluded_amodal import (
    FIXED_GRID_TOKEN_COUNT,
    StaticMaskAugmentation,
    augmentation_contract,
    conditioning_contract,
    reconstruct_r16_projection,
    runtime_visible_depth_support,
    sha256_canonical_json,
    static_mask_augmentation,
)
from ..utils.occluded_amodal_conditioning import (
    PixelRoles,
    build_occluded_dino_inputs,
    derive_pixel_roles,
    patch_valid_fraction,
    sample_query_valid_weight,
    visible_square_crop_affine,
)


COMOB_STAGE2_SS_DATASET_NAME = "comob-stage2-sparse-structure"
COMOB_STAGE2_SS_RESUME_SCHEMA = "comob-stage2-ss-resume-v1"
COMOB_MINIMAL_PAIR_INDEX_SCHEMA = "comob-pair-index-minimal-v1"
COMOB_STAGE2_MINIMAL_SS_RESUME_SCHEMA = "comob-stage2-minimal-ss-resume-v1"
COMOB_STAGE2_EXACT_DEPTH_DATASET_NAME = (
    "comob-stage2-exact-depth-sparse-structure"
)
COMOB_STAGE2_EXACT_DEPTH_RESUME_SCHEMA = (
    "comob-stage2-exact-depth-resume-v1"
)
COMOB_STAGE2_MINIMAL_EXACT_DEPTH_RESUME_SCHEMA = (
    "comob-stage2-minimal-exact-depth-resume-v1"
)
LEGACY_PREOCCUPIED_RELATION_SOURCE = "legacy_preoccupied_surface_v1"
SUCCESSOR_RELATION_SOURCE = "successor_nearest_surface_winner_v1"
COMOB_STAGE1_COMPLETE_RECIPE = "stage1_complete"
COMOB_STAGE2_25_25_50_RECIPE = "stage2_25_25_50"
COMOB_INPUT_VARIANT_RECIPES = {
    COMOB_STAGE1_COMPLETE_RECIPE: ("complete",),
    COMOB_STAGE2_25_25_50_RECIPE: (
        "complete",
        "synthetic",
        "natural",
        "natural",
    ),
}
FEATURE_QUERY_RECONSTRUCTION_ATOL = 1e-7
EXACT_DEPTH_ARRAY_NAMES = (
    "exact_depth_valid_mask",
    "ray_direction_local",
    "source_pixel_id",
    "surface_offset_cells",
    "surface_point_local",
)


def _feature_queries_numerically_equal(
    reconstructed: np.ndarray,
    cached: np.ndarray,
) -> bool:
    """Accept only finite float32 query replay within the fixed NDC epsilon."""
    left = np.asarray(reconstructed)
    right = np.asarray(cached)
    return bool(
        left.dtype == np.float32
        and right.dtype == np.float32
        and left.shape == right.shape
        and np.isfinite(left).all()
        and np.isfinite(right).all()
        and np.allclose(
            left,
            right,
            rtol=0.0,
            atol=FEATURE_QUERY_RECONSTRUCTION_ATOL,
        )
    )

_LEGACY_MINIMAL_SS_RESUME_KEYS = frozenset(
    {
        "version",
        "pair_index_schema",
        "ordered_pair_index_identity",
        "records_sha256",
        "split",
        "condition_image_mode",
        "verify_pair_sha256",
        "online_dino_runtime_identity_sha256",
        "conditioning_contract_sha256",
        "augmentation_contract_sha256",
        "dataset_length",
        "prefetch_data",
        "exact_resume_policy",
    }
)
_CURRENT_MINIMAL_SS_RESUME_ADDITIONS = frozenset(
    {
        "synthetic_occlusion",
        "synthetic_visible_voxel_size_m",
        "load_ss_latent",
        "raw_root",
    }
)
_MINIMAL_EXACT_DEPTH_RESUME_KEYS = frozenset(
    {
        "version",
        "parent",
        "exact_depth_source",
        "exact_depth_manifest_sha256",
        "verify_exact_depth_pair_sha256",
        "exact_depth_floor",
        "exact_depth_schema_version",
        "simulation_relation_index",
    }
)
_LEGACY_PAIR_SHARD_IDENTITY_KEYS = frozenset(
    {
        "path",
        "sha256",
        "bytes",
        "row_count",
        "selected_row_count",
    }
)
_CURRENT_PAIR_SHARD_IDENTITY_KEYS = frozenset(
    {
        "path",
        "identity_policy",
        "bytes",
        "mtime_ns",
        "row_count",
        "selected_row_count",
    }
)
_LEGACY_RELATION_IDENTITY_KEYS = frozenset(
    {
        "schema_version",
        "sha256",
        "size_bytes",
        "scene_count",
        "relation_row_count",
        "physical_relation_vocabulary",
    }
)
_CURRENT_RELATION_IDENTITY_KEYS = _LEGACY_RELATION_IDENTITY_KEYS | {
    "identity_policy",
    "mtime_ns",
}
COMOB_R16_ARRAY_NAMES = (
    "context_preoccupied_distance_cells",
    "context_preoccupied_instance_id",
    "context_preoccupied_mask",
    "context_preoccupied_normal_local",
    "context_preoccupied_normal_valid",
    "crop_box_pixel_edges",
    "depth_delta_cells",
    "depth_surface_valid_mask",
    "feature_queries_ndc",
    "full_to_crop",
    "in_camera_mask",
    "intrinsics_crop",
    "local_to_world",
    "preoccupied_distance_cells",
    "preoccupied_instance_id",
    "preoccupied_mask",
    "preoccupied_normal_local",
    "preoccupied_normal_valid",
    "sampled_surface_depth",
    "virtual_floor_below_mask",
    "virtual_floor_distance_cells",
    "virtual_floor_normal_local",
    "virtual_floor_occupied_mask",
    "virtual_floor_selected_mask",
    "virtual_floor_surface_mask",
)
_RECORD_KEYS = {
    "schema_version",
    "pair_key",
    "scene_id",
    "target_id",
    "view_index",
    "split",
    "target_instance_label",
    "objects_rendered",
    "visibility",
    "raw",
    "r16",
    "shape_slat",
    "ss_r64_voxel",
    "ss_latent",
    "shared_coordinate_identity",
    "virtual_floor",
}
_ARTIFACT_KEYS = {"path", "sha256", "bytes"}
_MINIMAL_PAIR_KEYS = {
    "pair_key",
    "scene_id",
    "target_id",
    "view_index",
    "split",
    "paths",
}
_MINIMAL_PATH_KEYS = {
    "r16_condition",
    "r16_crop",
    "shape_latent",
    "ss_voxel",
    "ss_latent",
    "exact_depth",
}
_MINIMAL_ARTIFACT_FAMILY = {
    "r16_condition": "r16",
    "r16_crop": "r16",
    "shape_latent": "shape_slat",
    "ss_voxel": "ss_voxel",
    "ss_latent": "ss_latent",
    "exact_depth": "exact_depth",
}
_MINIMAL_ARTIFACT_DIRECTORIES = {
    "r16": "r16",
    "shape_slat": "shape-slat",
    "ss_voxel": "ss-r64-voxel",
    "ss_latent": "ss-8x16x16x16-latent",
    "exact_depth": "exact-depth-sidecar-v1",
}


class ComobStage2SSDatasetError(RuntimeError):
    """Stable failure for a sealed-index, source, camera, or tensor drift."""


class ComobStage2SSReadError(ComobStage2SSDatasetError):
    """Selected artifact remained unreadable after bounded I/O retries."""


def _log_comob_read_event(event: str, **details: Any) -> None:
    """Emit each exceptional read/replacement, including worker provenance."""
    worker = torch.utils.data.get_worker_info()
    context = {
        "rank": os.environ.get("RANK"),
        "worker": None if worker is None else worker.id,
        "pid": os.getpid(),
        **details,
    }
    print(
        f"[COMOB-{event}] {json.dumps(context, sort_keys=True)}",
        file=sys.stderr,
        flush=True,
    )


def _minimal_exact_depth_resume_identity_compatible(
    saved: object,
    current: object,
    *,
    expected_raw_root: str,
) -> bool:
    if not isinstance(saved, Mapping) or not isinstance(current, Mapping):
        return False
    if (
        set(saved) != _MINIMAL_EXACT_DEPTH_RESUME_KEYS
        or set(current) != _MINIMAL_EXACT_DEPTH_RESUME_KEYS
        or saved.get("version") != COMOB_STAGE2_MINIMAL_EXACT_DEPTH_RESUME_SCHEMA
        or current.get("version")
        != COMOB_STAGE2_MINIMAL_EXACT_DEPTH_RESUME_SCHEMA
    ):
        return False

    for key in _MINIMAL_EXACT_DEPTH_RESUME_KEYS - {
        "parent",
        "simulation_relation_index",
    }:
        if saved.get(key) != current.get(key):
            return False

    saved_parent = saved.get("parent")
    current_parent = current.get("parent")
    if not isinstance(saved_parent, Mapping) or not isinstance(
        current_parent, Mapping
    ):
        return False
    if (
        set(saved_parent) != _LEGACY_MINIMAL_SS_RESUME_KEYS
        or set(current_parent)
        != _LEGACY_MINIMAL_SS_RESUME_KEYS
        | _CURRENT_MINIMAL_SS_RESUME_ADDITIONS
    ):
        return False
    for key in _LEGACY_MINIMAL_SS_RESUME_KEYS - {
        "ordered_pair_index_identity",
        "records_sha256",
    }:
        if saved_parent.get(key) != current_parent.get(key):
            return False

    saved_shards = saved_parent.get("ordered_pair_index_identity")
    current_shards = current_parent.get("ordered_pair_index_identity")
    if (
        not isinstance(saved_shards, list)
        or not isinstance(current_shards, list)
        or not saved_shards
        or len(saved_shards) != len(current_shards)
    ):
        return False
    for saved_shard, current_shard in zip(saved_shards, current_shards):
        if (
            not isinstance(saved_shard, Mapping)
            or not isinstance(current_shard, Mapping)
            or set(saved_shard) != _LEGACY_PAIR_SHARD_IDENTITY_KEYS
            or set(current_shard) != _CURRENT_PAIR_SHARD_IDENTITY_KEYS
            or not _is_sha256(saved_shard.get("sha256"))
            or current_shard.get("identity_policy")
            != "stat-only-squashfs-v1"
            or isinstance(current_shard.get("mtime_ns"), bool)
            or not isinstance(current_shard.get("mtime_ns"), int)
            or current_shard["mtime_ns"] < 0
        ):
            return False
        for key in ("path", "bytes", "row_count", "selected_row_count"):
            if saved_shard.get(key) != current_shard.get(key):
                return False

    records_payload_saved = {
        "schema_version": COMOB_MINIMAL_PAIR_INDEX_SCHEMA,
        "ordered_shards": saved_shards,
    }
    records_payload_current = {
        "schema_version": COMOB_MINIMAL_PAIR_INDEX_SCHEMA,
        "ordered_shards": current_shards,
    }
    if (
        saved_parent.get("records_sha256")
        != sha256_canonical_json(records_payload_saved)
        or current_parent.get("records_sha256")
        != sha256_canonical_json(records_payload_current)
    ):
        return False

    synthetic = current_parent.get("synthetic_occlusion")
    if (
        not isinstance(synthetic, Mapping)
        or synthetic.get("enabled") is not False
        or current_parent.get("synthetic_visible_voxel_size_m") != 0.1
        or current_parent.get("load_ss_latent") is not True
        or current_parent.get("raw_root") != expected_raw_root
    ):
        return False

    saved_relation = saved.get("simulation_relation_index")
    current_relation = current.get("simulation_relation_index")
    if saved_relation == current_relation:
        return True
    if (
        not isinstance(saved_relation, Mapping)
        or not isinstance(current_relation, Mapping)
        or set(saved_relation) != _LEGACY_RELATION_IDENTITY_KEYS
        or set(current_relation) != _CURRENT_RELATION_IDENTITY_KEYS
        or not _is_sha256(saved_relation.get("sha256"))
        or current_relation.get("identity_policy")
        != "optional-sha256-plus-stat-v1"
        or isinstance(current_relation.get("mtime_ns"), bool)
        or not isinstance(current_relation.get("mtime_ns"), int)
        or current_relation["mtime_ns"] < 0
    ):
        return False
    return all(
        saved_relation.get(key) == current_relation.get(key)
        for key in _LEGACY_RELATION_IDENTITY_KEYS
    )


@lru_cache(maxsize=8)
def _read_comob_depth_cached(path_text: str) -> np.ndarray:
    """Decode one immutable COMOB EXR once per recent worker/view."""
    value = np.asarray(_decode_depth(Path(path_text)), dtype=np.float32)
    if value.shape != (768, 768) or not np.isfinite(value).all():
        raise ComobStage2SSDatasetError("scene depth must be finite float32 768x768")
    value = np.ascontiguousarray(value)
    value.setflags(write=False)
    return value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _read_json(payload: bytes, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComobStage2SSDatasetError(f"cannot decode {label}") from exc
    if not isinstance(value, dict):
        raise ComobStage2SSDatasetError(f"{label} root is not an object")
    return value


def _read_regular_payload_without_hash(path: Path, *, label: str) -> bytes:
    """Read one selected artifact stably without computing a content digest."""
    identity_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    retryable_errnos = {
        errno.EIO, errno.ESTALE, errno.EINTR, errno.EAGAIN,
        errno.ETIMEDOUT, errno.ENOENT,
    }
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        details: dict[str, Any] = {
            "path": str(path), "label": label,
            "attempt": attempt, "max_attempts": max_attempts,
        }
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ComobStage2SSDatasetError(
                    f"{label} is not a regular file: {path}"
                )
            with path.open("rb") as handle:
                before = os.fstat(handle.fileno())
                payload = handle.read()
                after = os.fstat(handle.fileno())
                path_after = path.stat()
            changed_fields = [
                name for name in identity_fields
                if getattr(before, name) != getattr(after, name)
                or getattr(after, name) != getattr(path_after, name)
            ]
            if not changed_fields and payload and len(payload) == after.st_size:
                if attempt > 1:
                    _log_comob_read_event(
                        "READ-RECOVERED", **details, payload_bytes=len(payload)
                    )
                return payload
            details.update(
                reason="unstable_or_incomplete_read",
                changed_fields=changed_fields,
                before={name: getattr(before, name) for name in identity_fields},
                after={name: getattr(after, name) for name in identity_fields},
                path_after={
                    name: getattr(path_after, name) for name in identity_fields
                },
                payload_bytes=len(payload),
            )
        except OSError as exc:
            if exc.errno not in retryable_errnos:
                raise
            details.update(reason="io_error", errno=exc.errno, error=str(exc))
        _log_comob_read_event(
            "READ-RETRY" if attempt < max_attempts else "READ-FAILED",
            **details,
        )
        if attempt < max_attempts:
            time.sleep(0.01 * attempt)
    raise ComobStage2SSReadError(
        f"{label} unstable read after {max_attempts} attempts: "
        f"{json.dumps(details, sort_keys=True)}"
    )


def _safe_relative(value: object, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ComobStage2SSDatasetError(f"invalid {label}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ComobStage2SSDatasetError(f"unsafe {label}: {value!r}")
    return path


def _safe_join(root: Path, relative: object, *, label: str) -> Path:
    rel = _safe_relative(relative, label=label)
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ComobStage2SSDatasetError(
                f"{label} contains a symlink component: {rel}"
            )
    try:
        path = (root / Path(*rel.parts)).resolve(strict=True)
        path.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ComobStage2SSDatasetError(f"{label} escapes its root") from exc
    if path.is_symlink() or not path.is_file():
        raise ComobStage2SSDatasetError(f"{label} is not a regular file")
    return path


def _validate_minimal_pair_row(value: object, *, index: int) -> dict[str, Any]:
    """Validate only the row ABI; never touch a referenced artifact here."""
    if not isinstance(value, dict) or set(value) != _MINIMAL_PAIR_KEYS:
        raise ComobStage2SSDatasetError(
            f"minimal pair-index row schema mismatch at {index}"
        )
    scene_id = value.get("scene_id")
    target_id = value.get("target_id")
    view_index = value.get("view_index")
    split = value.get("split")
    if (
        not isinstance(scene_id, str)
        or not scene_id
        or PurePosixPath(scene_id).name != scene_id
        or not isinstance(target_id, str)
        or not target_id
        or PurePosixPath(target_id).name != target_id
        or isinstance(view_index, bool)
        or not isinstance(view_index, int)
        or view_index < 0
        or split not in ALLOWED_SPLITS
    ):
        raise ComobStage2SSDatasetError(
            f"minimal pair-index row value mismatch at {index}"
        )
    pair_key = f"{scene_id}/{target_id}/{view_index:04d}"
    if value.get("pair_key") != pair_key:
        raise ComobStage2SSDatasetError(
            f"minimal pair-index pair key mismatch at {index}"
        )
    paths = value.get("paths")
    if not isinstance(paths, dict) or set(paths) != _MINIMAL_PATH_KEYS:
        raise ComobStage2SSDatasetError(
            f"minimal pair-index path schema mismatch at {index}"
        )
    object_prefix = f"{scene_id}/{target_id}/objects/{target_id}"
    expected = {
        "r16_condition": (
            f"r16/{object_prefix}/data/{view_index:04d}.npz"
        ),
        "r16_crop": f"r16/{object_prefix}/data/{view_index:04d}.webp",
        "shape_latent": (
            f"shape-slat/{object_prefix}/shape_latent/view{view_index:02d}.npz"
        ),
        "ss_voxel": (
            f"ss-r64-voxel/{object_prefix}/ss_voxel/{view_index:04d}.npz"
        ),
        "ss_latent": (
            "ss-8x16x16x16-latent/"
            f"{object_prefix}/ss_latent/{view_index:04d}.npz"
        ),
        "exact_depth": (
            "exact-depth-sidecar-v1/"
            f"{object_prefix}/exact_depth/{view_index:04d}.npz"
        ),
    }
    for name, expected_path in expected.items():
        _safe_relative(paths.get(name), label=f"minimal {name} path")
        if paths[name] != expected_path:
            raise ComobStage2SSDatasetError(
                f"minimal pair-index canonical path mismatch: {name} at {index}"
            )
    return value


def _artifact_reference(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _ARTIFACT_KEYS:
        raise ComobStage2SSDatasetError(f"{label} artifact schema mismatch")
    if (
        not _is_sha256(value.get("sha256"))
        or isinstance(value.get("bytes"), bool)
        or not isinstance(value.get("bytes"), int)
        or value["bytes"] <= 0
    ):
        raise ComobStage2SSDatasetError(f"{label} artifact identity mismatch")
    _safe_relative(value.get("path"), label=f"{label} path")
    return value


def _raw_artifact_reference(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _ARTIFACT_KEYS:
        raise ComobStage2SSDatasetError(f"{label} artifact schema mismatch")
    if (
        value.get("sha256") is not None
        or isinstance(value.get("bytes"), bool)
        or not isinstance(value.get("bytes"), int)
        or value["bytes"] <= 0
    ):
        raise ComobStage2SSDatasetError(f"{label} raw identity mismatch")
    _safe_relative(value.get("path"), label=f"{label} path")
    return value


def _verified_payload(
    root: Path, reference: object, *, label: str
) -> tuple[bytes, Path]:
    artifact = _artifact_reference(reference, label=label)
    path = _safe_join(root, artifact["path"], label=label)
    snapshot = read_stable_regular_file(path)
    if (
        snapshot.size_bytes != artifact["bytes"]
        or snapshot.sha256 != artifact["sha256"]
    ):
        raise ComobStage2SSDatasetError(f"{label} content drift")
    return snapshot.payload, path


def _raw_payload_without_content_hash(
    root: Path,
    reference: object,
    *,
    label: str,
    allow_stale_declared_size: bool = False,
) -> tuple[bytes, Path]:
    artifact = _raw_artifact_reference(reference, label=label)
    path = _safe_join(root, artifact["path"], label=label)
    payload = _read_regular_payload_without_hash(path, label=label)
    if len(payload) != artifact["bytes"]:
        if not allow_stale_declared_size:
            raise ComobStage2SSDatasetError(
                f"{label} changed while being read: path={path} "
                f"declared_bytes={artifact['bytes']} actual_bytes={len(payload)}"
            )
        warnings.warn(
            f"{label}: accepting stale declared appearance byte size; "
            "stable-read and decoded tensor/visibility checks remain active",
            RuntimeWarning,
            stacklevel=2,
        )
    return payload, path


def _verify_raw_size_only(
    root: Path, reference: object, *, label: str
) -> Path:
    artifact = _raw_artifact_reference(reference, label=label)
    path = _safe_join(root, artifact["path"], label=label)
    if path.stat().st_size != artifact["bytes"]:
        raise ComobStage2SSDatasetError(f"{label} byte drift")
    return path


def resolve_minimal_artifact_path(
    root: Path,
    relative: str,
    artifact_roots: Mapping[str, Path] | None = None,
    *,
    label: str,
) -> Path:
    """Resolve a canonical record path within its explicitly mounted family."""
    parts = PurePosixPath(relative)
    if (
        parts.is_absolute() or ".." in parts.parts or len(parts.parts) < 2
        or parts.as_posix() != relative
    ):
        raise ComobStage2SSDatasetError(f"unsafe {label} path")
    overrides = artifact_roots or {}
    if parts.parts[0] not in overrides:
        return _safe_join(root, relative, label=label)
    return _safe_join(
        Path(overrides[parts.parts[0]]),
        PurePosixPath(*parts.parts[1:]).as_posix(),
        label=label,
    )


def _decode_rgb(payload: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "WEBP":
                raise ValueError("not WEBP")
            value = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        raise ComobStage2SSDatasetError("cannot decode scene RGB") from exc
    if value.shape != (768, 768, 3):
        raise ComobStage2SSDatasetError("scene RGB must be uint8 [768,768,3]")
    return np.ascontiguousarray(value)


def _decode_instance(payload: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "PNG":
                raise ValueError("not PNG")
            value = np.asarray(image).copy()
    except (OSError, ValueError) as exc:
        raise ComobStage2SSDatasetError("cannot decode instance raster") from exc
    if value.shape != (768, 768) or value.dtype.kind not in "iu":
        raise ComobStage2SSDatasetError(
            "instance raster must be integer [768,768]"
        )
    return np.ascontiguousarray(value)


def _decode_target_rgba(
    payload: bytes,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "WEBP" or image.mode != "RGBA":
                raise ValueError("not RGBA WEBP")
            value = np.asarray(image, dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        raise ComobStage2SSDatasetError("cannot decode target RGBA") from exc
    if value.shape != (768, 768, 4):
        raise ComobStage2SSDatasetError(
            "target RGBA must be uint8 [768,768,4]"
        )
    alpha = np.ascontiguousarray(value[..., 3])
    return (
        np.ascontiguousarray(value[..., :3]),
        alpha,
        np.ascontiguousarray(alpha > 127),
    )


def _decode_npz(
    payload: bytes, *, expected: Sequence[str], label: str
) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if tuple(sorted(archive.files)) != tuple(sorted(expected)):
                raise ComobStage2SSDatasetError(f"{label} array schema mismatch")
            return {
                name: np.array(archive[name], copy=True, order="C")
                for name in archive.files
            }
    except (OSError, ValueError) as exc:
        raise ComobStage2SSDatasetError(f"cannot decode {label}") from exc


def _validate_exact_depth_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    source_visible_pixel_count: int,
) -> ExactSurfaceField:
    """Validate the sidecar ABI before exposing any tensor to the model."""
    valid_u8 = np.asarray(arrays["exact_depth_valid_mask"])
    offsets = np.asarray(arrays["surface_offset_cells"])
    rays = np.asarray(arrays["ray_direction_local"])
    points = np.asarray(arrays["surface_point_local"])
    source_ids = np.asarray(arrays["source_pixel_id"])
    if (
        valid_u8.dtype != np.uint8
        or valid_u8.shape != (FIXED_GRID_TOKEN_COUNT,)
        or not np.isin(valid_u8, [0, 1]).all()
        or offsets.dtype != np.float32
        or offsets.shape != (FIXED_GRID_TOKEN_COUNT, 3)
        or rays.dtype != np.float32
        or rays.shape != (FIXED_GRID_TOKEN_COUNT, 3)
        or points.dtype != np.float32
        or points.shape != (FIXED_GRID_TOKEN_COUNT, 3)
        or source_ids.dtype != np.int64
        or source_ids.shape != (FIXED_GRID_TOKEN_COUNT,)
        or not np.isfinite(offsets).all()
        or not np.isfinite(rays).all()
        or not np.isfinite(points).all()
    ):
        raise ComobStage2SSDatasetError("exact-depth array contract mismatch")
    valid = valid_u8.astype(np.bool_)
    if (
        np.any(offsets[~valid] != 0)
        or np.any(rays[~valid] != 0)
        or np.any(points[~valid] != 0)
        or np.any(source_ids[~valid] != -1)
        or np.any(np.abs(offsets[valid]) > 0.500001)
        or np.any(source_ids[valid] < 0)
        or np.any(source_ids[valid] >= 768 * 768)
    ):
        raise ComobStage2SSDatasetError("exact-depth valid/invalid cell drift")
    if valid.any():
        norms = np.linalg.norm(rays[valid], axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=2.0e-6):
            raise ComobStage2SSDatasetError("exact-depth rays are not unit")
        axis = np.linspace(-0.5, 0.5, 16, dtype=np.float64)
        centers = np.stack(
            np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        reconstructed = centers + offsets.astype(np.float64) / 15.0
        if not np.allclose(
            reconstructed[valid],
            points[valid].astype(np.float64),
            rtol=0.0,
            atol=2.0e-8,
        ):
            raise ComobStage2SSDatasetError(
                "exact-depth surface point/offset reconstruction drift"
            )
    if (
        isinstance(source_visible_pixel_count, bool)
        or not isinstance(source_visible_pixel_count, int)
        or source_visible_pixel_count < 0
    ):
        raise ComobStage2SSDatasetError(
            "exact-depth source visible pixel count is invalid"
        )
    return ExactSurfaceField(
        depth_valid_mask=np.ascontiguousarray(valid),
        surface_offset_cells=np.ascontiguousarray(offsets),
        ray_direction_local=np.ascontiguousarray(rays),
        source_pixel_id=np.ascontiguousarray(source_ids),
        surface_point_local=np.ascontiguousarray(points),
        source_visible_pixel_count=source_visible_pixel_count,
    )


def _validate_record(value: object, *, index: int) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _RECORD_KEYS:
        raise ComobStage2SSDatasetError(f"record schema mismatch at {index}")
    if (
        value.get("schema_version") != COMOB_SS_RECORD_SCHEMA
        or not isinstance(value.get("pair_key"), str)
        or not value["pair_key"]
        or not isinstance(value.get("scene_id"), str)
        or not value["scene_id"]
        or not isinstance(value.get("target_id"), str)
        or not value["target_id"]
        or isinstance(value.get("view_index"), bool)
        or not isinstance(value.get("view_index"), int)
        or value["view_index"] < 0
        or value["view_index"] >= 8
        or value.get("split") not in {*ALLOWED_SPLITS, None}
        or isinstance(value.get("target_instance_label"), bool)
        or not isinstance(value.get("target_instance_label"), int)
        or value["target_instance_label"] <= 0
    ):
        raise ComobStage2SSDatasetError(f"record value mismatch at {index}")
    expected_key = (
        f"{value['scene_id']}/{value['target_id']}/{value['view_index']:04d}"
    )
    objects = value.get("objects_rendered")
    if (
        value["pair_key"] != expected_key
        or not isinstance(objects, list)
        or not objects
        or len(objects) != len(set(objects))
        or value["target_id"] not in objects
        or objects.index(value["target_id"]) + 1
        != value["target_instance_label"]
    ):
        raise ComobStage2SSDatasetError(f"record target join mismatch at {index}")
    raw = value.get("raw")
    r16 = value.get("r16")
    if not isinstance(raw, dict) or set(raw) != {
        "camera",
        "scene_depth",
        "scene_instance",
        "scene_rgb",
        "target_rgba",
    }:
        raise ComobStage2SSDatasetError(f"raw record mismatch at {index}")
    if not isinstance(r16, dict) or set(r16) != {
        "condition",
        "condition_metadata",
        "target_crop",
        "object_manifest",
    }:
        raise ComobStage2SSDatasetError(f"R16 record mismatch at {index}")
    _artifact_reference(raw["camera"], label="raw.camera")
    for name in ("scene_depth", "scene_instance", "scene_rgb", "target_rgba"):
        _raw_artifact_reference(raw[name], label=f"raw.{name}")
    for name, artifact in (
        *((f"r16.{name}", item) for name, item in r16.items()),
        ("shape_slat", value.get("shape_slat")),
        ("ss_r64_voxel", value.get("ss_r64_voxel")),
        ("ss_latent", value.get("ss_latent")),
    ):
        _artifact_reference(artifact, label=name)
    visibility = value.get("visibility")
    if (
        not isinstance(visibility, dict)
        or visibility.get("visible_outside_amodal_pixels") != 0
        or not isinstance(visibility.get("visible_pixels"), int)
        or visibility["visible_pixels"] < 64
        or not isinstance(visibility.get("amodal_pixels"), int)
        or visibility["amodal_pixels"] < visibility["visible_pixels"]
    ):
        raise ComobStage2SSDatasetError(f"visibility record mismatch at {index}")
    shared = value.get("shared_coordinate_identity")
    if (
        not isinstance(shared, dict)
        or shared.get("rows_exactly_equal") is not True
        or shared.get("independent_ss_mesh_voxelization") is not False
    ):
        raise ComobStage2SSDatasetError(
            f"shared-coordinate record mismatch at {index}"
        )
    if not isinstance(value.get("virtual_floor"), dict) or not np.isfinite(
        value["virtual_floor"].get("floor_z_render", np.nan)
    ):
        raise ComobStage2SSDatasetError(f"virtual-floor record mismatch at {index}")
    return value


class ComobStage2SparseStructureDataset(Dataset):
    """Load sealed COMOB SS targets and form synchronized DINO inputs on CPU."""

    dataset_name = COMOB_STAGE2_SS_DATASET_NAME
    requires_exact_unprefetched_resume = True
    allows_strict_native_resume_after_topology_migration = True

    def __init__(
        self,
        root: str | Path,
        *,
        expected_manifest_sha256: str | None = None,
        pair_index_path: (
            str | Path | Sequence[str | Path] | None
        ) = None,
        online_dino_runtime_identity: Mapping[str, object],
        condition_image_mode: str,
        split: str | None = "train",
        allow_deferred_split_for_smoke: bool = False,
        augmentation_enabled: bool = False,
        augmentation_probability_numerator: int = 0,
        augmentation_probability_denominator: int = 1,
        augmentation_launch_seed: int = 0,
        verify_pair_sha256: bool = False,
        synthetic_occlusion: Mapping[str, Any] | None = None,
        load_ss_latent: bool = True,
        synthetic_visible_voxel_size_m: float = 0.1,
        raw_root_override: str | Path | None = None,
        artifact_run_roots: Mapping[str, str | Path] | None = None,
        allow_stale_appearance_size_metadata: bool = True,
        artifact_roots: Mapping[str, str | Path] | None = None,
    ) -> None:
        super().__init__()
        self.root = Path(root).expanduser().resolve(strict=True)
        self._minimal_pair_mode = pair_index_path is not None
        if not isinstance(allow_stale_appearance_size_metadata, bool):
            raise ValueError("allow_stale_appearance_size_metadata must be bool")
        self.allow_stale_appearance_size_metadata = (
            allow_stale_appearance_size_metadata
        )
        self.artifact_roots = {}
        if artifact_roots is not None:
            if not self._minimal_pair_mode or not isinstance(artifact_roots, Mapping):
                raise ValueError("artifact_roots requires minimal-pair mode and a mapping")
            allowed = {
                "r16", "shape-slat", "ss-r64-voxel",
                "ss-8x16x16x16-latent", "exact-depth-sidecar-v1",
            }
            if not set(artifact_roots).issubset(allowed):
                raise ValueError("unknown artifact_roots family")
            for family, value in artifact_roots.items():
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = self.root / path
                if path.is_symlink():
                    raise ValueError("artifact root cannot be a symlink")
                resolved = path.resolve(strict=True)
                if not resolved.is_dir():
                    raise ValueError("artifact root must be a directory")
                self.artifact_roots[family] = resolved
        if self._minimal_pair_mode:
            if expected_manifest_sha256 is not None and not _is_sha256(
                expected_manifest_sha256
            ):
                raise ValueError(
                    "optional expected_manifest_sha256 must be lowercase SHA-256"
                )
        elif not _is_sha256(expected_manifest_sha256):
            raise ValueError(
                "legacy joined-index mode requires expected_manifest_sha256"
            )
        if condition_image_mode not in {"complete", "partial"}:
            raise ValueError("condition_image_mode must be complete or partial")
        if split not in {*ALLOWED_SPLITS, None}:
            raise ValueError("split is not a supported scene-level split")
        if not isinstance(allow_deferred_split_for_smoke, bool):
            raise ValueError("allow_deferred_split_for_smoke must be bool")
        if split is None and not allow_deferred_split_for_smoke:
            raise ValueError("split=None is restricted to explicit smoke mode")
        if not isinstance(verify_pair_sha256, bool):
            raise ValueError("verify_pair_sha256 must be bool")
        if not isinstance(load_ss_latent, bool):
            raise ValueError("load_ss_latent must be bool")
        if (
            isinstance(synthetic_visible_voxel_size_m, bool)
            or not isinstance(synthetic_visible_voxel_size_m, (int, float))
            or not np.isfinite(synthetic_visible_voxel_size_m)
            or float(synthetic_visible_voxel_size_m) <= 0.0
        ):
            raise ValueError(
                "synthetic_visible_voxel_size_m must be finite and positive"
            )
        if condition_image_mode == "complete" and augmentation_enabled:
            raise ValueError("synthetic mask augmentation is partial-only")
        self.condition_image_mode = condition_image_mode
        self.split = split
        self.allow_deferred_split_for_smoke = allow_deferred_split_for_smoke
        self.verify_pair_sha256 = (
            verify_pair_sha256 if self._minimal_pair_mode else True
        )
        self.load_ss_latent = load_ss_latent
        self.raw_root_override = (
            None
            if raw_root_override is None
            else Path(raw_root_override).expanduser()
        )
        if artifact_run_roots is None:
            artifact_run_roots = {}
        if not isinstance(artifact_run_roots, Mapping):
            raise ValueError("artifact_run_roots must be a mapping")
        unknown_artifact_roots = set(artifact_run_roots).difference(
            _MINIMAL_ARTIFACT_DIRECTORIES
        )
        if unknown_artifact_roots:
            raise ValueError(
                "artifact_run_roots has unsupported families: "
                f"{sorted(unknown_artifact_roots)}"
            )
        if artifact_run_roots and not self._minimal_pair_mode:
            raise ValueError(
                "artifact_run_roots is supported only with a minimal pair index"
            )
        self.artifact_run_roots: dict[str, Path] = {}
        for family, raw_path in artifact_run_roots.items():
            path = Path(raw_path).expanduser()
            if path.is_symlink():
                raise ValueError(
                    f"artifact_run_roots[{family}] cannot be a symlink"
                )
            resolved = path.resolve(strict=True)
            if not resolved.is_dir():
                raise ValueError(
                    f"artifact_run_roots[{family}] must be a directory"
                )
            self.artifact_run_roots[str(family)] = resolved
            directory = _MINIMAL_ARTIFACT_DIRECTORIES[family]
            family_root = (resolved / directory).resolve(strict=True)
            existing = self.artifact_roots.get(directory)
            if existing is not None and existing != family_root:
                raise ValueError(f"artifact roots disagree for {family}")
            self.artifact_roots[directory] = family_root
        self.synthetic_occlusion_spec = SyntheticOcclusionSpec.from_mapping(
            synthetic_occlusion
        )
        self.synthetic_visible_voxel_size_m = float(
            synthetic_visible_voxel_size_m
        )
        self._synthetic_mesh_cache: OrderedDict[
            str, tuple[np.ndarray, str]
        ] = OrderedDict()
        self.augmentation = augmentation_contract(
            enabled=augmentation_enabled,
            probability_numerator=augmentation_probability_numerator,
            probability_denominator=augmentation_probability_denominator,
            launch_seed=augmentation_launch_seed,
        )
        self.augmentation_sha256 = sha256_canonical_json(self.augmentation)
        self.conditioning_identity = conditioning_contract()
        self.conditioning_sha256 = sha256_canonical_json(
            self.conditioning_identity
        )
        self.online_dino_runtime_identity = dict(online_dino_runtime_identity)
        self.online_dino_sha256 = sha256_canonical_json(
            self.online_dino_runtime_identity
        )

        if self._minimal_pair_mode:
            assert pair_index_path is not None
            self._initialize_minimal_pair_index(pair_index_path)
            self._camera_cache: dict[str, dict[str, Any]] = {}
            return

        manifest_snapshot = read_stable_regular_file(self.root / "manifest.json")
        if manifest_snapshot.sha256 != expected_manifest_sha256:
            raise ComobStage2SSDatasetError(
                "index manifest differs from caller-pinned SHA"
            )
        manifest = _read_json(manifest_snapshot.payload, label="index manifest")
        if (
            manifest.get("schema_version") != COMOB_SS_INDEX_SCHEMA
            or manifest.get("record_schema_version") != COMOB_SS_RECORD_SCHEMA
            or manifest.get("complete") is not True
            or manifest.get("dino_mode") != "on-the-fly"
            or manifest.get("static_dino_cache_required") is not False
            or manifest.get("raw_source_payload_identity_policy")
            != RAW_SOURCE_PAYLOAD_IDENTITY_POLICY
            or manifest.get("nearest_surface_field_required") is not False
            or manifest.get("all_targets_are_real_objects") is not True
            or manifest.get("all_shape_ss_coordinate_rows_equal") is not True
            or manifest.get("independent_ss_mesh_voxelization") is not False
            or manifest.get("normalization_after_r16") != "none"
        ):
            raise ComobStage2SSDatasetError("index manifest contract mismatch")
        if manifest.get("training_ready") is not True:
            if not allow_deferred_split_for_smoke or split is not None:
                raise ComobStage2SSDatasetError(
                    "index is not training-ready; only split=None explicit smoke is allowed"
                )
        elif split is None:
            raise ComobStage2SSDatasetError(
                "a training-ready index must be opened with an explicit split"
            )
        roots = manifest.get("roots")
        if not isinstance(roots, dict) or set(roots) != {
            "raw",
            "r16",
            "shape_slat",
            "ss_voxel",
            "ss_latent",
        }:
            raise ComobStage2SSDatasetError("index root table mismatch")
        self.roots = {}
        for name, raw_path in roots.items():
            if not isinstance(raw_path, str) or not raw_path:
                raise ComobStage2SSDatasetError(f"invalid root: {name}")
            path = Path(raw_path).expanduser()
            if path.is_symlink():
                raise ComobStage2SSDatasetError(f"root cannot be symlink: {name}")
            resolved = path.resolve(strict=True)
            if not resolved.is_dir():
                raise ComobStage2SSDatasetError(f"root is not directory: {name}")
            self.roots[name] = resolved
        identities = manifest.get("stage_identities")
        if not isinstance(identities, dict):
            raise ComobStage2SSDatasetError("stage identities are absent")
        for name in ("raw", "r16", "shape_slat", "ss_voxel", "ss_latent"):
            value = identities.get(name)
            if (
                not isinstance(value, dict)
                or not _is_sha256(value.get("sha256"))
                or not isinstance(value.get("bytes"), int)
            ):
                raise ComobStage2SSDatasetError(f"stage identity mismatch: {name}")
            snapshot = read_stable_regular_file(self.roots[name] / "manifest.json")
            if (
                snapshot.sha256 != value["sha256"]
                or snapshot.size_bytes != value["bytes"]
            ):
                raise ComobStage2SSDatasetError(f"stage manifest drift: {name}")

        record_ref = manifest.get("records")
        if not isinstance(record_ref, dict) or set(record_ref) != {
            "path",
            "sha256",
            "bytes",
            "record_count",
        }:
            raise ComobStage2SSDatasetError("records reference mismatch")
        record_path = _safe_join(
            self.root, record_ref["path"], label="records JSONL"
        )
        record_snapshot = read_stable_regular_file(record_path)
        if (
            record_snapshot.sha256 != record_ref.get("sha256")
            or record_snapshot.size_bytes != record_ref.get("bytes")
            or not record_snapshot.payload.endswith(b"\n")
        ):
            raise ComobStage2SSDatasetError("records JSONL content drift")
        all_records = []
        seen = set()
        for index, line in enumerate(record_snapshot.payload.splitlines()):
            record = _validate_record(
                _read_json(line, label=f"record:{index}"), index=index
            )
            if record["pair_key"] in seen:
                raise ComobStage2SSDatasetError("duplicate pair key")
            seen.add(record["pair_key"])
            all_records.append(record)
        if (
            len(all_records) != record_ref.get("record_count")
            or len(all_records) != manifest.get("pair_count")
        ):
            raise ComobStage2SSDatasetError("record count mismatch")
        records = (
            all_records
            if split is None
            else [record for record in all_records if record["split"] == split]
        )
        if not records:
            raise ComobStage2SSDatasetError("selected split contains no pairs")
        self.manifest = manifest
        self.records = tuple(records)
        self.manifest_sha256 = manifest_snapshot.sha256
        self.records_sha256 = record_snapshot.sha256
        self.header = {
            "dino_identity": dict(self.online_dino_runtime_identity),
            "comob_ss_index_manifest_sha256": self.manifest_sha256,
            "comob_condition_image_mode": self.condition_image_mode,
        }
        self._camera_cache: dict[str, dict[str, Any]] = {}

    def _initialize_minimal_pair_index(
        self, pair_index_path: str | Path | Sequence[str | Path]
    ) -> None:
        """Index JSONL byte offsets without joining or opening corpus items."""
        if isinstance(pair_index_path, (str, Path)):
            raw_paths: list[str | Path] = [pair_index_path]
        elif isinstance(pair_index_path, Sequence):
            raw_paths = list(pair_index_path)
        else:
            raise ValueError("pair_index_path must be a path or path sequence")
        if not raw_paths:
            raise ValueError("pair_index_path sequence cannot be empty")

        index_paths = []
        for raw_path in raw_paths:
            if not isinstance(raw_path, (str, Path)):
                raise ValueError("every pair_index_path entry must be a path")
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                path = self.root / path
            if path.is_symlink():
                raise ComobStage2SSDatasetError(
                    "minimal pair-index cannot be a symlink"
                )
            resolved = path.resolve(strict=True)
            if not resolved.is_file():
                raise ComobStage2SSDatasetError(
                    "minimal pair-index is not a regular file"
                )
            index_paths.append(resolved)
        if len(index_paths) != len(set(index_paths)):
            raise ValueError("pair_index_path contains a duplicate shard")

        offsets_by_shard: list[array] = []
        cumulative_ends = []
        identities = []
        stat_identities = []
        selected_count = 0
        total_count = 0
        for shard_index, path in enumerate(index_paths):
            before = path.stat()
            offsets = array("Q", [0])
            byte_position = 0
            last_byte = b""
            with path.open("rb") as handle:
                while chunk := handle.read(8 * 1024 * 1024):
                    last_byte = chunk[-1:]
                    search_from = 0
                    while True:
                        newline = chunk.find(b"\n", search_from)
                        if newline < 0:
                            break
                        offsets.append(byte_position + newline + 1)
                        search_from = newline + 1
                    byte_position += len(chunk)
                if not last_byte or last_byte != b"\n":
                    raise ComobStage2SSDatasetError(
                        f"minimal pair-index shard {shard_index} is empty or "
                        "not newline terminated"
                    )
                offsets.pop()
                handle.seek(0)
                first_row = _validate_minimal_pair_row(
                    _read_json(
                        handle.readline(),
                        label=f"minimal pair-index shard {shard_index} first row",
                    ),
                    index=total_count,
                )
            shard_rows = len(offsets)
            if self.split is not None and first_row["split"] != self.split:
                raise ComobStage2SSDatasetError(
                    f"minimal pair-index shard {shard_index} does not match "
                    "the requested split"
                )
            after = path.stat()
            stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
            if any(
                getattr(before, name) != getattr(after, name)
                for name in stable_fields
            ):
                raise ComobStage2SSDatasetError(
                    f"minimal pair-index shard changed while scanning: {path}"
                )
            selected_count += shard_rows
            cumulative_ends.append(selected_count)
            offsets_by_shard.append(offsets)
            identities.append(
                {
                    "path": str(path),
                    "identity_policy": "stat-only-squashfs-v1",
                    "bytes": after.st_size,
                    "mtime_ns": after.st_mtime_ns,
                    "row_count": shard_rows,
                    "selected_row_count": shard_rows,
                }
            )
            stat_identities.append(
                (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                )
            )
            total_count += shard_rows
        if selected_count == 0:
            raise ComobStage2SSDatasetError(
                "minimal pair-index contains no rows for the requested split"
            )

        artifact_run_roots = {
            family: self.artifact_run_roots.get(family, self.root)
            for family in _MINIMAL_ARTIFACT_DIRECTORIES
        }
        r16_root = self._artifact_root("r16").resolve(strict=True)
        r16_manifest_path = r16_root / "manifest.json"
        r16_manifest = _read_json(
            _read_regular_payload_without_hash(
                r16_manifest_path, label="minimal R16 manifest"
            ),
            label="minimal R16 manifest",
        )
        if (
            r16_manifest.get("schema_version")
            != "pixal3d-comob-compact-r16-run-v1"
            or r16_manifest.get("complete") is not True
            or not isinstance(r16_manifest.get("source_corpus_root"), str)
        ):
            raise ComobStage2SSDatasetError(
                "minimal pair-index R16 source contract mismatch"
            )
        roots = {
            "raw": (
                Path(r16_manifest["source_corpus_root"])
                if self.raw_root_override is None
                else self.raw_root_override
            ),
            "r16": self._artifact_root("r16"),
            "shape_slat": self._artifact_root("shape-slat"),
            "ss_voxel": self._artifact_root("ss-r64-voxel"),
            "ss_latent": self._artifact_root("ss-8x16x16x16-latent"),
        }
        if getattr(self, "online_geometry_only", False):
            if self.load_ss_latent:
                raise ValueError("geometry-only input cannot load a cached latent")
            roots.pop("ss_latent")
            roots.pop("shape_slat")
        self.roots = {}
        for name, path in roots.items():
            expanded = path.expanduser()
            if expanded.is_symlink():
                raise ComobStage2SSDatasetError(
                    f"minimal pair-index root cannot be symlink: {name}"
                )
            resolved = expanded.resolve(strict=True)
            if not resolved.is_dir():
                raise ComobStage2SSDatasetError(
                    f"minimal pair-index root is not directory: {name}"
                )
            self.roots[name] = resolved
        self._minimal_artifact_run_roots = artifact_run_roots

        self._minimal_index_paths = tuple(index_paths)
        self._minimal_index_offsets = tuple(offsets_by_shard)
        self._minimal_index_cumulative_ends = tuple(cumulative_ends)
        self._minimal_index_handles: dict[int, Any] = {}
        self._minimal_index_handle_pid = os.getpid()
        self._minimal_pair_index_identities = tuple(identities)
        self._minimal_index_stat_identities = tuple(stat_identities)
        self._minimal_total_row_count = total_count
        self.manifest = {
            "schema_version": COMOB_MINIMAL_PAIR_INDEX_SCHEMA,
            "pair_count": selected_count,
            "total_row_count": total_count,
        }
        self.manifest_sha256 = None
        self.records_sha256 = sha256_canonical_json(
            {
                "schema_version": COMOB_MINIMAL_PAIR_INDEX_SCHEMA,
                "ordered_shards": identities,
            }
        )
        self.header = {
            "dino_identity": dict(self.online_dino_runtime_identity),
            "comob_pair_index_schema": COMOB_MINIMAL_PAIR_INDEX_SCHEMA,
            "comob_pair_index_sha256": self.records_sha256,
            "comob_pair_index_shards": len(index_paths),
            "comob_condition_image_mode": self.condition_image_mode,
        }

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_camera_cache"] = {}
        state["_synthetic_mesh_cache"] = OrderedDict()
        state["_minimal_index_handles"] = {}
        state["_minimal_index_handle_pid"] = None
        return state

    def close(self) -> None:
        """Close JSONL shard handles opened lazily by this worker."""
        handles = getattr(self, "_minimal_index_handles", {})
        for handle in handles.values():
            if not handle.closed:
                handle.close()
        handles.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        if self._minimal_pair_mode:
            return self._minimal_index_cumulative_ends[-1]
        return len(self.records)

    @property
    def resume_identity(self) -> dict[str, Any]:
        if self._minimal_pair_mode:
            identity = {
                "version": COMOB_STAGE2_MINIMAL_SS_RESUME_SCHEMA,
                "pair_index_schema": COMOB_MINIMAL_PAIR_INDEX_SCHEMA,
                "ordered_pair_index_identity": list(
                    self._minimal_pair_index_identities
                ),
                "records_sha256": self.records_sha256,
                "split": self.split,
                "condition_image_mode": self.condition_image_mode,
                "verify_pair_sha256": self.verify_pair_sha256,
                "online_dino_runtime_identity_sha256": self.online_dino_sha256,
                "conditioning_contract_sha256": self.conditioning_sha256,
                "augmentation_contract_sha256": self.augmentation_sha256,
                "synthetic_occlusion": self.synthetic_occlusion_spec.to_dict(),
                "synthetic_visible_voxel_size_m": (
                    self.synthetic_visible_voxel_size_m
                ),
                "load_ss_latent": self.load_ss_latent,
                "raw_root": str(self.roots["raw"]),
                "dataset_length": len(self),
                "prefetch_data": False,
                "exact_resume_policy": "unprefetched-minimal-pair-index-v1",
            }
            if self.artifact_run_roots:
                identity["artifact_run_roots"] = {
                    family: str(path)
                    for family, path in sorted(
                        self.artifact_run_roots.items()
                    )
                }
            return identity
        return {
            "version": COMOB_STAGE2_SS_RESUME_SCHEMA,
            "manifest_sha256": self.manifest_sha256,
            "records_sha256": self.records_sha256,
            "split": self.split,
            "condition_image_mode": self.condition_image_mode,
            "online_dino_runtime_identity_sha256": self.online_dino_sha256,
            "conditioning_contract_sha256": self.conditioning_sha256,
            "augmentation_contract_sha256": self.augmentation_sha256,
            "synthetic_occlusion": self.synthetic_occlusion_spec.to_dict(),
            "synthetic_visible_voxel_size_m": (
                self.synthetic_visible_voxel_size_m
            ),
            "load_ss_latent": self.load_ss_latent,
            "dataset_length": len(self),
            "prefetch_data": False,
            "exact_resume_policy": "unprefetched-static-pair-v1",
        }

    def _minimal_row_at(self, index: int) -> dict[str, Any]:
        shard_index = bisect_right(
            self._minimal_index_cumulative_ends, index
        )
        previous_end = (
            0
            if shard_index == 0
            else self._minimal_index_cumulative_ends[shard_index - 1]
        )
        local_index = index - previous_end
        worker_pid = os.getpid()
        spawn_rehydration = self._minimal_index_handle_pid is None
        if self._minimal_index_handle_pid != worker_pid:
            self.close()
            self._minimal_index_handle_pid = worker_pid
        path = self._minimal_index_paths[shard_index]
        expected_identity = self._minimal_index_stat_identities[shard_index]
        observed_identities = []
        current_identity = None
        for attempt in range(3):
            shard_stat = path.stat()
            current_identity = (
                shard_stat.st_dev,
                shard_stat.st_ino,
                shard_stat.st_size,
                shard_stat.st_mtime_ns,
            )
            observed_identities.append(current_identity)
            if current_identity == expected_identity:
                break
            if (
                spawn_rehydration
                and current_identity[2:] == expected_identity[2:]
            ):
                identities = list(self._minimal_index_stat_identities)
                identities[shard_index] = current_identity
                self._minimal_index_stat_identities = tuple(identities)
                expected_identity = current_identity
                break
            if attempt < 2:
                time.sleep(0.01)
        if current_identity != expected_identity:
            raise ComobStage2SSDatasetError(
                "minimal pair-index shard changed after initialization: "
                f"path={path} expected={expected_identity!r} "
                f"observed={observed_identities!r}"
            )
        handle = self._minimal_index_handles.get(shard_index)
        if handle is None or handle.closed:
            handle = self._minimal_index_paths[shard_index].open("rb")
            self._minimal_index_handles[shard_index] = handle
        handle.seek(self._minimal_index_offsets[shard_index][local_index])
        line = handle.readline()
        if not line.endswith(b"\n"):
            raise ComobStage2SSDatasetError(
                "minimal pair-index row changed after initialization"
            )
        row = _validate_minimal_pair_row(
            _read_json(line, label=f"minimal pair-index item {index}"),
            index=index,
        )
        if self.split is not None and row["split"] != self.split:
            raise ComobStage2SSDatasetError(
                "minimal pair-index offset no longer selects the requested split"
            )
        return row

    def _record_at(self, index: int) -> dict[str, Any]:
        if self._minimal_pair_mode:
            return self._materialize_minimal_record(
                self._minimal_row_at(index), index=index
            )
        return self.records[index]

    def _artifact_root(self, family: str) -> Path:
        """Resolve an explicitly relocated artifact family, or its old root."""
        return getattr(self, "artifact_roots", {}).get(family, self.root / family)

    def _relocated_artifact_path(self, relative: str, *, label: str) -> Path:
        return resolve_minimal_artifact_path(
            self.root, relative, getattr(self, "artifact_roots", {}),
            label=label,
        )

    def _minimal_artifact_path(
        self, record: Mapping[str, Any], name: str, *, label: str
    ) -> Path:
        paths = record.get("_minimal_paths")
        if not isinstance(paths, Mapping) or name not in paths:
            raise ComobStage2SSDatasetError(
                f"minimal runtime record lacks path: {name}"
            )
        return self._relocated_artifact_path(paths[name], label=label)

    def _minimal_artifact_payload(
        self,
        record: Mapping[str, Any],
        name: str,
        *,
        label: str,
        expected_sha256: str | None = None,
    ) -> tuple[bytes, Path]:
        path = self._minimal_artifact_path(record, name, label=label)
        payload = _read_regular_payload_without_hash(path, label=label)
        if self.verify_pair_sha256:
            if not _is_sha256(expected_sha256):
                raise ComobStage2SSDatasetError(
                    f"{label} has no item-local SHA for requested verification"
                )
            if hashlib.sha256(payload).hexdigest() != expected_sha256:
                raise ComobStage2SSDatasetError(f"{label} content drift")
        return payload, path

    def _minimal_expected_artifact_sha256(
        self, record: Mapping[str, Any], name: str
    ) -> str:
        """Resolve an optional current-item SHA from its local object manifest."""
        path = self._minimal_artifact_path(
            record, name, label=f"minimal {name} artifact"
        )
        manifest_path = path.parents[1] / "manifest.json"
        manifest = _read_json(
            _read_regular_payload_without_hash(
                manifest_path, label=f"minimal {name} object manifest"
            ),
            label=f"minimal {name} object manifest",
        )
        rows = manifest.get("pairs")
        if not isinstance(rows, list):
            raise ComobStage2SSDatasetError(
                f"minimal {name} object manifest lacks pairs"
            )
        matches = [
            row
            for row in rows
            if isinstance(row, dict)
            and row.get("pair_key") == record["pair_key"]
            and row.get("view_index") == record["view_index"]
        ]
        if len(matches) != 1:
            raise ComobStage2SSDatasetError(
                f"minimal {name} object manifest join mismatch"
            )
        expected = matches[0].get(
            "latent_sha256" if name == "shape_latent" else "npz_sha256"
        )
        if not _is_sha256(expected):
            raise ComobStage2SSDatasetError(
                f"minimal {name} object manifest SHA is invalid"
            )
        return expected

    def _materialize_minimal_record(
        self, row: Mapping[str, Any], *, index: int
    ) -> dict[str, Any]:
        """Join metadata for one selected row, never for the full corpus."""
        scene_id = str(row["scene_id"])
        target_id = str(row["target_id"])
        view_index = int(row["view_index"])
        pair_key = str(row["pair_key"])
        paths = dict(row["paths"])
        condition_path = self._minimal_artifact_path(
            {"_minimal_paths": paths},
            "r16_condition",
            label="minimal R16 condition",
        )
        metadata_path = condition_path.with_suffix(".json")
        metadata = _read_json(
            _read_regular_payload_without_hash(
                metadata_path, label="minimal R16 pair metadata"
            ),
            label="minimal R16 pair metadata",
        )
        if (
            metadata.get("schema_version")
            != "pixal3d-comob-compact-r16-pair-v1"
            or metadata.get("pair_key") != pair_key
            or metadata.get("source_scene_id") != scene_id
            or metadata.get("target_id") != target_id
            or metadata.get("view_index") != view_index
            or metadata.get("intrinsics_scope") != "per-view"
            or not _is_sha256(metadata.get("condition_sha256"))
            or not _is_sha256(metadata.get("crop_sha256"))
        ):
            raise ComobStage2SSDatasetError(
                f"minimal R16 pair metadata mismatch at {index}"
            )
        object_path = condition_path.parents[1] / "object.json"
        object_value = _read_json(
            _read_regular_payload_without_hash(
                object_path, label="minimal R16 object metadata"
            ),
            label="minimal R16 object metadata",
        )
        object_pair = object_value.get("pairs", {}).get(str(view_index))
        target_instance = object_value.get("instance_label")
        if (
            object_value.get("complete") is not True
            or object_value.get("source_scene_id") != scene_id
            or object_value.get("target_id") != target_id
            or object_pair != metadata
            or isinstance(target_instance, bool)
            or not isinstance(target_instance, int)
            or target_instance <= 0
        ):
            raise ComobStage2SSDatasetError(
                f"minimal R16 object join mismatch at {index}"
            )

        raw_artifacts = metadata.get("source_artifacts")
        if not isinstance(raw_artifacts, dict) or set(raw_artifacts) != {
            "scene_depth",
            "scene_instance",
            "scene_rgb",
            "target_rgba",
        }:
            raise ComobStage2SSDatasetError(
                f"minimal raw artifact schema mismatch at {index}"
            )
        for name, artifact in raw_artifacts.items():
            _raw_artifact_reference(artifact, label=f"minimal raw.{name}")
        raw_prefix = f"rendering/comob_render_v1/{scene_id}/targets/{target_id}"
        expected_raw_paths = {
            "scene_depth": f"{raw_prefix}/scene/depth_{view_index:04d}.exr",
            "scene_instance": (
                f"{raw_prefix}/scene/instance_{view_index:04d}.png"
            ),
            "scene_rgb": f"{raw_prefix}/scene/rgb_{view_index:04d}.webp",
            "target_rgba": f"{raw_prefix}/target/rgb_{view_index:04d}.webp",
        }
        if any(
            raw_artifacts[name].get("path") != expected
            for name, expected in expected_raw_paths.items()
        ):
            raise ComobStage2SSDatasetError(
                f"minimal raw artifact path mismatch at {index}"
            )

        camera_relative = f"{raw_prefix}/cameras.json"
        camera_path = _safe_join(
            self.roots["raw"], camera_relative, label="minimal target camera"
        )
        camera_payload = _read_regular_payload_without_hash(
            camera_path, label="minimal target camera"
        )
        camera = _read_json(camera_payload, label="minimal target camera")
        objects = camera.get("objects_rendered")
        labels = camera.get("instance_labels")
        views = camera.get("views")
        if (
            camera.get("schema") != "comob-target-cameras-v1"
            or camera.get("scene_id") != scene_id
            or camera.get("target_object_id") != target_id
            or camera.get("resolution") != [768, 768]
            or not isinstance(objects, list)
            or not objects
            or len(objects) != len(set(objects))
            or target_id not in objects
            or not isinstance(labels, dict)
            or labels.get(target_id) != target_instance
            or not isinstance(views, list)
            or view_index >= len(views)
        ):
            raise ComobStage2SSDatasetError(
                f"minimal camera join mismatch at {index}"
            )
        floor = metadata.get("floor")
        visible_pixels = metadata.get("visible_support_count")
        if (
            not isinstance(floor, dict)
            or not np.isfinite(floor.get("floor_z_render", np.nan))
            or isinstance(visible_pixels, bool)
            or not isinstance(visible_pixels, int)
            or visible_pixels < 64
        ):
            raise ComobStage2SSDatasetError(
                f"minimal visibility/floor metadata mismatch at {index}"
            )
        return {
            "pair_key": pair_key,
            "scene_id": scene_id,
            "target_id": target_id,
            "view_index": view_index,
            "split": row["split"],
            "target_instance_label": target_instance,
            "objects_rendered": list(objects),
            "visibility": {
                "visible_pixels": visible_pixels,
                "amodal_pixels": None,
                "visible_outside_amodal_pixels": 0,
            },
            "raw": {
                "camera": {
                    "path": camera_relative,
                    "sha256": None,
                    "bytes": len(camera_payload),
                },
                **{name: dict(value) for name, value in raw_artifacts.items()},
            },
            "virtual_floor": dict(floor),
            "_minimal_pair_index": True,
            "_minimal_paths": paths,
            "_minimal_condition_sha256": metadata["condition_sha256"],
            "_minimal_r16_object_metadata": object_value,
        }

    def _camera(self, record: Mapping[str, Any]) -> dict[str, Any]:
        reference = record["raw"]["camera"]
        cache_key = (
            reference["path"]
            if record.get("_minimal_pair_index") is True
            else reference["sha256"]
        )
        cached = self._camera_cache.get(cache_key)
        if cached is not None:
            return cached
        if record.get("_minimal_pair_index") is True:
            payload, _ = _raw_payload_without_content_hash(
                self.roots["raw"], reference, label="target camera"
            )
        else:
            payload, _ = _verified_payload(
                self.roots["raw"], reference, label="target camera"
            )
        camera = _read_json(payload, label="target camera")
        views = camera.get("views")
        objects = camera.get("objects_rendered")
        instance_labels = camera.get("instance_labels")
        if (
            camera.get("schema") != "comob-target-cameras-v1"
            or camera.get("scene_id") != record["scene_id"]
            or camera.get("target_object_id") != record["target_id"]
            or camera.get("resolution") != [768, 768]
            or objects != record["objects_rendered"]
            or not isinstance(instance_labels, dict)
            or set(instance_labels) != set(objects)
            or sorted(instance_labels.values())
            != list(range(1, len(objects) + 1))
            or instance_labels.get(record["target_id"])
            != record["target_instance_label"]
            or not isinstance(views, list)
            or camera.get("view_count") != len(views)
            or record["view_index"] >= len(views)
        ):
            raise ComobStage2SSDatasetError("runtime camera join mismatch")
        view = views[record["view_index"]]
        intrinsics = np.asarray(view.get("intrinsics_K"), dtype=np.float64)
        cam2world = np.asarray(view.get("cam2world"), dtype=np.float64)
        if (
            view.get("view_index") != record["view_index"]
            or intrinsics.shape != (3, 3)
            or cam2world.shape != (4, 4)
            or not np.isfinite(intrinsics).all()
            or not np.isfinite(cam2world).all()
        ):
            raise ComobStage2SSDatasetError("runtime camera matrix mismatch")
        self._camera_cache[cache_key] = camera
        return camera

    def _synthetic_target_geometry(
        self, record: Mapping[str, Any]
    ) -> tuple[np.ndarray, str]:
        """Load the target render-world AABB source once per worker/object."""
        target_key = f"{record['scene_id']}/{record['target_id']}"
        cached = self._synthetic_mesh_cache.pop(target_key, None)
        if cached is not None:
            self._synthetic_mesh_cache[target_key] = cached
            return cached
        if record.get("_minimal_pair_index") is True:
            condition_path = self._minimal_artifact_path(
                record, "r16_condition", label="synthetic R16 condition"
            )
            object_metadata = record.get("_minimal_r16_object_metadata")
        else:
            condition_path = _safe_join(
                self.roots["r16"],
                record["r16"]["condition"]["path"],
                label="synthetic R16 condition",
            )
            object_payload, _ = _verified_payload(
                self.roots["r16"],
                record["r16"]["object_manifest"],
                label="synthetic R16 object metadata",
            )
            object_metadata = _read_json(
                object_payload, label="synthetic R16 object metadata"
            )
        if not isinstance(object_metadata, Mapping):
            raise ComobStage2SSDatasetError(
                "synthetic target object metadata is unavailable"
            )
        expected_relative = f"objects/{record['target_id']}/mesh_r16.npz"
        mesh_sha256 = object_metadata.get("mesh_sha256")
        if (
            object_metadata.get("mesh_relative_path") != expected_relative
            or not _is_sha256(mesh_sha256)
        ):
            raise ComobStage2SSDatasetError(
                "synthetic target mesh metadata differs"
            )
        mesh_path = condition_path.parents[1] / "mesh_r16.npz"
        mesh_payload = _read_regular_payload_without_hash(
            mesh_path, label="synthetic target R16 mesh"
        )
        if (
            self.verify_pair_sha256
            and hashlib.sha256(mesh_payload).hexdigest() != mesh_sha256
        ):
            raise ComobStage2SSDatasetError(
                "synthetic target mesh content drift"
            )
        mesh = _decode_npz(
            mesh_payload,
            expected=(
                "faces",
                "local_to_world",
                "vertices_render_world",
                "view_indices",
                "world_to_local",
            ),
            label="synthetic target R16 mesh",
        )
        vertices = mesh["vertices_render_world"]
        if (
            vertices.dtype != np.float64
            or vertices.ndim != 2
            or vertices.shape[1:] != (3,)
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ComobStage2SSDatasetError(
                "synthetic target vertices are invalid"
            )
        value = (np.ascontiguousarray(vertices), str(mesh_sha256))
        self._synthetic_mesh_cache[target_key] = value
        while len(self._synthetic_mesh_cache) > 128:
            self._synthetic_mesh_cache.popitem(last=False)
        return value

    def _front_assumed_synthetic_result(
        self,
        record: Mapping[str, Any],
        *,
        camera: Mapping[str, Any],
        target_visible: np.ndarray,
        amodal_mask: np.ndarray,
        sample_key: str,
    ) -> SyntheticMaskResult:
        if not self.synthetic_occlusion_spec.enabled:
            raise ComobStage2SSDatasetError(
                "synthetic input requested while its recipe is disabled"
            )
        depth_path = _verify_raw_size_only(
            self.roots["raw"],
            record["raw"]["scene_depth"],
            label="synthetic scene depth",
        )
        scene_depth = _read_comob_depth_cached(str(depth_path))
        visible = (
            np.asarray(target_visible, dtype=np.bool_)
            & np.isfinite(scene_depth)
            & (scene_depth > 0.0)
            & (scene_depth < 1.0e4)
        )
        rows, columns = np.nonzero(visible)
        if len(rows) < self.synthetic_occlusion_spec.minimum_visible_pixels:
            raise ComobStage2SSDatasetError(
                "synthetic target has insufficient visible support"
            )
        view = camera["views"][int(record["view_index"])]
        intrinsics = np.asarray(view["intrinsics_K"], dtype=np.float64)
        cam2world = np.asarray(view["cam2world"], dtype=np.float64)
        z = scene_depth[rows, columns].astype(np.float64)
        x = (columns.astype(np.float64) + 0.5 - intrinsics[0, 2]) / (
            intrinsics[0, 0]
        ) * z
        y = (rows.astype(np.float64) + 0.5 - intrinsics[1, 2]) / (
            intrinsics[1, 1]
        ) * z
        camera_points = np.stack((x, -y, -z), axis=1)
        world_points = (
            camera_points @ cam2world[:3, :3].T + cam2world[:3, 3]
        )
        voxel = self.synthetic_visible_voxel_size_m
        voxel_keys = np.floor(world_points / voxel).astype(np.int64)
        _, first = np.unique(voxel_keys, axis=0, return_index=True)
        centers = np.ascontiguousarray(world_points[np.sort(first)])
        vertices, mesh_sha256 = self._synthetic_target_geometry(record)
        sidecar = PrimitiveCenterSidecar(
            candidate_centers_world=centers,
            aabb_min_world=np.ascontiguousarray(vertices.min(axis=0)),
            aabb_max_world=np.ascontiguousarray(vertices.max(axis=0)),
            mesh_sha256=mesh_sha256,
            source_mesh=(
                f"{record['scene_id']}/{record['target_id']}/mesh_r16.npz"
            ),
            voxel_size_m=voxel,
        )
        return generate_front_assumed_synthetic_mask(
            amodal_mask=np.ascontiguousarray(amodal_mask, dtype=np.bool_),
            intrinsics=intrinsics,
            cam2world=cam2world,
            sidecar=sidecar,
            sample_key=sample_key,
            spec=self.synthetic_occlusion_spec,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record = None
        try:
            record = self._record_at(index)
            return self._load_pair(record, include_debug=False)
        except Exception as exc:
            if isinstance(exc, ComobStage2SSDatasetError) and str(exc).startswith(
                "index="
            ):
                raise
            error_type = (
                ComobStage2SSReadError
                if isinstance(exc, ComobStage2SSReadError)
                else ComobStage2SSDatasetError
            )
            pair_key = "unavailable" if record is None else record["pair_key"]
            raise error_type(
                f"index={index} pair_key={pair_key}: {exc}"
            ) from exc

    def debug_sample(self, index: int) -> dict[str, Any]:
        """Return one normal sample plus synchronized CPU intermediates."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._load_pair(self._record_at(index), include_debug=True)

    def _load_pair(
        self,
        record: Mapping[str, Any],
        *,
        include_debug: bool,
        input_variant: str | None = None,
        variant_occurrence: int = 0,
        crop_geometry_mode: str = "visible",
    ) -> dict[str, Any]:
        variant = (
            ("complete" if self.condition_image_mode == "complete" else "natural")
            if input_variant is None
            else str(input_variant)
        )
        if variant not in {"complete", "synthetic", "natural"}:
            raise ValueError("input_variant must be complete, synthetic, or natural")
        if crop_geometry_mode not in {"visible", "amodal"}:
            raise ValueError("crop_geometry_mode must be visible or amodal")
        if (
            isinstance(variant_occurrence, bool)
            or not isinstance(variant_occurrence, int)
            or variant_occurrence < 0
        ):
            raise ValueError("variant_occurrence must be non-negative")
        camera = self._camera(record)
        _verify_raw_size_only(
            self.roots["raw"],
            record["raw"]["scene_depth"],
            label="scene depth",
        )
        rgb_payload, _ = _raw_payload_without_content_hash(
            self.roots["raw"],
            record["raw"]["scene_rgb"],
            label="scene RGB",
            allow_stale_declared_size=(
                getattr(self, "allow_stale_appearance_size_metadata", True)
            ),
        )
        instance_payload, _ = _raw_payload_without_content_hash(
            self.roots["raw"],
            record["raw"]["scene_instance"],
            label="scene instance",
        )
        target_payload, _ = _raw_payload_without_content_hash(
            self.roots["raw"],
            record["raw"]["target_rgba"],
            label="target RGBA",
            allow_stale_declared_size=(
                getattr(self, "allow_stale_appearance_size_metadata", True)
            ),
        )
        scene_rgb = _decode_rgb(rgb_payload)
        segmentation = _decode_instance(instance_payload)
        target_rgb, target_alpha, amodal = _decode_target_rgba(target_payload)
        target_instance = int(record["target_instance_label"])
        roles = derive_pixel_roles(
            segmentation,
            target_instance_id=target_instance,
            instance_inventory=range(1, len(record["objects_rendered"]) + 1),
            minimum_visible_support=64,
        )
        visible_count = int(roles.target_visible.sum())
        amodal_count = int(amodal.sum())
        expected_amodal_count = record["visibility"].get("amodal_pixels")
        if (
            bool((roles.target_visible & ~amodal).any())
            or visible_count != record["visibility"]["visible_pixels"]
            or (
                expected_amodal_count is not None
                and amodal_count != expected_amodal_count
            )
        ):
            raise ComobStage2SSDatasetError("runtime visibility evidence drift")

        if variant in {"complete", "synthetic"}:
            appearance_rgb = composite_complete_rgb(
                scene_rgb, target_rgb, target_alpha
            )
            appearance_roles = PixelRoles(
                target_visible=np.ascontiguousarray(amodal),
                background=np.ascontiguousarray(~amodal),
                ignore=np.zeros_like(amodal, dtype=np.bool_),
                unknown_labels=roles.unknown_labels,
                unknown_pixel_count=roles.unknown_pixel_count,
            )
        else:
            appearance_rgb = scene_rgb
            appearance_roles = roles
        synthetic_result: SyntheticMaskResult | None = None
        if variant == "synthetic":
            synthetic_result = self._front_assumed_synthetic_result(
                record,
                camera=camera,
                target_visible=roles.target_visible,
                amodal_mask=amodal,
                sample_key=(
                    f"{record['pair_key']}|synthetic|{variant_occurrence}"
                ),
            )
            synthetic_mask = synthetic_result.mask
            if not synthetic_result.accepted:
                synthetic_mask = np.zeros_like(amodal)
            effective_visible = np.ascontiguousarray(amodal & ~synthetic_mask)
            effective_ignore = np.ascontiguousarray(synthetic_mask)
            effective_background = np.ascontiguousarray(~amodal)
            appearance_rgb = np.array(appearance_rgb, copy=True)
            appearance_rgb[synthetic_mask] = 0
            effective_roles = PixelRoles(
                target_visible=effective_visible,
                background=effective_background,
                ignore=effective_ignore,
                unknown_labels=appearance_roles.unknown_labels,
                unknown_pixel_count=appearance_roles.unknown_pixel_count,
            )
            augmentation = StaticMaskAugmentation(
                mask_a=np.ascontiguousarray(synthetic_mask),
                roles=effective_roles,
                applied=bool(synthetic_result.accepted),
                candidate_index=synthetic_result.attempt,
                mask_sha256=hashlib.sha256(
                    synthetic_mask.tobytes(order="C")
                ).hexdigest(),
            )
        else:
            augmentation = static_mask_augmentation(
                appearance_roles,
                amodal,
                pair_key=record["pair_key"],
                contract=self.augmentation,
            )
        crop_support = (
            amodal
            if crop_geometry_mode == "amodal"
            else augmentation.roles.target_visible
        )
        _, full_to_crop = visible_square_crop_affine(crop_support)
        images = build_occluded_dino_inputs(
            appearance_rgb,
            segmentation,
            augmentation.roles,
            target_instance_id=target_instance,
            full_to_crop=full_to_crop,
            masked=True,
            effective_role_audit=True,
        )

        if record.get("_minimal_pair_index") is True:
            condition_payload, _ = self._minimal_artifact_payload(
                record,
                "r16_condition",
                label="R16 condition",
                expected_sha256=record["_minimal_condition_sha256"],
            )
        else:
            condition_payload, _ = _verified_payload(
                self.roots["r16"],
                record["r16"]["condition"],
                label="R16 condition",
            )
        arrays = _decode_npz(
            condition_payload,
            expected=COMOB_R16_ARRAY_NAMES,
            label="R16 condition",
        )
        queries = arrays["feature_queries_ndc"]
        in_camera_u8 = arrays["in_camera_mask"]
        sampled_depth = arrays["sampled_surface_depth"]
        depth_delta = arrays["depth_delta_cells"]
        cached_support_u8 = arrays["depth_surface_valid_mask"]
        local_to_world = arrays["local_to_world"]
        if (
            queries.dtype != np.float32
            or queries.shape != (FIXED_GRID_TOKEN_COUNT, 2)
            or in_camera_u8.dtype != np.uint8
            or in_camera_u8.shape != (FIXED_GRID_TOKEN_COUNT,)
            or not np.isin(in_camera_u8, [0, 1]).all()
            or sampled_depth.dtype != np.float32
            or sampled_depth.shape != (FIXED_GRID_TOKEN_COUNT,)
            or not np.isfinite(sampled_depth).all()
            or depth_delta.dtype != np.float32
            or depth_delta.shape != (FIXED_GRID_TOKEN_COUNT,)
            or not np.isfinite(depth_delta).all()
            or cached_support_u8.dtype != np.uint8
            or cached_support_u8.shape != (FIXED_GRID_TOKEN_COUNT,)
            or not np.isin(cached_support_u8, [0, 1]).all()
            or local_to_world.dtype != np.float64
            or local_to_world.shape != (4, 4)
            or not np.isfinite(local_to_world).all()
            or not np.isfinite(queries).all()
        ):
            raise ComobStage2SSDatasetError("R16 geometry/depth tensor drift")
        in_camera = in_camera_u8.astype(np.bool_)
        cached_support = cached_support_u8.astype(np.bool_)
        if not np.array_equal(cached_support, sampled_depth > 0):
            raise ComobStage2SSDatasetError("cached depth support/sample mismatch")
        view = camera["views"][record["view_index"]]
        intrinsics = np.asarray(view["intrinsics_K"], dtype=np.float64)
        cam2world = np.asarray(view["cam2world"], dtype=np.float64)
        reconstructed = reconstruct_r16_projection(
            local_to_world, intrinsics, cam2world
        )
        if not _feature_queries_numerically_equal(
            reconstructed.feature_queries_ndc, queries
        ):
            maximum = float(
                np.abs(reconstructed.feature_queries_ndc - queries).max()
            )
            raise ComobStage2SSDatasetError(
                "feature-query reconstruction mismatch: "
                f"max={maximum} atol={FEATURE_QUERY_RECONSTRUCTION_ATOL}"
            )
        if not np.array_equal(reconstructed.in_camera_mask, in_camera):
            raise ComobStage2SSDatasetError("in-camera reconstruction mismatch")
        runtime_support, removed_depth_winner = runtime_visible_depth_support(
            augmentation.mask_a,
            reconstructed.depth_queries_ndc,
            cached_support,
        )

        masks = {}
        for name in (
            "context_preoccupied_mask",
            "context_preoccupied_normal_valid",
            "preoccupied_mask",
            "preoccupied_normal_valid",
            "virtual_floor_below_mask",
            "virtual_floor_occupied_mask",
            "virtual_floor_selected_mask",
            "virtual_floor_surface_mask",
        ):
            value = arrays[name]
            if (
                value.dtype != np.uint8
                or value.shape != (FIXED_GRID_TOKEN_COUNT,)
                or not np.isin(value, [0, 1]).all()
            ):
                raise ComobStage2SSDatasetError(f"R16 mask drift: {name}")
            masks[name] = value.astype(np.bool_)
        if (
            not np.array_equal(
                masks["virtual_floor_selected_mask"],
                masks["virtual_floor_below_mask"]
                | masks["virtual_floor_surface_mask"],
            )
            or not np.array_equal(
                masks["virtual_floor_occupied_mask"],
                masks["virtual_floor_selected_mask"],
            )
            or not np.array_equal(
                masks["preoccupied_mask"],
                masks["context_preoccupied_mask"]
                | masks["virtual_floor_selected_mask"],
            )
            or not np.array_equal(
                masks["preoccupied_normal_valid"], masks["preoccupied_mask"]
            )
            or not np.array_equal(
                masks["context_preoccupied_normal_valid"],
                masks["context_preoccupied_mask"],
            )
        ):
            raise ComobStage2SSDatasetError("virtual-floor occupancy union drift")
        floor = record["virtual_floor"]
        if (
            int(masks["virtual_floor_below_mask"].sum())
            != floor.get("below_voxel_count")
            or int(masks["virtual_floor_surface_mask"].sum())
            != floor.get("surface_voxel_count")
            or int(masks["virtual_floor_selected_mask"].sum())
            != floor.get("floor_selected_voxel_count")
            or int(masks["preoccupied_mask"].sum())
            != floor.get("preoccupied_voxel_count_after_floor")
        ):
            raise ComobStage2SSDatasetError("virtual-floor count evidence drift")
        normal = arrays["preoccupied_normal_local"]
        occupied = masks["preoccupied_mask"]
        if (
            normal.dtype != np.float32
            or normal.shape != (FIXED_GRID_TOKEN_COUNT, 3)
            or not np.isfinite(normal).all()
            or np.any(normal[~occupied] != 0)
        ):
            raise ComobStage2SSDatasetError("preoccupied normal tensor drift")
        magnitudes = np.linalg.norm(normal[occupied], axis=1)
        if len(magnitudes) and np.any(
            (magnitudes < 0.9999) | (magnitudes > 1.0001)
        ):
            raise ComobStage2SSDatasetError("preoccupied normals are not unit")
        context_normal = arrays["context_preoccupied_normal_local"]
        context_occupied = masks["context_preoccupied_mask"]
        context_instance = arrays["context_preoccupied_instance_id"]
        context_labels = {
            int(label)
            for object_id, label in camera["instance_labels"].items()
            if object_id != record["target_id"]
        }
        if (
            context_normal.dtype != np.float32
            or context_normal.shape != (FIXED_GRID_TOKEN_COUNT, 3)
            or not np.isfinite(context_normal).all()
            or np.any(context_normal[~context_occupied] != 0)
            or context_instance.dtype != np.int32
            or context_instance.shape != (FIXED_GRID_TOKEN_COUNT,)
            or np.any(context_instance[~context_occupied] != 0)
            or np.any(context_instance[context_occupied] <= 0)
            or not set(np.unique(context_instance[context_occupied])).issubset(
                context_labels
            )
        ):
            raise ComobStage2SSDatasetError(
                "context preoccupied normal/instance tensor drift"
            )
        context_magnitudes = np.linalg.norm(
            context_normal[context_occupied], axis=1
        )
        if len(context_magnitudes) and np.any(
            (context_magnitudes < 0.9999) | (context_magnitudes > 1.0001)
        ):
            raise ComobStage2SSDatasetError(
                "context preoccupied normals are not unit"
            )

        latent = None
        if self.load_ss_latent:
            if record.get("_minimal_pair_index") is True:
                latent_payload, _ = self._minimal_artifact_payload(
                    record,
                    "ss_latent",
                    label="SS latent",
                    expected_sha256=(
                        self._minimal_expected_artifact_sha256(
                            record, "ss_latent"
                        )
                        if self.verify_pair_sha256
                        else None
                    ),
                )
            else:
                latent_payload, _ = _verified_payload(
                    self.roots["ss_latent"],
                    record["ss_latent"],
                    label="SS latent",
                )
            latent = _decode_npz(
                latent_payload, expected=("z",), label="SS latent"
            )["z"]
            if (
                latent.dtype != np.float32
                or latent.shape != (8, 16, 16, 16)
                or not np.isfinite(latent).all()
            ):
                raise ComobStage2SSDatasetError("SS latent tensor drift")

        crop_patch_valid_ratio = patch_valid_fraction(
            images.crop.ignore_resample_support
        )
        scene_patch_valid_ratio = patch_valid_fraction(
            images.scene.ignore_resample_support
        )
        image_valid_weight = sample_query_valid_weight(
            scene_patch_valid_ratio, queries, in_camera
        )
        if variant == "complete" and (
            augmentation.applied
            or bool(images.crop.ignore_resample_support.any())
            or bool(images.scene.ignore_resample_support.any())
            or not np.array_equal(
                crop_patch_valid_ratio,
                np.ones_like(crop_patch_valid_ratio),
            )
            or not np.array_equal(
                scene_patch_valid_ratio,
                np.ones_like(scene_patch_valid_ratio),
            )
            or not np.array_equal(
                image_valid_weight,
                in_camera.astype(np.float32),
            )
        ):
            raise ComobStage2SSDatasetError(
                "complete input violates the runtime-off null-mask ABI"
            )
        fractions = np.asarray(
            [
                images.crop.ignore_resample_support.mean(),
                images.scene.ignore_resample_support.mean(),
                crop_patch_valid_ratio.mean(),
                scene_patch_valid_ratio.mean(),
                image_valid_weight[in_camera].mean() if in_camera.any() else 0.0,
            ],
            dtype=np.float32,
        )
        actual_variant = (
            "synthetic"
            if variant == "synthetic"
            and synthetic_result is not None
            and synthetic_result.accepted
            else ("complete" if variant in {"complete", "synthetic"} else "natural")
        )
        sample_key = (
            f"{record['pair_key']}\x1e{actual_variant}\x1e{variant_occurrence}"
        )
        sample = {
            "cond": torch.from_numpy(images.crop.rgb8.copy()),
            "scene_cond": torch.from_numpy(images.scene.rgb8.copy()),
            "scene_feature_queries_ndc": torch.from_numpy(queries.copy()),
            "scene_in_camera_mask": torch.from_numpy(in_camera.copy()),
            "cached_sampled_depth": torch.from_numpy(sampled_depth.copy()),
            "cached_depth_delta_cells": torch.from_numpy(depth_delta.copy()),
            "cached_depth_support_mask": torch.from_numpy(cached_support.copy()),
            "runtime_visible_depth_support_mask": torch.from_numpy(
                runtime_support.copy()
            ),
            "crop_patch_valid_ratio": torch.from_numpy(
                crop_patch_valid_ratio.copy()
            ),
            "scene_patch_valid_ratio": torch.from_numpy(
                scene_patch_valid_ratio.copy()
            ),
            "preoccupied_mask": torch.from_numpy(
                occupied.reshape(16, 16, 16).copy()
            ),
            "preoccupied_surface_normal": torch.from_numpy(
                normal.reshape(16, 16, 16, 3).copy()
            ),
            "scene_local_to_world": torch.from_numpy(local_to_world.copy()),
            "occlusion_mixing_stats": torch.from_numpy(fractions),
            "occluded_amodal_input": torch.tensor(True),
            "fixed_grid_occluded_amodal_input": torch.tensor(True),
            "pair_key": sample_key,
            "physical_pair_key": record["pair_key"],
            "amodal_input_variant": actual_variant,
            "variant_occurrence": torch.tensor(
                variant_occurrence, dtype=torch.int32
            ),
            "synthetic_occlusion_requested": torch.tensor(
                variant == "synthetic", dtype=torch.bool
            ),
            "synthetic_occlusion_applied": torch.tensor(
                actual_variant == "synthetic", dtype=torch.bool
            ),
            "synthetic_occluded_fraction": torch.tensor(
                0.0
                if synthetic_result is None
                else synthetic_result.occluded_fraction,
                dtype=torch.float32,
            ),
            "_dataset_name": self.dataset_name,
            "_sha256": hashlib.sha256(sample_key.encode("utf-8")).hexdigest(),
        }
        if latent is not None:
            sample["x_0"] = torch.from_numpy(latent.copy())
        if include_debug:
            sample["_comob_stage2_debug"] = {
                "pair_key": record["pair_key"],
                "condition_image_mode": self.condition_image_mode,
                "input_variant": actual_variant,
                "requested_input_variant": variant,
                "variant_occurrence": variant_occurrence,
                "scene_rgb8": scene_rgb,
                "appearance_rgb8": appearance_rgb,
                "target_rgb8": target_rgb,
                "target_alpha8": target_alpha,
                "amodal_mask": amodal,
                "physical_target_visible": roles.target_visible,
                "effective_target_visible": augmentation.roles.target_visible,
                "augmentation_mask": augmentation.mask_a,
                "augmentation_applied": augmentation.applied,
                "synthetic_result": synthetic_result,
                "crop_rgb8": images.crop.rgb8,
                "crop_ignore_support": images.crop.ignore_resample_support,
                "scene_condition_rgb8": images.scene.rgb8,
                "full_to_crop": full_to_crop,
                "feature_queries_ndc": queries,
                "reconstructed_feature_queries_ndc": (
                    reconstructed.feature_queries_ndc
                ),
                "cached_depth_support_mask": cached_support,
                "runtime_depth_support_mask": runtime_support,
                "removed_depth_winner_mask": removed_depth_winner,
                "virtual_floor_selected_mask": masks[
                    "virtual_floor_selected_mask"
                ],
                "virtual_floor_surface_mask": masks[
                    "virtual_floor_surface_mask"
                ],
                "context_preoccupied_mask": context_occupied,
                "context_preoccupied_instance_id": context_instance,
                "context_preoccupied_normal_local": context_normal,
                "preoccupied_mask": occupied,
            }
        return sample

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}(pairs={len(self)}, split={self.split!r}, "
            f"condition_image_mode={self.condition_image_mode!r})"
        )


class ComobStage2ExactDepthSparseStructureDataset(
    ComobStage2SparseStructureDataset
):
    """Fail-closed COMOB loader for root-pinned exact-depth sidecars."""

    dataset_name = COMOB_STAGE2_EXACT_DEPTH_DATASET_NAME

    def _physical_relation_source_policy(self) -> str:
        """Select the relation-cell producer without changing legacy configs."""
        return LEGACY_PREOCCUPIED_RELATION_SOURCE

    def _postprocess_exact_sample(
        self,
        *,
        record: Mapping[str, Any],
        sample: dict[str, Any],
        base_debug: dict[str, Any],
        include_debug: bool,
    ) -> dict[str, Any]:
        """Protected successor hook; the default preserves legacy bytes."""
        del record, base_debug, include_debug
        return sample

    def __init__(
        self,
        *args,
        exact_depth_floor: Mapping[str, Any] | None = None,
        exact_depth_root: str | Path | None = None,
        expected_exact_depth_manifest_sha256: str | None = None,
        verify_exact_depth_pair_sha256: bool | None = None,
        max_cached_exact_objects: int = 128,
        simulation_relation_index_path: str | Path | None = None,
        expected_simulation_relation_index_sha256: str | None = None,
        _allow_relation_without_floor: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.exact_depth_floor_spec = ExactDepthFloorSpec.from_mapping(
            exact_depth_floor,
            allow_relation_without_floor=_allow_relation_without_floor,
        )
        if self.exact_depth_floor_spec.onto_support_id != PHYSICAL_RELATION_ONTO:
            raise ComobStage2SSDatasetError(
                "CoMoB simulation and model ONTO relation IDs differ"
            )
        if (
            simulation_relation_index_path is None
            and expected_simulation_relation_index_sha256 is not None
        ):
            raise ValueError(
                "simulation relation SHA requires simulation_relation_index_path"
            )
        self.simulation_relation_index: (
            ComobSimulationRelationIndex | None
        ) = None
        if simulation_relation_index_path is not None:
            relation_path = Path(simulation_relation_index_path).expanduser()
            if not relation_path.is_absolute():
                relation_path = self.root / relation_path
            try:
                self.simulation_relation_index = ComobSimulationRelationIndex(
                    relation_path,
                    expected_sha256=(
                        expected_simulation_relation_index_sha256
                    ),
                )
            except (OSError, ComobSimulationRelationError) as exc:
                raise ComobStage2SSDatasetError(
                    "cannot initialize CoMoB simulation relation index"
                ) from exc
        relation_identity = (
            None
            if self.simulation_relation_index is None
            else self.simulation_relation_index.identity
        )
        self.header = {
            **self.header,
            "simulation_relation_index": relation_identity,
        }
        if (
            isinstance(max_cached_exact_objects, bool)
            or not isinstance(max_cached_exact_objects, int)
            or max_cached_exact_objects <= 0
        ):
            raise ValueError("max_cached_exact_objects must be positive")
        if verify_exact_depth_pair_sha256 is None:
            verify_exact_depth_pair_sha256 = not self._minimal_pair_mode
        if not isinstance(verify_exact_depth_pair_sha256, bool):
            raise ValueError("verify_exact_depth_pair_sha256 must be bool")
        self.verify_exact_depth_pair_sha256 = verify_exact_depth_pair_sha256
        resolved_exact_root = (
            self._artifact_root("exact-depth-sidecar-v1")
            if exact_depth_root is None
            else Path(exact_depth_root).expanduser()
        )
        root = resolved_exact_root
        if root.is_symlink():
            raise ComobStage2SSDatasetError("exact-depth root cannot be a symlink")
        self.exact_depth_root = root.resolve(strict=True)
        self.max_cached_exact_objects = max_cached_exact_objects
        self._exact_object_cache: OrderedDict[
            str, tuple[dict[int, dict[str, Any]], PurePosixPath]
        ] = OrderedDict()
        self._target_floor_cache: OrderedDict[
            str, tuple[float, dict[int, np.ndarray]]
        ] = OrderedDict()

        if self._minimal_pair_mode:
            expected_root = self._artifact_root("exact-depth-sidecar-v1").resolve(strict=True)
            if self.exact_depth_root != expected_root:
                raise ComobStage2SSDatasetError(
                    "minimal pair-index exact-depth root differs from RUN_ROOT"
                )
            manifest_sha256 = None
            if expected_exact_depth_manifest_sha256 is not None:
                if not _is_sha256(expected_exact_depth_manifest_sha256):
                    raise ValueError(
                        "expected_exact_depth_manifest_sha256 must be lowercase SHA-256"
                    )
                manifest_snapshot = read_stable_regular_file(
                    self.exact_depth_root / "manifest.json"
                )
                if (
                    manifest_snapshot.sha256
                    != expected_exact_depth_manifest_sha256
                ):
                    raise ComobStage2SSDatasetError(
                        "exact-depth manifest differs from optional caller pin"
                    )
                manifest_sha256 = manifest_snapshot.sha256
            self.exact_depth_manifest = None
            self.exact_depth_manifest_sha256 = manifest_sha256
            self.exact_depth_record_index = None
            self._exact_room_references = {}
            self.header = {
                **self.header,
                "exact_depth_source": "minimal-pair-index-direct-path-v1",
                "exact_depth_manifest_sha256": manifest_sha256,
                "verify_exact_depth_pair_sha256": (
                    self.verify_exact_depth_pair_sha256
                ),
                "exact_depth_floor": self.exact_depth_floor_spec.to_dict(),
            }
            return

        if not _is_sha256(expected_exact_depth_manifest_sha256):
            raise ValueError(
                "legacy exact-depth mode requires expected manifest SHA-256"
            )
        if self.verify_exact_depth_pair_sha256 is not True:
            raise ValueError(
                "legacy exact-depth sidecar membership verification is required"
            )
        manifest_snapshot = read_stable_regular_file(
            self.exact_depth_root / "manifest.json"
        )
        if manifest_snapshot.sha256 != expected_exact_depth_manifest_sha256:
            raise ComobStage2SSDatasetError(
                "exact-depth manifest differs from caller-pinned SHA"
            )
        exact_manifest = _read_json(
            manifest_snapshot.payload, label="exact-depth root manifest"
        )
        r16_identity = self.manifest["stage_identities"]["r16"]["sha256"]
        raw_identity = self.manifest["stage_identities"]["raw"]["sha256"]
        geometry_source_sha256 = read_stable_regular_file(
            Path(exact_geometry.__file__).resolve()
        ).sha256
        if (
            exact_manifest.get("schema_version") != EXACT_DEPTH_RUN_SCHEMA
            or exact_manifest.get("complete") is not True
            or exact_manifest.get("grid_resolution") != 16
            or exact_manifest.get("flatten_order") != EXACT_DEPTH_FLATTEN_ORDER
            or exact_manifest.get("splat_policy") != EXACT_DEPTH_SPLAT_POLICY
            or exact_manifest.get("source_adapter_manifest_sha256")
            != r16_identity
            or exact_manifest.get("source_corpus_manifest_sha256") != raw_identity
            or exact_manifest.get("geometry_source_sha256")
            != geometry_source_sha256
            or exact_manifest.get("pair_count") != self.manifest["pair_count"]
        ):
            raise ComobStage2SSDatasetError(
                "exact-depth root/source coordinate identity mismatch"
            )
        try:
            record_index = load_pinned_record_index(
                self.exact_depth_root, exact_manifest
            )
        except PinnedRecordIndexError as exc:
            raise ComobStage2SSDatasetError(
                "exact-depth root membership index is invalid"
            ) from exc
        if len(record_index.records) != exact_manifest["pair_count"]:
            raise ComobStage2SSDatasetError(
                "exact-depth membership count differs from root"
            )
        rooms = exact_manifest.get("rooms")
        if not isinstance(rooms, list) or len(rooms) != exact_manifest.get(
            "room_count"
        ):
            raise ComobStage2SSDatasetError("exact-depth room inventory mismatch")
        room_references: dict[str, dict[str, Any]] = {}
        for room in rooms:
            if (
                not isinstance(room, dict)
                or not isinstance(room.get("scene_id"), str)
                or not _is_sha256(room.get("manifest_sha256"))
                or room["scene_id"] in room_references
            ):
                raise ComobStage2SSDatasetError(
                    "exact-depth root has an invalid/duplicate room"
                )
            room_references[room["scene_id"]] = dict(room)
        self.exact_depth_manifest = exact_manifest
        self.exact_depth_manifest_sha256 = manifest_snapshot.sha256
        self.exact_depth_record_index: PinnedRecordIndex = record_index
        self._exact_room_references = room_references
        self.header = {
            **self.header,
            "exact_depth_manifest_sha256": self.exact_depth_manifest_sha256,
            "exact_depth_record_index_sha256": record_index.index_sha256,
            "exact_depth_floor": self.exact_depth_floor_spec.to_dict(),
        }

    def __getstate__(self):
        state = super().__getstate__()
        state["_exact_object_cache"] = OrderedDict()
        state["_target_floor_cache"] = OrderedDict()
        return state

    def close(self) -> None:
        relation_index = getattr(self, "simulation_relation_index", None)
        if relation_index is not None:
            relation_index.close()
        super().close()

    @property
    def resume_identity(self) -> dict[str, Any]:
        if self._minimal_pair_mode:
            return {
                "version": COMOB_STAGE2_MINIMAL_EXACT_DEPTH_RESUME_SCHEMA,
                "parent": super().resume_identity,
                "exact_depth_source": "minimal-pair-index-direct-path-v1",
                "exact_depth_manifest_sha256": (
                    self.exact_depth_manifest_sha256
                ),
                "verify_exact_depth_pair_sha256": (
                    self.verify_exact_depth_pair_sha256
                ),
                "exact_depth_floor": self.exact_depth_floor_spec.to_dict(),
                "exact_depth_schema_version": EXACT_DEPTH_RUN_SCHEMA,
                "simulation_relation_index": (
                    None
                    if self.simulation_relation_index is None
                    else self.simulation_relation_index.identity
                ),
            }
        return {
            "version": COMOB_STAGE2_EXACT_DEPTH_RESUME_SCHEMA,
            "parent": super().resume_identity,
            "exact_depth_manifest_sha256": self.exact_depth_manifest_sha256,
            "exact_depth_record_index_sha256": (
                self.exact_depth_record_index.index_sha256
            ),
            "exact_depth_floor": self.exact_depth_floor_spec.to_dict(),
            "exact_depth_schema_version": EXACT_DEPTH_RUN_SCHEMA,
            "simulation_relation_index": (
                None
                if self.simulation_relation_index is None
                else self.simulation_relation_index.identity
            ),
        }

    def validate_sampler_resume_identity_compatibility(
        self,
        saved_identity: object,
        current_identity: object,
    ) -> bool:
        """Accept only the legacy minimal-index metadata representation.

        The generic sampler calls this hook before mutating its cursor.  Keeping
        the exception here makes the relaxation exclusive to this CoMoB exact-
        depth loader; every other dataset remains strictly identity-equal.
        """
        if not self._minimal_pair_mode:
            return False
        return _minimal_exact_depth_resume_identity_compatible(
            saved_identity,
            current_identity,
            expected_raw_root=str(self.roots["raw"]),
        )

    def _exact_object(
        self, record: Mapping[str, Any]
    ) -> tuple[dict[int, dict[str, Any]], PurePosixPath]:
        target_key = f"{record['scene_id']}/{record['target_id']}"
        cached = self._exact_object_cache.pop(target_key, None)
        if cached is not None:
            self._exact_object_cache[target_key] = cached
            return cached
        if self._minimal_pair_mode:
            exact_path = self._minimal_artifact_path(
                record, "exact_depth", label="exact-depth pair NPZ"
            )
            object_path = exact_path.parents[1]
            try:
                object_relative_path = object_path.relative_to(
                    self.exact_depth_root
                )
            except ValueError as exc:
                raise ComobStage2SSDatasetError(
                    "minimal exact-depth object escapes its root"
                ) from exc
            object_relative = PurePosixPath(
                object_relative_path.as_posix()
            )
            object_manifest = _read_json(
                _read_regular_payload_without_hash(
                    object_path / "manifest.json",
                    label="minimal exact-depth object manifest",
                ),
                label="minimal exact-depth object manifest",
            )
            pair_rows = object_manifest.get("pairs")
            if (
                object_manifest.get("schema_version")
                != EXACT_DEPTH_OBJECT_SCHEMA
                or object_manifest.get("complete") is not True
                or object_manifest.get("scene_id") != target_key
                or object_manifest.get("object_id") != record["target_id"]
                or not isinstance(pair_rows, list)
                or object_manifest.get("pair_count") != len(pair_rows)
            ):
                raise ComobStage2SSDatasetError(
                    "minimal exact-depth object contract drift"
                )
            pair_map: dict[int, dict[str, Any]] = {}
            for pair in pair_rows:
                view = pair.get("view_index") if isinstance(pair, dict) else None
                if (
                    isinstance(view, bool)
                    or not isinstance(view, int)
                    or view in pair_map
                ):
                    raise ComobStage2SSDatasetError(
                        "minimal exact-depth pair inventory drift"
                    )
                pair_map[view] = dict(pair)
            value = (pair_map, object_relative)
            self._exact_object_cache[target_key] = value
            while len(self._exact_object_cache) > self.max_cached_exact_objects:
                self._exact_object_cache.popitem(last=False)
            return value

        reference = self._exact_room_references.get(target_key)
        if reference is None:
            raise ComobStage2SSDatasetError(
                "pair target is absent from exact-depth root"
            )
        target_relative = PurePosixPath(target_key)
        room_path = _safe_join(
            self.exact_depth_root,
            target_relative.joinpath("manifest.json").as_posix(),
            label="exact-depth room manifest",
        )
        room_snapshot = read_stable_regular_file(room_path)
        if room_snapshot.sha256 != reference["manifest_sha256"]:
            raise ComobStage2SSDatasetError("exact-depth room manifest drift")
        room = _read_json(room_snapshot.payload, label="exact-depth room manifest")
        objects = room.get("objects")
        if (
            room.get("schema_version") != EXACT_DEPTH_ROOM_SCHEMA
            or room.get("complete") is not True
            or room.get("scene_id") != target_key
            or not isinstance(objects, list)
            or len(objects) != 1
            or objects[0].get("object_id") != record["target_id"]
            or not _is_sha256(objects[0].get("manifest_sha256"))
        ):
            raise ComobStage2SSDatasetError("exact-depth room contract drift")
        object_relative = target_relative.joinpath(
            "objects", str(record["target_id"])
        )
        object_path = _safe_join(
            self.exact_depth_root,
            object_relative.joinpath("manifest.json").as_posix(),
            label="exact-depth object manifest",
        )
        object_snapshot = read_stable_regular_file(object_path)
        if object_snapshot.sha256 != objects[0]["manifest_sha256"]:
            raise ComobStage2SSDatasetError("exact-depth object manifest drift")
        object_manifest = _read_json(
            object_snapshot.payload, label="exact-depth object manifest"
        )
        pair_rows = object_manifest.get("pairs")
        if (
            object_manifest.get("schema_version") != EXACT_DEPTH_OBJECT_SCHEMA
            or object_manifest.get("complete") is not True
            or object_manifest.get("scene_id") != target_key
            or object_manifest.get("object_id") != record["target_id"]
            or not isinstance(pair_rows, list)
            or object_manifest.get("pair_count") != len(pair_rows)
        ):
            raise ComobStage2SSDatasetError("exact-depth object contract drift")
        pair_map: dict[int, dict[str, Any]] = {}
        for pair in pair_rows:
            view = pair.get("view_index") if isinstance(pair, dict) else None
            if (
                isinstance(view, bool)
                or not isinstance(view, int)
                or view in pair_map
            ):
                raise ComobStage2SSDatasetError(
                    "exact-depth object pair inventory drift"
                )
            pair_map[view] = dict(pair)
        value = (pair_map, object_relative)
        self._exact_object_cache[target_key] = value
        while len(self._exact_object_cache) > self.max_cached_exact_objects:
            self._exact_object_cache.popitem(last=False)
        return value

    def _target_min_render_z(
        self,
        record: Mapping[str, Any],
        *,
        local_to_world: np.ndarray,
    ) -> float:
        """Return target bottom from the existing R16 object mesh."""
        target_key = f"{record['scene_id']}/{record['target_id']}"
        view_index = int(record["view_index"])
        cached = self._target_floor_cache.pop(target_key, None)
        if cached is not None:
            target_min, matrices = cached
            matrix = matrices.get(view_index)
            if matrix is None or not np.array_equal(matrix, local_to_world):
                raise ComobStage2SSDatasetError(
                    "cached target mesh/R16 affine mismatch"
                )
            self._target_floor_cache[target_key] = cached
            return target_min

        if self._minimal_pair_mode:
            condition_path = self._minimal_artifact_path(
                record, "r16_condition", label="R16 condition"
            )
            object_metadata = record.get("_minimal_r16_object_metadata")
            if not isinstance(object_metadata, Mapping):
                raise ComobStage2SSDatasetError(
                    "minimal R16 object metadata is unavailable"
                )
        else:
            condition_path = _safe_join(
                self.roots["r16"],
                record["r16"]["condition"]["path"],
                label="R16 condition",
            )
            object_payload, _ = _verified_payload(
                self.roots["r16"],
                record["r16"]["object_manifest"],
                label="R16 object metadata",
            )
            object_metadata = _read_json(
                object_payload, label="R16 object metadata"
            )
        expected_mesh_relative = (
            f"objects/{record['target_id']}/mesh_r16.npz"
        )
        mesh_sha256 = object_metadata.get("mesh_sha256")
        if (
            object_metadata.get("schema_version")
            != "pixal3d-comob-r16-mesh-object-v1"
            or object_metadata.get("source_scene_id") != record["scene_id"]
            or object_metadata.get("target_id") != record["target_id"]
            or object_metadata.get("mesh_relative_path")
            != expected_mesh_relative
            or not _is_sha256(mesh_sha256)
        ):
            raise ComobStage2SSDatasetError("R16 object mesh metadata drift")
        mesh_path = condition_path.parents[1] / "mesh_r16.npz"
        mesh_payload = _read_regular_payload_without_hash(
            mesh_path, label="R16 object mesh"
        )
        if (
            self.verify_pair_sha256
            and hashlib.sha256(mesh_payload).hexdigest() != mesh_sha256
        ):
            raise ComobStage2SSDatasetError("R16 object mesh content drift")
        mesh = _decode_npz(
            mesh_payload,
            expected=(
                "faces",
                "local_to_world",
                "vertices_render_world",
                "view_indices",
                "world_to_local",
            ),
            label="R16 object mesh",
        )
        vertices = mesh["vertices_render_world"]
        matrices_raw = mesh["local_to_world"]
        inverse_raw = mesh["world_to_local"]
        view_indices = mesh["view_indices"]
        faces = mesh["faces"]
        if (
            vertices.dtype != np.float64
            or vertices.ndim != 2
            or vertices.shape[1:] != (3,)
            or not len(vertices)
            or not np.isfinite(vertices).all()
            or matrices_raw.dtype != np.float64
            or matrices_raw.ndim != 3
            or matrices_raw.shape[1:] != (4, 4)
            or inverse_raw.dtype != np.float64
            or inverse_raw.shape != matrices_raw.shape
            or not np.isfinite(matrices_raw).all()
            or not np.isfinite(inverse_raw).all()
            or view_indices.dtype.kind not in "iu"
            or view_indices.shape != (len(matrices_raw),)
            or len(set(int(value) for value in view_indices))
            != len(view_indices)
            or faces.dtype != np.int64
            or faces.ndim != 2
            or faces.shape[1:] != (3,)
        ):
            raise ComobStage2SSDatasetError("R16 object mesh tensor drift")
        matrices = {
            int(view): np.ascontiguousarray(matrix)
            for view, matrix in zip(view_indices, matrices_raw)
        }
        matrix = matrices.get(view_index)
        if matrix is None or not np.array_equal(matrix, local_to_world):
            raise ComobStage2SSDatasetError("target mesh/R16 affine mismatch")
        target_min = float(vertices[:, 2].min())
        value = (target_min, matrices)
        self._target_floor_cache[target_key] = value
        while len(self._target_floor_cache) > self.max_cached_exact_objects:
            self._target_floor_cache.popitem(last=False)
        return target_min

    def _cached_exact_field(
        self, record: Mapping[str, Any]
    ) -> tuple[ExactSurfaceField, dict[str, Any]]:
        pair_map, object_relative = self._exact_object(record)
        view = int(record["view_index"])
        pair = pair_map.get(view)
        if pair is None:
            raise ComobStage2SSDatasetError("exact-depth pair is absent")
        condition_sha256 = (
            record["_minimal_condition_sha256"]
            if self._minimal_pair_mode
            else record["r16"]["condition"]["sha256"]
        )
        if (
            pair.get("pair_key") != record["pair_key"]
            or pair.get("grid_resolution") != 16
            or pair.get("flatten_order") != EXACT_DEPTH_FLATTEN_ORDER
            or pair.get("splat_policy") != EXACT_DEPTH_SPLAT_POLICY
            or pair.get("source_condition_sha256") != condition_sha256
            or pair.get("instance_label") != record["target_instance_label"]
            or pair.get("visible_pixel_count")
            != record["visibility"]["visible_pixels"]
            or not _is_sha256(pair.get("npz_sha256"))
            or not isinstance(pair.get("npz_size_bytes"), int)
        ):
            raise ComobStage2SSDatasetError("exact-depth pair metadata drift")
        relative = object_relative.joinpath(str(pair["npz_path"]))
        if self._minimal_pair_mode:
            path = self._minimal_artifact_path(
                record, "exact_depth", label="exact-depth pair NPZ"
            )
            expected_path = _safe_join(
                self.exact_depth_root,
                relative.as_posix(),
                label="exact-depth object-manifest pair NPZ",
            )
            if path != expected_path:
                raise ComobStage2SSDatasetError(
                    "minimal pair-index and exact object path disagree"
                )
            payload = _read_regular_payload_without_hash(
                path, label="exact-depth pair NPZ"
            )
            if len(payload) != pair["npz_size_bytes"]:
                raise ComobStage2SSDatasetError(
                    "minimal exact-depth pair size drift"
                )
            if (
                self.verify_exact_depth_pair_sha256
                and hashlib.sha256(payload).hexdigest() != pair["npz_sha256"]
            ):
                raise ComobStage2SSDatasetError(
                    "minimal exact-depth pair content drift"
                )
        else:
            expected_sha256 = self.exact_depth_record_index.expected_sha256(
                relative.as_posix()
            )
            if expected_sha256 != pair["npz_sha256"]:
                raise ComobStage2SSDatasetError(
                    "pair manifest differs from root-pinned membership"
                )
            path = _safe_join(
                self.exact_depth_root,
                relative.as_posix(),
                label="exact-depth pair NPZ",
            )
            snapshot = read_stable_regular_file(path)
            if (
                snapshot.sha256 != expected_sha256
                or snapshot.size_bytes != pair["npz_size_bytes"]
            ):
                raise ComobStage2SSDatasetError(
                    "exact-depth pair differs from root-pinned membership"
                )
            payload = snapshot.payload
        arrays = _decode_npz(
            payload,
            expected=EXACT_DEPTH_ARRAY_NAMES,
            label="exact-depth pair",
        )
        field = _validate_exact_depth_arrays(
            arrays,
            source_visible_pixel_count=int(pair["visible_pixel_count"]),
        )
        if int(field.depth_valid_mask.sum()) != pair.get("valid_cell_count"):
            raise ComobStage2SSDatasetError("exact-depth valid-cell count drift")
        return field, pair

    def _load_pair(
        self,
        record: Mapping[str, Any],
        *,
        include_debug: bool,
        input_variant: str | None = None,
        variant_occurrence: int = 0,
        crop_geometry_mode: str = "visible",
    ) -> dict[str, Any]:
        sample = super()._load_pair(
            record,
            include_debug=True,
            input_variant=input_variant,
            variant_occurrence=variant_occurrence,
            crop_geometry_mode=crop_geometry_mode,
        )
        debug = sample["_comob_stage2_debug"]
        augmentation_applied = bool(debug["augmentation_applied"])
        scene_depth: np.ndarray | None = None
        effective_visible: np.ndarray | None = None
        if augmentation_applied or include_debug:
            depth_path = _verify_raw_size_only(
                self.roots["raw"],
                record["raw"]["scene_depth"],
                label="scene depth",
            )
            scene_depth = _read_comob_depth_cached(str(depth_path))
            effective_visible = np.ascontiguousarray(
                np.asarray(debug["physical_target_visible"], dtype=np.bool_)
                & ~np.asarray(debug["augmentation_mask"], dtype=np.bool_)
                & np.isfinite(scene_depth)
                & (scene_depth > 0.0)
                & (scene_depth < 1.0e4)
            )
        if augmentation_applied:
            assert scene_depth is not None and effective_visible is not None
            camera = self._camera(record)
            view = camera["views"][int(record["view_index"])]
            field = build_exact_surface_field(
                scene_depth=scene_depth,
                visible_mask=effective_visible,
                intrinsics=np.asarray(view["intrinsics_K"], dtype=np.float64),
                cam2world=np.asarray(view["cam2world"], dtype=np.float64),
                local_to_world=sample["scene_local_to_world"].numpy().astype(
                    np.float64, copy=False
                ),
                grid_resolution=16,
            )
            field_source = "runtime-effective-visible-resplat"
            pair_metadata = None
        else:
            field, pair_metadata = self._cached_exact_field(record)
            field_source = (
                "minimal-pair-index-physical-visibility-sidecar"
                if self._minimal_pair_mode
                else "sealed-physical-visibility-sidecar"
            )
        if (
            field.source_visible_pixel_count > 0
            and not field.depth_valid_mask.any()
        ):
            raise ComobStage2SSDatasetError(
                "visible exact-depth points produced no canonical R16 cell"
            )
        shape = (16, 16, 16)
        spec = self.exact_depth_floor_spec
        relation_source_policy = self._physical_relation_source_policy()
        if relation_source_policy not in {
            LEGACY_PREOCCUPIED_RELATION_SOURCE,
            SUCCESSOR_RELATION_SOURCE,
        }:
            raise ComobStage2SSDatasetError(
                "unsupported physical relation source policy"
            )
        local_to_world = sample["scene_local_to_world"].numpy().astype(
            np.float64, copy=False
        )
        floor_metadata = record["virtual_floor"]
        floor_surface = np.asarray(
            debug["virtual_floor_surface_mask"], dtype=np.bool_
        ).copy()
        floor_valid = bool(spec.use_floor and floor_surface.any())
        if floor_valid:
            floor_z = float(floor_metadata["floor_z_render"])
            cell_size = float(floor_metadata["cell_size_render_world"])
            if not np.isfinite(cell_size) or cell_size <= 0.0:
                raise ComobStage2SSDatasetError(
                    "virtual-floor cell size is invalid"
                )
            target_min = self._target_min_render_z(
                record, local_to_world=local_to_world
            )
            onto_support, floor_delta = target_contacts_floor(
                target_min_world_z=target_min,
                floor_z_world=floor_z,
                cell_size_world=cell_size,
                contact_tolerance_cells=spec.contact_tolerance_cells,
                penetration_tolerance_cells=spec.penetration_tolerance_cells,
            )
        else:
            floor_surface.fill(False)
            floor_z = float("nan")
            floor_delta = float("nan")
            onto_support = False
            sample["preoccupied_mask"] = torch.from_numpy(
                np.asarray(
                    debug["context_preoccupied_mask"], dtype=np.bool_
                ).reshape(shape).copy()
            )
            sample["preoccupied_surface_normal"] = torch.from_numpy(
                np.asarray(
                    debug["context_preoccupied_normal_local"],
                    dtype=np.float32,
                ).reshape(*shape, 3).copy()
            )
        floor_relation_active = bool(
            floor_valid
            and onto_support
            and spec.use_physical_relation
            and relation_source_policy
            == LEGACY_PREOCCUPIED_RELATION_SOURCE
        )
        relation_valid = (
            floor_surface.copy()
            if floor_relation_active
            else np.zeros(FIXED_GRID_TOKEN_COUNT, dtype=np.bool_)
        )
        relation_ids = np.zeros(FIXED_GRID_TOKEN_COUNT, dtype=np.int64)
        relation_ids[relation_valid] = spec.onto_support_id
        relation_domain = relation_valid.copy()
        simulation_interaction: str | None = None
        simulation_mapping: dict[str, int] = {}
        simulation_relation_cell_counts: dict[str, int] = {}

        if (
            spec.use_physical_relation
            and self.simulation_relation_index is not None
        ):
            camera = self._camera(record)
            instance_labels = camera["instance_labels"]
            context_objects = [
                object_id
                for object_id in record["objects_rendered"]
                if object_id != record["target_id"]
            ]
            try:
                simulation_interaction, simulation_mapping = (
                    self.simulation_relation_index.lookup(
                        scene_id=record["scene_id"],
                        target_id=record["target_id"],
                        context_object_ids=context_objects,
                    )
                )
            except ComobSimulationRelationError as exc:
                raise ComobStage2SSDatasetError(
                    "CoMoB simulation relation lookup differs from pair"
                ) from exc
            if (
                relation_source_policy
                == LEGACY_PREOCCUPIED_RELATION_SOURCE
            ):
                context_surface = np.asarray(
                    debug["context_preoccupied_mask"], dtype=np.bool_
                )
                context_instance = np.asarray(
                    debug["context_preoccupied_instance_id"], dtype=np.int32
                )
                relation_domain |= context_surface
                relation_valid[context_surface] = True
                for object_id in context_objects:
                    object_cells = context_surface & (
                        context_instance == int(instance_labels[object_id])
                    )
                    relation_id = int(simulation_mapping[object_id])
                    relation_ids[object_cells] = relation_id
                    simulation_relation_cell_counts[object_id] = int(
                        object_cells.sum()
                    )

        preoccupied = sample["preoccupied_mask"].numpy().reshape(-1)
        if (
            np.any(floor_surface & ~preoccupied)
            or np.any(relation_valid & ~preoccupied)
            or not np.array_equal(relation_valid, relation_domain)
            or np.any(relation_ids[~relation_valid] != 0)
            or np.any(relation_ids < 0)
            or np.any(relation_ids >= spec.physical_relation_vocab_size)
        ):
            raise ComobStage2SSDatasetError(
                "CoMoB floor/relation tensor contract drift"
            )
        sample.update(
            {
                "exact_depth_valid_mask": torch.from_numpy(
                    field.depth_valid_mask.reshape(shape).copy()
                ),
                "surface_offset_cells": torch.from_numpy(
                    field.surface_offset_cells.reshape(*shape, 3).copy()
                ),
                "ray_direction_local": torch.from_numpy(
                    field.ray_direction_local.reshape(*shape, 3).copy()
                ),
                "exact_depth_source_pixel_id": torch.from_numpy(
                    field.source_pixel_id.reshape(shape).copy()
                ),
                "floor_surface_mask": torch.from_numpy(
                    floor_surface.reshape(shape).copy()
                ),
                "physical_attribute_ids": torch.from_numpy(
                    relation_ids.reshape(shape).copy()
                ),
                "physical_attribute_valid_mask": torch.from_numpy(
                    relation_valid.reshape(shape).copy()
                ),
                "floor_valid": torch.tensor(floor_valid, dtype=torch.bool),
                "floor_z_world": torch.tensor(floor_z, dtype=torch.float32),
                "target_floor_delta_world": torch.tensor(
                    floor_delta, dtype=torch.float32
                ),
                "onto_support_label": torch.tensor(
                    floor_relation_active, dtype=torch.bool
                ),
                "exact_depth_source_visible_pixel_count": torch.tensor(
                    field.source_visible_pixel_count, dtype=torch.int64
                ),
            }
        )
        debug["_physical_relation_successor_context"] = {
            "source_policy": relation_source_policy,
            "simulation_interaction": simulation_interaction,
            "mapping": dict(simulation_mapping),
        }
        try:
            sample = self._postprocess_exact_sample(
                record=record,
                sample=sample,
                base_debug=debug,
                include_debug=include_debug,
            )
        finally:
            debug.pop("_physical_relation_successor_context", None)
        if include_debug:
            assert scene_depth is not None and effective_visible is not None
            camera = self._camera(record)
            view = camera["views"][int(record["view_index"])]
            projection = reconstruct_r16_projection(
                sample["scene_local_to_world"].numpy().astype(np.float64),
                np.asarray(view["intrinsics_K"], dtype=np.float64),
                np.asarray(view["cam2world"], dtype=np.float64),
            )
            debug["r16_node_pixels"] = projection.node_pixels.copy()
            debug["cached_depth_delta_cells"] = sample[
                "cached_depth_delta_cells"
            ].numpy().copy()
            debug["exact_depth"] = {
                "field_source": field_source,
                "scene_depth": np.asarray(scene_depth).copy(),
                "effective_physical_visible": effective_visible.copy(),
                "exact_depth_valid_mask": field.depth_valid_mask.copy(),
                "surface_offset_cells": field.surface_offset_cells.copy(),
                "ray_direction_local": field.ray_direction_local.copy(),
                "surface_point_local": field.surface_point_local.copy(),
                "source_pixel_id": field.source_pixel_id.copy(),
                "source_visible_pixel_count": field.source_visible_pixel_count,
                "pair_metadata": pair_metadata,
                "manifest_sha256": self.exact_depth_manifest_sha256,
                "floor_surface_mask": floor_surface.copy(),
                "floor_valid": floor_valid,
                "floor_z_world": floor_z,
                "target_floor_delta_world": floor_delta,
                "onto_support_label": floor_relation_active,
                "physical_attribute_ids": relation_ids.copy(),
                "physical_attribute_valid_mask": relation_valid.copy(),
                "simulation_interaction": simulation_interaction,
                "simulation_relation_mapping": {
                    object_id: PHYSICAL_RELATION_NAMES[relation_id]
                    for object_id, relation_id in simulation_mapping.items()
                },
                "simulation_relation_cell_counts": (
                    simulation_relation_cell_counts
                ),
            }
        else:
            sample.pop("_comob_stage2_debug", None)
        return sample


class ComobTwoStageExactDepthSparseStructureDataset(
    ComobStage2ExactDepthSparseStructureDataset
):

    dataset_name = "comob-two-stage-exact-depth-sparse-structure"

    def __init__(
        self,
        *args,
        input_variant_recipe: str,
        **kwargs,
    ) -> None:
        if input_variant_recipe not in COMOB_INPUT_VARIANT_RECIPES:
            raise ValueError(
                "input_variant_recipe must be stage1_complete or "
                "stage2_25_25_50"
            )
        self.input_variant_recipe = input_variant_recipe
        self._input_variant_cycle = COMOB_INPUT_VARIANT_RECIPES[
            input_variant_recipe
        ]
        super().__init__(*args, **kwargs)
        if self.augmentation.get("augmentation_enabled"):
            raise ValueError(
                "two-stage recipe forbids the legacy rectangle augmentation"
            )
        synthetic_enabled = self.synthetic_occlusion_spec.enabled
        if (input_variant_recipe == COMOB_STAGE2_25_25_50_RECIPE) != (
            synthetic_enabled
        ):
            raise ValueError(
                "synthetic occlusion must be enabled exactly for Stage 2"
            )
        self._physical_pair_count = super().__len__()

    def __len__(self) -> int:
        physical = getattr(self, "_physical_pair_count", super().__len__())
        return physical * len(self._input_variant_cycle)

    def _logical_sample(self, index: int) -> tuple[int, str, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        period = len(self._input_variant_cycle)
        physical_index, occurrence = divmod(index, period)
        return physical_index, self._input_variant_cycle[occurrence], occurrence

    def variant_at(self, index: int) -> str:
        """Return the three-way appearance label without touching artifacts."""
        _, variant, _ = self._logical_sample(index)
        return variant

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": "comob-two-stage-exact-depth-resume-v1",
            "parent": super().resume_identity,
            "input_variant_recipe": self.input_variant_recipe,
            "input_variant_cycle": list(self._input_variant_cycle),
            "physical_pair_count": self._physical_pair_count,
            "logical_sample_count": len(self),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        physical_index, variant, occurrence = self._logical_sample(index)
        record = None
        try:
            record = self._record_at(physical_index)
            return self._load_pair(
                record,
                include_debug=False,
                input_variant=variant,
                variant_occurrence=occurrence,
            )
        except Exception as exc:
            if isinstance(exc, ComobStage2SSDatasetError) and str(exc).startswith(
                "index="
            ):
                raise
            error_type = (
                ComobStage2SSReadError
                if isinstance(exc, ComobStage2SSReadError)
                else ComobStage2SSDatasetError
            )
            pair_key = "unavailable" if record is None else record["pair_key"]
            raise error_type(
                f"index={index} physical_index={physical_index} "
                f"variant={variant} pair_key={pair_key}: {exc}"
            ) from exc

    def debug_sample(self, index: int) -> dict[str, Any]:
        physical_index, variant, occurrence = self._logical_sample(index)
        return self._load_pair(
            self._record_at(physical_index),
            include_debug=True,
            input_variant=variant,
            variant_occurrence=occurrence,
        )


__all__ = [
    "COMOB_MINIMAL_PAIR_INDEX_SCHEMA",
    "COMOB_INPUT_VARIANT_RECIPES",
    "COMOB_R16_ARRAY_NAMES",
    "COMOB_STAGE2_EXACT_DEPTH_DATASET_NAME",
    "COMOB_STAGE2_SS_DATASET_NAME",
    "ComobStage2ExactDepthSparseStructureDataset",
    "ComobTwoStageExactDepthSparseStructureDataset",
    "ComobStage2SSDatasetError",
    "ComobStage2SSReadError",
    "ComobStage2SparseStructureDataset",
]
