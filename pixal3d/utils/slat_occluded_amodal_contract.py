"""Exact image/validity contract for occluded-amodal Shape-SLat training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


BEHAVIOR_SCHEMA = "pixal3d_slat_occluded_amodal_behavior_v2"
JOIN_ROW_SCHEMA = "pixal3d_slat_occluded_amodal_join_row_v1"
JOIN_ROOT_SCHEMA = "pixal3d_slat_occluded_amodal_join_receipt_v1"
CAPABILITY_NONE = "none"
CAPABILITY_MASKED_DUAL_NULL = "masked_dual_null_v1"
PAIR_SEPARATOR = "\x1f"
SAMPLE_VARIANT_SEPARATOR = "\x1e"
SAMPLE_OCCURRENCE_SEPARATOR = "\x1d"
COMPLETE_OFFSETS = frozenset({0, 1, 2})
PARTIAL_OFFSETS = frozenset({3, 4, 5, 6, 7, 8, 9})
LOGICAL_PERIOD = 10
IMAGE_SIZE = 512
DINO_IMAGE_SIZE = 1024
DINO_PATCH_GRID = 64
DINO_PATCH_SIZE = 16
NAF_IMAGE_SIZE = 512


JOIN_ROW_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "pair_key",
        "scene_id",
        "room_id",
        "target_id",
        "view_index",
        "target_instance_id",
        "latent",
        "surface",
        "geometry",
        "camera",
        "image_sources",
        "eligibility",
        "source_artifact_sha256",
    }
)
JOIN_ROOT_FIELDS = frozenset(
    {
        "schema_version",
        "status",
        "canonical_encoding",
        "row_schema_version",
        "rows_file",
        "row_count",
        "ordered_row_sha256",
        "ordered_pair_key_lf_sha256",
        "counts",
        "source_roots",
        "source_artifacts",
        "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256",
        "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256",
        "publication_protocol",
        "identity_sha256",
    }
)


class SLatOccludedAmodalContractError(ValueError):
    """Stable fail-closed error for active Shape-SLat conditioning."""


def _require_digest(value: Any, *, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise SLatOccludedAmodalContractError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise SLatOccludedAmodalContractError(
            f"{label} is not SHA-256"
        ) from exc
    return text


def _require_relative_posix(value: Any, *, label: str) -> str:
    text = str(value)
    path = PurePosixPath(text)
    if (
        not text
        or path.is_absolute()
        or path.as_posix() != text
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise SLatOccludedAmodalContractError(
            f"{label} is not canonical relative POSIX"
        )
    return text


def _validate_join_file(value: Any, *, label: str) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "size_bytes", "sha256", "st_dev"
    }:
        raise SLatOccludedAmodalContractError(f"{label} file schema differs")
    if int(value["size_bytes"]) <= 0 or int(value["st_dev"]) < 0:
        raise SLatOccludedAmodalContractError(f"{label} file identity differs")
    _require_digest(value["sha256"], label=f"{label} file")


def _validate_shape(value: Any, *, label: str) -> None:
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(item, bool) or int(item) < 0 for item in value)
    ):
        raise SLatOccludedAmodalContractError(f"{label} shape differs")


def validate_join_row_record(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the exact nested v1 row ABI without touching source files."""

    if not isinstance(value, Mapping) or set(value) != JOIN_ROW_TOP_LEVEL_FIELDS:
        raise SLatOccludedAmodalContractError("join row top-level fields differ")
    if value.get("schema_version") != JOIN_ROW_SCHEMA:
        raise SLatOccludedAmodalContractError("join row schema version differs")
    scene_id, target_id, view_index = split_pair_key(str(value["pair_key"]))
    if (
        value["scene_id"] != scene_id
        or value["target_id"] != target_id
        or int(value["view_index"]) != view_index
        or not scene_id.endswith("/" + str(value["room_id"]))
        or int(value["target_instance_id"]) <= 0
    ):
        raise SLatOccludedAmodalContractError("join row pair identity differs")

    latent = value["latent"]
    if not isinstance(latent, Mapping) or set(latent) != {
        "relative_path",
        "file",
        "coords_dtype",
        "coords_shape",
        "feats_dtype",
        "feats_shape",
        "coords_payload_sha256",
        "feats_payload_sha256",
        "coords_feats_payload_sha256",
    }:
        raise SLatOccludedAmodalContractError("join latent fields differ")
    _require_relative_posix(latent["relative_path"], label="latent path")
    _validate_join_file(latent["file"], label="latent")
    if latent["coords_dtype"] != "int32" or latent["feats_dtype"] != "float32":
        raise SLatOccludedAmodalContractError("join latent dtype differs")
    _validate_shape(latent["coords_shape"], label="latent coords")
    _validate_shape(latent["feats_shape"], label="latent feats")
    if (
        latent["coords_shape"][1:] != [3]
        or latent["feats_shape"] != [latent["coords_shape"][0], 32]
    ):
        raise SLatOccludedAmodalContractError("join latent shape ABI differs")
    for key in (
        "coords_payload_sha256",
        "feats_payload_sha256",
        "coords_feats_payload_sha256",
    ):
        _require_digest(latent[key], label=f"latent {key}")

    surface = value["surface"]
    if not isinstance(surface, Mapping) or set(surface) != {
        "relative_path",
        "file",
        "pair_ordinal",
        "logical_key",
        "row_start",
        "row_stop",
        "coords_dtype",
        "coords_shape",
        "coords_payload_sha256",
        "features_dtype",
        "features_shape",
        "features_payload_sha256",
        "cache_payload_sha256",
        "target_transform_sha256",
        "context_closure_sha256",
        "latent_coords_sha256",
        "latent_payload_sha256",
    }:
        raise SLatOccludedAmodalContractError("join surface fields differ")
    _require_relative_posix(surface["relative_path"], label="surface path")
    _validate_join_file(surface["file"], label="surface")
    logical_key = surface["logical_key"]
    if not isinstance(logical_key, Mapping) or set(logical_key) != {
        "dataset_name",
        "scene_id",
        "target_id",
        "view_idx",
        "pipeline_stage_id",
        "runtime_grid_resolution",
    } or (
        logical_key["scene_id"] != scene_id
        or logical_key["target_id"] != target_id
        or int(logical_key["view_idx"]) != view_index
        or int(logical_key["runtime_grid_resolution"]) != 64
        or not isinstance(logical_key["dataset_name"], str)
        or not logical_key["dataset_name"]
        or not isinstance(logical_key["pipeline_stage_id"], str)
        or not logical_key["pipeline_stage_id"]
    ):
        raise SLatOccludedAmodalContractError(
            "join surface logical key differs"
        )
    if (
        int(surface["pair_ordinal"]) < 0
        or int(surface["row_start"]) < 0
        or int(surface["row_stop"]) < int(surface["row_start"])
        or surface["coords_dtype"] != "int32"
        or surface["features_dtype"] != "float32"
        or surface["coords_shape"] != latent["coords_shape"]
        or surface["features_shape"] != [latent["coords_shape"][0], 10]
        or surface["coords_payload_sha256"]
        != latent["coords_payload_sha256"]
    ):
        raise SLatOccludedAmodalContractError("join surface array ABI differs")
    for key in (
        "coords_payload_sha256",
        "features_payload_sha256",
        "cache_payload_sha256",
        "target_transform_sha256",
        "context_closure_sha256",
        "latent_coords_sha256",
        "latent_payload_sha256",
    ):
        _require_digest(surface[key], label=f"surface {key}")

    geometry = value["geometry"]
    if not isinstance(geometry, Mapping) or set(geometry) != {
        "pair_identity",
        "condition_relative_path",
        "condition_file",
        "object_manifest_relative_path",
        "object_manifest_file",
        "full_to_crop",
        "full_to_crop_dtype",
        "full_to_crop_shape",
        "full_to_crop_payload_sha256",
        "feature_queries_ndc_dtype",
        "feature_queries_ndc_shape",
        "feature_queries_ndc_payload_sha256",
        "front_mask_dtype",
        "front_mask_shape",
        "front_mask_payload_sha256",
        "in_crop_mask_dtype",
        "in_crop_mask_shape",
        "in_crop_mask_payload_sha256",
        "local_to_world",
        "local_to_world_dtype",
        "local_to_world_shape",
        "local_to_world_payload_sha256",
    }:
        raise SLatOccludedAmodalContractError("join geometry fields differ")
    pair_identity = geometry["pair_identity"]
    if not isinstance(pair_identity, Mapping) or set(pair_identity) != {
        "scene_id",
        "target_id",
        "view_index",
        "pair_schema_version",
        "pair_payload_sha256",
    } or (
        pair_identity["scene_id"] != scene_id
        or pair_identity["target_id"] != target_id
        or int(pair_identity["view_index"]) != view_index
        or pair_identity["pair_schema_version"]
        != "3dfront-camera-r16-pair-v1"
    ):
        raise SLatOccludedAmodalContractError("geometry pair identity differs")
    _require_digest(pair_identity["pair_payload_sha256"], label="geometry pair")
    for key in ("condition_relative_path", "object_manifest_relative_path"):
        _require_relative_posix(geometry[key], label=f"geometry {key}")
    _validate_join_file(geometry["condition_file"], label="geometry condition")
    _validate_join_file(
        geometry["object_manifest_file"], label="geometry object manifest"
    )
    expected_arrays = {
        "full_to_crop": ("float64", [3, 3]),
        "feature_queries_ndc": ("float32", [latent["coords_shape"][0], 2]),
        "front_mask": ("uint8", [latent["coords_shape"][0]]),
        "in_crop_mask": ("uint8", [latent["coords_shape"][0]]),
        "local_to_world": ("float64", [4, 4]),
    }
    for name, (dtype, shape) in expected_arrays.items():
        if (
            geometry[f"{name}_dtype"] != dtype
            or geometry[f"{name}_shape"] != shape
        ):
            raise SLatOccludedAmodalContractError(
                f"geometry {name} dtype/shape differs"
            )
        _require_digest(
            geometry[f"{name}_payload_sha256"], label=f"geometry {name}"
        )
    for name in ("full_to_crop", "local_to_world"):
        matrix = np.asarray(geometry[name])
        if (
            list(matrix.shape) != expected_arrays[name][1]
            or not np.issubdtype(matrix.dtype, np.number)
            or not bool(np.isfinite(matrix).all())
        ):
            raise SLatOccludedAmodalContractError(
                f"geometry {name} literal matrix differs"
            )

    camera = value["camera"]
    if not isinstance(camera, Mapping) or set(camera) != {
        "relative_path",
        "file",
        "intrinsics_K",
        "intrinsics_dtype",
        "intrinsics_shape",
        "intrinsics_payload_sha256",
        "cam2world",
        "cam2world_dtype",
        "cam2world_shape",
        "cam2world_payload_sha256",
    }:
        raise SLatOccludedAmodalContractError("join camera fields differ")
    _require_relative_posix(camera["relative_path"], label="camera path")
    _validate_join_file(camera["file"], label="camera")
    if (
        camera["intrinsics_dtype"] != "float64"
        or camera["intrinsics_shape"] != [3, 3]
        or camera["cam2world_dtype"] != "float64"
        or camera["cam2world_shape"] != [4, 4]
    ):
        raise SLatOccludedAmodalContractError("join camera array ABI differs")
    _require_digest(camera["intrinsics_payload_sha256"], label="camera K")
    _require_digest(camera["cam2world_payload_sha256"], label="camera pose")
    for name, shape in (("intrinsics_K", [3, 3]), ("cam2world", [4, 4])):
        matrix = np.asarray(camera[name])
        if (
            list(matrix.shape) != shape
            or not np.issubdtype(matrix.dtype, np.number)
            or not bool(np.isfinite(matrix).all())
        ):
            raise SLatOccludedAmodalContractError(
                f"camera {name} literal matrix differs"
            )

    image_sources = value["image_sources"]
    if not isinstance(image_sources, Mapping) or set(image_sources) != {
        "scene_rgb", "owner", "target_rgba"
    }:
        raise SLatOccludedAmodalContractError("join image inventory differs")
    for name, expected_channels in (
        ("scene_rgb", 3), ("owner", None), ("target_rgba", 4)
    ):
        row = image_sources[name]
        if not isinstance(row, Mapping) or set(row) != {
            "relative_path",
            "file",
            "decoded_dtype",
            "decoded_shape",
            "decoded_payload_sha256",
        }:
            raise SLatOccludedAmodalContractError(
                f"join image {name} fields differ"
            )
        _require_relative_posix(row["relative_path"], label=f"image {name}")
        _validate_join_file(row["file"], label=f"image {name}")
        _validate_shape(row["decoded_shape"], label=f"image {name}")
        if row["decoded_dtype"] not in {"uint8", "uint16", "int32", "int64"}:
            raise SLatOccludedAmodalContractError(
                f"image {name} decoded dtype differs"
            )
        if expected_channels is not None and row["decoded_shape"][-1:] != [
            expected_channels
        ]:
            raise SLatOccludedAmodalContractError(
                f"image {name} decoded channel count differs"
            )
        _require_digest(
            row["decoded_payload_sha256"], label=f"image {name} decoded"
        )
    scene_shape = image_sources["scene_rgb"]["decoded_shape"]
    owner_shape = image_sources["owner"]["decoded_shape"]
    target_shape = image_sources["target_rgba"]["decoded_shape"]
    if (
        len(scene_shape) != 3
        or len(owner_shape) != 2
        or len(target_shape) != 3
        or scene_shape[:2] != owner_shape
        or target_shape[:2] != owner_shape
    ):
        raise SLatOccludedAmodalContractError(
            "join decoded image alignment differs"
        )

    eligibility = value["eligibility"]
    if not isinstance(eligibility, Mapping) or set(eligibility) != {
        "visible_pixels",
        "amodal_pixels",
        "known_occluder_pixels",
        "status",
        "base_index",
        "receipt_row_sha256",
    }:
        raise SLatOccludedAmodalContractError("join eligibility fields differ")
    if (
        eligibility["status"] != "selected-visible-ge-10pct-v1"
        or int(eligibility["visible_pixels"]) < 64
        or int(eligibility["amodal_pixels"])
        < int(eligibility["visible_pixels"])
        or 10 * int(eligibility["visible_pixels"])
        < int(eligibility["amodal_pixels"])
        or int(eligibility["known_occluder_pixels"]) < 0
        or int(eligibility["base_index"]) < 0
    ):
        raise SLatOccludedAmodalContractError("join eligibility values differ")
    _require_digest(eligibility["receipt_row_sha256"], label="eligibility row")
    artifacts = value["source_artifact_sha256"]
    if not isinstance(artifacts, Mapping) or set(artifacts) != {
        "eligibility_receipt",
        "latent_snapshot",
        "surface_index",
        "geometry_manifest",
    }:
        raise SLatOccludedAmodalContractError("join row source artifacts differ")
    for key, digest in artifacts.items():
        _require_digest(digest, label=f"join source {key}")
    expected_source_digests = {
        "eligibility_receipt": (
            "88f0e3758e3f8c8044d1e62d72f5efbb7eee9a1840ad1e4e0f367a8fc6447471"
        ),
        "latent_snapshot": (
            "b3c04420d3b533ad5b637a068af19db874d1be9ced96ec3978e5483ce76c2a05"
        ),
        "surface_index": (
            "3bf5023c190f62d4d32e4a4d24e695bc551525eec7d0abc48e02a276fa44a7b0"
        ),
        "geometry_manifest": (
            "3539162a5f868cdb6a0c50448f004d73c2b5be756431669905047dbde8715c1e"
        ),
    }
    if dict(artifacts) != expected_source_digests:
        raise SLatOccludedAmodalContractError(
            "join row frozen source digests differ"
        )
    return dict(value)


def validate_join_root_record(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate exact completed-root fields before any row/source use."""

    if not isinstance(value, Mapping) or set(value) != JOIN_ROOT_FIELDS:
        raise SLatOccludedAmodalContractError("join root fields differ")
    if (
        value.get("schema_version") != JOIN_ROOT_SCHEMA
        or value.get("status") != "complete"
        or value.get("canonical_encoding")
        != "utf8-sort_keys-compact-one-terminal-lf-v1"
        or value.get("row_schema_version") != JOIN_ROW_SCHEMA
    ):
        raise SLatOccludedAmodalContractError("join root literals differ")
    rows = value["rows_file"]
    if not isinstance(rows, Mapping) or set(rows) != {
        "relative_path", "size_bytes", "sha256"
    }:
        raise SLatOccludedAmodalContractError("join rows-file fields differ")
    _require_relative_posix(rows["relative_path"], label="join rows path")
    if int(rows["size_bytes"]) <= 0:
        raise SLatOccludedAmodalContractError("join rows size differs")
    for key in (
        "sha256",
        "ordered_row_sha256",
        "ordered_pair_key_lf_sha256",
        "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256",
        "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256",
        "identity_sha256",
    ):
        digest = rows[key] if key == "sha256" else value[key]
        _require_digest(digest, label=f"join root {key}")
    if rows["sha256"] != value["ordered_row_sha256"]:
        raise SLatOccludedAmodalContractError("join row digests differ")
    if (
        int(value["row_count"]) != 120_624
        or value["ordered_pair_key_lf_sha256"]
        != "cee8a1f1b156bb6d7514aab98b4981ab50fa642a0c999485bd0c14ad40924cda"
    ):
        raise SLatOccludedAmodalContractError(
            "join frozen row count/order digest differs"
        )
    counts = value["counts"]
    if not isinstance(counts, Mapping) or dict(counts) != {
        "pairs": 120_624,
        "scenes": 6_667,
        "scene_objects": 35_123,
        "scene_views": 42_879,
    }:
        raise SLatOccludedAmodalContractError("join aggregate counts differ")
    if not isinstance(value["source_roots"], Mapping) or set(
        value["source_roots"]
    ) != {"raw", "geometry", "latent", "surface"}:
        raise SLatOccludedAmodalContractError("join source roots differ")
    artifacts = value["source_artifacts"]
    if not isinstance(artifacts, Mapping) or set(artifacts) != {
        "eligibility",
        "latent_snapshot",
        "surface",
        "geometry",
    }:
        raise SLatOccludedAmodalContractError("join source artifacts differ")
    for label, row in artifacts.items():
        if not isinstance(row, Mapping) or set(row) != {
            "path", "size_bytes", "sha256", "st_dev"
        }:
            raise SLatOccludedAmodalContractError(
                f"join source artifact schema differs: {label}"
            )
        _validate_join_file(
            {key: row[key] for key in ("size_bytes", "sha256", "st_dev")},
            label=f"join source artifact {label}",
        )
    frozen_source_digests = {
        "eligibility": (
            "88f0e3758e3f8c8044d1e62d72f5efbb7eee9a1840ad1e4e0f367a8fc6447471"
        ),
        "latent_snapshot": (
            "b3c04420d3b533ad5b637a068af19db874d1be9ced96ec3978e5483ce76c2a05"
        ),
        "surface": (
            "3bf5023c190f62d4d32e4a4d24e695bc551525eec7d0abc48e02a276fa44a7b0"
        ),
        "geometry": (
            "3539162a5f868cdb6a0c50448f004d73c2b5be756431669905047dbde8715c1e"
        ),
    }
    if {
        label: row["sha256"] for label, row in artifacts.items()
    } != frozen_source_digests:
        raise SLatOccludedAmodalContractError(
            "join root frozen source digests differ"
        )
    if value["publication_protocol"] != (
        "same-fs-fsync-root-last-renameat2-noreplace-parent-fsync-v1"
    ):
        raise SLatOccludedAmodalContractError("join publication protocol differs")
    return dict(value)


def canonical_json_bytes(value: Any) -> bytes:
    """Encode canonical JSON with exactly one terminal LF."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SLatOccludedAmodalContractError(
            "value is not canonical-JSON encodable"
        ) from exc
    return (payload + "\n").encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_payload_sha256(*arrays: np.ndarray) -> str:
    """Hash dtype/shape/bytes; values with equal bytes but different ABI differ."""
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"|")
        digest.update(",".join(map(str, array.shape)).encode("ascii"))
        digest.update(b"|")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _canonical_identifier(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SLatOccludedAmodalContractError(f"{label} must be non-empty text")
    if unicodedata.normalize("NFC", value) != value:
        raise SLatOccludedAmodalContractError(f"{label} must already be NFC")
    return value


def make_pair_key(scene_id: str, target_id: str, view_index: int) -> str:
    scene = _canonical_identifier(scene_id, label="scene_id")
    target = _canonical_identifier(target_id, label="target_id")
    if PAIR_SEPARATOR in scene or PAIR_SEPARATOR in target:
        raise SLatOccludedAmodalContractError(
            "pair identifiers cannot contain U+001F"
        )
    if isinstance(view_index, bool) or not 0 <= int(view_index) <= 9999:
        raise SLatOccludedAmodalContractError("view_index must fit four digits")
    return f"{scene}{PAIR_SEPARATOR}{target}{PAIR_SEPARATOR}{int(view_index):04d}"


def split_pair_key(value: str) -> tuple[str, str, int]:
    key = _canonical_identifier(value, label="pair_key")
    parts = key.split(PAIR_SEPARATOR)
    if len(parts) != 3 or len(parts[2]) != 4 or not parts[2].isdigit():
        raise SLatOccludedAmodalContractError("pair_key schema differs")
    scene, target, view_text = parts
    if make_pair_key(scene, target, int(view_text)) != key:
        raise SLatOccludedAmodalContractError("pair_key is not canonical")
    return scene, target, int(view_text)


def logical_variant(logical_index: int) -> tuple[str, int, int]:
    """Return variant, occurrence, and physical pair index for exact 3:7."""
    if isinstance(logical_index, bool) or int(logical_index) < 0:
        raise SLatOccludedAmodalContractError("logical_index must be non-negative")
    index = int(logical_index)
    pair_index, offset = divmod(index, LOGICAL_PERIOD)
    if offset in COMPLETE_OFFSETS:
        return "complete", offset, pair_index
    return "partial", offset - 3, pair_index


def make_sample_key(pair_key: str, variant: str, occurrence: int) -> str:
    split_pair_key(pair_key)
    limits = {"complete": 3, "partial": 7}
    if variant not in limits or isinstance(occurrence, bool) or not (
        0 <= int(occurrence) < limits[variant]
    ):
        raise SLatOccludedAmodalContractError("variant occurrence differs")
    return (
        f"{pair_key}{SAMPLE_VARIANT_SEPARATOR}{variant}"
        f"{SAMPLE_OCCURRENCE_SEPARATOR}{int(occurrence):04d}"
    )


@dataclass(frozen=True)
class VariantRoles:
    """Raw-frame roles and supports shared by image and validity builders."""

    visible: np.ndarray
    amodal: np.ndarray
    revealed: np.ndarray
    partial_ignore: np.ndarray
    complete_ignore: np.ndarray
    background: np.ndarray


@dataclass(frozen=True)
class ControlledImagePair:
    """Lossless raw canvases; complete differs from partial only on ``revealed``."""

    partial_rgb8: np.ndarray
    complete_rgb8: np.ndarray
    roles: VariantRoles


@dataclass(frozen=True)
class WarpedVariant:
    """Exact 512 image plus the conservative ignore/validity support."""

    rgb8: np.ndarray
    ignore_support: np.ndarray
    valid_high: np.ndarray


@dataclass(frozen=True)
class ProjectedValidityResult:
    """Projected feature payloads and exact low/high validity weights."""

    projected: torch.Tensor
    dino_valid_weight: torch.Tensor
    naf_valid_weight: torch.Tensor
    safe_queries: torch.Tensor
    active_mask: torch.Tensor


@dataclass(frozen=True)
class AllowedSpillMaskV1:
    """Conservative supports on which complete/partial bytes may differ."""

    raw_revealed: np.ndarray
    crop_bilinear: np.ndarray
    dino_lanczos: np.ndarray


def allowed_spill_mask_v1(
    revealed_mask: np.ndarray,
    *,
    full_to_crop: np.ndarray,
) -> AllowedSpillMaskV1:
    """Propagate revealed support through bilinear crop and LANCZOS resize.

    The crop support uses the exact four-tap grid used by ``warp_variant``.
    Pillow LANCZOS has radius three in source-pixel units for this 2x upsample;
    a 7x7 source dilation followed by exact 2x nearest expansion is a
    conservative nonzero-tap footprint (including boundary ties).
    """

    raw = np.asarray(revealed_mask)
    if raw.dtype != np.bool_ or raw.ndim != 2:
        raise SLatOccludedAmodalContractError(
            "revealed spill source must be bool [H,W]"
        )
    grid = _affine_grid(raw.shape, full_to_crop, IMAGE_SIZE)
    contribution = F.grid_sample(
        torch.from_numpy(raw.astype(np.float32))[None, None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    crop = contribution > 0
    expanded_source = F.max_pool2d(
        crop[None, None].float(), kernel_size=7, stride=1, padding=3
    )
    dino = F.interpolate(
        expanded_source,
        size=(DINO_IMAGE_SIZE, DINO_IMAGE_SIZE),
        mode="nearest",
    )[0, 0] > 0
    return AllowedSpillMaskV1(
        raw_revealed=np.ascontiguousarray(raw.copy()),
        crop_bilinear=np.ascontiguousarray(crop.numpy()),
        dino_lanczos=np.ascontiguousarray(dino.numpy()),
    )


def validate_spill_containment_v1(
    *,
    partial_raw: np.ndarray,
    complete_raw: np.ndarray,
    partial_crop: np.ndarray,
    complete_crop: np.ndarray,
    partial_dino: np.ndarray,
    complete_dino: np.ndarray,
    spill: AllowedSpillMaskV1,
) -> dict[str, int]:
    """Require byte differences to stay inside the frozen spill supports."""

    pairs = (
        ("raw", partial_raw, complete_raw, spill.raw_revealed),
        ("crop", partial_crop, complete_crop, spill.crop_bilinear),
        ("dino", partial_dino, complete_dino, spill.dino_lanczos),
    )
    counts: dict[str, int] = {}
    for name, partial, complete, allowed in pairs:
        left = np.asarray(partial)
        right = np.asarray(complete)
        mask = np.asarray(allowed)
        if (
            left.dtype != np.uint8
            or right.dtype != np.uint8
            or left.shape != right.shape
            or left.ndim != 3
            or left.shape[-1] != 3
            or mask.dtype != np.bool_
            or mask.shape != left.shape[:2]
        ):
            raise SLatOccludedAmodalContractError(
                f"{name} spill comparison ABI differs"
            )
        changed = np.any(left != right, axis=-1)
        leaked = changed & ~mask
        if bool(leaked.any()):
            raise SLatOccludedAmodalContractError(
                f"{name} complete/partial difference escaped allowed spill"
            )
        counts[f"{name}_changed_pixels"] = int(changed.sum())
        counts[f"{name}_allowed_pixels"] = int(mask.sum())
        counts[f"{name}_leaked_pixels"] = int(leaked.sum())
    return counts


def derive_variant_roles(
    owner: np.ndarray,
    target_alpha8: np.ndarray,
    *,
    target_instance_id: int,
    declared_instance_ids: Sequence[int],
) -> VariantRoles:
    """Validate owner/alpha and build the frozen partial/complete role algebra."""
    owner_value = np.asarray(owner)
    alpha = np.asarray(target_alpha8)
    if owner_value.ndim != 2 or not np.issubdtype(owner_value.dtype, np.integer):
        raise SLatOccludedAmodalContractError("owner must be integer [H,W]")
    if alpha.dtype != np.uint8 or alpha.shape != owner_value.shape:
        raise SLatOccludedAmodalContractError("target alpha must be uint8 owner-sized")
    if isinstance(target_instance_id, bool) or int(target_instance_id) <= 0:
        raise SLatOccludedAmodalContractError("target instance ID must be positive")
    declared = {int(value) for value in declared_instance_ids}
    if 0 in declared or int(target_instance_id) not in declared:
        raise SLatOccludedAmodalContractError("declared instance inventory differs")
    observed = {int(value) for value in np.unique(owner_value)}
    if not observed.issubset({0, *declared}):
        raise SLatOccludedAmodalContractError("owner contains undeclared labels")

    visible = np.ascontiguousarray(owner_value == int(target_instance_id))
    amodal = np.ascontiguousarray(alpha > np.uint8(127))
    if bool((visible & ~amodal).any()):
        raise SLatOccludedAmodalContractError("visible support is outside amodal")
    visible_count = int(visible.sum())
    amodal_count = int(amodal.sum())
    if visible_count < 64 or 10 * visible_count < amodal_count:
        raise SLatOccludedAmodalContractError(
            "pair violates visible>=64 and visible/amodal>=10%"
        )
    revealed = np.ascontiguousarray(amodal & ~visible)
    background = np.ascontiguousarray(owner_value == 0)
    partial_ignore = np.ascontiguousarray(~(visible | background))
    complete_background = background & ~amodal
    complete_ignore = np.ascontiguousarray(~(amodal | complete_background))
    return VariantRoles(
        visible=visible,
        amodal=amodal,
        revealed=revealed,
        partial_ignore=partial_ignore,
        complete_ignore=complete_ignore,
        background=background,
    )


def build_controlled_image_pair(
    scene_rgb8: np.ndarray,
    target_rgb8: np.ndarray,
    target_alpha8: np.ndarray,
    owner: np.ndarray,
    *,
    target_instance_id: int,
    declared_instance_ids: Sequence[int],
) -> ControlledImagePair:
    """Build black-background partial/complete uint8 canvases without a codec."""
    scene = np.asarray(scene_rgb8)
    target = np.asarray(target_rgb8)
    alpha = np.asarray(target_alpha8)
    if (
        scene.dtype != np.uint8
        or target.dtype != np.uint8
        or scene.ndim != 3
        or scene.shape[-1] != 3
        or target.shape != scene.shape
        or alpha.shape != scene.shape[:2]
    ):
        raise SLatOccludedAmodalContractError(
            "scene/target/alpha must be aligned uint8 RGB/RGBA planes"
        )
    roles = derive_variant_roles(
        owner,
        alpha,
        target_instance_id=target_instance_id,
        declared_instance_ids=declared_instance_ids,
    )
    partial = np.zeros_like(scene, dtype=np.uint8)
    partial[roles.visible] = scene[roles.visible]

    aeff = np.where(roles.amodal, alpha, np.uint8(0)).astype(np.uint32)
    reveal_rgb = (
        (aeff[..., None] * target.astype(np.uint32) + np.uint32(127))
        // np.uint32(255)
    ).astype(np.uint8)
    complete = partial.copy()
    complete[roles.revealed] = reveal_rgb[roles.revealed]
    if not np.array_equal(partial[~roles.revealed], complete[~roles.revealed]):
        raise AssertionError("controlled splice changed pixels outside U")
    if not np.array_equal(partial[roles.visible], scene[roles.visible]):
        raise AssertionError("controlled splice changed shared visible RGB")
    return ControlledImagePair(
        partial_rgb8=np.ascontiguousarray(partial),
        complete_rgb8=np.ascontiguousarray(complete),
        roles=roles,
    )


def square_crop_affine(
    amodal_mask: np.ndarray,
    *,
    margin_fraction_per_side: float = 0.10,
    output_size: int = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed amodal square crop in pixel-edge coordinates."""
    mask = np.asarray(amodal_mask)
    if mask.dtype != np.bool_ or mask.ndim != 2 or not bool(mask.any()):
        raise SLatOccludedAmodalContractError("amodal mask must be non-empty bool")
    if (
        isinstance(margin_fraction_per_side, bool)
        or not math.isfinite(float(margin_fraction_per_side))
        or float(margin_fraction_per_side) < 0
        or isinstance(output_size, bool)
        or int(output_size) <= 0
    ):
        raise SLatOccludedAmodalContractError("crop margin/output size differs")
    rows, columns = np.nonzero(mask)
    left, right = float(columns.min()), float(columns.max() + 1)
    top, bottom = float(rows.min()), float(rows.max() + 1)
    side = max(right - left, bottom - top) * (
        1.0 + 2.0 * float(margin_fraction_per_side)
    )
    center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0
    crop = np.asarray(
        [
            center_x - side / 2.0,
            center_y - side / 2.0,
            center_x + side / 2.0,
            center_y + side / 2.0,
        ],
        dtype=np.float64,
    )
    scale = float(output_size) / side
    affine = np.asarray(
        [
            [scale, 0.0, -scale * crop[0]],
            [0.0, scale, -scale * crop[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return np.ascontiguousarray(crop), np.ascontiguousarray(affine)


def _affine_grid(
    source_shape: tuple[int, int],
    full_to_crop: np.ndarray,
    output_size: int,
) -> torch.Tensor:
    height, width = map(int, source_shape)
    affine = np.asarray(full_to_crop, dtype=np.float64)
    if affine.shape != (3, 3) or not np.isfinite(affine).all():
        raise SLatOccludedAmodalContractError("full_to_crop must be finite [3,3]")
    try:
        inverse = np.linalg.inv(affine)
    except np.linalg.LinAlgError as exc:
        raise SLatOccludedAmodalContractError("crop affine is singular") from exc
    columns = np.arange(output_size, dtype=np.float64) + 0.5
    rows = np.arange(output_size, dtype=np.float64) + 0.5
    x, y = np.meshgrid(columns, rows, indexing="xy")
    output_h = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    source_h = output_h @ inverse.T
    source_xy = source_h[:, :2] / source_h[:, 2:3]
    ndc = np.empty_like(source_xy, dtype=np.float32)
    ndc[:, 0] = 2.0 * source_xy[:, 0] / float(width) - 1.0
    ndc[:, 1] = 2.0 * source_xy[:, 1] / float(height) - 1.0
    return torch.from_numpy(ndc.reshape(1, output_size, output_size, 2))


def warp_variant(
    rgb8: np.ndarray,
    ignore_mask: np.ndarray,
    *,
    full_to_crop: np.ndarray,
    output_size: int = IMAGE_SIZE,
) -> WarpedVariant:
    """Apply the frozen CPU bilinear crop with exact black zero padding."""
    rgb = np.asarray(rgb8)
    ignore = np.asarray(ignore_mask)
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or ignore.dtype != np.bool_
        or ignore.shape != rgb.shape[:2]
    ):
        raise SLatOccludedAmodalContractError("warp input schema differs")
    grid = _affine_grid(rgb.shape[:2], full_to_crop, int(output_size))
    source = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
    sampled = F.grid_sample(
        source,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0].permute(1, 2, 0)
    warped_rgb = sampled.clamp(0.0, 255.0).round().to(torch.uint8).numpy()
    support = F.grid_sample(
        torch.from_numpy(ignore.astype(np.float32))[None, None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    ignore_support = np.ascontiguousarray((support > 0.0).numpy())
    valid_high = np.ascontiguousarray((~ignore_support).astype(np.float32))
    return WarpedVariant(
        rgb8=np.ascontiguousarray(warped_rgb),
        ignore_support=ignore_support,
        valid_high=valid_high,
    )


def resize_dino_input(rgb8_512: np.ndarray) -> np.ndarray:
    """Direct Pillow-12 LANCZOS resize; no intermediate lossy encode/decode."""
    value = np.asarray(rgb8_512)
    if value.dtype != np.uint8 or value.shape != (512, 512, 3):
        raise SLatOccludedAmodalContractError("DINO resize input must be RGB8 512")
    result = np.asarray(
        Image.fromarray(value, mode="RGB").resize(
            (DINO_IMAGE_SIZE, DINO_IMAGE_SIZE),
            resample=Image.Resampling.LANCZOS,
        ),
        dtype=np.uint8,
    )
    return np.ascontiguousarray(result)


def pool_validity_8x8(valid_high: torch.Tensor) -> torch.Tensor:
    """Pool 512 validity to the non-overlapping DINO 64x64 lattice in FP32."""
    if (
        not isinstance(valid_high, torch.Tensor)
        or valid_high.ndim != 3
        or tuple(valid_high.shape[1:]) != (512, 512)
        or not torch.is_floating_point(valid_high)
    ):
        raise SLatOccludedAmodalContractError(
            "valid_high must be floating [B,512,512]"
        )
    value = valid_high.float()
    if not bool(torch.isfinite(value).all()) or bool(
        ((value < 0) | (value > 1)).any()
    ):
        raise SLatOccludedAmodalContractError("validity must be finite in [0,1]")
    return value.reshape(-1, 64, 8, 64, 8).mean(dim=(2, 4)).contiguous()


def _endpoint_mean(value: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    """Mean with exact all-zero/all-one endpoints and no epsilon snapping."""
    all_zero = torch.all(value == 0, dim=dims, keepdim=False)
    all_one = torch.all(value == 1, dim=dims, keepdim=False)
    arithmetic = value.float().mean(dim=dims)
    arithmetic = torch.where(all_zero, torch.zeros_like(arithmetic), arithmetic)
    return torch.where(all_one, torch.ones_like(arithmetic), arithmetic)


def build_global_context(
    low_map: torch.Tensor,
    valid_low: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create fixed-order [full, TL, TR, BL, BR] weighted DINO tokens."""
    if (
        low_map.ndim != 4
        or tuple(low_map.shape[1:3]) != (64, 64)
        or low_map.shape[-1] != 1024
        or valid_low.shape != low_map.shape[:3]
    ):
        raise SLatOccludedAmodalContractError("low DINO/validity topology differs")
    features = low_map.float()
    validity = valid_low.float()
    if not bool(torch.isfinite(features).all()) or not bool(
        torch.isfinite(validity).all()
    ):
        raise SLatOccludedAmodalContractError("global inputs contain NaN or Inf")
    regions = (
        (slice(None), slice(None)),
        (slice(0, 32), slice(0, 32)),
        (slice(0, 32), slice(32, 64)),
        (slice(32, 64), slice(0, 32)),
        (slice(32, 64), slice(32, 64)),
    )
    payloads = []
    weights = []
    for rows, columns in regions:
        v = validity[:, rows, columns]
        f = features[:, rows, columns]
        payloads.append((v[..., None] * f).mean(dim=(1, 2)))
        weights.append(_endpoint_mean(v, (1, 2)).unsqueeze(-1))
    return torch.stack(payloads, dim=1), torch.stack(weights, dim=1)


def _stencil_endpoint_weights(
    valid_map: torch.Tensor,
    queries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact all-zero/all-one flags from actual nonzero border taps."""
    batch, height, width = valid_map.shape
    if queries.shape[0] != batch or queries.shape[-1] != 2:
        raise SLatOccludedAmodalContractError("query batch/shape differs")
    x = ((queries[..., 0].double() + 1.0) * width - 1.0) / 2.0
    y = ((queries[..., 1].double() + 1.0) * height - 1.0) / 2.0
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    x1 = x0 + 1.0
    y1 = y0 + 1.0
    wx1 = x - x0
    wy1 = y - y0
    taps = (
        (x0, y0, (1.0 - wx1) * (1.0 - wy1)),
        (x1, y0, wx1 * (1.0 - wy1)),
        (x0, y1, (1.0 - wx1) * wy1),
        (x1, y1, wx1 * wy1),
    )
    batch_index = torch.arange(batch, device=queries.device).reshape(batch, 1)
    all_zero = torch.ones(queries.shape[:-1], device=queries.device, dtype=torch.bool)
    all_one = torch.ones_like(all_zero)
    for tap_x, tap_y, coefficient in taps:
        active = coefficient != 0.0
        ix = tap_x.clamp(0, width - 1).long()
        iy = tap_y.clamp(0, height - 1).long()
        values = valid_map[batch_index, iy, ix]
        all_zero &= (~active) | (values == 0)
        all_one &= (~active) | (values == 1)
    return all_zero, all_one


def _sample_weighted_map(
    feature_map: torch.Tensor,
    valid_map: torch.Tensor,
    queries: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if feature_map.ndim != 4 or valid_map.shape != (
        feature_map.shape[0], feature_map.shape[2], feature_map.shape[3]
    ):
        raise SLatOccludedAmodalContractError("feature/valid map layout differs")
    weighted = feature_map.float() * valid_map.float().unsqueeze(1)
    grid = queries.reshape(queries.shape[0], -1, 1, 2)
    payload = F.grid_sample(
        weighted,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(-1).transpose(1, 2)
    sampled = F.grid_sample(
        valid_map.float().unsqueeze(1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(-1).transpose(1, 2).clamp(0.0, 1.0)
    all_zero, all_one = _stencil_endpoint_weights(valid_map.float(), queries)
    weight = torch.where(all_zero[..., None], torch.zeros_like(sampled), sampled)
    weight = torch.where(all_one[..., None], torch.ones_like(weight), weight)
    active = active_mask[..., None].to(payload.dtype)
    return payload * active, weight * active


def project_dual_features(
    low_bchw: torch.Tensor,
    high_bchw: torch.Tensor,
    valid_low: torch.Tensor,
    valid_high: torch.Tensor,
    queries: torch.Tensor,
    *,
    front_mask: torch.Tensor,
    in_crop_mask: torch.Tensor,
) -> ProjectedValidityResult:
    """Sample DINO+NAF with a finite sentinel and exact validity endpoints."""
    if (
        low_bchw.ndim != 4
        or tuple(low_bchw.shape[1:]) != (1024, 64, 64)
        or high_bchw.ndim != 4
        or tuple(high_bchw.shape[1:]) != (1024, 512, 512)
        or valid_low.shape != low_bchw.shape[:1] + low_bchw.shape[2:]
        or valid_high.shape != high_bchw.shape[:1] + high_bchw.shape[2:]
        or queries.ndim != 3
        or queries.shape[0] != low_bchw.shape[0]
        or queries.shape[2] != 2
        or front_mask.shape != queries.shape[:2]
        or in_crop_mask.shape != queries.shape[:2]
        or front_mask.dtype != torch.bool
        or in_crop_mask.dtype != torch.bool
    ):
        raise SLatOccludedAmodalContractError("projected feature ABI differs")
    finite = torch.isfinite(queries).all(dim=-1)
    safe_queries = torch.where(
        finite[..., None], queries.float(), torch.zeros_like(queries.float())
    )
    active = finite & front_mask & in_crop_mask
    low_payload, low_weight = _sample_weighted_map(
        low_bchw, valid_low, safe_queries, active
    )
    high_payload, high_weight = _sample_weighted_map(
        high_bchw, valid_high, safe_queries, active
    )
    projected = torch.cat([low_payload, high_payload], dim=-1).contiguous()
    return ProjectedValidityResult(
        projected=projected,
        dino_valid_weight=low_weight.contiguous(),
        naf_valid_weight=high_weight.contiguous(),
        safe_queries=safe_queries.contiguous(),
        active_mask=active.contiguous(),
    )


def mix_with_null(
    payload: torch.Tensor,
    weight: torch.Tensor,
    null_embedding: torch.Tensor,
) -> torch.Tensor:
    """Frozen piecewise mix, preserving the exact payload at weight one."""
    if (
        weight.shape != (*payload.shape[:-1], 1)
        or null_embedding.ndim != 1
        or null_embedding.shape[0] != payload.shape[-1]
    ):
        raise SLatOccludedAmodalContractError("null-mix shape differs")
    p = payload.float()
    w = weight.float()
    e = null_embedding.float().reshape(*([1] * (p.ndim - 1)), -1)
    mixed = p + (1.0 - w) * e
    mixed = torch.where(w == 0, e.expand_as(p), mixed)
    return torch.where(w == 1, p, mixed)


__all__ = [
    "BEHAVIOR_SCHEMA",
    "AllowedSpillMaskV1",
    "CAPABILITY_MASKED_DUAL_NULL",
    "CAPABILITY_NONE",
    "ControlledImagePair",
    "JOIN_ROOT_SCHEMA",
    "JOIN_ROOT_FIELDS",
    "JOIN_ROW_SCHEMA",
    "JOIN_ROW_TOP_LEVEL_FIELDS",
    "LOGICAL_PERIOD",
    "ProjectedValidityResult",
    "SLatOccludedAmodalContractError",
    "VariantRoles",
    "WarpedVariant",
    "array_payload_sha256",
    "allowed_spill_mask_v1",
    "build_controlled_image_pair",
    "build_global_context",
    "canonical_json_bytes",
    "canonical_sha256",
    "derive_variant_roles",
    "file_sha256",
    "logical_variant",
    "make_pair_key",
    "make_sample_key",
    "mix_with_null",
    "pool_validity_8x8",
    "project_dual_features",
    "resize_dino_input",
    "split_pair_key",
    "square_crop_affine",
    "validate_join_root_record",
    "validate_join_row_record",
    "validate_spill_containment_v1",
    "warp_variant",
]
