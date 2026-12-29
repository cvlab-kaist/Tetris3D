"""Fail-closed provenance gates for occluded-to-amodal SS training.

The materialized recipe is not merely documentation.  This module authenticates
its sealed config inode, primary dataset, local DINO snapshot, source checkpoint,
and executed Python closure before any CUDA model or W&B run is constructed.
"""

from __future__ import annotations

import hashlib
import json
import os
import copy
from pathlib import Path
import stat
from typing import Any, Mapping

from data_toolkit.occluded_amodal_training.publication import (
    validate_primary_root,
)
from data_toolkit.occluded_amodal_training.source_identity import (
    compute_occluded_amodal_source_identity,
)
from pixal3d.inference.atomic_io import (
    StableFileSnapshot,
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from pixal3d.inference.dino_features import validate_local_dino_snapshot


CONFIG_MATERIALIZATION_SCHEMA = (
    "occluded-amodal-training-config-materialization-v3"
)
CONFIG_SEAL_SCHEMA = "occluded-amodal-training-config-seal-v1"
LAUNCH_BINDING_SCHEMA = "occluded-amodal-training-launch-binding-v2"
ORACLE_MATERIALIZATION_SCHEMA = "oracle-amodal-training-config-v2"

_ORACLE_BASE_CONFIGS = {
    "configs/custom/spatial_control/scene_conditioning/"
    "ss_3dfront_cached_scene_rayfill_run48g.json": (
        "5c2d4804c97616105068c4ef2e9d6b356a9542bf71897739b99e7fa1f7250106",
        False,
    ),
    "configs/custom/spatial_control/scene_conditioning/"
    "ss_3dfront_cached_scene_rayfill_depth_run48g.json": (
        "b599a8243a71fe72b62f7f69a75a9c13740dd708540c33124ef244d942e32b1f",
        True,
    ),
}
_ORACLE_LAUNCH_KEYS = {
    "schema_version",
    "base_config",
    "base_config_repo_relative",
    "base_config_sha256",
    "base_config_size_bytes",
    "dataset_root",
    "dataset_manifest",
    "dataset_record_count",
    "source_checkpoint",
    "use_depth",
    "microbatch_per_gpu",
    "batch_size_per_gpu",
    "batch_split",
    "num_workers",
    "max_steps",
    "save_interval",
}

_MATERIALIZATION_KEYS = {
    "batch_size_per_gpu",
    "batch_split",
    "dataset_length",
    "dataset_manifest_sha256",
    "dataset_root",
    "dino_identity",
    "execution_source_aggregate_sha256",
    "execution_source_identity_sha256",
    "max_steps",
    "microbatch_per_gpu",
    "num_workers",
    "primary_completion_sha256",
    "primary_preflight_receipt_sha256",
    "primary_root",
    "primary_run_identity_sha256",
    "primary_runtime_identity_sha256",
    "primary_source_code_aggregate_sha256",
    "save_interval",
    "schema_version",
    "source_checkpoint",
    "template_path",
    "template_sha256",
}
_FILTERED_MATERIALIZATION_KEYS = _MATERIALIZATION_KEYS | {
    "visibility_filter_identity"
}
_CHECKPOINT_KEYS = {
    "adapter_block_count",
    "depth_block_count",
    "device",
    "inode",
    "mtime_ns",
    "occlusion_null_key_count",
    "occupancy_key_count",
    "path",
    "serialization",
    "sha256",
    "size_bytes",
    "state_key_count",
}
_FILE_IDENTITY_KEYS = {
    "device",
    "inode",
    "mtime_ns",
    "path",
    "sha256",
    "size_bytes",
}
_APPROVED_TEMPLATE_NAMES = {
    "ss_occluded_amodal_masked_rayfill.template.json",
    "ss_occluded_amodal_masked_rayfill_depth.template.json",
    "ss_occluded_amodal_masked_rayfill_depth_occupancy_visible10.template.json",
}
_FILTERED_OCCUPANCY_TEMPLATE = (
    "ss_occluded_amodal_masked_rayfill_depth_occupancy_visible10.template.json"
)


class OccludedAmodalTrainingProvenanceError(RuntimeError):
    """Raised before training when any sealed dependency differs."""


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _snapshot_identity(
    path: Path,
    snapshot: StableFileSnapshot,
) -> dict[str, Any]:
    return {
        "device": snapshot.device,
        "inode": snapshot.inode,
        "mtime_ns": snapshot.mtime_ns,
        "path": str(path),
        "sha256": snapshot.sha256,
        "size_bytes": snapshot.size_bytes,
    }


def stable_file_identity(path: str | Path) -> dict[str, Any]:
    """Stream-hash one stable inode without materializing multi-GB payloads."""
    unresolved = Path(path).expanduser()
    absolute = Path(os.path.abspath(unresolved))
    cursor = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise OccludedAmodalTrainingProvenanceError(
                "provenance path cannot contain a symlink"
            )
    resolved = absolute.resolve(strict=True)
    descriptor = os.open(
        resolved,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise OccludedAmodalTrainingProvenanceError(
                "provenance input is not a regular file"
            )
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(descriptor, 8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    path_after = os.lstat(resolved)
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    path_identity = (
        path_after.st_dev,
        path_after.st_ino,
        path_after.st_mode,
        path_after.st_size,
        path_after.st_mtime_ns,
        path_after.st_ctime_ns,
    )
    if before_identity != after_identity or after_identity != path_identity:
        raise OccludedAmodalTrainingProvenanceError(
            "provenance file changed during streaming hash"
        )
    if size != before.st_size:
        raise OccludedAmodalTrainingProvenanceError(
            "provenance file size changed during streaming hash"
        )
    return {
        "device": int(before.st_dev),
        "inode": int(before.st_ino),
        "mtime_ns": int(before.st_mtime_ns),
        "path": str(resolved),
        "sha256": digest.hexdigest(),
        "size_bytes": int(size),
    }


def _require_file_identity(
    expected: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    if not isinstance(expected, Mapping) or set(expected) != _FILE_IDENTITY_KEYS:
        raise OccludedAmodalTrainingProvenanceError(
            f"{label} identity schema mismatch"
        )
    actual = stable_file_identity(expected["path"])
    if dict(expected) != actual:
        raise OccludedAmodalTrainingProvenanceError(
            f"{label} identity changed"
        )
    return actual


def config_seal_path(config_path: str | Path) -> Path:
    """Return the deterministic detached seal beside a materialized config."""
    path = Path(config_path).expanduser().resolve()
    return path.with_name(f"{path.name}.seal.json")


def publish_materialized_config_seal(config_path: str | Path) -> Path:
    """Seal the config's exact bytes and inode after no-replace publication."""
    path = Path(config_path).expanduser().resolve(strict=True)
    snapshot = read_stable_regular_file(path)
    document = json.loads(snapshot.payload.decode("utf-8"))
    if (
        not isinstance(document, Mapping)
        or not isinstance(document.get("_materialization"), Mapping)
        or document["_materialization"].get("schema_version")
        != CONFIG_MATERIALIZATION_SCHEMA
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "cannot seal a non-materialized occluded-amodal config"
        )
    payload = _canonical_json(
        {
            "schema_version": CONFIG_SEAL_SCHEMA,
            "config": _snapshot_identity(path, snapshot),
        }
    )
    output = config_seal_path(path)
    try:
        atomic_write_bytes_noreplace(output, payload)
    except FileExistsError:
        if read_stable_regular_file(output).payload != payload:
            raise OccludedAmodalTrainingProvenanceError(
                "existing config seal belongs to another config inode"
            )
    seal_snapshot = read_stable_regular_file(output)
    if seal_snapshot.payload != payload:
        raise OccludedAmodalTrainingProvenanceError(
            "materialized config seal failed exact reopen"
        )
    _require_file_identity(
        json.loads(payload.decode("utf-8"))["config"],
        label="materialized config",
    )
    return output


def _load_config_seal(
    config_path: Path,
    config_snapshot: StableFileSnapshot,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seal_path = config_seal_path(config_path)
    seal_snapshot = read_stable_regular_file(seal_path)
    try:
        seal = json.loads(seal_snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalTrainingProvenanceError(
            "materialized config seal cannot be decoded"
        ) from exc
    expected_config = _snapshot_identity(config_path, config_snapshot)
    if (
        not isinstance(seal, Mapping)
        or set(seal) != {"schema_version", "config"}
        or seal.get("schema_version") != CONFIG_SEAL_SCHEMA
        or seal.get("config") != expected_config
        or _canonical_json(seal) != seal_snapshot.payload
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "materialized config seal differs from current config inode/bytes"
        )
    return dict(seal), _snapshot_identity(seal_path, seal_snapshot)


def _validate_checkpoint_identity(
    expected: Mapping[str, Any],
    *,
    expected_use_depth: bool | None = None,
    expected_use_occupancy: bool | None = None,
) -> dict[str, Any]:
    if not isinstance(expected, Mapping) or set(expected) != _CHECKPOINT_KEYS:
        raise OccludedAmodalTrainingProvenanceError(
            "source checkpoint identity schema mismatch"
        )
    integer_fields = (
        "state_key_count",
        "adapter_block_count",
        "depth_block_count",
        "occupancy_key_count",
        "occlusion_null_key_count",
    )
    if any(
        isinstance(expected.get(name), bool)
        or not isinstance(expected.get(name), int)
        or expected[name] < 0
        for name in integer_fields
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "source checkpoint topology counters are invalid"
        )
    suffix = Path(str(expected.get("path"))).suffix.lower()
    expected_serialization = {
        ".pt": "torch-weights-only",
        ".safetensors": "safetensors",
    }.get(suffix)
    if (
        expected_serialization is None
        or expected.get("serialization") != expected_serialization
        or expected["state_key_count"] <= 0
        or expected["adapter_block_count"] != 30
        or expected["depth_block_count"] not in {0, 30}
        or expected["occupancy_key_count"] not in {0, 120}
        or expected["occlusion_null_key_count"] != 0
        or (
            expected_use_depth is not None
            and expected["depth_block_count"]
            != (30 if expected_use_depth else 0)
        )
        or (
            expected_use_occupancy is not None
            and expected["occupancy_key_count"]
            != (120 if expected_use_occupancy else 0)
        )
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "source checkpoint topology claims are not canonical"
        )
    file_expected = {
        key: expected[key] for key in _FILE_IDENTITY_KEYS
    }
    _require_file_identity(file_expected, label="source checkpoint")
    return dict(expected)


def _positive_integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise OccludedAmodalTrainingProvenanceError(
            f"{label} must be a positive integer"
        )
    return value


def _nonnegative_integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise OccludedAmodalTrainingProvenanceError(
            f"{label} must be a non-negative integer"
        )
    return value


def _reconstruct_expected_config(
    config: Mapping[str, Any],
    materialization: Mapping[str, Any],
    *,
    repository_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    approved_root = (
        repository_root
        / "configs/custom/spatial_control/occluded_amodal"
    ).resolve(strict=True)
    declared = materialization.get("template_path")
    if not isinstance(declared, str):
        raise OccludedAmodalTrainingProvenanceError(
            "materialized template path is invalid"
        )
    template_path = Path(declared)
    if (
        template_path.name not in _APPROVED_TEMPLATE_NAMES
        or template_path.parent != approved_root
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "materialized template is outside the approved recipe set"
        )
    template_identity = stable_file_identity(template_path)
    declared_sha = materialization.get("template_sha256")
    if (
        not isinstance(declared_sha, str)
        or len(declared_sha) != 64
        or any(character not in "0123456789abcdef" for character in declared_sha)
        or declared_sha != template_identity["sha256"]
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "materialized template identity differs from approved bytes"
        )
    try:
        expected = json.loads(
            read_stable_regular_file(template_path).payload.decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalTrainingProvenanceError(
            "approved template cannot be decoded"
        ) from exc
    if not isinstance(expected, dict):
        raise OccludedAmodalTrainingProvenanceError(
            "approved template root is not an object"
        )
    trainer_args = expected["trainer"]["args"]
    trainer_args["batch_size_per_gpu"] = materialization[
        "batch_size_per_gpu"
    ]
    trainer_args["batch_split"] = materialization["batch_split"]
    trainer_args["num_workers"] = materialization["num_workers"]
    trainer_args["max_steps"] = materialization["max_steps"]
    trainer_args["i_save"] = materialization["save_interval"]
    trainer_args["finetune_ckpt"]["denoiser"] = materialization[
        "source_checkpoint"
    ]["path"]
    expected["dataset"]["args"][
        "expected_manifest_sha256"
    ] = materialization["dataset_manifest_sha256"]
    visibility_filter_identity = materialization.get(
        "visibility_filter_identity"
    )
    if visibility_filter_identity is not None:
        if (
            not isinstance(visibility_filter_identity, Mapping)
            or not _is_sha256(
                visibility_filter_identity.get("identity_sha256")
            )
        ):
            raise OccludedAmodalTrainingProvenanceError(
                "materialized visibility-filter identity is invalid"
            )
        expected["dataset"]["args"][
            "expected_visibility_filter_sha256"
        ] = visibility_filter_identity["identity_sha256"]
        expected["dataset"]["args"][
            "expected_filtered_length"
        ] = materialization["dataset_length"]
    trainer_args["conditioning"]["image_cond_model"]["args"][
        "expected_identity"
    ] = copy.deepcopy(materialization["dino_identity"])
    expected["_materialization"] = copy.deepcopy(dict(materialization))
    expected_payload = _canonical_json(expected)
    try:
        actual_payload = _canonical_json(dict(config))
    except (TypeError, ValueError) as exc:
        raise OccludedAmodalTrainingProvenanceError(
            "materialized executable config is not canonical JSON"
        ) from exc
    if expected_payload != actual_payload:
        raise OccludedAmodalTrainingProvenanceError(
            "materialized executable config differs from exact template reconstruction"
        )
    canonical_sha256 = hashlib.sha256(expected_payload).hexdigest()
    return expected, template_identity, canonical_sha256


def _validate_executable_semantics(
    config: Mapping[str, Any],
    materialization: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Cross-check every producer claim against the executable recipe."""
    template_name = Path(str(materialization.get("template_path"))).name
    filtered_occupancy = template_name == _FILTERED_OCCUPANCY_TEMPLATE
    dataset = config.get("dataset")
    expected_dataset_keys = {
        "expected_manifest_sha256",
        "occlusion_feature_mode",
        "occlusion_null_capability",
    }
    if filtered_occupancy:
        expected_dataset_keys |= {
            "minimum_visible_fraction",
            "visibility_filter_workers",
            "expected_visibility_filter_sha256",
            "expected_filtered_length",
        }
    if (
        not isinstance(dataset, Mapping)
        or set(dataset) != {"name", "args"}
        or dataset.get("name") != "OccludedAmodalSpatialControlDataset"
        or not isinstance(dataset.get("args"), Mapping)
        or set(dataset["args"]) != expected_dataset_keys
        or dataset["args"].get("expected_manifest_sha256")
        != materialization["dataset_manifest_sha256"]
        or dataset["args"].get("occlusion_feature_mode")
        != "masked_null_mix"
        or dataset["args"].get("occlusion_null_capability")
        != "masked_null_mix_v2"
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "dataset executable semantics differ from materialization"
        )
    record_count = manifest.get("record_count")
    if (
        isinstance(record_count, bool)
        or not isinstance(record_count, int)
        or record_count <= 0
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "sealed index record count is invalid"
        )
    dataset_length = materialization.get("dataset_length")
    if filtered_occupancy:
        filter_identity = materialization.get("visibility_filter_identity")
        if not isinstance(filter_identity, Mapping):
            raise OccludedAmodalTrainingProvenanceError(
                "filtered recipe omitted visibility-filter identity"
            )
        filter_body = dict(filter_identity)
        filter_sha256 = filter_body.pop("identity_sha256", None)
        if (
            not _is_sha256(filter_sha256)
            or hashlib.sha256(_canonical_json(filter_body)).hexdigest()
            != filter_sha256
            or filter_identity.get("schema_version")
            != "occluded-amodal-visible-fraction-filter-v1"
            or filter_identity.get("minimum_visible_fraction") != "1/10"
            or filter_identity.get("source_record_count") != record_count
            or filter_identity.get("filtered_record_count") != dataset_length
            or isinstance(dataset_length, bool)
            or not isinstance(dataset_length, int)
            or not 0 < dataset_length <= record_count
            or dataset["args"].get("minimum_visible_fraction") != 0.1
            or dataset["args"].get("visibility_filter_workers") != 32
            or dataset["args"].get("expected_visibility_filter_sha256")
            != filter_sha256
            or dataset["args"].get("expected_filtered_length")
            != dataset_length
        ):
            raise OccludedAmodalTrainingProvenanceError(
                "visibility-filter executable semantics differ from evidence"
            )
    elif (
        materialization.get("visibility_filter_identity") is not None
        or dataset_length != record_count
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "unfiltered dataset length differs from sealed index"
        )

    trainer = config.get("trainer")
    if (
        not isinstance(trainer, Mapping)
        or trainer.get("name")
        != "ImageConditionedProjFlowMatchingCFGTrainer"
        or not isinstance(trainer.get("args"), Mapping)
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "trainer executable semantics are invalid"
        )
    args = trainer["args"]
    batch_size = _positive_integer(
        args.get("batch_size_per_gpu"), label="batch_size_per_gpu"
    )
    batch_split = _positive_integer(
        args.get("batch_split"), label="batch_split"
    )
    max_steps = _positive_integer(args.get("max_steps"), label="max_steps")
    save_interval = _positive_integer(args.get("i_save"), label="i_save")
    num_workers = _nonnegative_integer(
        args.get("num_workers"), label="num_workers"
    )
    if batch_size % batch_split:
        raise OccludedAmodalTrainingProvenanceError(
            "batch size must be divisible by batch split"
        )
    microbatch = batch_size // batch_split
    expected_scalars = {
        "batch_size_per_gpu": batch_size,
        "batch_split": batch_split,
        "microbatch_per_gpu": microbatch,
        "max_steps": max_steps,
        "save_interval": save_interval,
        "num_workers": num_workers,
    }
    if any(
        materialization.get(name) != value
        for name, value in expected_scalars.items()
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "materialized batch/step policy differs from trainer args"
        )
    if args.get("prefetch_data") is not False or args.get("i_sample") != -1:
        raise OccludedAmodalTrainingProvenanceError(
            "masked-null training must remain unprefetched with samples disabled"
        )

    conditioning = args.get("conditioning")
    spatial = (
        conditioning.get("spatial_control")
        if isinstance(conditioning, Mapping)
        else None
    )
    image_model = (
        conditioning.get("image_cond_model")
        if isinstance(conditioning, Mapping)
        else None
    )
    if (
        not isinstance(conditioning, Mapping)
        or conditioning.get("image_attn_mode") != "spatial_control"
        or not isinstance(spatial, Mapping)
        or set(spatial)
        != {
            "depth_band_radius",
            "depth_feature_mode",
            "occlusion_feature_mode",
            "occlusion_null_capability",
            "use_depth",
            "use_occupancy",
            "use_rayfill",
        }
        or not isinstance(spatial.get("use_depth"), bool)
        or spatial.get("depth_band_radius") != 1
        or spatial.get("depth_feature_mode") != "embedding"
        or spatial.get("occlusion_feature_mode") != "masked_null_mix"
        or spatial.get("occlusion_null_capability") != "masked_null_mix_v2"
        or spatial.get("use_rayfill") is not True
        or spatial.get("use_occupancy") is not filtered_occupancy
        or spatial.get("use_depth") is not (
            template_name
            != "ss_occluded_amodal_masked_rayfill.template.json"
        )
        or not isinstance(image_model, Mapping)
        or image_model.get("name")
        != "OccludedAmodalLocalDinoFeatureExtractor"
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "masked-null spatial-control topology is not canonical"
        )
    image_args = image_model.get("args")
    if (
        not isinstance(image_args, Mapping)
        or image_args.get("grid_resolution") != 16
        or image_args.get("image_size") != 512
        or image_args.get("scene_image_size") != 1024
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "online DINO executable dimensions are not canonical"
        )
    expected_policy = {
        "projection": {"mode": "strict", "source_image_attn_mode": None},
        "topology_migration": {
            "mode": "spatial_add_occlusion_null_mix_v2"
        },
    }
    if args.get("finetune_policy") != expected_policy:
        raise OccludedAmodalTrainingProvenanceError(
            "finetune policy differs from masked-null migration"
        )
    denoiser = config.get("models", {}).get("denoiser")
    if (
        not isinstance(denoiser, Mapping)
        or denoiser.get("name") != "SparseStructureFlowModel"
        or denoiser.get("args", {}).get("num_blocks") != 30
        or denoiser.get("args", {}).get("resolution") != 16
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "denoiser executable topology is not the expected 30-block R16 family"
        )
    return {
        "dataset_length": dataset_length,
        "source_record_count": record_count,
        **expected_scalars,
        "use_depth": spatial["use_depth"],
        "use_rayfill": True,
        "use_occupancy": filtered_occupancy,
        "occlusion_feature_mode": "masked_null_mix",
        "occlusion_null_capability": "masked_null_mix_v2",
        "denoiser_block_count": 30,
        "grid_resolution": 16,
        "finetune_policy": copy.deepcopy(expected_policy),
    }


def validate_occluded_amodal_checkpoint_topology(
    binding: Mapping[str, Any],
    state_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Join materialized topology claims to the normally loaded state keys."""
    if not isinstance(state_dict, Mapping) or any(
        not isinstance(key, str) for key in state_dict
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "loaded source checkpoint is not a string-keyed state dict"
        )
    claims = binding.get("source_checkpoint")
    semantics = binding.get("executable_semantics")
    if not isinstance(claims, Mapping) or not isinstance(semantics, Mapping):
        raise OccludedAmodalTrainingProvenanceError(
            "launch binding omitted checkpoint semantics"
        )
    actual = {
        "state_key_count": len(state_dict),
        "adapter_block_count": sum(
            key.endswith(".cross_attn.adapter_gate") for key in state_dict
        ),
        "depth_block_count": sum(
            key.endswith(".cross_attn.depth_embedding") for key in state_dict
        ),
        "occupancy_key_count": sum(
            ".cross_attn.occupied_" in key for key in state_dict
        ),
        "occlusion_null_key_count": sum(
            key.endswith(".cross_attn.occlusion_null_embedding")
            for key in state_dict
        ),
    }
    if any(claims.get(name) != value for name, value in actual.items()) or (
        actual["depth_block_count"]
        != (30 if semantics.get("use_depth") else 0)
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "normally loaded checkpoint topology differs from materialized claims"
        )
    return actual


def validate_occluded_amodal_training_launch(
    *,
    config_path: str | Path,
    config_snapshot: StableFileSnapshot,
    config: Mapping[str, Any],
    data_dir: str | Path,
    repository_root: str | Path,
) -> dict[str, Any] | None:
    """Authenticate an opt-in materialized recipe before CUDA/W&B mutation.

    Ordinary repository configs omit ``_materialization`` and remain unchanged.
    Presence of that key is an opt-in hard contract: malformed or stale values
    abort instead of falling back to generic training behavior.
    """
    materialization = config.get("_materialization")
    if materialization is None:
        return None
    if (
        not isinstance(materialization, Mapping)
        or set(materialization)
        not in (_MATERIALIZATION_KEYS, _FILTERED_MATERIALIZATION_KEYS)
        or materialization.get("schema_version")
        != CONFIG_MATERIALIZATION_SCHEMA
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "occluded-amodal config materialization schema mismatch"
        )
    resolved_config = Path(config_path).expanduser().resolve(strict=True)
    seal, seal_identity = _load_config_seal(resolved_config, config_snapshot)

    primary_root = Path(materialization["primary_root"]).resolve(strict=True)
    dataset_root = Path(materialization["dataset_root"]).resolve(strict=True)
    if dataset_root != primary_root / "index" or Path(data_dir).resolve(
        strict=True
    ) != dataset_root:
        raise OccludedAmodalTrainingProvenanceError(
            "CLI data_dir differs from the sealed primary/index join"
        )
    primary_manifest = validate_primary_root(primary_root)
    completion_identity = stable_file_identity(
        primary_root / "primary_completion.json"
    )
    index_manifest_identity = stable_file_identity(
        dataset_root / "manifest.json"
    )
    try:
        index_manifest = json.loads(
            read_stable_regular_file(
                dataset_root / "manifest.json"
            ).payload.decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalTrainingProvenanceError(
            "sealed index manifest cannot be decoded"
        ) from exc
    if not isinstance(index_manifest, Mapping):
        raise OccludedAmodalTrainingProvenanceError(
            "sealed index manifest root is not an object"
        )
    expected_primary = {
        "primary_completion_sha256": completion_identity["sha256"],
        "primary_run_identity_sha256": primary_manifest[
            "run_identity_sha256"
        ],
        "primary_preflight_receipt_sha256": primary_manifest[
            "preflight_receipt_sha256"
        ],
        "primary_source_code_aggregate_sha256": primary_manifest[
            "source_code_aggregate_sha256"
        ],
        "primary_runtime_identity_sha256": primary_manifest[
            "runtime_identity_sha256"
        ],
        "dataset_manifest_sha256": index_manifest_identity["sha256"],
    }
    if any(
        materialization.get(key) != value
        for key, value in expected_primary.items()
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "materialized primary/index identity differs from current bytes"
        )

    repository = Path(repository_root).expanduser().resolve(strict=True)
    _, template_identity, reconstructed_config_sha256 = (
        _reconstruct_expected_config(
            config,
            materialization,
            repository_root=repository,
        )
    )
    executable_semantics = _validate_executable_semantics(
        config,
        materialization,
        manifest=index_manifest,
    )
    checkpoint = _validate_checkpoint_identity(
        materialization["source_checkpoint"],
        expected_use_depth=executable_semantics["use_depth"],
        expected_use_occupancy=executable_semantics["use_occupancy"],
    )
    trainer_checkpoint = config.get("trainer", {}).get("args", {}).get(
        "finetune_ckpt", {}
    ).get("denoiser")
    if trainer_checkpoint != checkpoint["path"]:
        raise OccludedAmodalTrainingProvenanceError(
            "trainer finetune checkpoint differs from materialization"
        )

    conditioner = (
        config.get("trainer", {})
        .get("args", {})
        .get("conditioning", {})
        .get("image_cond_model", {})
        .get("args", {})
    )
    current_dino = validate_local_dino_snapshot(conditioner.get("snapshot"))
    if (
        conditioner.get("expected_identity") != current_dino
        or materialization.get("dino_identity") != current_dino
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "local DINO identity differs from materialized config"
        )

    source_identity = compute_occluded_amodal_source_identity(repository)
    if (
        source_identity["aggregate_sha256"]
        != materialization["execution_source_aggregate_sha256"]
        or source_identity["identity_sha256"]
        != materialization["execution_source_identity_sha256"]
        or source_identity["aggregate_sha256"]
        != primary_manifest["source_code_aggregate_sha256"]
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "executed source closure differs from primary/config provenance"
        )

    binding = {
        "schema_version": LAUNCH_BINDING_SCHEMA,
        "config": _snapshot_identity(resolved_config, config_snapshot),
        "config_seal": seal_identity,
        "config_seal_document": seal,
        "primary_root": str(primary_root),
        "primary_completion": completion_identity,
        "primary_run_identity_sha256": primary_manifest[
            "run_identity_sha256"
        ],
        "primary_preflight_receipt_sha256": primary_manifest[
            "preflight_receipt_sha256"
        ],
        "dataset_root": str(dataset_root),
        "dataset_manifest": index_manifest_identity,
        "source_checkpoint": checkpoint,
        "executable_semantics": executable_semantics,
        "approved_template": template_identity,
        "reconstructed_executable_config_sha256": (
            reconstructed_config_sha256
        ),
        "dino_identity": current_dino,
        "execution_source_identity": source_identity,
    }
    binding["binding_sha256"] = hashlib.sha256(
        _canonical_json(binding)
    ).hexdigest()
    validate_occluded_amodal_launch_binding_current(
        binding, verify_checkpoint=False
    )
    return binding


def validate_oracle_amodal_training_launch(
    *,
    config: Mapping[str, Any],
    data_dir: str | Path,
    repository_root: str | Path,
) -> dict[str, Any] | None:
    """Authenticate the paired oracle recipe before CUDA/W&B side effects."""
    launch = config.get("_oracle_amodal_launch")
    if launch is None:
        return None
    if config.get("_materialization") is not None:
        raise OccludedAmodalTrainingProvenanceError(
            "oracle and occluded materialization contracts are mutually exclusive"
        )
    if (
        not isinstance(launch, Mapping)
        or set(launch) != _ORACLE_LAUNCH_KEYS
        or launch.get("schema_version") != ORACLE_MATERIALIZATION_SCHEMA
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "oracle-amodal materialization schema mismatch"
        )
    root = Path(repository_root).expanduser().resolve(strict=True)
    relative = launch.get("base_config_repo_relative")
    approved = _ORACLE_BASE_CONFIGS.get(relative)
    if approved is None:
        raise OccludedAmodalTrainingProvenanceError(
            "oracle base config is not in the exact approved allowlist"
        )
    base_path = (root / relative).resolve(strict=True)
    if base_path.parent == root or not base_path.is_relative_to(root):
        raise OccludedAmodalTrainingProvenanceError(
            "oracle base config escaped the repository"
        )
    base_snapshot = read_stable_regular_file(base_path)
    approved_sha256, approved_depth = approved
    if (
        str(base_path) != launch.get("base_config")
        or base_snapshot.sha256 != approved_sha256
        or launch.get("base_config_sha256") != approved_sha256
        or launch.get("base_config_size_bytes") != base_snapshot.size_bytes
        or launch.get("use_depth") is not approved_depth
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "oracle base path/hash/depth identity differs"
        )

    dataset_root = Path(launch["dataset_root"]).resolve(strict=True)
    if Path(data_dir).resolve(strict=True) != dataset_root:
        raise OccludedAmodalTrainingProvenanceError(
            "oracle CLI data_dir differs from materialized dataset root"
        )
    manifest = stable_file_identity(dataset_root / "manifest.json")
    declared_manifest = launch.get("dataset_manifest")
    if not isinstance(declared_manifest, Mapping) or any(
        manifest.get(key) != declared_manifest.get(key)
        for key in ("path", "sha256", "size_bytes")
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "oracle dataset manifest identity differs"
        )

    checkpoint = launch.get("source_checkpoint")
    if not isinstance(checkpoint, Mapping) or not isinstance(
        checkpoint.get("path"), str
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "oracle source checkpoint identity is missing"
        )
    current_checkpoint = stable_file_identity(checkpoint["path"])
    if any(
        current_checkpoint.get(key) != checkpoint.get(key)
        for key in current_checkpoint
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "oracle source checkpoint identity differs"
        )

    try:
        expected = json.loads(base_snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalTrainingProvenanceError(
            "approved oracle base config is not valid UTF-8 JSON"
        ) from exc
    args = expected["trainer"]["args"]
    args["batch_size_per_gpu"] = launch["batch_size_per_gpu"]
    args["batch_split"] = launch["batch_split"]
    args["num_workers"] = launch["num_workers"]
    args["max_steps"] = launch["max_steps"]
    args["i_save"] = launch["save_interval"]
    args["paired_training_seed"] = 20260812
    args["emit_spatial_inference_receipts"] = False
    args["finetune_ckpt"]["denoiser"] = checkpoint["path"]
    args["finetune_policy"] = {
        "projection": {"mode": "strict", "source_image_attn_mode": None},
        "topology_migration": {"mode": "none"},
    }
    debug = args.get("spatial_control_debug")
    if isinstance(debug, dict):
        debug["enabled"] = False
    expected["_oracle_amodal_launch"] = copy.deepcopy(dict(launch))
    if expected != config:
        raise OccludedAmodalTrainingProvenanceError(
            "oracle materialized config differs outside permitted overrides"
        )
    return {
        "schema_version": "oracle-amodal-training-launch-binding-v1",
        "base_config_sha256": approved_sha256,
        "dataset_manifest_sha256": manifest["sha256"],
        "source_checkpoint_sha256": current_checkpoint["sha256"],
        "use_depth": approved_depth,
    }


def validate_occluded_amodal_launch_binding_current(
    binding: Mapping[str, Any],
    *,
    verify_checkpoint: bool = True,
) -> None:
    """Reopen config, seal, checkpoint, and source closure around model load."""
    if (
        not isinstance(binding, Mapping)
        or binding.get("schema_version") != LAUNCH_BINDING_SCHEMA
        or not isinstance(binding.get("binding_sha256"), str)
    ):
        raise OccludedAmodalTrainingProvenanceError(
            "occluded-amodal launch binding schema mismatch"
        )
    body = dict(binding)
    declared_sha = body.pop("binding_sha256")
    if hashlib.sha256(_canonical_json(body)).hexdigest() != declared_sha:
        raise OccludedAmodalTrainingProvenanceError(
            "occluded-amodal launch binding self digest differs"
        )
    _require_file_identity(binding["config"], label="materialized config")
    _require_file_identity(binding["config_seal"], label="materialized config seal")
    _require_file_identity(binding["approved_template"], label="approved template")
    if verify_checkpoint:
        _validate_checkpoint_identity(
            binding["source_checkpoint"],
            expected_use_depth=binding.get("executable_semantics", {}).get(
                "use_depth"
            ),
            expected_use_occupancy=binding.get(
                "executable_semantics", {}
            ).get("use_occupancy"),
        )
    root = Path(__file__).resolve().parents[2]
    current_source = compute_occluded_amodal_source_identity(root)
    if current_source != binding["execution_source_identity"]:
        raise OccludedAmodalTrainingProvenanceError(
            "execution source closure changed after launch validation"
        )


__all__ = [
    "CONFIG_MATERIALIZATION_SCHEMA",
    "CONFIG_SEAL_SCHEMA",
    "LAUNCH_BINDING_SCHEMA",
    "ORACLE_MATERIALIZATION_SCHEMA",
    "OccludedAmodalTrainingProvenanceError",
    "config_seal_path",
    "publish_materialized_config_seal",
    "stable_file_identity",
    "validate_occluded_amodal_checkpoint_topology",
    "validate_occluded_amodal_launch_binding_current",
    "validate_occluded_amodal_training_launch",
    "validate_oracle_amodal_training_launch",
]
