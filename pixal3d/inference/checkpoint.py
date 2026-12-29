"""Receipt-first sealing and strict loading for spatial SS checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .atomic_io import StableFileReadError, read_stable_regular_file
from .runtime_identity import (
    RuntimeIdentityError,
    current_runtime_identity,
    validate_runtime_identity,
    validate_torch_module_runtime,
)


SPATIAL_INFERENCE_RECEIPT_SCHEMA = "spatial-inference-receipt-v1"
POSTHOC_ASSURANCE_GRADE = "posthoc_development_only_v1"
TRAINER_ASSURANCE_GRADE = "trainer_transaction_verified_v1"
_CHECKPOINT_PATTERN = re.compile(
    r"^denoiser(?:_ema(?P<ema>[0-9.]+))?_step(?P<step>[0-9]{7})\.pt$"
)
_TRANSACTION_MODEL_PATTERN = re.compile(
    r"^(?P<model>[A-Za-z0-9][A-Za-z0-9_-]*?)"
    r"(?:_ema(?P<ema>[0-9.]+))?_step(?P<step>[0-9]{7})\.pt$"
)
_TRANSACTION_PUBLICATION_POLICY = "files-noreplace-receipt-last-v2"
RELEASED_CASCADE_SCHEMA = "released-pixal3d-cascade-receipt-v1"
MOGE_BRIDGE_VERSION = "legacy_crop_moge_v1"
MOGE_CHECKPOINT = Path(
    "models/huggingface/hub/models--Ruicheng--moge-2-vitl/snapshots/"
    "39c4d5e957afe587e04eec59dc2bcc3be5ecd968/model.pt"
)
NAF_REPOSITORY = Path.home() / ".cache/torch/hub/valeoai_NAF_main"
NAF_CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/naf_release.pth"


class SpatialCheckpointError(RuntimeError):
    """Stable error for an unsealed or incompatible inference checkpoint."""


class ValidatedSpatialReceipt(dict):
    """Receipt token returned only after the complete preflight has passed."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _require_sha(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise SpatialCheckpointError(f"{label} must be lowercase SHA-256")
    return value


def _stable_file(path: Path, *, allow_empty: bool = False) -> os.stat_result:
    """Reject a checkpoint still being appended by the async trainer writer."""
    first = path.stat()
    time.sleep(0.25)
    second = path.stat()
    if (
        first.st_size != second.st_size
        or first.st_mtime_ns != second.st_mtime_ns
        or first.st_ino != second.st_ino
        or (second.st_size <= 0 and not allow_empty)
    ):
        raise SpatialCheckpointError(f"file is not stable: {path}")
    return second


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    """Compare fields that detect replacement or mutation during a hash/read."""
    return (
        left.st_dev,
        left.st_ino,
        left.st_size,
        left.st_mtime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_size,
        right.st_mtime_ns,
    )


def _source_closure(repository_root: Path) -> dict[str, str]:
    entry_points = (
        "pixal3d/models/sparse_structure_flow.py",
        "pixal3d/modules/attention/spatial_control_proj_attention.py",
        "pixal3d/modules/transformer/modulated.py",
        "pixal3d/modules/spatial_control/config.py",
        "pixal3d/modules/spatial_control/condition_builder.py",
        "pixal3d/modules/spatial_control/depth_aware_field.py",
        "pixal3d/modules/spatial_control/feature_codec.py",
        "pixal3d/modules/spatial_control/state_validation.py",
        "pixal3d/inference/checkpoint.py",
        "pixal3d/inference/contracts.py",
        "pixal3d/inference/preprocessing.py",
        "pixal3d/inference/dino_features.py",
        "pixal3d/inference/occluded_amodal.py",
        "pixal3d/inference/file_adapter.py",
        "pixal3d/inference/generation.py",
        "pixal3d/inference/output.py",
        "pixal3d/pipelines/scene_spatial_control_adapter.py",
        "pixal3d/utils/safetensors_compat.py",
        "scripts/run_live_spatial_inference_gpu0.py",
        "scripts/run_occluded_amodal_ss_inference_gpu0.py",
        "scripts/run_multi_object_spatial_inference_gpu0.py",
        "scripts/audit_scene_grid_perturbation_gpu0.py",
        "scripts/build_spatial_robustness_manifest.py",
        "scripts/run_stratified_spatial_robustness_gpu0.py",
        "scripts/seal_spatial_inference_checkpoint.py",
        "scripts/validate_live_spatial_preprocessing_golden.py",
        "scripts/validate_live_dino_condition_parity_gpu0.py",
        "scripts/compare_live_spatial_ss_outputs.py",
        "scripts/render_glb_debug_gpu0.py",
        "train.py",
    )
    closure_paths = {repository_root / relative for relative in entry_points}
    for relative_directory in (
        "pixal3d/inference",
        "pixal3d/models",
        "pixal3d/modules",
        "pixal3d/pipelines",
        "pixal3d/representations",
        "pixal3d/trainers",
        "pixal3d/datasets",
        "pixal3d/utils",
        "data_toolkit/scene_object_training_pairs",
        "data_toolkit/occluded_amodal_training",
    ):
        closure_paths.update(
            (repository_root / relative_directory).rglob("*.py")
        )
    result = {}
    for path in sorted(closure_paths):
        relative = path.relative_to(repository_root).as_posix()
        if not path.is_file():
            raise SpatialCheckpointError(f"source closure is missing {relative}")
        result[relative] = sha256_file(path)
    return result


def _file_identity(path: Path) -> dict[str, object]:
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise SpatialCheckpointError(f"dependency is not a file: {resolved}")
    stable = _stable_file(resolved, allow_empty=True)
    digest = sha256_file(resolved)
    if not _same_file_identity(stable, resolved.stat()):
        raise SpatialCheckpointError(
            f"dependency changed while its identity was captured: {resolved}"
        )
    return {
        "path": str(resolved),
        "size_bytes": stable.st_size,
        "sha256": digest,
    }


def _checkpoint_layout(
    *,
    model_names: list[str] | tuple[str, ...],
    ema_rates: list[float] | tuple[float, ...],
) -> dict[str, object]:
    """Normalize the complete save-family layout captured before training."""
    names = [str(name) for name in model_names]
    rate_tokens = [str(rate) for rate in ema_rates]
    if (
        not names
        or len(set(names)) != len(names)
        or any(
            _TRANSACTION_MODEL_PATTERN.fullmatch(
                f"{name}_step0000000.pt"
            )
            is None
            for name in names
        )
    ):
        raise SpatialCheckpointError("training model names are invalid or duplicated")
    if "denoiser" not in names:
        raise SpatialCheckpointError(
            "spatial receipt training requires a denoiser model"
        )
    if (
        not rate_tokens
        or len(set(rate_tokens)) != len(rate_tokens)
        or any(
            re.fullmatch(r"[0-9.]+", token) is None
            or not math.isfinite(float(token))
            or not 0.0 < float(token) <= 1.0
            for token in rate_tokens
        )
    ):
        raise SpatialCheckpointError("training EMA rates are invalid or duplicated")
    return {
        "schema_version": "spatial-checkpoint-layout-v1",
        "model_names": sorted(names),
        "ema_rate_tokens": sorted(rate_tokens, key=lambda item: float(item)),
        "misc_required": True,
    }


def _expected_transaction_filenames(
    layout: Mapping[str, object],
    *,
    step: int,
) -> dict[str, dict[str, object]]:
    """Expand a captured layout into the exact filenames and semantic roles."""
    if (
        set(layout)
        != {"schema_version", "model_names", "ema_rate_tokens", "misc_required"}
        or layout.get("schema_version") != "spatial-checkpoint-layout-v1"
        or layout.get("misc_required") is not True
    ):
        raise SpatialCheckpointError("checkpoint transaction layout is malformed")
    names = layout.get("model_names")
    rates = layout.get("ema_rate_tokens")
    if not isinstance(names, list) or not isinstance(rates, list):
        raise SpatialCheckpointError("checkpoint transaction layout lists are malformed")
    try:
        numeric_rates = [float(token) for token in rates]
    except (TypeError, ValueError) as exc:
        raise SpatialCheckpointError(
            "checkpoint transaction EMA tokens are malformed"
        ) from exc
    normalized = _checkpoint_layout(model_names=names, ema_rates=numeric_rates)
    normalized_rates = normalized["ema_rate_tokens"]
    if names != normalized["model_names"] or rates != normalized_rates:
        raise SpatialCheckpointError("checkpoint transaction layout is not canonical")

    expected: dict[str, dict[str, object]] = {}
    for name in names:
        expected[f"{name}_step{step:07d}.pt"] = {
            "semantic_role": "model_state",
            "model_name": name,
            "ema_rate": None,
        }
        for token in rates:
            expected[f"{name}_ema{token}_step{step:07d}.pt"] = {
                "semantic_role": "ema_model_state",
                "model_name": name,
                "ema_rate": float(token),
            }
    expected[f"misc_step{step:07d}.pt"] = {
        "semantic_role": "trainer_misc_state",
        "model_name": None,
        "ema_rate": None,
    }
    return expected


def _released_cascade_identity(repository_root: Path) -> dict[str, object]:
    """Seal every local dependency used after the spatial SS denoiser."""
    pipeline_path = (repository_root / "pipeline.json").resolve(strict=True)
    try:
        pipeline = json.loads(pipeline_path.read_text(encoding="utf-8"))
        model_mapping = pipeline["args"]["models"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SpatialCheckpointError("released pipeline.json is malformed") from exc
    if not isinstance(model_mapping, dict) or not model_mapping:
        raise SpatialCheckpointError("released pipeline model mapping is empty")
    models: dict[str, dict[str, object]] = {}
    for logical_name, relative_prefix in sorted(model_mapping.items()):
        if not isinstance(logical_name, str) or not isinstance(relative_prefix, str):
            raise SpatialCheckpointError("released pipeline model mapping is invalid")
        prefix = (repository_root / relative_prefix).resolve()
        try:
            prefix.relative_to(repository_root)
        except ValueError as exc:
            raise SpatialCheckpointError("released model prefix escaped repository") from exc
        models[logical_name] = {
            "prefix": str(prefix),
            "config": _file_identity(Path(f"{prefix}.json")),
            "weights": _file_identity(Path(f"{prefix}.safetensors")),
        }

    from .dino_features import (
        DEFAULT_DINO_SNAPSHOT,
        validate_local_dino_snapshot,
    )

    dino = validate_local_dino_snapshot(DEFAULT_DINO_SNAPSHOT)

    moge_root = Path(
        "models/moge"
    ).resolve(strict=True)
    moge_sources = {
        str(path.relative_to(moge_root)): _file_identity(path)
        for path in sorted(moge_root.rglob("*.py"))
    }
    if not moge_sources:
        raise SpatialCheckpointError("MoGe source closure is empty")

    naf_root = NAF_REPOSITORY.resolve(strict=True)
    naf_source_paths = sorted((naf_root / "src").rglob("*.py"))
    naf_source_paths.extend(
        [naf_root / "hubconf.py", naf_root / "config/model/naf.yaml"]
    )
    naf_sources = {
        str(path.relative_to(naf_root)): _file_identity(path)
        for path in naf_source_paths
    }
    import torch

    moge_checkpoint = torch.load(
        MOGE_CHECKPOINT.resolve(strict=True),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if (
        not isinstance(moge_checkpoint, Mapping)
        or not isinstance(moge_checkpoint.get("model_config"), Mapping)
        or not isinstance(moge_checkpoint.get("model"), Mapping)
    ):
        raise SpatialCheckpointError("MoGe checkpoint schema is invalid")
    moge_config_sha = hashlib.sha256(
        _canonical_json(moge_checkpoint["model_config"])
    ).hexdigest()
    del moge_checkpoint

    return {
        "schema_version": RELEASED_CASCADE_SCHEMA,
        "pipeline": _file_identity(pipeline_path),
        "models": models,
        "released_safetensors_policy": "safetensors-c64-rope-compat-v1",
        "released_dtype_materialization_policy": (
            "verified-storage-dtype-explicit-runtime-cast-v1"
        ),
        "dino": dino,
        "moge": {
            "bridge_version": MOGE_BRIDGE_VERSION,
            "input_preprocessing": "exact-decoded-crop-rgb8-to-float32-chw-v1",
            "checkpoint": _file_identity(MOGE_CHECKPOINT),
            "embedded_model_config_sha256": moge_config_sha,
            "source_root": str(moge_root),
            "source_closure": moge_sources,
        },
        "naf": {
            "repository_root": str(naf_root),
            "checkpoint": _file_identity(NAF_CHECKPOINT),
            "source_closure": naf_sources,
        },
        "runtime": current_runtime_identity(),
    }


def _training_data_identity(config: Mapping[str, Any]) -> dict[str, object]:
    """Seal the training index, records, and its three upstream manifests."""
    data_value = config.get("data_dir")
    if not isinstance(data_value, str) or not data_value:
        raise SpatialCheckpointError("resolved config has no concrete data_dir")
    data_root = Path(data_value).expanduser().resolve(strict=True)
    if not data_root.is_dir():
        raise SpatialCheckpointError("training data_dir must be a directory")
    manifest_path = (data_root / "manifest.json").resolve(strict=True)
    try:
        manifest_snapshot = read_stable_regular_file(manifest_path)
        manifest = json.loads(manifest_snapshot.payload.decode("utf-8"))
    except (
        StableFileReadError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        raise SpatialCheckpointError("training index manifest cannot be parsed") from exc
    if not isinstance(manifest, Mapping):
        raise SpatialCheckpointError("training index manifest root is not an object")
    records_name = manifest.get("records_filename")
    if (
        not isinstance(records_name, str)
        or not records_name
        or Path(records_name).is_absolute()
        or ".." in Path(records_name).parts
    ):
        raise SpatialCheckpointError("training index records_filename is unsafe")
    records_path = (data_root / records_name).resolve(strict=True)
    try:
        records_path.relative_to(data_root)
    except ValueError as exc:
        raise SpatialCheckpointError("training records escaped data_dir") from exc
    records = _file_identity(records_path)
    if records["sha256"] != manifest.get("records_sha256"):
        raise SpatialCheckpointError(
            "training records do not match the index manifest"
        )

    upstream_specs = {
        "geometry": ("geometry_root", "geometry_manifest_sha256"),
        "dino": ("dino_root", "dino_manifest_sha256"),
        "latent": ("latent_root", "latent_run_identity_sha256"),
    }
    upstream = {}
    for label, (root_key, sha_key) in upstream_specs.items():
        root_value = manifest.get(root_key)
        expected_sha = manifest.get(sha_key)
        _require_sha(expected_sha, f"training index {sha_key}")
        if not isinstance(root_value, str) or not root_value:
            raise SpatialCheckpointError(
                f"training index has no concrete {root_key}"
            )
        source_root = Path(root_value).expanduser().resolve(strict=True)
        candidates = [source_root / "manifest.json", source_root / "run_identity.json"]
        matches = []
        for candidate in candidates:
            if candidate.is_file() and not candidate.is_symlink():
                row = _file_identity(candidate)
                if row["sha256"] == expected_sha:
                    matches.append(row)
        if len(matches) != 1:
            raise SpatialCheckpointError(
                f"training {label} manifest identity is missing or ambiguous"
            )
        upstream[label] = matches[0]

    return {
        "schema_version": "spatial-training-data-identity-v1",
        "data_root": str(data_root),
        "index_manifest": {
            "path": str(manifest_path),
            "size_bytes": manifest_snapshot.size_bytes,
            "sha256": manifest_snapshot.sha256,
        },
        "records": records,
        "upstream_manifests": upstream,
    }


def _unverified_training_lineage(reason: str) -> dict[str, object]:
    return {
        "schema_version": "spatial-training-lineage-v1",
        "mode": "posthoc_unknown",
        "verified": False,
        "reason": reason,
        "resolved_step": None,
        "parent_artifacts": [],
        "parent_receipts": [],
    }


def _resolved_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    try:
        model = config["models"]["denoiser"]
        trainer = config["trainer"]["args"]
        conditioning = trainer["conditioning"]
        spatial = conditioning["spatial_control"]
    except (KeyError, TypeError) as exc:
        raise SpatialCheckpointError("resolved training config is incomplete") from exc
    from ..modules.spatial_control.config import SpatialControlSpec

    try:
        parsed_spatial = SpatialControlSpec.from_mapping(spatial)
    except (TypeError, ValueError) as exc:
        raise SpatialCheckpointError(
            "training spatial spec is invalid"
        ) from exc
    expected_spatial = parsed_spatial.to_dict()
    if (
        spatial != expected_spatial
        or parsed_spatial.depth_band_radius != 1
        or parsed_spatial.depth_feature_mode != "embedding"
        or parsed_spatial.use_rayfill is not True
    ):
        raise SpatialCheckpointError(
            "training spatial spec differs from current A/B/O1/masked topology"
        )
    variant_by_switches = {
        (False, False): "rayfill_A",
        (True, False): "rayfill_depth_B",
        (True, True): "rayfill_depth_occupancy_O1",
    }
    try:
        expected_variant = variant_by_switches[
            (parsed_spatial.use_depth, parsed_spatial.use_occupancy)
        ]
    except KeyError as exc:
        raise SpatialCheckpointError(
            "occupancy inference requires the rayfill+depth O1 topology"
        ) from exc
    model_args = dict(model["args"])
    topology = {
        key: model_args.get(key)
        for key in (
            "resolution",
            "in_channels",
            "out_channels",
            "model_channels",
            "cond_channels",
            "proj_in_channels",
            "num_blocks",
            "num_heads",
            "mlp_ratio",
            "pe_mode",
            "share_mod",
            "initialization",
            "qk_rms_norm",
            "qk_rms_norm_cross",
            "use_checkpoint",
            "image_attn_mode",
            "spatial_control",
        )
    }
    if topology["resolution"] != 16 or topology["image_attn_mode"] != (
        "spatial_control"
    ):
        raise SpatialCheckpointError("training model is not spatial R16")
    return {
        "variant": expected_variant,
        "model_name": model["name"],
        "model_args": model_args,
        "topology": topology,
        "spatial_spec": expected_spatial,
        "sampler": {
            "name": "FlowEulerGuidanceIntervalSampler",
            "args": {"sigma_min": float(trainer["sigma_min"])},
            "params": {
                "steps": 12,
                "guidance_strength": 7.5,
                "guidance_rescale": 0.7,
                "guidance_interval": [0.6, 1.0],
                "rescale_t": 5.0,
            },
            "cfg_policy": "drop_semantic_keep_spatial_control_v1",
        },
    }


def _validate_state_schema_row(checkpoint: Mapping[str, Any]) -> None:
    schema = checkpoint.get("state_schema")
    if not isinstance(schema, list) or not schema:
        raise SpatialCheckpointError("checkpoint state schema is missing")
    previous = None
    for index, row in enumerate(schema):
        if not isinstance(row, Mapping) or set(row) != {"key", "shape", "dtype"}:
            raise SpatialCheckpointError(
                f"checkpoint state schema row {index} is malformed"
            )
        key = row.get("key")
        shape = row.get("shape")
        dtype = row.get("dtype")
        if (
            not isinstance(key, str)
            or not key
            or (previous is not None and key <= previous)
            or not isinstance(shape, list)
            or any(
                isinstance(size, bool) or not isinstance(size, int) or size < 0
                for size in shape
            )
            or not isinstance(dtype, str)
            or not dtype
        ):
            raise SpatialCheckpointError(
                f"checkpoint state schema row {index} is invalid"
            )
        previous = key
    expected = _require_sha(
        checkpoint.get("state_schema_sha256"),
        "checkpoint.state_schema_sha256",
    )
    if hashlib.sha256(_canonical_json(schema)).hexdigest() != expected:
        raise SpatialCheckpointError("checkpoint state schema digest mismatch")


def _validate_training_lineage_schema(lineage: object) -> None:
    required = {
        "schema_version",
        "mode",
        "verified",
        "reason",
        "resolved_step",
        "parent_artifacts",
        "parent_receipts",
    }
    if (
        not isinstance(lineage, Mapping)
        or set(lineage) != required
        or lineage.get("schema_version") != "spatial-training-lineage-v1"
        or lineage.get("mode")
        not in {"fresh", "resume", "finetune", "posthoc_unknown"}
        or not isinstance(lineage.get("verified"), bool)
        or not isinstance(lineage.get("parent_artifacts"), list)
        or not isinstance(lineage.get("parent_receipts"), list)
    ):
        raise SpatialCheckpointError("training lineage schema is malformed")
    verified = lineage["verified"]
    reason = lineage.get("reason")
    if (verified and reason is not None) or (
        not verified and (not isinstance(reason, str) or not reason)
    ):
        raise SpatialCheckpointError("training lineage reason is inconsistent")
    if (lineage["mode"] == "fresh" and not verified) or (
        lineage["mode"] == "posthoc_unknown" and verified
    ):
        raise SpatialCheckpointError("parent-free lineage verification is inconsistent")
    step = lineage.get("resolved_step")
    if lineage["mode"] == "resume":
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise SpatialCheckpointError("resume lineage has no concrete step")
    elif step is not None:
        raise SpatialCheckpointError("non-resume lineage cannot claim a resume step")

    artifacts = lineage["parent_artifacts"]
    artifact_keys = {
        "path",
        "size_bytes",
        "sha256",
        "semantic_role",
        "model_name",
        "ema_rate",
    }
    for index, row in enumerate(artifacts):
        if not isinstance(row, Mapping) or set(row) != artifact_keys:
            raise SpatialCheckpointError(
                f"training lineage parent artifact {index} is malformed"
            )
        path = row.get("path")
        size = row.get("size_bytes")
        if (
            not isinstance(path, str)
            or not Path(path).is_absolute()
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            or not isinstance(row.get("semantic_role"), str)
            or not row.get("semantic_role")
            or (row.get("model_name") is not None and not isinstance(row.get("model_name"), str))
            or (row.get("ema_rate") is not None and not isinstance(row.get("ema_rate"), (int, float)))
        ):
            raise SpatialCheckpointError(
                f"training lineage parent artifact {index} identity is invalid"
            )
        _require_sha(row.get("sha256"), f"training lineage artifact {index}")
    artifact_paths = [row["path"] for row in artifacts]
    if len(set(artifact_paths)) != len(artifact_paths) or artifact_paths != sorted(
        artifact_paths, key=os.fsencode
    ):
        raise SpatialCheckpointError(
            "training lineage parent artifacts are duplicated or non-canonical"
        )
    receipt_keys = {
        "path",
        "size_bytes",
        "sha256",
        "receipt_sha256",
        "assurance_grade",
        "checkpoint_path",
    }
    for index, row in enumerate(lineage["parent_receipts"]):
        if not isinstance(row, Mapping) or set(row) != receipt_keys:
            raise SpatialCheckpointError(
                f"training lineage parent receipt {index} is malformed"
            )
        if (
            not isinstance(row.get("path"), str)
            or not Path(str(row["path"])).is_absolute()
            or isinstance(row.get("size_bytes"), bool)
            or not isinstance(row.get("size_bytes"), int)
            or row["size_bytes"] <= 0
            or row.get("assurance_grade") != TRAINER_ASSURANCE_GRADE
            or not isinstance(row.get("checkpoint_path"), str)
            or not Path(str(row["checkpoint_path"])).is_absolute()
        ):
            raise SpatialCheckpointError(
                f"training lineage parent receipt {index} identity is invalid"
            )
        _require_sha(row.get("sha256"), f"training lineage receipt file {index}")
        _require_sha(
            row.get("receipt_sha256"), f"training lineage receipt content {index}"
        )
    receipt_paths = [row["path"] for row in lineage["parent_receipts"]]
    if len(set(receipt_paths)) != len(receipt_paths) or receipt_paths != sorted(
        receipt_paths, key=os.fsencode
    ):
        raise SpatialCheckpointError(
            "training lineage parent receipts are duplicated or non-canonical"
        )
    if any(
        row["checkpoint_path"] not in set(artifact_paths)
        for row in lineage["parent_receipts"]
    ):
        raise SpatialCheckpointError(
            "training lineage receipt does not point at a captured parent artifact"
        )
    if lineage["mode"] in {"fresh", "posthoc_unknown"} and (
        artifacts or lineage["parent_receipts"]
    ):
        raise SpatialCheckpointError("parent-free lineage unexpectedly has parents")
    if lineage["mode"] in {"resume", "finetune"} and not artifacts:
        raise SpatialCheckpointError("parent lineage has no checkpoint artifacts")
    if verified and lineage["mode"] in {"resume", "finetune"} and not lineage[
        "parent_receipts"
    ]:
        raise SpatialCheckpointError("verified parent lineage has no trainer receipt")


def _validate_resolved_receipt_contract(value: Mapping[str, Any]) -> None:
    """Exact-join path/run/config/topology/state/runtime receipt fields."""
    required = {
        "schema_version",
        "assurance_grade",
        "training_source_verified",
        "distribution_matched",
        "distribution_mismatch_reason",
        "run_directory",
        "run_id",
        "step",
        "ema_rate",
        "checkpoint",
        "resolved_config",
        "variant",
        "model_name",
        "model_args",
        "topology",
        "spatial_spec",
        "sampler",
        "repository_root",
        "source_closure",
        "released_cascade",
        "runtime_at_seal",
        "training_data",
        "training_lineage",
        "receipt_sha256",
    }
    missing = required - set(value)
    if missing:
        raise SpatialCheckpointError(
            f"receipt required fields are missing: {sorted(missing)}"
        )
    unexpected = set(value) - required - {"checkpoint_transaction"}
    if unexpected:
        raise SpatialCheckpointError(
            f"receipt has unexpected fields: {sorted(unexpected)}"
        )
    run_directory = Path(str(value.get("run_directory", "")))
    if not run_directory.is_absolute() or not run_directory.is_dir():
        raise SpatialCheckpointError("run_directory must be an existing absolute directory")
    run_directory = run_directory.resolve(strict=True)
    if value.get("run_id") != run_directory.name:
        raise SpatialCheckpointError("run_id does not match run_directory")
    step = value.get("step")
    ema_rate = value.get("ema_rate")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise SpatialCheckpointError("receipt step must be a non-negative integer")
    if ema_rate is not None and (
        isinstance(ema_rate, bool)
        or not isinstance(ema_rate, (int, float))
        or not math.isfinite(float(ema_rate))
        or not 0.0 < float(ema_rate) <= 1.0
    ):
        raise SpatialCheckpointError("receipt EMA rate is invalid")

    checkpoint = value["checkpoint"]
    config_row = value["resolved_config"]
    if not isinstance(checkpoint, Mapping) or not isinstance(config_row, Mapping):
        raise SpatialCheckpointError("checkpoint/config identities are malformed")
    checkpoint_path = Path(str(checkpoint.get("path", ""))).resolve(strict=True)
    config_path = Path(str(config_row.get("path", ""))).resolve(strict=True)
    if checkpoint_path.parent != run_directory / "ckpts":
        raise SpatialCheckpointError("checkpoint is outside the run ckpts directory")
    if config_path.parent != run_directory or config_path.name != "config_resolved.json":
        raise SpatialCheckpointError("resolved config path does not match the run")
    match = _CHECKPOINT_PATTERN.fullmatch(checkpoint_path.name)
    if match is None or int(match.group("step")) != step:
        raise SpatialCheckpointError("checkpoint filename step does not match receipt")
    filename_ema = (
        float(match.group("ema")) if match.group("ema") is not None else None
    )
    if filename_ema != (float(ema_rate) if ema_rate is not None else None):
        raise SpatialCheckpointError("checkpoint filename EMA does not match receipt")
    _validate_state_schema_row(checkpoint)

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpatialCheckpointError("resolved config cannot be parsed") from exc
    if not isinstance(config, Mapping):
        raise SpatialCheckpointError("resolved config root must be an object")
    resolved = _resolved_training_config(config)
    for field in (
        "variant",
        "model_name",
        "model_args",
        "topology",
        "spatial_spec",
        "sampler",
    ):
        if value.get(field) != resolved[field]:
            raise SpatialCheckpointError(
                f"receipt {field} differs from resolved training config"
            )
    expected_training_data = _training_data_identity(config)
    if value.get("training_data") != expected_training_data:
        raise SpatialCheckpointError(
            "training dataset/index identity changed after receipt sealing"
        )
    _validate_training_lineage_schema(value.get("training_lineage"))

    try:
        validate_runtime_identity(value.get("runtime_at_seal"))
    except RuntimeIdentityError as exc:
        raise SpatialCheckpointError("runtime_at_seal identity drifted") from exc


def _validate_trainer_transaction(value: Mapping[str, Any]) -> None:
    transaction = value.get("checkpoint_transaction")
    required_transaction_keys = {
        "schema_version",
        "step",
        "publication_policy",
        "checkpoint_layout",
        "expected_artifact_count",
        "artifacts",
        "artifact_set_sha256",
    }
    if (
        not isinstance(transaction, Mapping)
        or set(transaction) != required_transaction_keys
        or transaction.get("schema_version")
        != "spatial-checkpoint-transaction-v2"
    ):
        raise SpatialCheckpointError("trainer receipt transaction identity is missing")
    if (
        value.get("training_source_verified") is not True
        or value.get("distribution_matched") is not True
        or value.get("distribution_mismatch_reason") is not None
    ):
        raise SpatialCheckpointError("trainer assurance flags are inconsistent")
    lineage = value.get("training_lineage")
    _validate_training_lineage_schema(lineage)
    if lineage.get("verified") is not True or lineage.get("mode") == (
        "posthoc_unknown"
    ):
        raise SpatialCheckpointError(
            "trainer assurance requires verified fresh/resume/finetune lineage"
        )
    if transaction.get("step") != value.get("step"):
        raise SpatialCheckpointError("trainer transaction step mismatch")
    if transaction.get("publication_policy") != _TRANSACTION_PUBLICATION_POLICY:
        raise SpatialCheckpointError("trainer transaction publication policy mismatch")
    if value.get("ema_rate") is None:
        raise SpatialCheckpointError(
            "trainer assurance requires an EMA inference checkpoint"
        )
    layout = transaction.get("checkpoint_layout")
    if not isinstance(layout, Mapping):
        raise SpatialCheckpointError("trainer transaction layout is missing")
    expected = _expected_transaction_filenames(layout, step=int(value["step"]))
    artifacts = transaction.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise SpatialCheckpointError("trainer transaction artifact set is empty")
    if (
        isinstance(transaction.get("expected_artifact_count"), bool)
        or transaction.get("expected_artifact_count") != len(expected)
        or len(artifacts) != len(expected)
    ):
        raise SpatialCheckpointError(
            "trainer transaction does not contain the complete save family"
        )
    checkpoint_path = str(value["checkpoint"]["path"])
    seen = set()
    selected = []
    ordered_paths = []
    for index, row in enumerate(artifacts):
        if not isinstance(row, Mapping) or set(row) != {
            "path",
            "size_bytes",
            "sha256",
            "semantic_role",
            "model_name",
            "ema_rate",
            "selected_for_inference",
        }:
            raise SpatialCheckpointError(
                f"trainer transaction artifact {index} is malformed"
            )
        _validate_dependency_identity(row, f"checkpoint_transaction[{index}]")
        path = str(row.get("path"))
        if path in seen:
            raise SpatialCheckpointError("trainer transaction has duplicate artifacts")
        seen.add(path)
        ordered_paths.append(path)
        resolved_path = Path(path).resolve(strict=True)
        if resolved_path.parent != Path(str(value["run_directory"])) / "ckpts":
            raise SpatialCheckpointError(
                "trainer transaction artifact is outside the run ckpts directory"
            )
        metadata = expected.get(resolved_path.name)
        if metadata is None or any(
            row.get(key) != metadata[key]
            for key in ("semantic_role", "model_name", "ema_rate")
        ):
            raise SpatialCheckpointError(
                f"trainer transaction artifact role mismatch: {resolved_path.name}"
            )
        selected_flag = row.get("selected_for_inference")
        if not isinstance(selected_flag, bool):
            raise SpatialCheckpointError(
                "trainer transaction selected flag must be boolean"
            )
        if selected_flag:
            selected.append(path)
    if ordered_paths != sorted(ordered_paths, key=os.fsencode):
        raise SpatialCheckpointError("trainer transaction artifact order is not canonical")
    if {Path(path).name for path in seen} != set(expected):
        raise SpatialCheckpointError(
            "trainer transaction filename set differs from captured layout"
        )
    if checkpoint_path not in seen:
        raise SpatialCheckpointError(
            "trainer transaction does not contain the selected checkpoint"
        )
    if selected != [checkpoint_path]:
        raise SpatialCheckpointError(
            "trainer transaction selected checkpoint marker is inconsistent"
        )
    digest = _require_sha(
        transaction.get("artifact_set_sha256"),
        "checkpoint_transaction.artifact_set_sha256",
    )
    if hashlib.sha256(_canonical_json(artifacts)).hexdigest() != digest:
        raise SpatialCheckpointError("trainer transaction artifact-set digest mismatch")


def build_posthoc_spatial_receipt(
    *,
    checkpoint_path: str | Path,
    resolved_config_path: str | Path,
    repository_root: str | Path,
    allow_development_posthoc: bool,
) -> dict[str, Any]:
    """Hash and inspect a stable trainer checkpoint without modifying its run."""
    if allow_development_posthoc is not True:
        raise SpatialCheckpointError(
            "posthoc receipt creation requires explicit development opt-in"
        )
    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    config_path = Path(resolved_config_path).expanduser().resolve(strict=True)
    root = Path(repository_root).expanduser().resolve(strict=True)
    match = _CHECKPOINT_PATTERN.fullmatch(checkpoint.name)
    if match is None:
        raise SpatialCheckpointError("unsupported trainer checkpoint filename")
    checkpoint_stat = _stable_file(checkpoint)
    config_stat = _stable_file(config_path)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpatialCheckpointError("cannot parse resolved training config") from exc
    if not isinstance(config, dict):
        raise SpatialCheckpointError("resolved training config root must be an object")
    resolved = _resolved_training_config(config)

    import torch

    runtime_at_seal = current_runtime_identity()
    try:
        validate_torch_module_runtime(runtime_at_seal, torch)
    except RuntimeIdentityError as exc:
        raise SpatialCheckpointError(
            "installed and imported Torch runtime identities disagree"
        ) from exc

    from ..modules.spatial_control.state_validation import (
        state_schema,
        state_schema_sha256,
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if not isinstance(state, Mapping):
        raise SpatialCheckpointError("checkpoint is not a flat state mapping")
    schema = state_schema(state)
    schema_sha = state_schema_sha256(state)
    del state
    checkpoint_sha = sha256_file(checkpoint)
    config_sha = sha256_file(config_path)
    if not _same_file_identity(checkpoint_stat, checkpoint.stat()):
        raise SpatialCheckpointError("checkpoint changed while it was sealed")
    if not _same_file_identity(config_stat, config_path.stat()):
        raise SpatialCheckpointError("config changed while it was sealed")
    return {
        "schema_version": SPATIAL_INFERENCE_RECEIPT_SCHEMA,
        "assurance_grade": POSTHOC_ASSURANCE_GRADE,
        "training_source_verified": False,
        "distribution_matched": False,
        "distribution_mismatch_reason": "training_source_not_transaction_verified",
        "run_directory": str(config_path.parent),
        "run_id": config_path.parent.name,
        "step": int(match.group("step")),
        "ema_rate": (
            float(match.group("ema")) if match.group("ema") is not None else None
        ),
        "checkpoint": {
            "path": str(checkpoint),
            "size_bytes": checkpoint_stat.st_size,
            "sha256": checkpoint_sha,
            "state_schema": schema,
            "state_schema_sha256": schema_sha,
        },
        "resolved_config": {
            "path": str(config_path),
            "size_bytes": config_stat.st_size,
            "sha256": config_sha,
        },
        **resolved,
        "repository_root": str(root),
        "source_closure": _source_closure(root),
        "released_cascade": _released_cascade_identity(root),
        "runtime_at_seal": runtime_at_seal,
        "training_data": _training_data_identity(config),
        "training_lineage": _unverified_training_lineage(
            "posthoc receipt has no authenticated training-start lineage"
        ),
    }


def _parent_receipt_identity(
    *,
    checkpoint_path: Path,
    receipt_path: Path,
) -> tuple[dict[str, object], ValidatedSpatialReceipt]:
    """Validate a parent's strongest receipt and bind its exact file bytes."""
    try:
        snapshot = read_stable_regular_file(receipt_path)
        payload = json.loads(snapshot.payload.decode("utf-8"))
    except (StableFileReadError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpatialCheckpointError("parent receipt cannot be read stably") from exc
    if not isinstance(payload, Mapping):
        raise SpatialCheckpointError("parent receipt root is not an object")
    validated = validate_spatial_receipt_preflight(
        payload,
        allow_development_posthoc=False,
    )
    if (
        validated.get("assurance_grade") != TRAINER_ASSURANCE_GRADE
        or Path(str(validated["checkpoint"]["path"])).resolve(strict=True)
        != checkpoint_path.resolve(strict=True)
    ):
        raise SpatialCheckpointError(
            "parent receipt does not authenticate the selected parent checkpoint"
        )
    return (
        {
            "path": str(receipt_path.resolve(strict=True)),
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
            "receipt_sha256": validated["receipt_sha256"],
            "assurance_grade": validated["assurance_grade"],
            "checkpoint_path": str(checkpoint_path.resolve(strict=True)),
        },
        validated,
    )


def _capture_training_lineage(
    *,
    checkpoint_provenance: Mapping[str, object] | None,
    parent_receipt_paths: Mapping[str, str] | None,
    checkpoint_layout: Mapping[str, object],
) -> dict[str, object]:
    provenance = dict(checkpoint_provenance or {})
    explicit_receipts = dict(parent_receipt_paths or {})
    load_dir = provenance.get("load_dir")
    step = provenance.get("requested_step")
    finetune = provenance.get("finetune_ckpt")

    if step is not None:
        if (
            isinstance(step, bool)
            or not isinstance(step, int)
            or step < 0
            or not isinstance(load_dir, str)
            or not load_dir
        ):
            raise SpatialCheckpointError("resume provenance is not concrete")
        mode = "resume"
        if set(explicit_receipts) - {"denoiser"}:
            raise SpatialCheckpointError(
                "resume parent receipt mapping supports only the denoiser"
            )
        checkpoint_root = Path(load_dir).expanduser().resolve(strict=True) / "ckpts"
        expected = _expected_transaction_filenames(checkpoint_layout, step=step)
        artifacts = []
        for filename, metadata in sorted(expected.items()):
            row = _file_identity(checkpoint_root / filename)
            row.update(metadata)
            artifacts.append(row)
        denoiser_ema = [
            row
            for row in artifacts
            if row["model_name"] == "denoiser" and row["ema_rate"] is not None
        ]
        if not denoiser_ema:
            raise SpatialCheckpointError("resume lineage has no denoiser EMA")
        selected = Path(str(denoiser_ema[0]["path"]))
        receipt_value = explicit_receipts.get("denoiser")
        receipt_path = (
            Path(receipt_value).expanduser()
            if receipt_value is not None
            else selected.with_suffix(".receipt.json")
        )
        receipts = []
        reason = None
        if receipt_path.is_file():
            try:
                receipt_row, parent_receipt = _parent_receipt_identity(
                    checkpoint_path=selected,
                    receipt_path=receipt_path,
                )
                parent_transaction = parent_receipt["checkpoint_transaction"][
                    "artifacts"
                ]
                captured = {
                    (row["path"], row["size_bytes"], row["sha256"])
                    for row in artifacts
                }
                authenticated = {
                    (row["path"], row["size_bytes"], row["sha256"])
                    for row in parent_transaction
                }
                if captured != authenticated:
                    raise SpatialCheckpointError(
                        "parent receipt transaction differs from resume artifacts"
                    )
                receipts.append(receipt_row)
            except (OSError, json.JSONDecodeError, SpatialCheckpointError) as exc:
                reason = f"resume parent receipt is not verified: {exc}"
        else:
            reason = "resume parent has no trainer-grade receipt"
        return {
            "schema_version": "spatial-training-lineage-v1",
            "mode": mode,
            "verified": reason is None,
            "reason": reason,
            "resolved_step": step,
            "parent_artifacts": artifacts,
            "parent_receipts": receipts,
        }

    if finetune is not None:
        if not isinstance(finetune, Mapping) or not finetune:
            raise SpatialCheckpointError("finetune provenance is malformed")
        artifacts = []
        receipts = []
        reasons = []
        for model_name, path_value in sorted(finetune.items()):
            if not isinstance(model_name, str) or not isinstance(path_value, str):
                raise SpatialCheckpointError("finetune parent mapping is malformed")
            checkpoint = Path(path_value).expanduser().resolve(strict=True)
            row = _file_identity(checkpoint)
            row.update(
                {
                    "semantic_role": "finetune_model_state",
                    "model_name": model_name,
                    "ema_rate": None,
                }
            )
            artifacts.append(row)
            receipt_value = explicit_receipts.get(model_name)
            receipt_path = (
                Path(receipt_value).expanduser()
                if receipt_value is not None
                else checkpoint.with_suffix(".receipt.json")
            )
            if receipt_path.is_file():
                try:
                    receipt_row, _ = _parent_receipt_identity(
                        checkpoint_path=checkpoint,
                        receipt_path=receipt_path,
                    )
                    receipts.append(receipt_row)
                except SpatialCheckpointError as exc:
                    reasons.append(f"{model_name}: {exc}")
            else:
                reasons.append(f"{model_name}: no trainer-grade parent receipt")
        if set(explicit_receipts) - set(finetune):
            raise SpatialCheckpointError(
                "parent receipt mapping contains an unknown finetune model"
            )
        artifacts.sort(key=lambda row: os.fsencode(str(row["path"])))
        receipts.sort(key=lambda row: os.fsencode(str(row["path"])))
        return {
            "schema_version": "spatial-training-lineage-v1",
            "mode": "finetune",
            "verified": not reasons and len(receipts) == len(artifacts),
            "reason": "; ".join(reasons) if reasons else None,
            "resolved_step": None,
            "parent_artifacts": artifacts,
            "parent_receipts": receipts,
        }

    if explicit_receipts:
        raise SpatialCheckpointError("fresh training cannot declare parent receipts")
    return {
        "schema_version": "spatial-training-lineage-v1",
        "mode": "fresh",
        "verified": True,
        "reason": None,
        "resolved_step": None,
        "parent_artifacts": [],
        "parent_receipts": [],
    }


def capture_spatial_training_identity(
    *,
    repository_root: str | Path,
    resolved_config_path: str | Path,
    model_names: list[str] | tuple[str, ...],
    ema_rates: list[float] | tuple[float, ...],
    checkpoint_provenance: Mapping[str, object] | None = None,
    parent_receipt_paths: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Capture source/config identity once before the first training step."""
    root = Path(repository_root).expanduser().resolve(strict=True)
    config_path = Path(resolved_config_path).expanduser().resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise SpatialCheckpointError("resolved training config root must be an object")
    resolved = _resolved_training_config(config)
    layout = _checkpoint_layout(
        model_names=model_names,
        ema_rates=ema_rates,
    )
    return {
        "schema_version": "spatial-training-start-identity-v3",
        "repository_root": str(root),
        "resolved_config_path": str(config_path),
        "resolved_config_sha256": sha256_file(config_path),
        "source_closure": _source_closure(root),
        "variant": resolved["variant"],
        "training_data": _training_data_identity(config),
        "training_lineage": _capture_training_lineage(
            checkpoint_provenance=checkpoint_provenance,
            parent_receipt_paths=parent_receipt_paths,
            checkpoint_layout=layout,
        ),
        "checkpoint_layout": layout,
    }


def validate_spatial_training_parent_lineage_current(
    training_start_identity: Mapping[str, Any],
) -> None:
    """Recheck the sealed parent bytes immediately after trainer state loading."""
    if training_start_identity.get("schema_version") != (
        "spatial-training-start-identity-v3"
    ):
        raise SpatialCheckpointError("training-start identity schema mismatch")
    lineage = training_start_identity.get("training_lineage")
    _validate_training_lineage_schema(lineage)
    for index, row in enumerate(lineage["parent_artifacts"]):
        _validate_dependency_identity(
            row,
            f"post-load training parent artifact {index}",
        )
    for index, row in enumerate(lineage["parent_receipts"]):
        _validate_dependency_identity(
            row,
            f"post-load training parent receipt {index}",
        )


def build_trainer_spatial_receipt(
    *,
    checkpoint_path: str | Path,
    resolved_config_path: str | Path,
    repository_root: str | Path,
    transaction_artifact_paths: list[str | Path],
    training_start_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the receipt-last identity for one trainer checkpoint transaction.

    The normal/EMA/misc files are already fsynced and published no-replace when
    this function runs. The receipt is the transaction's completion marker.
    """
    value = build_posthoc_spatial_receipt(
        checkpoint_path=checkpoint_path,
        resolved_config_path=resolved_config_path,
        repository_root=repository_root,
        allow_development_posthoc=True,
    )
    if training_start_identity.get("schema_version") != (
        "spatial-training-start-identity-v3"
    ):
        raise SpatialCheckpointError("training-start identity schema mismatch")
    if (
        training_start_identity.get("repository_root") != value["repository_root"]
        or training_start_identity.get("resolved_config_path")
        != value["resolved_config"]["path"]
        or training_start_identity.get("resolved_config_sha256")
        != value["resolved_config"]["sha256"]
        or training_start_identity.get("source_closure") != value["source_closure"]
        or training_start_identity.get("variant") != value["variant"]
        or training_start_identity.get("training_data") != value["training_data"]
    ):
        raise SpatialCheckpointError(
            "training source/config changed after the training-start capture"
        )
    lineage = training_start_identity.get("training_lineage")
    _validate_training_lineage_schema(lineage)
    value["training_lineage"] = dict(lineage)

    lineage_current = bool(lineage["verified"])
    if lineage_current:
        try:
            for index, row in enumerate(lineage["parent_artifacts"]):
                _validate_dependency_identity(
                    row, f"training parent artifact {index}"
                )
            for index, row in enumerate(lineage["parent_receipts"]):
                _validate_dependency_identity(
                    row, f"training parent receipt {index}"
                )
        except SpatialCheckpointError as exc:
            lineage_current = False
            downgraded = dict(lineage)
            downgraded["verified"] = False
            downgraded["reason"] = (
                f"parent lineage drifted before child save: {exc}"
            )
            value["training_lineage"] = downgraded
    raw_paths = [Path(path).expanduser() for path in transaction_artifact_paths]
    if any(path.is_symlink() for path in raw_paths):
        raise SpatialCheckpointError(
            "checkpoint transaction artifacts cannot be symlinks"
        )
    resolved_paths = [path.resolve(strict=True) for path in raw_paths]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise SpatialCheckpointError(
            "checkpoint transaction artifact paths are duplicated"
        )
    paths = sorted(resolved_paths, key=lambda path: os.fsencode(path))
    if not paths:
        raise SpatialCheckpointError("checkpoint transaction has no artifacts")
    selected = Path(value["checkpoint"]["path"])
    if selected not in paths:
        raise SpatialCheckpointError(
            "selected inference checkpoint is outside the save transaction"
        )
    layout = training_start_identity.get("checkpoint_layout")
    if not isinstance(layout, Mapping):
        raise SpatialCheckpointError("training-start checkpoint layout is missing")
    expected = _expected_transaction_filenames(layout, step=int(value["step"]))
    if (
        any(path.parent != selected.parent for path in paths)
        or {path.name for path in paths} != set(expected)
        or len(paths) != len(expected)
    ):
        raise SpatialCheckpointError(
            "published artifacts differ from the complete training-start layout"
        )
    if not lineage_current:
        return value
    artifacts = []
    for path in paths:
        row = _file_identity(path)
        row.update(expected[path.name])
        row["selected_for_inference"] = path == selected
        artifacts.append(row)
    value.update(
        {
            "assurance_grade": TRAINER_ASSURANCE_GRADE,
            "training_source_verified": True,
            "distribution_matched": True,
            "distribution_mismatch_reason": None,
            "checkpoint_transaction": {
                "schema_version": "spatial-checkpoint-transaction-v2",
                "step": value["step"],
                "publication_policy": _TRANSACTION_PUBLICATION_POLICY,
                "checkpoint_layout": dict(layout),
                "expected_artifact_count": len(expected),
                "artifacts": artifacts,
                "artifact_set_sha256": hashlib.sha256(
                    _canonical_json(artifacts)
                ).hexdigest(),
            },
        }
    )
    return value


def receipt_sha256(receipt: Mapping[str, Any]) -> str:
    value = dict(receipt)
    value.pop("receipt_sha256", None)
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _iter_file_identity_rows(value: object, prefix: str = ""):
    """Yield nested dependency rows with an explicit path/size/SHA triple."""
    if isinstance(value, Mapping):
        keys = set(value)
        if {"path", "size_bytes", "sha256"}.issubset(keys):
            yield prefix or "dependency", value
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _iter_file_identity_rows(child, child_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _iter_file_identity_rows(child, f"{prefix}[{index}]")


def _validate_dependency_identity(row: Mapping[str, object], label: str) -> None:
    path = Path(str(row.get("path", "")))
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise SpatialCheckpointError(f"{label} path is not a regular absolute file")
    stat = _stable_file(path, allow_empty=True)
    if stat.st_size != row.get("size_bytes"):
        raise SpatialCheckpointError(f"{label} size mismatch")
    expected = _require_sha(row.get("sha256"), f"{label}.sha256")
    actual = sha256_file(path)
    try:
        after = path.stat()
    except OSError as exc:
        raise SpatialCheckpointError(f"{label} disappeared during hashing") from exc
    if not _same_file_identity(stat, after):
        raise SpatialCheckpointError(f"{label} changed during hashing")
    if actual != expected:
        raise SpatialCheckpointError(f"{label} content hash mismatch")


def validate_receipt_file_identity(
    row: Mapping[str, object],
    *,
    label: str,
) -> None:
    """Public exact-file recheck used immediately before/after local loading."""
    _validate_dependency_identity(row, label)


def validate_spatial_receipt_preflight(
    receipt: Mapping[str, Any],
    *,
    allow_development_posthoc: bool,
) -> ValidatedSpatialReceipt:
    """Stdlib-only receipt/path/hash gate run before model construction."""
    if not isinstance(receipt, Mapping):
        raise SpatialCheckpointError("receipt must be a mapping")
    value = dict(receipt)
    if value.get("schema_version") != SPATIAL_INFERENCE_RECEIPT_SCHEMA:
        raise SpatialCheckpointError("spatial receipt schema mismatch")
    expected_receipt_sha = _require_sha(
        value.get("receipt_sha256"), "receipt_sha256"
    )
    if receipt_sha256(value) != expected_receipt_sha:
        raise SpatialCheckpointError("receipt canonical content hash mismatch")
    _validate_resolved_receipt_contract(value)
    grade = value.get("assurance_grade")
    if grade not in {POSTHOC_ASSURANCE_GRADE, TRAINER_ASSURANCE_GRADE}:
        raise SpatialCheckpointError("unsupported receipt assurance grade")
    if grade == POSTHOC_ASSURANCE_GRADE:
        if allow_development_posthoc is not True:
            raise SpatialCheckpointError(
                "development posthoc receipt requires explicit load opt-in"
            )
        if (
            value.get("training_source_verified") is not False
            or value.get("distribution_matched") is not False
            or value.get("distribution_mismatch_reason")
            != "training_source_not_transaction_verified"
        ):
            raise SpatialCheckpointError("posthoc assurance flags are inconsistent")
        if "checkpoint_transaction" in value:
            raise SpatialCheckpointError(
                "posthoc receipt cannot claim a trainer checkpoint transaction"
            )
    else:
        _validate_trainer_transaction(value)
    for field in ("checkpoint", "resolved_config"):
        row = value.get(field)
        if not isinstance(row, Mapping):
            raise SpatialCheckpointError(f"receipt is missing {field}")
        path = Path(str(row.get("path", "")))
        if not path.is_absolute() or not path.is_file():
            raise SpatialCheckpointError(f"{field} path must be an existing absolute file")
        stat = _stable_file(path)
        if stat.st_size != row.get("size_bytes"):
            raise SpatialCheckpointError(f"{field} size mismatch")
        _require_sha(row.get("sha256"), f"{field}.sha256")
        if sha256_file(path) != row["sha256"]:
            raise SpatialCheckpointError(f"{field} content hash mismatch")
    closure = value.get("source_closure")
    root = Path(str(value.get("repository_root", "")))
    if not root.is_absolute() or not root.is_dir() or not isinstance(closure, Mapping):
        raise SpatialCheckpointError("source closure is malformed")
    root = root.resolve(strict=True)
    actual_closure = _source_closure(root)
    if dict(closure) != actual_closure:
        missing = sorted(set(actual_closure) - set(closure))
        unexpected = sorted(set(closure) - set(actual_closure))
        drifted = sorted(
            key
            for key in set(actual_closure) & set(closure)
            if actual_closure[key] != closure[key]
        )
        raise SpatialCheckpointError(
            "source closure is not exact: "
            f"missing={missing}, unexpected={unexpected}, drifted={drifted}"
        )
    cascade = value.get("released_cascade")
    if (
        not isinstance(cascade, Mapping)
        or cascade.get("schema_version") != RELEASED_CASCADE_SCHEMA
        or cascade.get("released_safetensors_policy")
        != "safetensors-c64-rope-compat-v1"
        or cascade.get("released_dtype_materialization_policy")
        != "verified-storage-dtype-explicit-runtime-cast-v1"
    ):
        raise SpatialCheckpointError("released cascade receipt is malformed")
    moge_identity = cascade.get("moge")
    if (
        not isinstance(moge_identity, Mapping)
        or moge_identity.get("bridge_version") != MOGE_BRIDGE_VERSION
    ):
        raise SpatialCheckpointError("released cascade camera bridge mismatch")
    dependency_rows = list(
        _iter_file_identity_rows(cascade, "released_cascade")
    )
    if not dependency_rows:
        raise SpatialCheckpointError("released cascade has no sealed files")
    for label, row in dependency_rows:
        _validate_dependency_identity(row, label)
    pipeline_row = cascade.get("pipeline")
    models = cascade.get("models")
    dino = cascade.get("dino")
    moge = cascade.get("moge")
    naf = cascade.get("naf")
    if not all(
        isinstance(item, Mapping)
        for item in (pipeline_row, models, dino, moge, naf)
    ):
        raise SpatialCheckpointError("released cascade dependency groups are incomplete")
    try:
        pipeline = json.loads(
            Path(str(pipeline_row["path"])).read_text(encoding="utf-8")
        )
        pipeline_models = pipeline["args"]["models"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SpatialCheckpointError("sealed released pipeline cannot be parsed") from exc
    if not isinstance(pipeline_models, Mapping) or set(models) != set(pipeline_models):
        raise SpatialCheckpointError("released cascade model set differs from pipeline")
    for logical_name, relative_prefix in pipeline_models.items():
        row = models[logical_name]
        expected_prefix = str((root / relative_prefix).resolve())
        if not isinstance(row, Mapping) or row.get("prefix") != expected_prefix:
            raise SpatialCheckpointError(
                f"released cascade prefix mismatch: {logical_name}"
            )
    dino_required = {
        "model_id",
        "revision",
        "snapshot",
        "config_path",
        "config_sha256",
        "weights_path",
        "weights_size_bytes",
        "weights_sha256",
    }
    if set(dino) != dino_required:
        raise SpatialCheckpointError("released cascade DINO identity is incomplete")
    config_path = Path(str(dino["config_path"]))
    weights_path = Path(str(dino["weights_path"]))
    if (
        not config_path.is_absolute()
        or not config_path.is_file()
        or not weights_path.is_absolute()
        or not weights_path.is_file()
        or weights_path.stat().st_size != dino.get("weights_size_bytes")
        or sha256_file(config_path)
        != _require_sha(dino.get("config_sha256"), "dino.config_sha256")
        or sha256_file(weights_path)
        != _require_sha(dino.get("weights_sha256"), "dino.weights_sha256")
    ):
        raise SpatialCheckpointError("released cascade DINO files drifted")
    if not isinstance(moge.get("source_closure"), Mapping) or not moge[
        "source_closure"
    ]:
        raise SpatialCheckpointError("released cascade MoGe closure is empty")
    if not isinstance(naf.get("source_closure"), Mapping) or not naf[
        "source_closure"
    ]:
        raise SpatialCheckpointError("released cascade NAF closure is empty")
    runtime = cascade.get("runtime")
    if runtime != value.get("runtime_at_seal"):
        raise SpatialCheckpointError(
            "released cascade runtime differs from the sealed top-level runtime"
        )
    try:
        validate_runtime_identity(runtime)
    except RuntimeIdentityError as exc:
        raise SpatialCheckpointError("released cascade runtime drifted") from exc
    if "torch" in sys.modules:
        try:
            validate_torch_module_runtime(runtime, sys.modules["torch"])
        except RuntimeIdentityError as exc:
            raise SpatialCheckpointError("imported Torch runtime drifted") from exc
    return ValidatedSpatialReceipt(value)


def require_validated_spatial_receipt(
    receipt: Mapping[str, Any],
    *,
    allow_development_posthoc: bool,
) -> ValidatedSpatialReceipt:
    """Check an in-memory preflight token without repeating 20+ GiB hashing."""
    if not isinstance(receipt, ValidatedSpatialReceipt):
        raise SpatialCheckpointError(
            "generation requires a ValidatedSpatialReceipt from preflight"
        )
    if receipt_sha256(receipt) != receipt.get("receipt_sha256"):
        raise SpatialCheckpointError("validated receipt was mutated in memory")
    try:
        validate_runtime_identity(receipt.get("runtime_at_seal"))
        if "torch" in sys.modules:
            validate_torch_module_runtime(
                receipt.get("runtime_at_seal"), sys.modules["torch"]
            )
    except RuntimeIdentityError as exc:
        raise SpatialCheckpointError(
            "validated receipt runtime changed before model use"
        ) from exc
    if (
        receipt.get("assurance_grade") == POSTHOC_ASSURANCE_GRADE
        and allow_development_posthoc is not True
    ):
        raise SpatialCheckpointError(
            "development posthoc receipt requires explicit generation opt-in"
        )
    return receipt


def load_spatial_denoiser_strict(
    receipt: Mapping[str, Any],
    *,
    device: str = "cuda:0",
    allow_development_posthoc: bool,
):
    """Construct and strict-load the exact model described by a receipt."""
    value = (
        require_validated_spatial_receipt(
            receipt,
            allow_development_posthoc=allow_development_posthoc,
        )
        if isinstance(receipt, ValidatedSpatialReceipt)
        else validate_spatial_receipt_preflight(
            receipt,
            allow_development_posthoc=allow_development_posthoc,
        )
    )
    import torch

    try:
        validate_torch_module_runtime(value["runtime_at_seal"], torch)
    except RuntimeIdentityError as exc:
        raise SpatialCheckpointError("imported Torch runtime drifted") from exc

    from ..models.sparse_structure_flow import SparseStructureFlowModel
    from ..modules.spatial_control.state_validation import (
        state_schema_sha256,
        validate_strict_state_dict,
    )

    if value.get("model_name") != "SparseStructureFlowModel":
        raise SpatialCheckpointError("receipt model class is unsupported")
    model = SparseStructureFlowModel(**value["model_args"])
    checkpoint = torch.load(
        value["checkpoint"]["path"],
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if state_schema_sha256(checkpoint) != value["checkpoint"][
        "state_schema_sha256"
    ]:
        raise SpatialCheckpointError("checkpoint state schema digest mismatch")
    validate_strict_state_dict(
        checkpoint,
        model.state_dict(),
        label="spatial inference checkpoint",
    )
    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    _validate_dependency_identity(value["checkpoint"], "checkpoint post-load")
    _validate_dependency_identity(value["resolved_config"], "config post-load")
    if _source_closure(Path(value["repository_root"])) != value["source_closure"]:
        raise SpatialCheckpointError("source closure drifted during model load")
    model.eval().requires_grad_(False)
    model._spatial_inference_receipt_sha256 = value["receipt_sha256"]
    model._spatial_inference_variant = value["variant"]
    return model.to(device)


__all__ = [
    "POSTHOC_ASSURANCE_GRADE",
    "SPATIAL_INFERENCE_RECEIPT_SCHEMA",
    "SpatialCheckpointError",
    "TRAINER_ASSURANCE_GRADE",
    "ValidatedSpatialReceipt",
    "build_posthoc_spatial_receipt",
    "build_trainer_spatial_receipt",
    "capture_spatial_training_identity",
    "load_spatial_denoiser_strict",
    "receipt_sha256",
    "require_validated_spatial_receipt",
    "sha256_file",
    "validate_spatial_training_parent_lineage_current",
    "validate_spatial_receipt_preflight",
    "validate_receipt_file_identity",
]
