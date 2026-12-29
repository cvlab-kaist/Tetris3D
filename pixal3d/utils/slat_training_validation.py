"""Fail-closed trace helpers for the Shape-SLat staged GPU validator."""

from __future__ import annotations

import copy
import hashlib
import gc
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import torch

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from ..modules import sparse as sp


TRACE_CONFIG_SCHEMA = "slat_surface_field_validation_trace_config_v1"
TRACE_STEP_SCHEMA = "slat_surface_field_validation_step_v1"
DECODE_RECEIPT_SCHEMA = "slat_surface_field_decode_receipt_v1"
TRACE_MODES = {"micro_overfit", "lr0_negative"}
VALIDATION_SPEC_SCHEMA = "slat_surface_field_validation_execution_spec_v1"
VALIDATION_LAUNCH_BINDING_SCHEMA = "slat_surface_field_validation_launch_binding_v1"


class SLatTrainingValidationError(RuntimeError):
    """Raised when a staged validation trace is incomplete or inconsistent."""


def canonical_json_bytes(value: Any) -> bytes:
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


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def tensor_payload_sha256(value: torch.Tensor) -> str:
    """Hash dtype, shape and raw contiguous bytes, including BF16 tensors."""
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(b"|")
    digest.update(",".join(map(str, tensor.shape)).encode("ascii"))
    digest.update(b"|")
    digest.update(
        tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
    )
    return digest.hexdigest()


def _describe_value(value: Any) -> Any:
    if isinstance(value, sp.SparseTensor):
        return {
            "kind": "SparseTensor",
            "shape": list(value.shape),
            "coords": _describe_value(value.coords),
            "feats": _describe_value(value.feats),
        }
    if isinstance(value, torch.Tensor):
        return {
            "kind": "Tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": tensor_payload_sha256(value),
        }
    if isinstance(value, Mapping):
        return {
            str(key): _describe_value(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_describe_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            raise SLatTrainingValidationError("validation input is non-finite")
        return value
    raise SLatTrainingValidationError(
        f"unsupported validation input type: {type(value).__name__}"
    )


def training_input_identity(data_list: list[Mapping[str, Any]]) -> dict[str, Any]:
    described = _describe_value(data_list)
    pair_order: list[str] = []
    for microbatch in data_list:
        values = microbatch.get("pair_key", [])
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, (list, tuple)) or not all(
            isinstance(value, str) for value in values
        ):
            raise SLatTrainingValidationError("pair_key batch schema differs")
        pair_order.extend(values)
    return {
        "pair_order": pair_order,
        "payload_sha256": canonical_digest(described),
    }


def normalize_trace_config(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise SLatTrainingValidationError("validation trace config must be an object")
    config = dict(value)
    expected_keys = {
        "schema_version",
        "mode",
        "expected_steps",
        "fixed_batch",
        "fixed_stochastic_inputs",
        "decode_after_training",
    }
    if set(config) != expected_keys:
        raise SLatTrainingValidationError(
            f"validation trace config schema differs: {sorted(set(config))}"
        )
    if (
        config["schema_version"] != TRACE_CONFIG_SCHEMA
        or config["mode"] not in TRACE_MODES
        or isinstance(config["expected_steps"], bool)
        or not isinstance(config["expected_steps"], int)
        or config["expected_steps"] < 2
        or config["fixed_batch"] is not True
        or config["fixed_stochastic_inputs"] is not True
        or config["decode_after_training"]
        is not (config["mode"] == "micro_overfit")
    ):
        raise SLatTrainingValidationError("validation trace policy differs")
    return config


def _load_identity_json(path: Path, *, schema: str) -> dict[str, Any]:
    from .slat_3dfront_training import stable_file_identity

    if path.is_symlink():
        raise SLatTrainingValidationError("validation identity cannot be a symlink")
    resolved = path.resolve(strict=True)
    before = stable_file_identity(resolved, label="validation identity")
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SLatTrainingValidationError("cannot parse validation identity") from exc
    after = stable_file_identity(resolved, label="validation identity")
    if before != after or not isinstance(value, Mapping):
        raise SLatTrainingValidationError("validation identity changed while reading")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if value.get("schema_version") != schema or claimed != canonical_digest(body):
        raise SLatTrainingValidationError("validation identity self digest differs")
    return dict(value)


def _validation_variant_semantics(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SLatTrainingValidationError("validation variant must be an object")
    variant = dict(value)
    expected_keys = {
        "schema_version",
        "mode",
        "steps",
        "seed",
        "learning_rate",
        "source_template",
        "trace_config",
        "identity_sha256",
    }
    body = dict(variant)
    claimed = body.pop("identity_sha256", None)
    expected_lr = 0.0 if variant.get("mode") == "lr0_negative" else 2e-5
    if (
        set(variant) != expected_keys
        or variant.get("schema_version")
        != "slat_surface_field_validation_variant_v1"
        or variant.get("mode") not in TRACE_MODES
        or variant.get("steps") != 8
        or variant.get("seed") != 20260811
        or variant.get("learning_rate") != expected_lr
        or claimed != canonical_digest(body)
        or normalize_trace_config(variant.get("trace_config"))
        != variant.get("trace_config")
    ):
        raise SLatTrainingValidationError("validation variant semantics differ")
    return variant


def load_validation_spec(path: str | Path) -> dict[str, Any]:
    """Load and validate the frozen v1 staged-execution contract."""
    spec = _load_identity_json(Path(path), schema=VALIDATION_SPEC_SCHEMA)
    expected_keys = {
        "schema_version",
        "status",
        "condition_upstreams",
        "integration",
        "stages",
        "stage_order",
        "training_policy",
        "decode_policy",
        "migration_policy",
        "decoder",
        "environment_policy",
        "storage_floor_bytes",
        "identity_sha256",
    }
    if (
        set(spec) != expected_keys
        or spec.get("status") != "SEALED_BEFORE_GPU_TRAINING"
        or spec.get("stage_order")
        != ["micro_a", "micro_b", "lr0_negative"]
        or spec.get("storage_floor_bytes") != 20 * 1024 ** 3
    ):
        raise SLatTrainingValidationError("validation spec top-level policy differs")

    stages = spec.get("stages")
    expected_modes = {
        "micro_a": "micro_overfit",
        "micro_b": "micro_overfit",
        "lr0_negative": "lr0_negative",
    }
    if not isinstance(stages, Mapping) or set(stages) != set(expected_modes):
        raise SLatTrainingValidationError("validation stages differ")
    for name, expected_mode in expected_modes.items():
        stage = stages[name]
        if (
            not isinstance(stage, Mapping)
            or set(stage)
            != {"mode", "output_dir", "variant_template", "variant_semantics"}
            or stage.get("mode") != expected_mode
            or not isinstance(stage.get("output_dir"), str)
            or _validation_variant_semantics(stage.get("variant_semantics"))[
                "mode"
            ]
            != expected_mode
        ):
            raise SLatTrainingValidationError(f"validation stage differs: {name}")
    if stages["micro_a"]["variant_template"] != stages["micro_b"][
        "variant_template"
    ]:
        raise SLatTrainingValidationError("micro stages do not share one template")

    policy = spec.get("training_policy")
    expected_policy_values = {
        "updates": 8,
        "batch_size_per_gpu": 1,
        "batch_split": 1,
        "fixed_real_batch": True,
        "fixed_stochastic_inputs": True,
        "training_seed": 20260811,
        "loss_atol": 1e-5,
        "loss_rtol": 1e-4,
        "minimum_relative_decrease": 0.02,
        "require_negative_slope": True,
        "require_final_minimum": True,
        "lr0_learning_rate": 0.0,
    }
    if (
        not isinstance(policy, Mapping)
        or set(policy) != set(expected_policy_values) | {"fixed_batch"}
        or any(policy.get(key) != value for key, value in expected_policy_values.items())
    ):
        raise SLatTrainingValidationError("validation training policy differs")
    fixed_batch = policy.get("fixed_batch")
    fixed_batch_keys = {
        "sampler_class",
        "sampler_seed",
        "sampler_epoch",
        "world_size",
        "batch_size",
        "dataset_index",
        "pair_order",
        "record_order_sha256",
        "records_file",
        "integration_file",
    }
    if (
        not isinstance(fixed_batch, Mapping)
        or set(fixed_batch) != fixed_batch_keys
        or fixed_batch.get("sampler_class") != "BalancedResumableSampler"
        or fixed_batch.get("sampler_seed") != 0
        or fixed_batch.get("sampler_epoch") != 0
        or fixed_batch.get("world_size") != 1
        or fixed_batch.get("batch_size") != 1
        or isinstance(fixed_batch.get("dataset_index"), bool)
        or not isinstance(fixed_batch.get("dataset_index"), int)
        or not 0 <= fixed_batch["dataset_index"] < 95
        or not isinstance(fixed_batch.get("pair_order"), list)
        or len(fixed_batch["pair_order"]) != 1
        or not isinstance(fixed_batch["pair_order"][0], str)
    ):
        raise SLatTrainingValidationError("validation fixed-batch policy differs")

    if spec.get("decode_policy") != {
        "sampler_steps": 12,
        "guidance_strength": 3.0,
        "seed": 20260823,
        "require_nonempty_finite_mesh": True,
        "require_parseable_glb": True,
        "require_render": True,
        "input_is_fixed_training_batch": True,
        "weight_source": "raw_training_after_update_8",
        "model_mode": "eval",
    }:
        raise SLatTrainingValidationError("validation decode policy differs")
    if spec.get("migration_policy") != {
        "shared_key_count": 700,
        "fp32_to_bfloat16_count": 480,
        "surface_gate_count": 30,
        "surface_parameter_key_count": 150,
    }:
        raise SLatTrainingValidationError("validation migration policy differs")
    if spec.get("environment_policy") != {
        "cuda_visible_devices": "0",
        "cublas_workspace_config": ":4096:8",
        "deterministic_algorithms": True,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    }:
        raise SLatTrainingValidationError("validation environment policy differs")
    decoder = spec.get("decoder")
    if (
        not isinstance(decoder, Mapping)
        or set(decoder) != {"config", "checkpoint", "strict_load"}
        or decoder.get("strict_load") is not True
    ):
        raise SLatTrainingValidationError("validation decoder policy differs")
    return spec


def validate_validation_binding(
    value: Any,
) -> tuple[Path, dict[str, Any], str, dict[str, Any]]:
    """Authenticate a launch binding embedded in ``config_resolved.json``."""
    from .slat_3dfront_training import (
        EXECUTION_RECEIPT_SCHEMA,
        EXECUTION_SPEC_SCHEMA,
        EXPECTATION_SCHEMA,
        INTEGRATION_SCHEMA,
        validate_file_identity,
        validate_identity_artifact_reference,
    )

    if not isinstance(value, Mapping):
        raise SLatTrainingValidationError("validation launch binding is missing")
    binding = dict(value)
    expected_keys = {
        "schema_version",
        "stage",
        "spec",
        "variant_template",
        "materialized_config",
        "output_dir",
        "identity_sha256",
    }
    body = dict(binding)
    claimed = body.pop("identity_sha256", None)
    if (
        set(binding) != expected_keys
        or binding.get("schema_version") != VALIDATION_LAUNCH_BINDING_SCHEMA
        or claimed != canonical_digest(body)
    ):
        raise SLatTrainingValidationError("validation launch binding differs")
    spec_path, referenced_spec = validate_identity_artifact_reference(
        binding["spec"],
        expected_schema=VALIDATION_SPEC_SCHEMA,
        label="validation execution spec",
    )
    spec = load_validation_spec(spec_path)
    if spec != referenced_spec:
        raise SLatTrainingValidationError("validation spec stable read differs")
    stage_name = binding.get("stage")
    stage = spec["stages"].get(stage_name)
    if (
        not isinstance(stage, Mapping)
        or binding.get("variant_template") != stage.get("variant_template")
        or binding.get("output_dir") != stage.get("output_dir")
    ):
        raise SLatTrainingValidationError("validation binding stage differs")
    variant_path = validate_file_identity(
        binding["variant_template"], label="validation variant"
    )
    variant_snapshot = read_stable_regular_file(variant_path)
    try:
        variant_document = json.loads(variant_snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatTrainingValidationError("cannot parse bound validation variant") from exc
    if (
        not isinstance(variant_document, Mapping)
        or variant_document.get("_validation_variant")
        != stage["variant_semantics"]
    ):
        raise SLatTrainingValidationError("bound validation variant differs")
    validate_file_identity(
        binding["materialized_config"], label="materialized validation config"
    )
    validate_file_identity(
        stage["variant_semantics"]["source_template"],
        label="validation base template",
    )
    for name, schema in (
        ("expectation", EXPECTATION_SCHEMA),
        ("execution_spec", EXECUTION_SPEC_SCHEMA),
        ("execution_receipt", EXECUTION_RECEIPT_SCHEMA),
    ):
        validate_identity_artifact_reference(
            spec["condition_upstreams"][name],
            expected_schema=schema,
            label=f"validation condition {name}",
        )
    validate_identity_artifact_reference(
        spec["integration"],
        expected_schema=INTEGRATION_SCHEMA,
        label="validation integration",
    )
    validate_file_identity(
        spec["training_policy"]["fixed_batch"]["records_file"],
        label="validation fixed-batch records",
    )
    validate_file_identity(
        spec["training_policy"]["fixed_batch"]["integration_file"],
        label="validation fixed-batch integration",
    )
    validate_file_identity(spec["decoder"]["config"], label="validation decoder config")
    validate_file_identity(
        spec["decoder"]["checkpoint"], label="validation decoder checkpoint"
    )
    return spec_path, spec, str(stage_name), dict(stage)


def validate_validation_launch(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Authenticate the staged spec before output/model/W&B mutation."""
    from .slat_3dfront_training import (
        EXECUTION_RECEIPT_SCHEMA,
        EXECUTION_SPEC_SCHEMA,
        EXPECTATION_SCHEMA,
        INTEGRATION_SCHEMA,
        identity_artifact_reference,
        stable_file_identity,
        validate_file_identity,
        validate_identity_artifact_reference,
    )

    variant = config.get("_validation_variant")
    if variant is None:
        if os.environ.get("SLAT_VALIDATION_SPEC") or os.environ.get(
            "SLAT_VALIDATION_STAGE"
        ):
            raise SLatTrainingValidationError(
                "validation environment is set for a non-validation config"
            )
        return None
    spec_raw = os.environ.get("SLAT_VALIDATION_SPEC")
    stage_name = os.environ.get("SLAT_VALIDATION_STAGE")
    if not spec_raw or not stage_name:
        raise SLatTrainingValidationError("validation spec/stage environment is missing")
    spec_path = Path(spec_raw)
    spec = load_validation_spec(spec_path)
    stages = spec.get("stages")
    if not isinstance(stages, Mapping) or stage_name not in stages:
        raise SLatTrainingValidationError("validation stage is not presealed")
    stage = stages[stage_name]
    variant = _validation_variant_semantics(variant)
    if (
        not isinstance(stage, Mapping)
        or stage.get("variant_semantics") != variant
        or stage.get("mode") != variant.get("mode")
    ):
        raise SLatTrainingValidationError("validation stage/variant semantics differ")
    pilot = config.get("_pilot_identity")
    if (
        not isinstance(pilot, Mapping)
        or pilot.get("materialization_template") != stage.get("variant_template")
        or pilot.get("integration") != spec.get("integration")
        or pilot.get("expectation") != spec.get("condition_upstreams", {}).get(
            "expectation"
        )
        or pilot.get("execution_spec")
        != spec.get("condition_upstreams", {}).get("execution_spec")
        or pilot.get("execution_receipt")
        != spec.get("condition_upstreams", {}).get("execution_receipt")
    ):
        raise SLatTrainingValidationError("validation spec/pilot DAG differs")
    variant_path = validate_file_identity(
        stage["variant_template"], label="validation variant"
    )
    validate_file_identity(
        variant["source_template"], label="validation base template"
    )
    for name, schema in (
        ("expectation", EXPECTATION_SCHEMA),
        ("execution_spec", EXECUTION_SPEC_SCHEMA),
        ("execution_receipt", EXECUTION_RECEIPT_SCHEMA),
    ):
        validate_identity_artifact_reference(
            spec["condition_upstreams"][name],
            expected_schema=schema,
            label=f"validation condition {name}",
        )
    validate_identity_artifact_reference(
        spec["integration"],
        expected_schema=INTEGRATION_SCHEMA,
        label="validation integration",
    )
    validate_file_identity(
        spec["training_policy"]["fixed_batch"]["records_file"],
        label="validation fixed-batch records",
    )
    validate_file_identity(
        spec["training_policy"]["fixed_batch"]["integration_file"],
        label="validation fixed-batch integration",
    )
    validate_file_identity(spec["decoder"]["config"], label="validation decoder config")
    validate_file_identity(
        spec["decoder"]["checkpoint"], label="validation decoder checkpoint"
    )
    try:
        trainer_config = config["trainer"]
        trainer = trainer_config["args"]
        trace = trainer["surface_field_validation_trace"]
    except (KeyError, TypeError) as exc:
        raise SLatTrainingValidationError("validation trainer config is missing") from exc
    policy = spec["training_policy"]
    environment = spec["environment_policy"]
    if (
        trace != variant.get("trace_config")
        or trainer.get("max_steps") != policy["updates"]
        or trainer.get("batch_size_per_gpu") != 1
        or trainer.get("batch_split") != 1
        or trainer.get("paired_training_seed") != policy["training_seed"]
        or trainer.get("optimizer", {}).get("name") != "AdamW"
        or trainer.get("optimizer", {}).get("args", {}).get("lr")
        != variant["learning_rate"]
        or trainer.get("num_workers") != 0
        or trainer.get("prefetch_data") is not False
        or trainer.get("mix_precision_mode") != "amp"
        or trainer.get("mix_precision_dtype") != "bfloat16"
        or trainer.get("log_param_stats") is not False
        or trainer.get("i_print") != 1
        or trainer.get("i_log") != 1
        or trainer.get("i_sample") != -1
        or trainer.get("i_save") != policy["updates"] + 1
        or trainer.get("i_ddpcheck") != policy["updates"] + 1
        or bool(config.get("use_wandb"))
        or int(config.get("num_gpus", -1)) != 1
        or int(config.get("num_nodes", -1)) != 1
        or int(config.get("node_rank", -1)) != 0
        or int(config.get("auto_retry", -1)) != 0
        or config.get("ckpt") != "none"
        or bool(config.get("tryrun"))
        or bool(config.get("profile"))
        or str(Path(str(config.get("output_dir"))).resolve())
        != stage["output_dir"]
        or str(Path(str(config.get("load_dir"))).resolve())
        != stage["output_dir"]
        or os.environ.get("CUDA_VISIBLE_DEVICES")
        != environment["cuda_visible_devices"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        != environment["cublas_workspace_config"]
    ):
        raise SLatTrainingValidationError("validation runtime policy differs")

    variant_snapshot = read_stable_regular_file(variant_path)
    try:
        variant_document = json.loads(variant_snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatTrainingValidationError("cannot parse validation variant") from exc
    if (
        not isinstance(variant_document, Mapping)
        or variant_document.get("_validation_variant") != variant
        or config.get("models") != variant_document.get("models")
        or config.get("_comment") != variant_document.get("_comment")
    ):
        raise SLatTrainingValidationError("validation variant/model differs")
    expected_dataset = copy.deepcopy(variant_document.get("dataset"))
    actual_dataset = config.get("dataset")
    expected_trainer = copy.deepcopy(variant_document.get("trainer"))
    actual_trainer = config.get("trainer")
    try:
        for name in (
            "condition_execution_spec",
            "condition_execution_receipt",
            "expected_integration",
        ):
            expected_dataset["args"][name] = actual_dataset["args"][name]
        expected_trainer["args"]["finetune_ckpt"]["denoiser"] = (
            actual_trainer["args"]["finetune_ckpt"]["denoiser"]
        )
        for name in (
            "source_config_path",
            "source_config_sha256",
            "source_checkpoint_sha256",
        ):
            expected_trainer["args"]["surface_field_finetune"][name] = (
                actual_trainer["args"]["surface_field_finetune"][name]
            )
        for name in (
            "expectation_path",
            "expected_expectation_identity_sha256",
        ):
            expected_trainer["args"]["image_cond_model"]["args"][name] = (
                actual_trainer["args"]["image_cond_model"]["args"][name]
            )
    except (KeyError, TypeError) as exc:
        raise SLatTrainingValidationError(
            "validation materialized runtime shape differs"
        ) from exc
    if expected_dataset != actual_dataset or expected_trainer != actual_trainer:
        raise SLatTrainingValidationError(
            "validation materialized runtime fields differ"
        )

    materialized_path = Path(str(config.get("config")))
    materialized_identity = stable_file_identity(
        materialized_path, label="materialized validation config"
    )
    materialized_snapshot = read_stable_regular_file(materialized_path)
    try:
        materialized_document = json.loads(
            materialized_snapshot.payload.decode("utf-8")
        )
    except Exception as exc:
        raise SLatTrainingValidationError(
            "cannot parse materialized validation config"
        ) from exc
    if (
        materialized_snapshot.sha256 != materialized_identity["sha256"]
        or not isinstance(materialized_document, Mapping)
        or set(materialized_document)
        != {
            "_comment",
            "_pilot_identity",
            "_validation_variant",
            "models",
            "dataset",
            "trainer",
        }
        or any(
            materialized_document.get(name) != config.get(name)
            for name in materialized_document
        )
    ):
        raise SLatTrainingValidationError("materialized validation config differs")
    spec_ref = identity_artifact_reference(
        spec_path, expected_schema=VALIDATION_SPEC_SCHEMA
    )
    binding = {
        "schema_version": VALIDATION_LAUNCH_BINDING_SCHEMA,
        "stage": stage_name,
        "spec": spec_ref,
        "variant_template": stable_file_identity(
            Path(stage["variant_template"]["path"]), label="validation variant"
        ),
        "materialized_config": materialized_identity,
        "output_dir": stage["output_dir"],
    }
    binding["identity_sha256"] = canonical_digest(binding)
    return binding


def _render_mesh_png(vertices, faces) -> tuple[bytes, int]:
    """Create a deterministic CPU triangle render for receipt inspection."""
    import numpy as np
    from PIL import Image, ImageDraw

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    extent = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
    if not math.isfinite(extent) or extent <= 0:
        raise SLatTrainingValidationError("decoded mesh extent is invalid")
    points = (vertices - center) / extent
    yaw = math.radians(35.0)
    pitch = math.radians(20.0)
    rotation_y = np.asarray(
        [
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ]
    )
    rotation_x = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ]
    )
    camera = points @ (rotation_y @ rotation_x).T
    pixels = np.empty((len(camera), 2), dtype=np.float64)
    pixels[:, 0] = 256.0 + camera[:, 0] * 430.0
    pixels[:, 1] = 256.0 - camera[:, 1] * 430.0
    max_faces = 50_000
    stride = max(1, int(math.ceil(len(faces) / max_faces)))
    selected = faces[::stride]
    triangles = camera[selected]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    order = np.argsort(triangles[:, :, 2].mean(axis=1), kind="stable")
    image = Image.new("RGB", (512, 512), (238, 238, 238))
    draw = ImageDraw.Draw(image)
    for face_index in order:
        face = selected[face_index]
        polygon = [tuple(map(float, pixels[index])) for index in face]
        normal = np.abs(normals[face_index])
        color = tuple(int(55 + 180 * min(1.0, component)) for component in normal)
        draw.polygon(polygon, fill=color, outline=(35, 35, 35))
    output = io.BytesIO()
    image.save(output, format="PNG", compress_level=9)
    return output.getvalue(), len(selected)


@torch.no_grad()
def run_surface_validation_decode(trainer) -> Path:
    """Run sealed 12-step sampling, strict local decode, GLB parse and render."""
    import numpy as np
    import trimesh

    from .. import models
    from ..modules import sparse as sparse_module
    from ..utils.safetensors_compat import load_file_compatible
    from .slat_3dfront_training import (
        deterministic_npz_bytes,
        stable_file_identity,
        storage_floor_receipt,
    )

    config = trainer.surface_field_validation_trace
    if config is None or config.get("decode_after_training") is not True:
        raise SLatTrainingValidationError("decode called outside micro validation")
    if int(trainer.step) != int(config["expected_steps"]):
        raise SLatTrainingValidationError("decode requires the completed update count")
    fixed_batch = getattr(trainer, "_validation_fixed_batch", None)
    if not isinstance(fixed_batch, list) or len(fixed_batch) != 1:
        raise SLatTrainingValidationError("decode fixed training batch is missing")
    decode_input = training_input_identity(fixed_batch)
    batch_data = dict(fixed_batch[0])
    x_0 = batch_data.pop("x_0", None)
    if not isinstance(x_0, sparse_module.SparseTensor) or x_0.shape[0] != 1:
        raise SLatTrainingValidationError("decode fixed latent batch differs")
    batch_data["coords"] = x_0.coords
    inference_args = trainer.get_inference_cond(**batch_data)
    generator = torch.Generator(device=x_0.feats.device)
    generator.manual_seed(20260823)
    noise = x_0.replace(
        torch.empty_like(x_0.feats).normal_(generator=generator)
    )
    noise_sha256 = tensor_payload_sha256(noise.feats)
    denoiser = trainer.models["denoiser"]
    denoiser.eval()
    result = trainer.get_sampler().sample(
        denoiser,
        noise=noise,
        **inference_args,
        steps=12,
        guidance_strength=3.0,
        verbose=True,
    )
    generated = result.samples
    if not isinstance(generated, sparse_module.SparseTensor):
        raise SLatTrainingValidationError("decode sample is not sparse")
    coords = generated.coords.detach().cpu().contiguous()
    normalized = generated.feats.detach().float().cpu().contiguous()
    if (
        coords.dtype != torch.int32
        or coords.ndim != 2
        or coords.shape[1] != 4
        or normalized.shape != (coords.shape[0], 32)
        or coords.shape[0] == 0
        or not bool(torch.isfinite(normalized).all())
    ):
        raise SLatTrainingValidationError("generated sparse latent is invalid")
    denormalized = (
        normalized * trainer.dataset.std + trainer.dataset.mean
    ).contiguous()
    if not bool(torch.isfinite(denormalized).all()):
        raise SLatTrainingValidationError("denormalized sparse latent is non-finite")

    output_root = Path(trainer.output_dir) / "validation_decode"
    output_root.mkdir(parents=True, exist_ok=True)
    storage_floor_receipt(
        [output_root], estimated_write_bytes=1024 ** 3
    )
    latent_path = output_root / "generated_slat_12step.npz"
    atomic_write_bytes_noreplace(
        latent_path,
        deterministic_npz_bytes(
            {
                "coords": coords.numpy(),
                "feats_denormalized": denormalized.numpy(),
                "feats_normalized": normalized.numpy(),
            }
        ),
    )

    trainer.optimizer.state.clear()
    trainer.optimizer.param_groups.clear()
    trainer.ema_params.clear()
    trainer.master_params.clear()
    trainer.model_params.clear()
    trainer.training_models.clear()
    trainer.models.clear()
    conditioner = getattr(trainer, "_image_cond_module", None)
    trainer._image_cond_module = None
    trainer.image_cond_model = None
    trainer._validation_fixed_batch = None
    del batch_data, denoiser, inference_args, noise, result, x_0, generated
    if conditioner is not None:
        del conditioner
    gc.collect()
    torch.cuda.empty_cache()

    repository_root = Path(__file__).resolve().parents[2]
    decoder_prefix = repository_root / "ckpts/shape_dec_next_dc_f16c32_fp16"
    decoder_config_path = decoder_prefix.with_suffix(".json")
    decoder_checkpoint_path = decoder_prefix.with_suffix(".safetensors")
    decoder_config = json.loads(decoder_config_path.read_text(encoding="utf-8"))
    decoder = getattr(models, decoder_config["name"])(**decoder_config["args"])
    state = load_file_compatible(decoder_checkpoint_path, device="cpu")
    decoder.load_state_dict(state, strict=True)
    del state
    decoder = decoder.cuda().eval()
    latent = sparse_module.SparseTensor(
        feats=denormalized.cuda(), coords=coords.cuda()
    )
    decoded = decoder(latent)
    if not isinstance(decoded, list) or len(decoded) != 1:
        raise SLatTrainingValidationError("shape decoder output schema differs")
    representation = decoded[0]
    vertices = representation.vertices.detach().float().cpu().numpy()
    faces = representation.faces.detach().long().cpu().numpy()
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or len(vertices) == 0
        or len(faces) == 0
        or not np.isfinite(vertices).all()
        or faces.min(initial=0) < 0
        or faces.max(initial=-1) >= len(vertices)
    ):
        raise SLatTrainingValidationError("decoded mesh is empty/non-finite/invalid")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    glb_payload = mesh.export(file_type="glb")
    if not isinstance(glb_payload, bytes) or not glb_payload:
        raise SLatTrainingValidationError("GLB export is empty")
    parsed = trimesh.load(io.BytesIO(glb_payload), file_type="glb", force="scene")
    if not isinstance(parsed, trimesh.Scene) or not parsed.geometry:
        raise SLatTrainingValidationError("exported GLB is not parseable/non-empty")
    parsed_vertices = sum(len(item.vertices) for item in parsed.geometry.values())
    parsed_faces = sum(len(item.faces) for item in parsed.geometry.values())
    if parsed_vertices <= 0 or parsed_faces <= 0:
        raise SLatTrainingValidationError("parsed GLB has no geometry")
    glb_path = output_root / "generated_shape_12step.glb"
    atomic_write_bytes_noreplace(glb_path, glb_payload)
    render_payload, rendered_faces = _render_mesh_png(vertices, faces)
    render_path = output_root / "generated_shape_12step.png"
    atomic_write_bytes_noreplace(render_path, render_payload)

    body = {
        "schema_version": DECODE_RECEIPT_SCHEMA,
        "status": "PASSED",
        "sampler_steps": 12,
        "guidance_strength": 3.0,
        "seed": 20260823,
        "training_updates_before_decode": int(config["expected_steps"]),
        "weight_source": "raw_training_after_update_8",
        "model_mode": "eval",
        "input": decode_input,
        "initial_noise_feats_sha256": noise_sha256,
        "latent": stable_file_identity(latent_path, label="generated SLat NPZ"),
        "decoder_config": stable_file_identity(
            decoder_config_path, label="shape decoder config"
        ),
        "decoder_checkpoint": stable_file_identity(
            decoder_checkpoint_path, label="shape decoder checkpoint"
        ),
        "mesh": {
            "vertex_count": int(len(vertices)),
            "face_count": int(len(faces)),
            "vertices_finite": True,
            "faces_in_bounds": True,
        },
        "glb": {
            **stable_file_identity(glb_path, label="generated GLB"),
            "parsed_vertex_count": int(parsed_vertices),
            "parsed_face_count": int(parsed_faces),
        },
        "render": {
            **stable_file_identity(render_path, label="generated render"),
            "rendered_face_count": int(rendered_faces),
            "resolution": [512, 512],
        },
    }
    body["identity_sha256"] = canonical_digest(body)
    receipt_path = output_root / "decode_receipt_v1.json"
    storage_floor_receipt(
        [output_root], estimated_write_bytes=16 * 1024 ** 2
    )
    atomic_write_bytes_noreplace(receipt_path, canonical_json_bytes(body))
    return receipt_path


def _surface_parameters(model) -> tuple[dict[str, torch.nn.Parameter], dict[str, torch.nn.Parameter]]:
    gates: dict[str, torch.nn.Parameter] = {}
    mlp: dict[str, torch.nn.Parameter] = {}
    for name, parameter in model.named_parameters():
        if name.endswith(".cross_attn.surface_field_gate"):
            gates[name] = parameter
        elif ".cross_attn.surface_field_mlp." in name:
            mlp[name] = parameter
    expected_blocks = int(getattr(model, "num_blocks", -1))
    local_schemas = []
    for block in getattr(model, "blocks", ()):
        attention = getattr(block, "cross_attn", None)
        branch = getattr(attention, "surface_field_mlp", None)
        if branch is None:
            local_schemas.append(())
        else:
            local_schemas.append(tuple(name for name, _ in branch.named_parameters()))
    if (
        len(gates) != expected_blocks
        or len(local_schemas) != expected_blocks
        or not local_schemas
        or not local_schemas[0]
        or any(schema != local_schemas[0] for schema in local_schemas[1:])
        or len(mlp) != len(local_schemas[0]) * expected_blocks
    ):
        raise SLatTrainingValidationError(
            "surface gate/typed-encoder parameter inventory differs from model blocks"
        )
    return gates, mlp


def _tensor_map_identity(values: Mapping[str, torch.Tensor]) -> str:
    return canonical_digest(
        {
            name: tensor_payload_sha256(values[name])
            for name in sorted(values)
        }
    )


def _gradient_identity(
    parameters: Mapping[str, torch.nn.Parameter],
) -> dict[str, Any]:
    gradients: dict[str, torch.Tensor] = {}
    finite = True
    nonzero_tensors = 0
    nonzero_elements = 0
    for name, parameter in parameters.items():
        gradient = parameter.grad
        if gradient is None:
            raise SLatTrainingValidationError(
                f"validation gradient is missing: {name}"
            )
        finite = finite and bool(torch.isfinite(gradient).all())
        count = int(torch.count_nonzero(gradient).item())
        nonzero_elements += count
        nonzero_tensors += int(count > 0)
        gradients[name] = gradient
    return {
        "payload_sha256": _tensor_map_identity(gradients),
        "tensor_count": len(gradients),
        "all_finite": finite,
        "nonzero_tensor_count": nonzero_tensors,
        "nonzero_element_count": nonzero_elements,
    }


def _optimizer_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": tensor_payload_sha256(value),
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            raise SLatTrainingValidationError("optimizer state is non-finite")
        return value
    raise SLatTrainingValidationError(
        f"unsupported optimizer state type: {type(value).__name__}"
    )


def _optimizer_identity(
    optimizer: torch.optim.Optimizer,
    parameters: Mapping[str, torch.nn.Parameter],
) -> dict[str, Any]:
    described: dict[str, Any] = {}
    for name in sorted(parameters):
        state = optimizer.state.get(parameters[name])
        if not isinstance(state, Mapping) or not state:
            raise SLatTrainingValidationError(
                f"optimizer state is missing after update: {name}"
            )
        described[name] = {
            str(key): _optimizer_value(state[key])
            for key in sorted(state, key=lambda item: str(item))
        }
    return {
        "parameter_count": len(parameters),
        "payload_sha256": canonical_digest(described),
    }


def capture_surface_training_state(model, optimizer) -> dict[str, Any]:
    """Capture exact new-branch params, gradients, and Adam state after a step."""
    gates, mlp = _surface_parameters(model)
    gate_values = {name: parameter.detach() for name, parameter in gates.items()}
    mlp_values = {name: parameter.detach() for name, parameter in mlp.items()}
    return {
        "gate_parameters": {
            "payload_sha256": _tensor_map_identity(gate_values),
            "tensor_count": len(gate_values),
            "abs_max": max(
                float(parameter.detach().abs().max()) for parameter in gates.values()
            ),
        },
        "mlp_parameters": {
            "payload_sha256": _tensor_map_identity(mlp_values),
            "tensor_count": len(mlp_values),
        },
        "gate_gradients": _gradient_identity(gates),
        "mlp_gradients": _gradient_identity(mlp),
        "gate_optimizer": _optimizer_identity(optimizer, gates),
        "mlp_optimizer": _optimizer_identity(optimizer, mlp),
    }


def capture_model_gradient_summary(model) -> dict[str, Any]:
    """Prove every trainable gradient exists and is finite without huge logs."""
    parameter_count = 0
    element_count = 0
    missing: list[str] = []
    nonfinite: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter_count += 1
        element_count += int(parameter.numel())
        if parameter.grad is None:
            missing.append(name)
        elif not bool(torch.isfinite(parameter.grad).all()):
            nonfinite.append(name)
    return {
        "parameter_count": parameter_count,
        "element_count": element_count,
        "missing_gradient_names": missing,
        "nonfinite_gradient_names": nonfinite,
        "all_present_and_finite": not missing and not nonfinite,
    }


def capture_validation_runtime() -> dict[str, Any]:
    """Record the determinism switches that govern each real GPU update."""
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "cuda_matmul_allow_tf32": bool(
            torch.backends.cuda.matmul.allow_tf32
        ),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def capture_surface_parameter_state(model) -> dict[str, Any]:
    gates, mlp = _surface_parameters(model)
    return {
        "gate_parameters_sha256": _tensor_map_identity(
            {name: value.detach() for name, value in gates.items()}
        ),
        "mlp_parameters_sha256": _tensor_map_identity(
            {name: value.detach() for name, value in mlp.items()}
        ),
        "gate_abs_max": max(
            float(parameter.detach().abs().max()) for parameter in gates.values()
        ),
    }


def capture_surface_forward_audit(model) -> dict[str, Any]:
    """Collect the validation-only legacy-plus-zero proof from every block."""
    blocks: list[dict[str, Any]] = []
    for index, block in enumerate(model.blocks):
        attention = block.cross_attn
        debug = getattr(attention, "_last_surface_field_debug", None)
        required = {
            "raw_delta_all_finite",
            "gated_delta_nonzero_count",
            "legacy_output_exact",
        }
        if (
            not getattr(attention, "validation_audit_enabled", False)
            or not isinstance(debug, Mapping)
            or not required.issubset(debug)
        ):
            raise SLatTrainingValidationError(
                f"surface forward validation audit is missing at block {index}"
            )
        blocks.append(
            {
                "block_index": index,
                "raw_delta_all_finite": bool(debug["raw_delta_all_finite"]),
                "gated_delta_nonzero_count": int(
                    debug["gated_delta_nonzero_count"]
                ),
                "legacy_output_exact": bool(debug["legacy_output_exact"]),
            }
        )
    passed = all(
        block["raw_delta_all_finite"]
        and block["gated_delta_nonzero_count"] == 0
        and block["legacy_output_exact"]
        for block in blocks
    )
    return {
        "block_count": len(blocks),
        "all_legacy_exact_with_zero_gate": passed,
        "blocks": blocks,
    }


def publish_validation_step(
    *,
    output_dir: str | Path,
    step: int,
    body: Mapping[str, Any],
) -> Path:
    if step <= 0:
        raise SLatTrainingValidationError("validation step must be positive")
    value = {
        "schema_version": TRACE_STEP_SCHEMA,
        **dict(body),
    }
    if value.get("step") != step:
        raise SLatTrainingValidationError("validation step body differs")
    value["identity_sha256"] = canonical_digest(value)
    path = Path(output_dir) / "validation_trace" / f"step_{step:04d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes_noreplace(path, canonical_json_bytes(value))
    return path


__all__ = [
    "SLatTrainingValidationError",
    "TRACE_CONFIG_SCHEMA",
    "DECODE_RECEIPT_SCHEMA",
    "TRACE_MODES",
    "TRACE_STEP_SCHEMA",
    "VALIDATION_SPEC_SCHEMA",
    "VALIDATION_LAUNCH_BINDING_SCHEMA",
    "canonical_digest",
    "canonical_json_bytes",
    "capture_validation_runtime",
    "capture_surface_parameter_state",
    "capture_surface_forward_audit",
    "capture_surface_training_state",
    "capture_model_gradient_summary",
    "normalize_trace_config",
    "publish_validation_step",
    "tensor_payload_sha256",
    "training_input_identity",
    "run_surface_validation_decode",
    "load_validation_spec",
    "validate_validation_binding",
    "validate_validation_launch",
]
