from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch

from ..conditionwise_cfg import CFG_ALL_CONDITIONS, CFG_IMAGE_ONLY, normalize_cfg_mode

from ...utils.safetensors_compat import load_file_compatible
from ...inference.atomic_io import atomic_write_bytes_noreplace
from ..spatial_control.state_validation import (
    state_schema_sha256,
    validate_strict_state_dict,
)
from .contract import (
    DISTANCE_WEIGHTING_NORMALIZED_TUDF,
    DISTANCE_WEIGHTING_SURFACE_PROXIMITY,
    INACTIVE_SURFACE_ROW_EXACT_ZERO,
    INACTIVE_SURFACE_ROW_LEARNABLE_NULL,
    SURFACE_FIELD_MODE,
    SurfaceFieldSpec,
    SurfaceInteractionSpec,
)


MIGRATION_MODE = "legacy_proj_to_slat_surface_field_v1"
MIGRATION_REPORT_SCHEMA = "slat_surface_field_migration_report_v2"
SHARED_DTYPE_CAST_POLICY = "released_fp32_to_declared_bfloat16_or_identity_v1"
DIGEST_BUFFER_KEY = "surface_field_contract_digest"
MODEL_SEMANTIC_TOPOLOGY_SCHEMA = "slat_surface_field_model_semantics_v2"
POLICY_SUCCESSOR_MODE = "slat_surface_policy_successor_v1"


class SLatSurfaceFieldCheckpointError(RuntimeError):
    """Base fail-closed surface-field checkpoint error."""


class SLatSurfaceFieldCheckpointCapacityError(SLatSurfaceFieldCheckpointError):
    """Raised before live mutation when a full family cannot be preflighted."""


def normalize_json_receipt_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact representation that survives receipt JSON storage.

    Native misc checkpoints preserve Python tuples and integer mapping keys,
    while the family receipt is JSON and therefore stores those values as
    lists and string keys.  Comparing the in-memory identity directly with the
    decoded receipt rejects semantically identical checkpoints.  Keep the
    typed misc comparison strict and normalize only the receipt side of the
    contract.
    """

    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        normalized = json.loads(payload)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SLatSurfaceFieldCheckpointError(
            "surface-field identity is not JSON serializable"
        ) from exc
    if not isinstance(normalized, dict):
        raise SLatSurfaceFieldCheckpointError(
            "surface-field receipt identity must be a mapping"
        )
    return normalized


def _validate_strict_checkpoint_state(
    checkpoint: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    """Keep all public surface-field load failures under one typed hierarchy."""
    try:
        validate_strict_state_dict(checkpoint, target_state, label=label)
    except RuntimeError as exc:
        raise SLatSurfaceFieldCheckpointError(str(exc)) from exc


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_payload_sha256(value: torch.Tensor) -> str:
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


def state_tensor_payload_sha256(
    state: Mapping[str, torch.Tensor],
) -> str:
    """Aggregate every key and tensor byte digest into one canonical token."""
    payload = {
        str(key): tensor_payload_sha256(value)
        for key, value in sorted(state.items())
    }
    return _canonical_mapping_sha256(payload)


def checkpoint_tree_schema_sha256(value: Any) -> str:
    """Hash nested checkpoint topology without hashing mutable tensor values."""
    def describe(item: Any) -> Any:
        if isinstance(item, torch.Tensor):
            return {
                "kind": "tensor",
                "dtype": str(item.dtype),
                "shape": list(item.shape),
            }
        if isinstance(item, Mapping):
            return {
                "kind": "mapping",
                "items": [
                    [str(key), describe(item[key])]
                    for key in sorted(item, key=lambda key: str(key))
                ],
            }
        if isinstance(item, (list, tuple)):
            return {
                "kind": "tuple" if isinstance(item, tuple) else "list",
                "items": [describe(child) for child in item],
            }
        if item is None or isinstance(item, (bool, int, float, str)):
            return {"kind": type(item).__name__, "value": item}
        return {"kind": f"unsupported:{type(item).__module__}.{type(item).__name__}"}

    payload = json.dumps(
        describe(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_mapping_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def surface_field_model_semantic_topology(model) -> dict[str, Any]:
    """Describe active denoiser behavior that tensor shapes cannot identify."""
    spec = getattr(model, "surface_field_spec", None)
    if getattr(model, "image_attn_mode", None) != SURFACE_FIELD_MODE or not isinstance(
        spec, SurfaceFieldSpec
    ):
        raise SLatSurfaceFieldCheckpointError(
            "semantic topology requires a proj_sdf_control denoiser"
        )
    payload = {
        "schema_version": MODEL_SEMANTIC_TOPOLOGY_SCHEMA,
        "model_class": type(model).__name__,
        "resolution": int(model.resolution),
        "in_channels": int(model.in_channels),
        "out_channels": int(model.out_channels),
        "model_channels": int(model.model_channels),
        "cond_channels": int(model.cond_channels),
        "num_blocks": int(model.num_blocks),
        "num_heads": int(model.num_heads),
        "mlp_ratio": float(model.mlp_ratio),
        "pe_mode": str(model.pe_mode),
        "rope_freq": [float(value) for value in model.rope_freq],
        "dtype": str(model.dtype).removeprefix("torch."),
        "use_checkpoint": bool(model.use_checkpoint),
        "share_mod": bool(model.share_mod),
        "initialization": str(model.initialization),
        "qk_rms_norm": bool(model.qk_rms_norm),
        "qk_rms_norm_cross": bool(model.qk_rms_norm_cross),
        "image_attn_mode": str(model.image_attn_mode),
        "proj_in_channels": (
            None if model.proj_in_channels is None else int(model.proj_in_channels)
        ),
        "vae_in_channels": (
            None if model.vae_in_channels is None else int(model.vae_in_channels)
        ),
        "surface_field_hidden_channels": int(
            model.surface_field_hidden_channels
        ),
        "surface_field_initialization_seed": int(
            model.surface_field_initialization_seed
        ),
        "surface_field_contract": spec.semantic_payload(),
        "surface_field_contract_digest": spec.digest_hex,
        "surface_interaction_encoder": (
            model.surface_interaction_spec.semantic_payload()
        ),
    }
    cfg_mode = normalize_cfg_mode(
        getattr(model, "cfg_conditioning_mode", CFG_IMAGE_ONLY)
    )
    if cfg_mode == CFG_ALL_CONDITIONS:
        payload["cfg_conditioning_mode"] = cfg_mode
    return payload


def surface_field_model_semantic_topology_from_config(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve the same active semantics from authoritative config bytes."""
    model_name, args = _extract_model_config(config)
    required = {
        "resolution", "in_channels", "out_channels", "model_channels",
        "cond_channels", "num_blocks",
    }
    missing = sorted(required - set(args))
    if missing:
        raise SLatSurfaceFieldCheckpointError(
            f"surface-field config lacks semantic fields: {missing}"
        )
    model_channels = int(args["model_channels"])
    num_heads_raw = args.get("num_heads")
    num_heads = (
        int(num_heads_raw)
        if num_heads_raw is not None
        else model_channels // int(args.get("num_head_channels", 64))
    )
    if args.get("image_attn_mode", "cross") != SURFACE_FIELD_MODE:
        raise SLatSurfaceFieldCheckpointError(
            "authoritative config is not proj_sdf_control"
        )
    nominal = int(args["resolution"])
    spec = SurfaceFieldSpec.from_value(
        args.get("surface_field_control"),
        nominal_grid_resolution=nominal,
    )
    interaction_spec = SurfaceInteractionSpec.from_value(
        args.get("surface_interaction_control")
    )
    dtype_value = str(args.get("dtype", "float32")).removeprefix("torch.")
    payload = {
        "schema_version": MODEL_SEMANTIC_TOPOLOGY_SCHEMA,
        "model_class": model_name,
        "resolution": nominal,
        "in_channels": int(args["in_channels"]),
        "out_channels": int(args["out_channels"]),
        "model_channels": model_channels,
        "cond_channels": int(args["cond_channels"]),
        "num_blocks": int(args["num_blocks"]),
        "num_heads": num_heads,
        "mlp_ratio": float(args.get("mlp_ratio", 4)),
        "pe_mode": str(args.get("pe_mode", "ape")),
        "rope_freq": [float(value) for value in args.get("rope_freq", (1.0, 10000.0))],
        "dtype": dtype_value,
        "use_checkpoint": bool(args.get("use_checkpoint", False)),
        "share_mod": bool(args.get("share_mod", False)),
        "initialization": str(args.get("initialization", "vanilla")),
        "qk_rms_norm": bool(args.get("qk_rms_norm", False)),
        "qk_rms_norm_cross": bool(args.get("qk_rms_norm_cross", False)),
        "image_attn_mode": SURFACE_FIELD_MODE,
        "proj_in_channels": (
            None if args.get("proj_in_channels") is None
            else int(args["proj_in_channels"])
        ),
        "vae_in_channels": (
            None if args.get("vae_in_channels") is None
            else int(args["vae_in_channels"])
        ),
        "surface_field_hidden_channels": int(
            args.get("surface_field_hidden_channels", 256)
        ),
        "surface_field_initialization_seed": int(
            args.get("surface_field_initialization_seed", 3407)
        ),
        "surface_field_contract": spec.semantic_payload(),
        "surface_field_contract_digest": spec.digest_hex,
        "surface_interaction_encoder": interaction_spec.semantic_payload(),
    }
    cfg_mode = normalize_cfg_mode(args.get("cfg_conditioning_mode"))
    if cfg_mode == CFG_ALL_CONDITIONS:
        payload["cfg_conditioning_mode"] = cfg_mode
    return payload


def surface_field_model_semantic_topology_digest(
    value_or_model: Mapping[str, Any] | Any,
) -> str:
    """Hash either a canonical semantic payload or a live model."""
    payload = (
        dict(value_or_model)
        if isinstance(value_or_model, Mapping)
        else surface_field_model_semantic_topology(value_or_model)
    )
    if payload.get("schema_version") != MODEL_SEMANTIC_TOPOLOGY_SCHEMA:
        raise SLatSurfaceFieldCheckpointError("model semantic topology schema differs")
    return _canonical_mapping_sha256(payload)


def validate_surface_field_model_semantic_config(
    config: Mapping[str, Any], model
) -> tuple[dict[str, Any], str]:
    """Require authoritative config semantics to equal the live denoiser."""
    configured = surface_field_model_semantic_topology_from_config(config)
    active = surface_field_model_semantic_topology(model)
    if configured != active:
        mismatches = {
            key: {"config": configured.get(key), "active": active.get(key)}
            for key in sorted(set(configured) | set(active))
            if configured.get(key) != active.get(key)
        }
        raise SLatSurfaceFieldCheckpointError(
            f"resolved config/live model semantic topology mismatch: {mismatches}"
        )
    return active, surface_field_model_semantic_topology_digest(active)


def _field_parameter_key(key: str) -> bool:
    return (
        ".cross_attn.surface_field_mlp." in key
        or key.endswith(".cross_attn.surface_field_gate")
    )


def target_only_state_keys(
    target_state: Mapping[str, torch.Tensor],
) -> tuple[set[str], set[str]]:
    parameters = {key for key in target_state if _field_parameter_key(key)}
    buffers = {key for key in target_state if key == DIGEST_BUFFER_KEY}
    if buffers != {DIGEST_BUFFER_KEY}:
        raise SLatSurfaceFieldCheckpointError(
            "target must contain exactly one model-level digest buffer"
        )
    return parameters, buffers


def _extract_model_config(config: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if "models" in config:
        model = config.get("models", {}).get("denoiser")
    else:
        model = config
    if not isinstance(model, Mapping):
        raise SLatSurfaceFieldCheckpointError(
            "authoritative source config lacks denoiser"
        )
    name = model.get("name")
    args = model.get("args")
    if name not in {
        "SLatFlowModel",
        "ElasticSLatFlowModel",
        "AmodalRobustElasticSLatFlowModel",
    } or not isinstance(args, Mapping):
        raise SLatSurfaceFieldCheckpointError(
            "source config is not a supported Shape-SLat flow model"
        )
    return str(name), dict(args)


def prepare_surface_field_policy_successor_state(
    source_state: Mapping[str, torch.Tensor],
    target_model,
    *,
    source_config: Mapping[str, Any],
    source_config_sha256: str,
    source_checkpoint_sha256: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Reset only surface gates/digest for a legacy→proximity RAW transition."""
    if getattr(target_model, "image_attn_mode", None) != SURFACE_FIELD_MODE:
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor requires proj_sdf_control target"
        )
    _, source_args = _extract_model_config(source_config)
    if source_args.get("image_attn_mode") != SURFACE_FIELD_MODE:
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor source must use proj_sdf_control"
        )
    source_interaction = SurfaceInteractionSpec.from_value(
        source_args.get("surface_interaction_control")
    )
    target_interaction = getattr(target_model, "surface_interaction_spec", None)
    if not isinstance(target_interaction, SurfaceInteractionSpec):
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor target interaction spec is absent"
        )
    if (
        source_interaction.distance_weighting_policy
        != DISTANCE_WEIGHTING_NORMALIZED_TUDF
        or source_interaction.inactive_surface_row_policy
        != INACTIVE_SURFACE_ROW_LEARNABLE_NULL
    ):
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor source is not the legacy u/null policy"
        )
    if (
        target_interaction.distance_weighting_policy
        != DISTANCE_WEIGHTING_SURFACE_PROXIMITY
        or target_interaction.inactive_surface_row_policy
        != INACTIVE_SURFACE_ROW_EXACT_ZERO
    ):
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor target is not proximity/exact-zero"
        )
    source_field = SurfaceFieldSpec.from_value(
        source_args.get("surface_field_control"),
        nominal_grid_resolution=int(source_args["resolution"]),
    )
    target_field = getattr(target_model, "surface_field_spec", None)
    if not isinstance(target_field, SurfaceFieldSpec):
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor target field spec is absent"
        )
    if not isinstance(source_state, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in source_state.items()
    ):
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor source must be a flat tensor state"
        )
    target_state = target_model.state_dict()
    unexpected = sorted(set(source_state) - set(target_state))
    if unexpected:
        raise SLatSurfaceFieldCheckpointError(
            f"surface policy successor has unexpected keys: {unexpected[:8]}"
        )
    if DIGEST_BUFFER_KEY not in source_state or DIGEST_BUFFER_KEY not in target_state:
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor lacks the field digest buffer"
        )

    transitioned: dict[str, torch.Tensor] = {}
    reset_records: list[dict[str, Any]] = []
    digest_record: dict[str, str] | None = None
    for key, source_value in source_state.items():
        target_value = target_state[key]
        if (
            source_value.shape != target_value.shape
            or source_value.dtype != target_value.dtype
        ):
            raise SLatSurfaceFieldCheckpointError(
                f"surface policy successor tensor schema mismatch at {key}"
            )
        if torch.is_floating_point(source_value) and not bool(
            torch.isfinite(source_value).all()
        ):
            raise SLatSurfaceFieldCheckpointError(
                f"surface policy successor source is non-finite at {key}"
            )
        if key.endswith(".cross_attn.surface_field_gate"):
            if (
                source_value.shape != torch.Size([])
                or source_value.dtype != torch.float32
            ):
                raise SLatSurfaceFieldCheckpointError(
                    f"surface policy successor gate schema differs at {key}"
                )
            replacement = target_value.detach().cpu().clone().contiguous()
            if replacement.numpy().tobytes() != torch.tensor(
                0.0, dtype=torch.float32
            ).numpy().tobytes():
                raise SLatSurfaceFieldCheckpointError(
                    f"surface policy successor target gate is not bitwise +0 at {key}"
                )
            transitioned[key] = replacement
            reset_records.append(
                {
                    "key": key,
                    "source_tensor_sha256": tensor_payload_sha256(source_value),
                    "target_tensor_sha256": tensor_payload_sha256(replacement),
                }
            )
        elif key == DIGEST_BUFFER_KEY:
            replacement = target_value.detach().cpu().clone().contiguous()
            transitioned[key] = replacement
            digest_record = {
                "source_tensor_sha256": tensor_payload_sha256(source_value),
                "target_tensor_sha256": tensor_payload_sha256(replacement),
            }
        else:
            transitioned[key] = source_value

    expected_gate_keys = [
        f"blocks.{index}.cross_attn.surface_field_gate"
        for index in range(int(target_model.num_blocks))
    ]
    reset_by_key = {record["key"]: record for record in reset_records}
    if set(reset_by_key) != set(expected_gate_keys):
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor did not reset every block gate in order"
        )
    reset_records = [reset_by_key[key] for key in expected_gate_keys]
    if digest_record is None:
        raise SLatSurfaceFieldCheckpointError(
            "surface policy successor digest was not replaced"
        )
    report = {
        "schema_version": "slat_surface_policy_successor_report_v1",
        "mode": POLICY_SUCCESSOR_MODE,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_config_sha256": source_config_sha256,
        "source_tau_cells": float(source_field.tau_cells),
        "target_tau_cells": float(target_field.tau_cells),
        "source_distance_weighting_policy": (
            source_interaction.distance_weighting_policy
        ),
        "target_distance_weighting_policy": (
            target_interaction.distance_weighting_policy
        ),
        "source_inactive_surface_row_policy": (
            source_interaction.inactive_surface_row_policy
        ),
        "target_inactive_surface_row_policy": (
            target_interaction.inactive_surface_row_policy
        ),
        "gate_reset_policy": "all_blocks_bitwise_positive_zero_v1",
        "gate_reset_count": len(reset_records),
        "gate_resets": reset_records,
        "field_digest_transition": digest_record,
        "preserved_non_gate_source_key_count": (
            len(transitioned) - len(reset_records) - 1
        ),
        "target_model_semantic_topology_sha256": (
            surface_field_model_semantic_topology_digest(target_model)
        ),
    }
    return transitioned, report


def validate_released_proj_source_config(
    source_config: Mapping[str, Any],
    *,
    target_model,
    checkpoint_kind: str,
) -> dict[str, Any]:
    """Validate scientific source identity rather than inferring from keys."""
    if checkpoint_kind != "normal":
        raise SLatSurfaceFieldCheckpointError(
            "v1 migration accepts only a released raw normal denoiser"
        )
    model_name, args = _extract_model_config(source_config)
    if args.get("image_attn_mode") != "proj":
        raise SLatSurfaceFieldCheckpointError("migration source mode must be proj")
    expected = {
        "resolution": target_model.resolution,
        "in_channels": target_model.in_channels,
        "out_channels": target_model.out_channels,
        "model_channels": target_model.model_channels,
        "cond_channels": target_model.cond_channels,
        "num_blocks": target_model.num_blocks,
        "num_heads": target_model.num_heads,
        "mlp_ratio": target_model.mlp_ratio,
        "pe_mode": target_model.pe_mode,
        "rope_freq": list(target_model.rope_freq),
        "proj_in_channels": target_model.proj_in_channels,
        "share_mod": target_model.share_mod,
        "qk_rms_norm": target_model.qk_rms_norm,
        "qk_rms_norm_cross": target_model.qk_rms_norm_cross,
        "dtype": str(target_model.dtype).removeprefix("torch."),
    }
    source_defaults = {
        "mlp_ratio": 4,
        "rope_freq": [1.0, 10000.0],
        "share_mod": False,
        "qk_rms_norm": False,
        "qk_rms_norm_cross": False,
        "dtype": "float32",
    }
    source_values = {
        key: args.get(key, source_defaults.get(key)) for key in expected
    }
    if source_values.get("rope_freq") is not None:
        source_values["rope_freq"] = list(source_values["rope_freq"])
    mismatches = {
        key: {"source": source_values[key], "target": value}
        for key, value in expected.items()
        if source_values[key] != value
    }
    if mismatches:
        raise SLatSurfaceFieldCheckpointError(
            f"released proj source topology mismatch: {mismatches}"
        )
    return {
        "model_name": model_name,
        "checkpoint_kind": checkpoint_kind,
        "topology": expected,
    }


def _normalize_source_keys(
    state: Mapping[str, torch.Tensor],
    *,
    uniform_wrapper_prefix: str,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    prefix = str(uniform_wrapper_prefix)
    if prefix and any(not key.startswith(prefix) for key in state):
        raise SLatSurfaceFieldCheckpointError(
            "declared wrapper prefix is not uniform across source keys"
        )
    normalized: dict[str, torch.Tensor] = {}
    mapping: dict[str, str] = {}
    for source_key, value in state.items():
        if not isinstance(source_key, str) or not isinstance(value, torch.Tensor):
            raise SLatSurfaceFieldCheckpointError(
                "source state must map string keys to tensors"
            )
        target_key = source_key[len(prefix):] if prefix else source_key
        if target_key in normalized:
            raise SLatSurfaceFieldCheckpointError(
                f"source key mapping collision at {target_key}"
            )
        normalized[target_key] = value
        mapping[source_key] = target_key
    return normalized, mapping


def prepare_legacy_proj_surface_field_state(
    source_state: Mapping[str, torch.Tensor],
    target_model,
    *,
    source_config: Mapping[str, Any],
    source_config_sha256: str,
    source_checkpoint_sha256: str,
    checkpoint_kind: str = "normal",
    uniform_wrapper_prefix: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build a complete strict target state with no generic finetune exceptions."""
    if getattr(target_model, "image_attn_mode", None) != SURFACE_FIELD_MODE:
        raise SLatSurfaceFieldCheckpointError(
            "migration target must use proj_sdf_control"
        )
    source_identity = validate_released_proj_source_config(
        source_config,
        target_model=target_model,
        checkpoint_kind=checkpoint_kind,
    )
    normalized, mapping = _normalize_source_keys(
        source_state,
        uniform_wrapper_prefix=uniform_wrapper_prefix,
    )
    target_state = target_model.state_dict()
    parameter_keys, buffer_keys = target_only_state_keys(target_state)
    target_only = parameter_keys | buffer_keys
    shared_target = set(target_state) - target_only
    source_keys = set(normalized)
    if source_keys != shared_target:
        raise SLatSurfaceFieldCheckpointError(
            "released source/shared target key mismatch: "
            f"missing={sorted(shared_target - source_keys)}, "
            f"unconsumed={sorted(source_keys - shared_target)}"
        )
    complete: dict[str, torch.Tensor] = {}
    shared_source_payload_hashes: dict[str, str] = {}
    shared_target_payload_hashes: dict[str, str] = {}
    shared_dtype_conversions: list[dict[str, str]] = []
    declared_target_dtype = source_identity["topology"]["dtype"]
    for key in sorted(shared_target):
        source = normalized[key]
        target = target_state[key]
        if source.shape != target.shape:
            raise SLatSurfaceFieldCheckpointError(
                f"shared tensor schema mismatch for {key}: "
                f"{tuple(source.shape)}/{source.dtype} vs "
                f"{tuple(target.shape)}/{target.dtype}"
            )
        if torch.is_floating_point(source) and not bool(
            torch.isfinite(source).all()
        ):
            raise SLatSurfaceFieldCheckpointError(
                f"released shared tensor is non-finite: {key}"
            )
        if source.dtype == target.dtype:
            migrated = source.contiguous()
        elif (
            source.dtype == torch.float32
            and target.dtype == torch.bfloat16
            and declared_target_dtype == "bfloat16"
        ):
            migrated = source.to(dtype=torch.bfloat16).contiguous()
            shared_dtype_conversions.append(
                {
                    "key": key,
                    "source_dtype": "float32",
                    "target_dtype": "bfloat16",
                }
            )
        else:
            raise SLatSurfaceFieldCheckpointError(
                f"shared tensor dtype migration is forbidden for {key}: "
                f"{source.dtype} -> {target.dtype}, "
                f"declared_target_dtype={declared_target_dtype}"
            )
        if migrated.dtype != target.dtype or migrated.shape != target.shape:
            raise SLatSurfaceFieldCheckpointError(
                f"shared tensor cast result differs for {key}"
            )
        if torch.is_floating_point(migrated) and not bool(
            torch.isfinite(migrated).all()
        ):
            raise SLatSurfaceFieldCheckpointError(
                f"migrated shared tensor is non-finite: {key}"
            )
        complete[key] = migrated
        shared_source_payload_hashes[key] = tensor_payload_sha256(source)
        shared_target_payload_hashes[key] = tensor_payload_sha256(migrated)
    for key in sorted(parameter_keys):
        value = target_state[key]
        if key.endswith("surface_field_gate"):
            if value.dtype != torch.float32 or value.shape != torch.Size([]):
                raise SLatSurfaceFieldCheckpointError(
                    f"invalid migration gate schema: {key}"
                )
            if value.detach().cpu().numpy().tobytes() != (
                torch.tensor(0.0, dtype=torch.float32).numpy().tobytes()
            ):
                raise SLatSurfaceFieldCheckpointError(
                    f"migration gate is not bitwise +0.0: {key}"
                )
        elif not bool(torch.isfinite(value).all()):
            raise SLatSurfaceFieldCheckpointError(
                f"field encoder target initialization is non-finite: {key}"
            )
        elif key.endswith(".bias"):
            if not bool((value == 0).all()):
                raise SLatSurfaceFieldCheckpointError(
                    f"field encoder bias must initialize to zero: {key}"
                )
        elif not bool((value != 0).any()):
            raise SLatSurfaceFieldCheckpointError(
                f"field encoder parameter must initialize nonzero: {key}"
            )
        complete[key] = value
    expected_digest = torch.tensor(
        list(target_model.surface_field_spec.digest_bytes), dtype=torch.uint8
    )
    digest_value = target_state[DIGEST_BUFFER_KEY]
    if digest_value.dtype != torch.uint8 or not torch.equal(
        digest_value.cpu(), expected_digest
    ):
        raise SLatSurfaceFieldCheckpointError("target digest buffer is invalid")
    complete[DIGEST_BUFFER_KEY] = digest_value
    _validate_strict_checkpoint_state(
        complete,
        target_state,
        label="legacy proj to SLat surface-field migration",
    )
    parameter_numel = sum(target_state[key].numel() for key in parameter_keys)
    if parameter_numel > 15_000_000:
        raise SLatSurfaceFieldCheckpointError(
            f"target-only parameter budget exceeded: {parameter_numel}"
        )
    report = {
        "schema_version": MIGRATION_REPORT_SCHEMA,
        "mode": MIGRATION_MODE,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_config_sha256": source_config_sha256,
        "source_identity": source_identity,
        "uniform_wrapper_prefix": uniform_wrapper_prefix,
        "key_mapping": [
            {"source": source, "target": target}
            for source, target in sorted(mapping.items())
        ],
        "shared_key_count": len(shared_target),
        "shared_state_schema_sha256": state_schema_sha256(normalized),
        "shared_tensor_payload_sha256": shared_source_payload_hashes,
        "shared_target_state_schema_sha256": state_schema_sha256(
            {key: complete[key] for key in shared_target}
        ),
        "shared_target_tensor_payload_sha256": shared_target_payload_hashes,
        "shared_dtype_cast_policy": SHARED_DTYPE_CAST_POLICY,
        "shared_dtype_conversion_count": len(shared_dtype_conversions),
        "shared_dtype_conversions": shared_dtype_conversions,
        "target_state_schema_sha256": state_schema_sha256(complete),
        "target_state_payload_sha256": state_tensor_payload_sha256(complete),
        "target_only_parameter_keys": sorted(parameter_keys),
        "target_only_parameter_numel": parameter_numel,
        "target_only_buffer_keys": sorted(buffer_keys),
        "target_only_buffer_bytes": 32,
        "field_contract_digest": target_model.surface_field_spec.digest_hex,
        "target_model_semantic_topology": (
            surface_field_model_semantic_topology(target_model)
        ),
        "target_model_semantic_topology_sha256": (
            surface_field_model_semantic_topology_digest(target_model)
        ),
    }
    return complete, report


def validate_native_surface_field_state_before_load(
    checkpoint: Mapping[str, torch.Tensor],
    target_model,
    *,
    label: str,
) -> None:
    """Compare semantic bytes and full schema before ``load_state_dict``."""
    target_state = target_model.state_dict()
    if DIGEST_BUFFER_KEY not in checkpoint:
        raise SLatSurfaceFieldCheckpointError(
            f"{label} is missing {DIGEST_BUFFER_KEY}"
        )
    source_digest = checkpoint[DIGEST_BUFFER_KEY]
    expected = target_state[DIGEST_BUFFER_KEY]
    if (
        not isinstance(source_digest, torch.Tensor)
        or source_digest.dtype != torch.uint8
        or source_digest.shape != torch.Size([32])
        or not torch.equal(source_digest.cpu(), expected.cpu())
    ):
        raise SLatSurfaceFieldCheckpointError(
            f"{label} surface-field contract digest mismatch"
        )
    _validate_strict_checkpoint_state(checkpoint, target_state, label=label)
    for key, value in checkpoint.items():
        if torch.is_floating_point(value) and not bool(torch.isfinite(value).all()):
            raise SLatSurfaceFieldCheckpointError(
                f"{label} contains non-finite tensor {key}"
            )
        if key.endswith("surface_field_gate") and value.dtype != torch.float32:
            raise SLatSurfaceFieldCheckpointError(
                f"{label} gate is not FP32: {key}"
            )


def load_checkpoint_state_cpu(path: str | os.PathLike[str]) -> dict[str, torch.Tensor]:
    path = str(path)
    if path.endswith(".safetensors"):
        state = load_file_compatible(path, device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise SLatSurfaceFieldCheckpointError("checkpoint is not a state dict")
    return dict(state)


def publish_migration_report_noreplace(
    path: str | os.PathLike[str],
    report: Mapping[str, Any],
) -> str:
    payload = canonical_migration_report_bytes(report)
    atomic_write_bytes_noreplace(Path(path), payload)
    return hashlib.sha256(payload).hexdigest()


def canonical_migration_report_bytes(report: Mapping[str, Any]) -> bytes:
    if report.get("schema_version") != MIGRATION_REPORT_SCHEMA:
        raise SLatSurfaceFieldCheckpointError("migration report schema differs")
    return (
        json.dumps(
            report,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def migration_report_sha256(report: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_migration_report_bytes(report)).hexdigest()


def load_native_surface_field_model_for_inference(
    model,
    *,
    checkpoint_path: str | os.PathLike[str],
    family_receipt_path: str | os.PathLike[str],
    resolved_config_path: str | os.PathLike[str],
    checkpoint_kind: str,
    ema_rate: float | None = None,
) -> dict[str, Any]:
    """Preflight one declared normal/EMA artifact before inference mutation."""
    if checkpoint_kind not in {"normal", "ema"}:
        raise SLatSurfaceFieldCheckpointError(
            "inference checkpoint_kind must be normal or ema"
        )
    if checkpoint_kind == "ema" and ema_rate is None:
        raise SLatSurfaceFieldCheckpointError("EMA inference requires ema_rate")
    if checkpoint_kind == "normal" and ema_rate is not None:
        raise SLatSurfaceFieldCheckpointError("normal inference cannot declare ema_rate")
    checkpoint_raw = Path(checkpoint_path)
    receipt_raw = Path(family_receipt_path)
    config_raw = Path(resolved_config_path)
    if any(path.is_symlink() for path in (checkpoint_raw, receipt_raw, config_raw)):
        raise SLatSurfaceFieldCheckpointError(
            "native inference inputs cannot be symlinks"
        )
    checkpoint = checkpoint_raw.resolve(strict=True)
    receipt_path = receipt_raw.resolve(strict=True)
    config_path = config_raw.resolve(strict=True)
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes.decode("utf-8"))
    if receipt.get("schema_version") != "slat_surface_field_checkpoint_family_v1":
        raise SLatSurfaceFieldCheckpointError("invalid inference family receipt")
    if file_sha256(config_path) != receipt.get("config_resolved_sha256"):
        raise SLatSurfaceFieldCheckpointError(
            "inference resolved config differs from checkpoint family"
        )
    try:
        resolved_config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SLatSurfaceFieldCheckpointError(
            "cannot parse inference resolved config"
        ) from exc
    model_semantics, model_semantics_sha = (
        validate_surface_field_model_semantic_config(resolved_config, model)
    )
    if (
        receipt.get("model_semantic_topology") != model_semantics
        or receipt.get("model_semantic_topology_sha256") != model_semantics_sha
    ):
        raise SLatSurfaceFieldCheckpointError(
            "inference active model semantics differ from checkpoint family"
        )
    expected_identity = {
        "schema_version": "slat_surface_field_checkpoint_identity_v1",
        "field_contract_digest": model.surface_field_spec.digest_hex,
        "model_nominal_grid_resolution": model.resolution,
        "allowed_runtime_grid_resolutions": list(
            model.surface_field_spec.allowed_runtime_grid_resolutions
        ),
        "model_semantic_topology": model_semantics,
        "model_semantic_topology_sha256": model_semantics_sha,
    }
    receipt_identity = receipt.get("field_identity")
    if not isinstance(receipt_identity, Mapping) or any(
        receipt_identity.get(key) != value
        for key, value in expected_identity.items()
    ):
        raise SLatSurfaceFieldCheckpointError(
            "inference model/contract identity differs from family"
        )
    rows = receipt.get("artifacts")
    if not isinstance(rows, list):
        raise SLatSurfaceFieldCheckpointError("invalid inference artifact inventory")
    matches = [row for row in rows if row.get("name") == checkpoint.name]
    if len(matches) != 1:
        raise SLatSurfaceFieldCheckpointError(
            "selected inference checkpoint is not unique in its family"
        )
    row = matches[0]
    if checkpoint.stat().st_size != int(row.get("size_bytes", -1)) or (
        file_sha256(checkpoint) != row.get("sha256")
    ):
        raise SLatSurfaceFieldCheckpointError(
            "selected inference checkpoint bytes differ from family receipt"
        )
    if checkpoint_kind == "ema":
        marker = f"_ema{ema_rate}_"
        if marker not in checkpoint.name:
            raise SLatSurfaceFieldCheckpointError("EMA rate/name mismatch")
    elif "_ema" in checkpoint.name:
        raise SLatSurfaceFieldCheckpointError("normal kind points at an EMA artifact")
    state = load_checkpoint_state_cpu(checkpoint)
    schema = state_schema_sha256(state)
    expected_schema = (
        receipt.get("normal_state_schema_sha256")
        if checkpoint_kind == "normal"
        else receipt.get("ema_state_schema_sha256", {}).get(str(ema_rate))
    )
    if schema != expected_schema or schema != receipt.get("model_topology_digest"):
        raise SLatSurfaceFieldCheckpointError(
            "inference checkpoint topology differs from family receipt"
        )
    validate_native_surface_field_state_before_load(
        state, model, label=f"inference {checkpoint_kind} denoiser"
    )
    if (
        file_sha256(config_path) != receipt.get("config_resolved_sha256")
        or file_sha256(checkpoint) != row.get("sha256")
        or hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        != hashlib.sha256(receipt_bytes).hexdigest()
    ):
        raise SLatSurfaceFieldCheckpointError(
            "native inference inputs changed during preflight"
        )
    model.load_state_dict(state, strict=True)
    model._validate_surface_field_parameter_invariants(expect_zero_gate=None)
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": row["sha256"],
        "checkpoint_kind": checkpoint_kind,
        "ema_rate": ema_rate,
        "family_receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        "field_contract_digest": model.surface_field_spec.digest_hex,
    }


__all__ = [
    "canonical_migration_report_bytes",
    "checkpoint_tree_schema_sha256",
    "DIGEST_BUFFER_KEY",
    "MIGRATION_MODE",
    "MODEL_SEMANTIC_TOPOLOGY_SCHEMA",
    "POLICY_SUCCESSOR_MODE",
    "SHARED_DTYPE_CAST_POLICY",
    "SLatSurfaceFieldCheckpointCapacityError",
    "SLatSurfaceFieldCheckpointError",
    "file_sha256",
    "load_checkpoint_state_cpu",
    "load_native_surface_field_model_for_inference",
    "migration_report_sha256",
    "normalize_json_receipt_identity",
    "prepare_legacy_proj_surface_field_state",
    "prepare_surface_field_policy_successor_state",
    "publish_migration_report_noreplace",
    "surface_field_model_semantic_topology",
    "surface_field_model_semantic_topology_digest",
    "surface_field_model_semantic_topology_from_config",
    "state_tensor_payload_sha256",
    "target_only_state_keys",
    "tensor_payload_sha256",
    "validate_native_surface_field_state_before_load",
    "validate_released_proj_source_config",
    "validate_surface_field_model_semantic_config",
]
