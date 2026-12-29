from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch

from ...inference.atomic_io import atomic_write_bytes_noreplace, read_stable_regular_file
from ...utils.slat_occluded_amodal_contract import canonical_json_bytes
from ..slat_surface_field.checkpoint import (
    SHARED_DTYPE_CAST_POLICY,
    SLatSurfaceFieldCheckpointError,
    file_sha256,
    state_tensor_payload_sha256,
    tensor_payload_sha256,
    validate_released_proj_source_config,
)
from ..spatial_control.state_validation import (
    state_schema_sha256,
    validate_strict_state_dict,
)


MIGRATION_MODE = "released_proj_to_slat_surface_occlusion_v1"
MIGRATION_REPORT_SCHEMA = "pixal3d_slat_occlusion_migration_report_v1"
TOPOLOGY_SCHEMA = "pixal3d_slat_occlusion_semantic_topology_v2"
OCCLUSION_DIGEST_BUFFER_KEY = "slat_occlusion_contract_digest"
SURFACE_DIGEST_BUFFER_KEY = "surface_field_contract_digest"
EXPECTED_PARAMETER_KEYS = 360
EXPECTED_PARAMETER_NUMEL = 13_960_350
EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256 = (
    "a0b5d75e2e1a91967ed6ecb8934836ab32c119feed46d34fa976d40ca509ea1e"
)


class SLatOccludedAmodalCheckpointError(SLatSurfaceFieldCheckpointError):
    pass


def _is_target_parameter(key: str) -> bool:
    return (
        ".cross_attn.surface_field_mlp." in key
        or key.endswith(".cross_attn.surface_field_gate")
        or key.endswith(".cross_attn.global_occlusion_null_embedding")
        or key.endswith(".cross_attn.projected_occlusion_null_embedding")
    )


def active_target_only_state_keys(
    target_state: Mapping[str, torch.Tensor],
    *,
    topology: Mapping[str, Any] | None = None,
) -> tuple[set[str], set[str]]:
    parameters = {key for key in target_state if _is_target_parameter(key)}
    buffers = {
        key
        for key in target_state
        if key in {OCCLUSION_DIGEST_BUFFER_KEY, SURFACE_DIGEST_BUFFER_KEY}
    }
    if (
        len(parameters) != EXPECTED_PARAMETER_KEYS
        or sum(target_state[key].numel() for key in parameters)
        != EXPECTED_PARAMETER_NUMEL
        or buffers
        != {OCCLUSION_DIGEST_BUFFER_KEY, SURFACE_DIGEST_BUFFER_KEY}
    ):
        raise SLatOccludedAmodalCheckpointError(
            "active target-only state inventory differs"
        )
    if topology is not None:
        expected_parameters = {
            str(row["key"]) for row in topology["target_only_parameters"]
        }
        expected_buffers = {
            str(row["key"]) for row in topology["target_only_buffers"]
        }
        if parameters != expected_parameters or buffers != expected_buffers:
            raise SLatOccludedAmodalCheckpointError(
                "live target-only keys differ from reviewed topology"
            )
    return parameters, buffers


def _torch_dtype_name(value: torch.dtype) -> str:
    name = str(value)
    return name.removeprefix("torch.")


def validate_live_target_against_topology(
    target_model,
    topology: Mapping[str, Any],
    *,
    topology_file_sha256: str,
) -> tuple[set[str], set[str]]:

    state = target_model.state_dict()
    parameter_names = dict(target_model.named_parameters())
    buffer_names = dict(target_model.named_buffers())
    parameters, buffers = active_target_only_state_keys(state, topology=topology)
    expected_parameter_order = [
        str(row["key"]) for row in topology["target_only_parameters"]
    ]
    expected_buffer_order = [
        str(row["key"]) for row in topology["target_only_buffers"]
    ]
    if expected_parameter_order != sorted(expected_parameter_order) or (
        expected_buffer_order != sorted(expected_buffer_order)
    ):
        raise SLatOccludedAmodalCheckpointError(
            "reviewed target-only literals are not deterministic key order"
        )
    for row in topology["target_only_parameters"]:
        if set(row) != {
            "dtype", "initialization", "key", "numel", "role", "shape"
        }:
            raise SLatOccludedAmodalCheckpointError(
                "reviewed parameter literal schema differs"
            )
        key = str(row["key"])
        value = parameter_names.get(key)
        if (
            value is None
            or list(value.shape) != list(row["shape"])
            or value.numel() != int(row["numel"])
            or _torch_dtype_name(value.dtype) != row["dtype"]
        ):
            raise SLatOccludedAmodalCheckpointError(
                f"live parameter literal differs: {key}"
            )
        _validate_active_target_initialization(key, value)
    for row in topology["target_only_buffers"]:
        if set(row) != {
            "dtype", "initialization", "key", "numel", "role", "shape"
        }:
            raise SLatOccludedAmodalCheckpointError(
                "reviewed buffer literal schema differs"
            )
        key = str(row["key"])
        value = buffer_names.get(key)
        if (
            value is None
            or list(value.shape) != list(row["shape"])
            or value.numel() != int(row["numel"])
            or _torch_dtype_name(value.dtype) != row["dtype"]
        ):
            raise SLatOccludedAmodalCheckpointError(
                f"live buffer literal differs: {key}"
            )
    expected_occlusion = torch.tensor(
        list(bytes.fromhex(topology_file_sha256)), dtype=torch.uint8
    )
    expected_surface = torch.tensor(
        list(target_model.surface_field_spec.digest_bytes), dtype=torch.uint8
    )
    if not torch.equal(
        buffer_names[OCCLUSION_DIGEST_BUFFER_KEY].detach().cpu(),
        expected_occlusion,
    ) or not torch.equal(
        buffer_names[SURFACE_DIGEST_BUFFER_KEY].detach().cpu(), expected_surface
    ):
        raise SLatOccludedAmodalCheckpointError(
            "live semantic digest buffer payload differs"
        )
    return parameters, buffers


def _normalize_source_keys(
    state: Mapping[str, torch.Tensor], *, uniform_wrapper_prefix: str
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    prefix = str(uniform_wrapper_prefix)
    if prefix and any(not key.startswith(prefix) for key in state):
        raise SLatOccludedAmodalCheckpointError(
            "released wrapper prefix is not uniform"
        )
    normalized: dict[str, torch.Tensor] = {}
    mapping: dict[str, str] = {}
    for source_key, value in state.items():
        if not isinstance(source_key, str) or not isinstance(value, torch.Tensor):
            raise SLatOccludedAmodalCheckpointError(
                "released state must map string keys to tensors"
            )
        target_key = source_key[len(prefix) :] if prefix else source_key
        if target_key in normalized:
            raise SLatOccludedAmodalCheckpointError(
                "released wrapper normalization collided"
            )
        normalized[target_key] = value
        mapping[source_key] = target_key
    return normalized, mapping


def _positive_zero(value: torch.Tensor) -> bool:
    reference = torch.zeros(value.shape, dtype=value.dtype)
    return value.detach().cpu().contiguous().reshape(-1).view(
        torch.uint8
    ).numpy().tobytes() == (
        reference.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    )


def _validate_active_target_initialization(
    key: str, value: torch.Tensor
) -> None:
    if torch.is_floating_point(value) and not bool(torch.isfinite(value).all()):
        raise SLatOccludedAmodalCheckpointError(
            f"active target initialization is non-finite: {key}"
        )
    if key.endswith(
        (
            "surface_field_gate",
            "global_occlusion_null_embedding",
            "projected_occlusion_null_embedding",
        )
    ):
        if value.dtype != torch.float32 or not _positive_zero(value):
            raise SLatOccludedAmodalCheckpointError(
                f"active FP32 neutral parameter is not bitwise +0: {key}"
            )
    elif key.endswith(".bias"):
        if not _positive_zero(value):
            raise SLatOccludedAmodalCheckpointError(
                f"active encoder bias is not bitwise +0: {key}"
            )
    elif not bool((value != 0).any()):
        raise SLatOccludedAmodalCheckpointError(
            f"active RNG parameter initialized entirely zero: {key}"
        )


def prepare_released_proj_active_state(
    source_state: Mapping[str, torch.Tensor],
    target_model,
    *,
    source_config: Mapping[str, Any],
    source_config_sha256: str,
    source_checkpoint_sha256: str,
    semantic_topology_path: str | Path,
    semantic_topology_sha256: str,
    semantic_topology_dependency_overrides: Mapping[str, str] | None = None,
    semantic_topology_sealed_dependencies: tuple[str, ...] = (),
    checkpoint_kind: str = "normal",
    uniform_wrapper_prefix: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Construct a complete active state without generic missing-key logic."""
    if getattr(target_model, "slat_occlusion_capability", None) != (
        "masked_dual_null_v1"
    ):
        raise SLatOccludedAmodalCheckpointError(
            "migration target lacks masked_dual_null_v1"
        )
    topology = validate_semantic_topology_manifest(
        semantic_topology_path,
        expected_file_sha256=semantic_topology_sha256,
        dependency_path_overrides=semantic_topology_dependency_overrides,
        sealed_unavailable_dependencies=semantic_topology_sealed_dependencies,
    )
    if target_model.slat_occlusion_contract_sha256 != semantic_topology_sha256:
        raise SLatOccludedAmodalCheckpointError(
            "live model is bound to another semantic topology"
        )
    source_identity = validate_released_proj_source_config(
        source_config,
        target_model=target_model,
        checkpoint_kind=checkpoint_kind,
    )
    normalized, mapping = _normalize_source_keys(
        source_state, uniform_wrapper_prefix=uniform_wrapper_prefix
    )
    target_state = target_model.state_dict()
    parameter_keys, buffer_keys = validate_live_target_against_topology(
        target_model,
        topology,
        topology_file_sha256=semantic_topology_sha256,
    )
    target_only = parameter_keys | buffer_keys
    shared_target = set(target_state) - target_only
    if set(normalized) != shared_target:
        raise SLatOccludedAmodalCheckpointError(
            "released/shared active key mismatch: "
            f"missing={sorted(shared_target - set(normalized))}, "
            f"unexpected={sorted(set(normalized) - shared_target)}"
        )
    complete: dict[str, torch.Tensor] = {}
    casts: list[dict[str, str]] = []
    source_payload: dict[str, str] = {}
    target_payload: dict[str, str] = {}
    declared_dtype = source_identity["topology"]["dtype"]
    for key in sorted(shared_target):
        source = normalized[key]
        target = target_state[key]
        if source.shape != target.shape:
            raise SLatOccludedAmodalCheckpointError(
                f"released shared shape differs: {key}"
            )
        if torch.is_floating_point(source) and not bool(torch.isfinite(source).all()):
            raise SLatOccludedAmodalCheckpointError(
                f"released shared tensor is non-finite: {key}"
            )
        if source.dtype == target.dtype:
            migrated = source.contiguous()
        elif (
            source.dtype == torch.float32
            and target.dtype == torch.bfloat16
            and declared_dtype == "bfloat16"
        ):
            migrated = source.to(torch.bfloat16).contiguous()
            casts.append(
                {
                    "key": key,
                    "source_dtype": "float32",
                    "target_dtype": "bfloat16",
                }
            )
        else:
            raise SLatOccludedAmodalCheckpointError(
                f"released shared dtype conversion is forbidden: {key} "
                f"{source.dtype}->{target.dtype}"
            )
        complete[key] = migrated
        source_payload[key] = tensor_payload_sha256(source)
        target_payload[key] = tensor_payload_sha256(migrated)
    for key in sorted(parameter_keys):
        value = target_state[key]
        _validate_active_target_initialization(key, value)
        complete[key] = value
    expected_surface = torch.tensor(
        list(target_model.surface_field_spec.digest_bytes), dtype=torch.uint8
    )
    expected_occlusion = torch.tensor(
        list(bytes.fromhex(semantic_topology_sha256)), dtype=torch.uint8
    )
    if not torch.equal(target_state[SURFACE_DIGEST_BUFFER_KEY].cpu(), expected_surface):
        raise SLatOccludedAmodalCheckpointError("surface digest buffer differs")
    if not torch.equal(
        target_state[OCCLUSION_DIGEST_BUFFER_KEY].cpu(), expected_occlusion
    ):
        raise SLatOccludedAmodalCheckpointError("occlusion digest buffer differs")
    complete[SURFACE_DIGEST_BUFFER_KEY] = target_state[SURFACE_DIGEST_BUFFER_KEY]
    complete[OCCLUSION_DIGEST_BUFFER_KEY] = target_state[
        OCCLUSION_DIGEST_BUFFER_KEY
    ]
    try:
        validate_strict_state_dict(
            complete, target_state, label="released proj to active Shape-SLat"
        )
    except RuntimeError as exc:
        raise SLatOccludedAmodalCheckpointError(str(exc)) from exc
    report = {
        "schema_version": MIGRATION_REPORT_SCHEMA,
        "mode": MIGRATION_MODE,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_config_sha256": source_config_sha256,
        "source_identity": source_identity,
        "uniform_wrapper_prefix": uniform_wrapper_prefix,
        "semantic_topology_file_sha256": semantic_topology_sha256,
        "semantic_topology_identity_sha256": topology["identity_sha256"],
        "semantic_topology_dependency_overrides": dict(
            sorted((semantic_topology_dependency_overrides or {}).items())
        ),
        "semantic_topology_sealed_dependencies": sorted(
            semantic_topology_sealed_dependencies
        ),
        "key_mapping": [
            {"source": source, "target": target}
            for source, target in sorted(mapping.items())
        ],
        "shared_key_count": len(shared_target),
        "shared_state_schema_sha256": state_schema_sha256(normalized),
        "shared_tensor_payload_sha256": source_payload,
        "shared_target_tensor_payload_sha256": target_payload,
        "shared_dtype_cast_policy": SHARED_DTYPE_CAST_POLICY,
        "shared_dtype_conversions": casts,
        "target_state_schema_sha256": state_schema_sha256(complete),
        "target_state_payload_sha256": state_tensor_payload_sha256(complete),
        "target_only_parameter_keys": sorted(parameter_keys),
        "target_only_parameter_numel": EXPECTED_PARAMETER_NUMEL,
        "target_only_buffer_keys": sorted(buffer_keys),
        "target_only_buffer_bytes": 64,
    }
    return complete, report


def validate_native_active_state_before_load(
    checkpoint: Mapping[str, torch.Tensor], target_model, *, label: str
) -> None:
    """Validate both semantic digest bytes and the complete native schema."""
    target = target_model.state_dict()
    for key in (SURFACE_DIGEST_BUFFER_KEY, OCCLUSION_DIGEST_BUFFER_KEY):
        source_value = checkpoint.get(key)
        if (
            not isinstance(source_value, torch.Tensor)
            or source_value.dtype != torch.uint8
            or source_value.shape != torch.Size([32])
            or not torch.equal(source_value.cpu(), target[key].cpu())
        ):
            raise SLatOccludedAmodalCheckpointError(
                f"{label} semantic digest differs: {key}"
            )
    try:
        validate_strict_state_dict(checkpoint, target, label=label)
    except RuntimeError as exc:
        raise SLatOccludedAmodalCheckpointError(str(exc)) from exc
    for key, value in checkpoint.items():
        if torch.is_floating_point(value) and not bool(torch.isfinite(value).all()):
            raise SLatOccludedAmodalCheckpointError(
                f"{label} contains non-finite tensor: {key}"
            )
        if key.endswith(
            (
                "surface_field_gate",
                "global_occlusion_null_embedding",
                "projected_occlusion_null_embedding",
            )
        ) and value.dtype != torch.float32:
            raise SLatOccludedAmodalCheckpointError(
                f"{label} active direct parameter is not FP32: {key}"
            )


def _topology_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _file_ref(path: str | Path) -> dict[str, Any]:
    raw = Path(path)
    if raw.is_symlink():
        raise SLatOccludedAmodalCheckpointError("topology input cannot be symlink")
    resolved = raw.resolve(strict=True)
    before = resolved.stat()
    digest = file_sha256(resolved)
    after = resolved.stat()
    identity = lambda value: (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
    )
    if identity(before) != identity(after) or not resolved.is_file():
        raise SLatOccludedAmodalCheckpointError(
            "topology dependency changed while hashing"
        )
    return {
        "path": str(resolved),
        "size_bytes": int(after.st_size),
        "sha256": digest,
    }


def build_semantic_topology_manifest(
    *,
    output_path: str | Path,
    reviewed_topology_v1_path: str | Path,
    active_behavior_contract_path: str | Path,
    planning_freeze_receipt_path: str | Path,
    component_expectation_path: str | Path,
    completed_join_manifest_path: str | Path,
    final_runtime_expectation_path: str | Path,
    released_config_path: str | Path,
    released_raw_checkpoint_path: str | Path,
    conditionwise_cfg_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    reviewed_ref = _file_ref(reviewed_topology_v1_path)
    if reviewed_ref["sha256"] != EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256:
        raise SLatOccludedAmodalCheckpointError(
            "reviewed target-only topology SHA-256 differs"
        )
    reviewed = json.loads(
        read_stable_regular_file(reviewed_topology_v1_path).payload.decode("utf-8")
    )
    parameters = reviewed.get("target_only_parameters")
    buffers = reviewed.get("target_only_buffers")
    if (
        reviewed.get("schema_version")
        != "pixal3d_slat_occlusion_target_only_topology_v1"
        or not isinstance(parameters, list)
        or not isinstance(buffers, list)
        or len(parameters) != EXPECTED_PARAMETER_KEYS
        or len(buffers) != 2
        or sum(int(row["numel"]) for row in parameters)
        != EXPECTED_PARAMETER_NUMEL
        or len({row["key"] for row in [*parameters, *buffers]}) != 362
        or set(reviewed) != {
            "canonical_bytes",
            "counts",
            "digest_rule",
            "migration",
            "schema_version",
            "target_model",
            "target_only_buffers",
            "target_only_parameters",
        }
    ):
        raise SLatOccludedAmodalCheckpointError(
            "reviewed target-only topology inventory differs"
        )
    dependencies = {
        "reviewed_topology_v1": reviewed_ref,
        "active_behavior_contract": _file_ref(active_behavior_contract_path),
        "planning_freeze_receipt": _file_ref(planning_freeze_receipt_path),
        "component_expectation": _file_ref(component_expectation_path),
        "completed_join_manifest": _file_ref(completed_join_manifest_path),
        "final_runtime_expectation": _file_ref(final_runtime_expectation_path),
        "released_config": _file_ref(released_config_path),
        "released_raw_checkpoint": _file_ref(released_raw_checkpoint_path),
    }
    join = json.loads(
        read_stable_regular_file(completed_join_manifest_path).payload.decode("utf-8")
    )
    final_runtime = json.loads(
        read_stable_regular_file(final_runtime_expectation_path).payload.decode("utf-8")
    )
    body = {
        "schema_version": TOPOLOGY_SCHEMA,
        "canonical_encoding": "utf8-sort-keys-indent2-one-terminal-lf-v1",
        "dependencies": dependencies,
        "dependency_semantic_identities": {
            "completed_join": join["identity_sha256"],
            "final_runtime": final_runtime["identity_sha256"],
        },
        "target_model": reviewed["target_model"],
        "migration": reviewed["migration"],
        "counts": reviewed["counts"],
        "target_only_parameters": parameters,
        "target_only_buffers": buffers,
    }
    if conditionwise_cfg_identity is not None:
        body["conditionwise_cfg_identity"] = dict(
            conditionwise_cfg_identity
        )
    value = {
        **body,
        "identity_sha256": hashlib.sha256(canonical_json_bytes(body)).hexdigest(),
    }
    payload = _topology_bytes(value)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes_noreplace(output, payload)
    return value


def validate_semantic_topology_manifest(
    path: str | Path,
    *,
    expected_file_sha256: str,
    dependency_path_overrides: Mapping[str, str] | None = None,
    sealed_unavailable_dependencies: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Validate final topology bytes, all 362 literals, and dependencies."""
    raw = Path(path)
    if raw.is_symlink():
        raise SLatOccludedAmodalCheckpointError("topology manifest cannot be symlink")
    resolved = raw.resolve(strict=True)
    snapshot = read_stable_regular_file(resolved)
    if snapshot.sha256 != expected_file_sha256:
        raise SLatOccludedAmodalCheckpointError("topology file SHA-256 differs")
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalCheckpointError(
            "cannot parse topology manifest"
        ) from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != TOPOLOGY_SCHEMA
        or _topology_bytes(value) != snapshot.payload
    ):
        raise SLatOccludedAmodalCheckpointError(
            "topology schema/canonical bytes differ"
        )
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest():
        raise SLatOccludedAmodalCheckpointError("topology identity differs")
    expected_top_level = {
        "canonical_encoding",
        "counts",
        "dependencies",
        "dependency_semantic_identities",
        "identity_sha256",
        "migration",
        "schema_version",
        "target_model",
        "target_only_buffers",
        "target_only_parameters",
    }
    if "conditionwise_cfg_identity" in value:
        expected_top_level.add("conditionwise_cfg_identity")
    if set(value) != expected_top_level:
        raise SLatOccludedAmodalCheckpointError("topology top-level fields differ")
    parameters = value.get("target_only_parameters", [])
    buffers = value.get("target_only_buffers", [])
    if (
        len(parameters) != EXPECTED_PARAMETER_KEYS
        or len(buffers) != 2
        or sum(int(row["numel"]) for row in parameters)
        != EXPECTED_PARAMETER_NUMEL
        or len({row["key"] for row in [*parameters, *buffers]}) != 362
        or value.get("counts", {}).get("total_state_keys") != 362
    ):
        raise SLatOccludedAmodalCheckpointError("topology literal inventory differs")
    dependencies = value.get("dependencies")
    expected_dependencies = {
        "reviewed_topology_v1",
        "active_behavior_contract",
        "planning_freeze_receipt",
        "component_expectation",
        "completed_join_manifest",
        "final_runtime_expectation",
        "released_config",
        "released_raw_checkpoint",
    }
    if not isinstance(dependencies, Mapping) or set(dependencies) != expected_dependencies:
        raise SLatOccludedAmodalCheckpointError(
            "topology dependency inventory differs"
        )
    overrides = dict(dependency_path_overrides or {})
    sealed = set(sealed_unavailable_dependencies)
    if (
        not set(overrides).issubset(expected_dependencies)
        or not sealed.issubset(expected_dependencies)
        or set(overrides) & sealed
        or any(
            not isinstance(value, str) or not value
            for value in overrides.values()
        )
    ):
        raise SLatOccludedAmodalCheckpointError(
            "topology dependency relocation policy differs"
        )
    reviewed_ref = dependencies["reviewed_topology_v1"]
    if reviewed_ref.get("sha256") != EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256:
        raise SLatOccludedAmodalCheckpointError(
            "topology parent reviewed SHA-256 differs"
        )
    reviewed_path = overrides.get("reviewed_topology_v1", reviewed_ref["path"])
    reviewed_snapshot = read_stable_regular_file(reviewed_path)
    if reviewed_snapshot.sha256 != EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256:
        raise SLatOccludedAmodalCheckpointError(
            "reviewed topology parent bytes differ"
        )
    try:
        reviewed = json.loads(reviewed_snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalCheckpointError(
            "cannot parse reviewed topology parent"
        ) from exc
    if (
        parameters != reviewed.get("target_only_parameters")
        or buffers != reviewed.get("target_only_buffers")
        or value.get("counts") != reviewed.get("counts")
        or value.get("migration") != reviewed.get("migration")
        or value.get("target_model") != reviewed.get("target_model")
    ):
        raise SLatOccludedAmodalCheckpointError(
            "final topology literals differ from reviewed parent"
        )
    for name, reference in dependencies.items():
        candidate = overrides.get(name, reference["path"])
        if name in sealed and not Path(candidate).exists():
            continue
        actual = _file_ref(candidate)
        expected = dict(reference)
        if name in overrides:
            actual.pop("path")
            expected.pop("path")
        if actual != expected:
            raise SLatOccludedAmodalCheckpointError(
                f"topology dependency differs: {name}"
            )
    return dict(value)


def canonical_migration_report_bytes(report: Mapping[str, Any]) -> bytes:
    if report.get("schema_version") != MIGRATION_REPORT_SCHEMA:
        raise SLatOccludedAmodalCheckpointError("migration report schema differs")
    return canonical_json_bytes(report)


def migration_report_sha256(report: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_migration_report_bytes(report)).hexdigest()


def publish_migration_report_noreplace(
    path: str | Path, report: Mapping[str, Any]
) -> str:
    payload = canonical_migration_report_bytes(report)
    expected_sha256 = hashlib.sha256(payload).hexdigest()
    output = Path(path)
    try:
        atomic_write_bytes_noreplace(output, payload)
    except FileExistsError:
        try:
            existing = read_stable_regular_file(output)
        except Exception as exc:
            raise SLatOccludedAmodalCheckpointError(
                "existing migration report is not a stable regular file"
            ) from exc
        if (
            existing.sha256 != expected_sha256
            or existing.payload != payload
        ):
            raise SLatOccludedAmodalCheckpointError(
                "existing migration report differs"
            )
    return expected_sha256


__all__ = [
    "EXPECTED_PARAMETER_KEYS",
    "EXPECTED_PARAMETER_NUMEL",
    "EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256",
    "MIGRATION_MODE",
    "MIGRATION_REPORT_SCHEMA",
    "OCCLUSION_DIGEST_BUFFER_KEY",
    "SLatOccludedAmodalCheckpointError",
    "TOPOLOGY_SCHEMA",
    "active_target_only_state_keys",
    "build_semantic_topology_manifest",
    "canonical_migration_report_bytes",
    "migration_report_sha256",
    "prepare_released_proj_active_state",
    "publish_migration_report_noreplace",
    "validate_native_active_state_before_load",
    "validate_live_target_against_topology",
    "validate_semantic_topology_manifest",
]
