"""Immutable runtime DAG for occluded-amodal Shape-SLat training."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping, Sequence

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from .slat_occluded_amodal_stdlib import (
    ACTIVE_SOURCE_RELATIVE_PATHS,
    StandaloneLaunchError,
    discover_repository_local_import_closure,
    verify_materialized_launch,
)
COMPONENT_SCHEMA = "pixal3d_slat_occluded_amodal_component_runtime_v1"
FINAL_RUNTIME_SCHEMA = "pixal3d_slat_occluded_amodal_final_runtime_v1"
LAUNCH_BINDING_SCHEMA = "pixal3d_slat_occluded_amodal_launch_binding_v1"
CONFIG_IDENTITY_KEY = "_slat_occluded_amodal_identity"
EXPECTED_UPSTREAM_EXPECTATION_FILE_SHA256 = (
    "4998847cf652e1903ed7877ae377231767b8a9dc6b583d622e85e6825ebc6206"
)
EXPECTED_RELEASED_CONFIG_SHA256 = (
    "f47fca56311959a643e8cfd2750229a2c53cbab0027406d8426cd564ce4fb5bc"
)
EXPECTED_RELEASED_RAW_SHA256 = (
    "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1"
)
EXPECTED_BEHAVIOR_SHA256 = (
    "6d8724a1d2060c26d3ededc578ce3261fc9d6e6374ea72d413676bf69cf915f4"
)
EXPECTED_FREEZE_SHA256 = (
    "a4e236a22ee674991c33e9a6dff03d632b3a525925619f28bcfa485d8317a228"
)

class SLatOccludedAmodalRuntimeError(RuntimeError):
    """Raised before CUDA/output/W&B mutation when runtime evidence differs."""


def canonical_json_bytes(value: Any) -> bytes:
    """Stdlib-only canonical encoder used by the pre-CUDA launch gate."""
    try:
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
    except (TypeError, ValueError) as exc:
        raise SLatOccludedAmodalRuntimeError(
            "runtime value is not canonical-JSON encodable"
        ) from exc


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise SLatOccludedAmodalRuntimeError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise SLatOccludedAmodalRuntimeError(
            f"{label} is not SHA-256"
        ) from exc
    return text


def _stable_identity(path: str | Path) -> dict[str, Any]:
    raw = Path(path)
    if raw.is_symlink():
        raise SLatOccludedAmodalRuntimeError(
            f"runtime artifact cannot be a symlink: {raw}"
        )
    resolved = raw.resolve(strict=True)
    before = os.lstat(resolved)
    if not stat.S_ISREG(before.st_mode):
        raise SLatOccludedAmodalRuntimeError(
            f"runtime artifact is not a regular file: {resolved}"
        )
    descriptor = os.open(
        resolved,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    digest = hashlib.sha256()
    try:
        descriptor_before = os.fstat(descriptor)
        while True:
            chunk = os.read(descriptor, 8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        descriptor_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    after = os.lstat(resolved)
    identity = lambda value: (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
    )
    if not (
        identity(before)
        == identity(descriptor_before)
        == identity(descriptor_after)
        == identity(after)
    ):
        raise SLatOccludedAmodalRuntimeError(
            f"runtime artifact changed while hashing: {resolved}"
        )
    return {
        "path": str(resolved),
        "size_bytes": int(descriptor_before.st_size),
        "sha256": digest.hexdigest(),
        "st_dev": int(descriptor_before.st_dev),
    }


def _validate_identity(value: Mapping[str, Any], *, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {
        "path", "size_bytes", "sha256", "st_dev"
    }:
        raise SLatOccludedAmodalRuntimeError(f"{label} identity schema differs")
    actual = _stable_identity(str(value["path"]))
    if actual != dict(value):
        raise SLatOccludedAmodalRuntimeError(f"{label} bytes/inode differ")
    return Path(actual["path"])


def _source_closure(repository_root: Path) -> list[dict[str, Any]]:
    root = repository_root.resolve(strict=True)
    traced = set(
        discover_repository_local_import_closure(
            root, seed_paths=ACTIVE_SOURCE_RELATIVE_PATHS
        )
    )
    declared = set(ACTIVE_SOURCE_RELATIVE_PATHS)
    missing = sorted(traced - declared, key=lambda value: value.encode("utf-8"))
    if missing:
        raise SLatOccludedAmodalRuntimeError(
            "active source inventory omits local imports: " + ", ".join(missing)
        )
    rows = []
    for relative in ACTIVE_SOURCE_RELATIVE_PATHS:
        value = PurePosixPath(relative)
        if value.is_absolute() or any(part in {"", ".", ".."} for part in value.parts):
            raise SLatOccludedAmodalRuntimeError(
                "active source inventory contains a non-canonical path"
            )
        path = root.joinpath(*value.parts)
        identity = _stable_identity(path)
        rows.append({"relative_path": relative, **identity})
    return rows


def _validate_source_closure(
    repository_root: str | Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    root = Path(repository_root).resolve(strict=True)
    if [row.get("relative_path") for row in rows] != list(
        ACTIVE_SOURCE_RELATIVE_PATHS
    ):
        raise SLatOccludedAmodalRuntimeError("active source inventory differs")
    for row in rows:
        relative = PurePosixPath(str(row["relative_path"]))
        expected_path = root.joinpath(*relative.parts).resolve(strict=True)
        identity = {key: row[key] for key in ("path", "size_bytes", "sha256", "st_dev")}
        if Path(str(identity["path"])) != expected_path:
            raise SLatOccludedAmodalRuntimeError(
                f"active source root/path differs: {relative}"
            )
        _validate_identity(identity, label=f"active source {relative}")


def _read_canonical(
    path: str | Path,
    *,
    schema: str,
    expected_file_sha256: str | None = None,
) -> tuple[Path, dict[str, Any], str]:
    raw = Path(path)
    if raw.is_symlink():
        raise SLatOccludedAmodalRuntimeError("runtime JSON cannot be a symlink")
    resolved = raw.resolve(strict=True)
    snapshot = read_stable_regular_file(resolved)
    if expected_file_sha256 is not None and snapshot.sha256 != _require_sha256(
        expected_file_sha256, label="expected runtime file"
    ):
        raise SLatOccludedAmodalRuntimeError("runtime file SHA-256 differs")
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalRuntimeError("cannot parse runtime JSON") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != schema
        or canonical_json_bytes(value) != snapshot.payload
    ):
        raise SLatOccludedAmodalRuntimeError(
            "runtime JSON schema/canonical bytes differ"
        )
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != _sha256_bytes(canonical_json_bytes(body)):
        raise SLatOccludedAmodalRuntimeError("runtime JSON identity differs")
    return resolved, value, snapshot.sha256


def _publish_identity(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    value = {
        **dict(body),
        "identity_sha256": _sha256_bytes(canonical_json_bytes(dict(body))),
    }
    payload = canonical_json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes_noreplace(path, payload)
    return value


def build_component_runtime_expectation(
    *,
    output_path: str | Path,
    repository_root: str | Path,
    behavior_contract_path: str | Path,
    behavior_contract_sha256: str,
    planning_freeze_receipt_path: str | Path,
    planning_freeze_receipt_sha256: str,
    upstream_condition_expectation_path: str | Path,
    upstream_condition_expectation_identity_sha256: str,
    released_config_path: str | Path,
    released_raw_checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Publish component evidence without a future join reference."""
    root = Path(repository_root).resolve(strict=True)
    behavior = _stable_identity(behavior_contract_path)
    freeze = _stable_identity(planning_freeze_receipt_path)
    upstream = _stable_identity(upstream_condition_expectation_path)
    released_config = _stable_identity(released_config_path)
    released_raw = _stable_identity(released_raw_checkpoint_path)
    if behavior["sha256"] != _require_sha256(
        behavior_contract_sha256, label="behavior contract"
    ):
        raise SLatOccludedAmodalRuntimeError("behavior contract bytes differ")
    if freeze["sha256"] != _require_sha256(
        planning_freeze_receipt_sha256, label="planning freeze receipt"
    ):
        raise SLatOccludedAmodalRuntimeError("planning freeze bytes differ")
    upstream_value = json.loads(
        read_stable_regular_file(upstream["path"]).payload.decode("utf-8")
    )
    if upstream_value.get("identity_sha256") != _require_sha256(
        upstream_condition_expectation_identity_sha256,
        label="upstream condition expectation identity",
    ):
        raise SLatOccludedAmodalRuntimeError(
            "upstream condition expectation identity differs"
        )
    if upstream["sha256"] != EXPECTED_UPSTREAM_EXPECTATION_FILE_SHA256:
        raise SLatOccludedAmodalRuntimeError(
            "upstream condition expectation file SHA differs"
        )
    if released_config["sha256"] != EXPECTED_RELEASED_CONFIG_SHA256:
        raise SLatOccludedAmodalRuntimeError("released config SHA differs")
    if released_raw["sha256"] != EXPECTED_RELEASED_RAW_SHA256:
        raise SLatOccludedAmodalRuntimeError("released RAW checkpoint SHA differs")
    body = {
        "schema_version": COMPONENT_SCHEMA,
        "canonical_encoding": "utf8-sort-keys-compact-one-terminal-lf-v1",
        "active_behavior_contract": behavior,
        "planning_freeze_receipt": freeze,
        "upstream_condition_expectation": {
            **upstream,
            "identity_sha256": upstream_value["identity_sha256"],
        },
        "released": {
            "config": released_config,
            "raw_checkpoint": released_raw,
        },
        "repository_root": str(root),
        "active_source_closure": _source_closure(root),
        "network_policy": "local-files-only; no torch.hub or network access",
    }
    return _publish_identity(Path(output_path), body)


def validate_component_runtime_expectation(
    path: str | Path,
    *,
    expected_file_sha256: str | None = None,
) -> dict[str, Any]:
    """Re-hash every active source and reusable upstream evidence file."""
    _, value, _ = _read_canonical(
        path,
        schema=COMPONENT_SCHEMA,
        expected_file_sha256=expected_file_sha256,
    )
    expected_fields = {
        "schema_version",
        "canonical_encoding",
        "active_behavior_contract",
        "planning_freeze_receipt",
        "upstream_condition_expectation",
        "released",
        "repository_root",
        "active_source_closure",
        "network_policy",
        "identity_sha256",
    }
    if set(value) != expected_fields or value["network_policy"] != (
        "local-files-only; no torch.hub or network access"
    ):
        raise SLatOccludedAmodalRuntimeError("component runtime fields differ")
    _validate_identity(value["active_behavior_contract"], label="behavior")
    _validate_identity(value["planning_freeze_receipt"], label="freeze receipt")
    if value["active_behavior_contract"]["sha256"] != EXPECTED_BEHAVIOR_SHA256:
        raise SLatOccludedAmodalRuntimeError("frozen behavior SHA differs")
    if value["planning_freeze_receipt"]["sha256"] != EXPECTED_FREEZE_SHA256:
        raise SLatOccludedAmodalRuntimeError("frozen plan receipt SHA differs")
    upstream = dict(value["upstream_condition_expectation"])
    upstream_identity = upstream.pop("identity_sha256", None)
    upstream_path = _validate_identity(upstream, label="upstream expectation")
    if upstream["sha256"] != EXPECTED_UPSTREAM_EXPECTATION_FILE_SHA256:
        raise SLatOccludedAmodalRuntimeError("frozen upstream evidence SHA differs")
    upstream_value = json.loads(
        read_stable_regular_file(upstream_path).payload.decode("utf-8")
    )
    if upstream_value.get("identity_sha256") != upstream_identity:
        raise SLatOccludedAmodalRuntimeError(
            "upstream expectation semantic identity differs"
        )
    if set(value["released"]) != {"config", "raw_checkpoint"}:
        raise SLatOccludedAmodalRuntimeError("released identity inventory differs")
    _validate_identity(value["released"]["config"], label="released config")
    _validate_identity(
        value["released"]["raw_checkpoint"], label="released raw checkpoint"
    )
    if value["released"]["config"]["sha256"] != EXPECTED_RELEASED_CONFIG_SHA256:
        raise SLatOccludedAmodalRuntimeError("frozen released config SHA differs")
    if value["released"]["raw_checkpoint"]["sha256"] != EXPECTED_RELEASED_RAW_SHA256:
        raise SLatOccludedAmodalRuntimeError("frozen released RAW SHA differs")
    _validate_source_closure(
        value["repository_root"], value["active_source_closure"]
    )
    return dict(value)


def build_final_runtime_expectation(
    *,
    output_path: str | Path,
    component_expectation_path: str | Path,
    completed_join_manifest_path: str | Path,
) -> dict[str, Any]:
    """Publish the component+join closure and allowed execution profiles."""
    component = validate_component_runtime_expectation(
        component_expectation_path
    )
    component_ref = _stable_identity(component_expectation_path)
    join_ref = _stable_identity(completed_join_manifest_path)
    join = json.loads(
        read_stable_regular_file(completed_join_manifest_path).payload.decode("utf-8")
    )
    join_body = dict(join)
    join_identity = join_body.pop("identity_sha256", None)
    if (
        join.get("status") != "complete"
        or join_identity != _sha256_bytes(canonical_json_bytes(join_body))
        or join.get("runtime_component_expectation_sha256")
        != component_ref["sha256"]
    ):
        raise SLatOccludedAmodalRuntimeError("completed join closure differs")
    body = {
        "schema_version": FINAL_RUNTIME_SCHEMA,
        "canonical_encoding": "utf8-sort-keys-compact-one-terminal-lf-v1",
        "component_expectation": {
            **component_ref,
            "identity_sha256": component["identity_sha256"],
        },
        "completed_join_manifest": {
            **join_ref,
            "identity_sha256": join_identity,
        },
        "execution_profiles": {
            "artifact_test": {
                "requires_cuda": False,
                "world_size": 1,
                "physical_gpu_ids": [],
                "batch_size_per_gpu": 1,
                "batch_split": 1,
            },
            "gpu0_smoke": {
                "requires_cuda": True,
                "world_size": 1,
                "physical_gpu_ids": [0],
                "batch_size_per_gpu": 1,
                "batch_split": 1,
            },
            "production": {
                "requires_cuda": True,
                "world_size": 4,
                "physical_gpu_ids": [4, 5, 6, 7],
                "batch_size_per_gpu": 4,
                "batch_split": 2,
            },
        },
    }
    return _publish_identity(Path(output_path), body)


def validate_final_runtime_expectation(
    path: str | Path,
    *,
    expected_file_sha256: str,
    expected_join_identity_sha256: str,
    expected_semantic_topology_sha256: str | None = None,
    execution_profile: str | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Validate the acyclic runtime closure and, optionally, launch topology."""
    _, value, _ = _read_canonical(
        path,
        schema=FINAL_RUNTIME_SCHEMA,
        expected_file_sha256=expected_file_sha256,
    )
    if set(value) != {
        "schema_version",
        "canonical_encoding",
        "component_expectation",
        "completed_join_manifest",
        "execution_profiles",
        "identity_sha256",
    }:
        raise SLatOccludedAmodalRuntimeError("final runtime fields differ")
    component_ref = dict(value["component_expectation"])
    component_identity = component_ref.pop("identity_sha256", None)
    component_path = _validate_identity(component_ref, label="component runtime")
    component = validate_component_runtime_expectation(
        component_path, expected_file_sha256=component_ref["sha256"]
    )
    if component["identity_sha256"] != component_identity:
        raise SLatOccludedAmodalRuntimeError("component semantic identity differs")
    join_ref = dict(value["completed_join_manifest"])
    join_identity = join_ref.pop("identity_sha256", None)
    join_path = _validate_identity(join_ref, label="completed join manifest")
    join = json.loads(read_stable_regular_file(join_path).payload.decode("utf-8"))
    join_body = dict(join)
    claimed_join_identity = join_body.pop("identity_sha256", None)
    if (
        claimed_join_identity != _sha256_bytes(canonical_json_bytes(join_body))
        or claimed_join_identity != join_identity
        or claimed_join_identity != _require_sha256(
            expected_join_identity_sha256, label="expected join identity"
        )
        or join.get("runtime_component_expectation_sha256")
        != component_ref["sha256"]
    ):
        raise SLatOccludedAmodalRuntimeError("final runtime join identity differs")
    if expected_semantic_topology_sha256 is not None:
        _require_sha256(
            expected_semantic_topology_sha256,
            label="semantic topology manifest",
        )
    if execution_profile is not None:
        profiles = value["execution_profiles"]
        if execution_profile not in profiles:
            raise SLatOccludedAmodalRuntimeError("unknown execution profile")
        profile = profiles[execution_profile]
        if world_size is not None and int(world_size) != int(profile["world_size"]):
            raise SLatOccludedAmodalRuntimeError("execution world size differs")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        actual_ids = [
            int(item.strip()) for item in visible.split(",") if item.strip()
        ]
        if profile["requires_cuda"] and actual_ids != profile["physical_gpu_ids"]:
            raise SLatOccludedAmodalRuntimeError(
                "CUDA_VISIBLE_DEVICES differs from the selected physical profile"
            )
    return dict(value)


def validate_materialized_training_launch(
    *,
    config_path: str | Path,
    config_snapshot,
    config: Mapping[str, Any],
    data_dir: str | Path,
    repository_root: str | Path,
    num_gpus: int,
    use_wandb: bool = False,
    wandb_resume: str = "allow",
    wandb_id: str = "",
    wandb_project: str = "",
    wandb_entity: str = "",
) -> dict[str, Any] | None:
    """Authenticate an active config before output, CUDA model, or W&B."""
    marker = config.get(CONFIG_IDENTITY_KEY)
    if marker is None:
        return None
    if isinstance(marker, Mapping) and marker.get("schema_version") == (
        "pixal3d_slat_two_cohort_launch_binding_v2"
    ):
        validate_v2_launch = importlib.import_module(
            "pixal3d.utils.slat_two_cohort_runtime"
        ).validate_materialized_training_launch

        return validate_v2_launch(
            config_path=config_path,
            config_snapshot=config_snapshot,
            config=config,
            data_dir=data_dir,
            repository_root=repository_root,
            num_gpus=num_gpus,
            use_wandb=use_wandb,
            wandb_resume=wandb_resume,
            wandb_id=wandb_id,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
        )
    try:
        binding = verify_materialized_launch(
            config_path=config_path,
            data_root=data_dir,
            repository_root=repository_root,
            num_gpus=num_gpus,
            use_wandb=use_wandb,
            wandb_resume=wandb_resume,
            wandb_id=wandb_id,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
        )
    except StandaloneLaunchError as exc:
        raise SLatOccludedAmodalRuntimeError(str(exc)) from exc
    if binding["config_sha256"] != config_snapshot.sha256 or json.loads(
        config_snapshot.payload.decode("utf-8")
    ) != dict(config):
        raise SLatOccludedAmodalRuntimeError(
            "active config changed between parent parse and standalone gate"
        )
    return binding


__all__ = [
    "ACTIVE_SOURCE_RELATIVE_PATHS",
    "COMPONENT_SCHEMA",
    "CONFIG_IDENTITY_KEY",
    "FINAL_RUNTIME_SCHEMA",
    "LAUNCH_BINDING_SCHEMA",
    "SLatOccludedAmodalRuntimeError",
    "build_component_runtime_expectation",
    "build_final_runtime_expectation",
    "validate_component_runtime_expectation",
    "validate_final_runtime_expectation",
    "validate_materialized_training_launch",
]
