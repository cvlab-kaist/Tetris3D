"""Immutable runtime closure for Shape-SLat complete/partial v2 training."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping

from ..inference.atomic_io import atomic_write_bytes_noreplace, read_stable_regular_file
from ..modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    CONDITIONWISE_CFG_BEHAVIOR_SHA256,
    SHAPE_SLAT_FAMILY,
    normalize_conditionwise_cfg,
    shape_slat_active_groups,
)
from ..modules.slat_surface_field import SurfaceInteractionSpec
from ..modules.slat_occluded_amodal.checkpoint import (
    validate_semantic_topology_manifest,
)
from .slat_occluded_amodal_stdlib import discover_repository_local_import_closure
from .slat_two_cohort_stdlib import SOURCE_SEEDS
from .slat_two_cohort_contract import (
    CANONICAL_ENCODING,
    JOIN_ROOT_SCHEMA,
    JOIN_ROW_SCHEMA,
    canonical_json_bytes,
)


COMPONENT_SCHEMA = "pixal3d_slat_two_cohort_component_runtime_v2"
FINAL_RUNTIME_SCHEMA = "pixal3d_slat_two_cohort_final_runtime_v2"
LAUNCH_BINDING_SCHEMA = "pixal3d_slat_two_cohort_launch_binding_v2"
CONFIG_IDENTITY_KEY = "_slat_occluded_amodal_identity"

class SLatTwoCohortRuntimeError(RuntimeError):
    """Fail-closed v2 runtime/config/source binding error."""


def _require_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or value != value.lower():
        raise SLatTwoCohortRuntimeError(f"{label} is not lowercase SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise SLatTwoCohortRuntimeError(f"{label} is not SHA-256") from exc
    return value


def _validate_conditionwise_cfg_identity(
    value: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the complete mode/registry/topology/probability identity."""
    if not isinstance(value, Mapping):
        raise SLatTwoCohortRuntimeError("condition-wise CFG identity is missing")
    expected_keys = {
        "behavior_sha256",
        "mode",
        "model_family",
        "p_uncond",
        "ordered_registry",
        "topology_active_groups",
        "independent_probabilities",
        "joint_rng_purpose",
        "independent_rng_prefix",
        "identity_sha256",
    }
    if set(value) != expected_keys:
        raise SLatTwoCohortRuntimeError("condition-wise CFG identity fields differ")
    if value.get("behavior_sha256") != CONDITIONWISE_CFG_BEHAVIOR_SHA256:
        raise SLatTwoCohortRuntimeError("condition-wise behavior SHA differs")
    if config is None:
        interaction = SurfaceInteractionSpec()
        probabilities = value.get("independent_probabilities")
        p_uncond = value.get("p_uncond")
    else:
        try:
            model_args = config["models"]["denoiser"]["args"]
            trainer_args = config["trainer"]["args"]
            interaction = SurfaceInteractionSpec.from_value(
                model_args["surface_interaction_control"]
            )
            if (
                model_args.get("cfg_conditioning_mode")
                != trainer_args.get("cfg_conditioning_mode")
            ):
                raise SLatTwoCohortRuntimeError(
                    "trainer/model condition-wise CFG modes differ"
                )
            probabilities = trainer_args.get(
                "cfg_independent_dropout_probabilities"
            )
            p_uncond = trainer_args.get("p_uncond")
        except (KeyError, TypeError) as exc:
            raise SLatTwoCohortRuntimeError(
                "materialized condition-wise CFG config is incomplete"
            ) from exc
    spec = normalize_conditionwise_cfg(
        mode=CFG_ALL_CONDITIONS,
        model_family=SHAPE_SLAT_FAMILY,
        p_uncond=p_uncond,
        independent_probabilities=probabilities,
        active_groups=shape_slat_active_groups(interaction),
    )
    expected = {
        **spec.semantic_payload(),
        "identity_sha256": spec.identity_sha256,
    }
    if dict(value) != expected:
        raise SLatTwoCohortRuntimeError("condition-wise CFG semantic identity differs")
    return expected


def _validate_cfg_profile(
    value: Mapping[str, Any],
    *,
    profile: str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Restrict the generic identity validator to two sealed run profiles."""
    identity = _validate_conditionwise_cfg_identity(value, config=config)
    if profile == "production":
        expected_p = 0.1
        expected_q = {
            "image": 0.05,
            "surface_usdf": 0.05,
            "surface_direction": 0.05,
            "surface_normal": 0.05,
            "interaction_type": 0.0,
        }
    elif profile == "gpu0_smoke":
        expected_p = 1.0
        expected_q = {group: 0.0 for group in identity["ordered_registry"]}
    else:
        raise SLatTwoCohortRuntimeError("unknown condition-wise CFG profile")
    if (
        identity["p_uncond"] != expected_p
        or identity["independent_probabilities"] != expected_q
    ):
        raise SLatTwoCohortRuntimeError(
            "condition-wise CFG profile probabilities differ"
        )
    return identity


def _identity(path: str | Path) -> dict[str, Any]:
    """Hash one regular non-symlink inode without a pathname race."""
    raw = Path(path)
    try:
        before_path = os.lstat(raw)
    except OSError as exc:
        raise SLatTwoCohortRuntimeError(f"cannot stat runtime file: {raw}") from exc
    if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(before_path.st_mode):
        raise SLatTwoCohortRuntimeError(f"runtime file is not regular: {raw}")
    descriptor = os.open(
        raw,
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
    )
    digest = hashlib.sha256()
    total = 0
    try:
        before_fd = os.fstat(descriptor)
        while True:
            payload = os.read(descriptor, 8 * 1024 * 1024)
            if not payload:
                break
            digest.update(payload)
            total += len(payload)
        after_fd = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    after_path = os.lstat(raw)
    key = lambda row: (
        int(row.st_dev), int(row.st_ino), int(row.st_mode),
        int(row.st_size), int(row.st_mtime_ns),
    )
    if not (
        key(before_path) == key(before_fd) == key(after_fd) == key(after_path)
        and total == int(before_fd.st_size)
    ):
        raise SLatTwoCohortRuntimeError(f"runtime file changed: {raw}")
    return {
        "path": str(raw.resolve(strict=True)),
        "size_bytes": total,
        "sha256": digest.hexdigest(),
        "st_dev": int(before_fd.st_dev),
    }


def _validate_identity(value: Mapping[str, Any], *, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {
        "path", "size_bytes", "sha256", "st_dev"
    }:
        raise SLatTwoCohortRuntimeError(f"{label} identity schema differs")
    actual = _identity(str(value["path"]))
    if actual != dict(value):
        raise SLatTwoCohortRuntimeError(f"{label} identity differs")
    return Path(actual["path"])


def _read_identity_json(
    path: str | Path,
    *,
    schema: str,
    expected_file_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    identity = _identity(path)
    if expected_file_sha256 is not None and identity["sha256"] != _require_sha256(
        expected_file_sha256, label=f"{schema} file"
    ):
        raise SLatTwoCohortRuntimeError(f"{schema} file digest differs")
    snapshot = read_stable_regular_file(identity["path"])
    if (
        snapshot.size_bytes != identity["size_bytes"]
        or snapshot.sha256 != identity["sha256"]
        or snapshot.device != identity["st_dev"]
    ):
        raise SLatTwoCohortRuntimeError(f"{schema} reread identity differs")
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatTwoCohortRuntimeError(f"cannot parse {schema}") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != schema
        or canonical_json_bytes(value) != snapshot.payload
    ):
        raise SLatTwoCohortRuntimeError(f"{schema} canonical schema differs")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest():
        raise SLatTwoCohortRuntimeError(f"{schema} semantic identity differs")
    return value, identity


def _publish(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    value = {
        **dict(body),
        "identity_sha256": hashlib.sha256(
            canonical_json_bytes(dict(body))
        ).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes_noreplace(path, canonical_json_bytes(value))
    return value


def _source_closure(repository_root: Path) -> list[dict[str, Any]]:
    repository = repository_root.resolve(strict=True)
    traced = set(
        discover_repository_local_import_closure(
            repository, seed_paths=SOURCE_SEEDS
        )
    )
    paths = sorted(traced | set(SOURCE_SEEDS), key=lambda item: item.encode("utf-8"))
    rows = []
    for relative in paths:
        posix = PurePosixPath(relative)
        if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
            raise SLatTwoCohortRuntimeError("source path is not canonical")
        rows.append({"relative_path": relative, **_identity(repository / relative)})
    return rows


def _validate_source_closure(repository_root: Path, rows: Any) -> None:
    expected = _source_closure(repository_root)
    if not isinstance(rows, list) or rows != expected:
        raise SLatTwoCohortRuntimeError("v2 active source closure differs")


def build_component_runtime_expectation(
    *,
    output_path: str | Path,
    repository_root: str | Path,
    active_behavior_contract_path: str | Path,
    frozen_plan_path: str | Path,
    upstream_condition_expectation_path: str | Path,
    upstream_condition_expectation_identity_sha256: str,
    released_config_path: str | Path,
    released_raw_checkpoint_path: str | Path,
    conditionwise_cfg_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish the model/source half of the v2 runtime DAG."""
    repository = Path(repository_root).resolve(strict=True)
    upstream, _ = _read_identity_json(
        upstream_condition_expectation_path,
        schema="condition_runtime_expectation_v1",
    )
    if upstream["identity_sha256"] != _require_sha256(
        upstream_condition_expectation_identity_sha256,
        label="upstream condition expectation",
    ):
        raise SLatTwoCohortRuntimeError(
            "upstream condition expectation identity differs"
        )
    body = {
        "schema_version": COMPONENT_SCHEMA,
        "canonical_encoding": CANONICAL_ENCODING,
        "repository_root": str(repository),
        "source_seed_paths": list(SOURCE_SEEDS),
        "active_source_closure": _source_closure(repository),
        "active_behavior_contract": _identity(active_behavior_contract_path),
        "frozen_two_cohort_plan": _identity(frozen_plan_path),
        "conditionwise_cfg_identity": _validate_conditionwise_cfg_identity(
            conditionwise_cfg_identity
        ),
        "upstream_condition_expectation": {
            **_identity(upstream_condition_expectation_path),
            "identity_sha256": upstream["identity_sha256"],
        },
        "released": {
            "config": _identity(released_config_path),
            "raw_checkpoint": _identity(released_raw_checkpoint_path),
        },
        "network_policy": "local-files-only; no torch.hub or network access",
    }
    return _publish(Path(output_path), body)


def validate_component_runtime_expectation(
    path: str | Path, *, expected_file_sha256: str | None = None
) -> dict[str, Any]:
    value, _ = _read_identity_json(
        path, schema=COMPONENT_SCHEMA, expected_file_sha256=expected_file_sha256
    )
    if set(value) != {
        "schema_version", "canonical_encoding", "repository_root",
        "source_seed_paths", "active_source_closure",
        "active_behavior_contract", "frozen_two_cohort_plan", "released",
        "conditionwise_cfg_identity",
        "upstream_condition_expectation",
        "network_policy", "identity_sha256",
    } or value["source_seed_paths"] != list(SOURCE_SEEDS):
        raise SLatTwoCohortRuntimeError("v2 component fields differ")
    repository = Path(str(value["repository_root"])).resolve(strict=True)
    _validate_source_closure(repository, value["active_source_closure"])
    _validate_identity(value["active_behavior_contract"], label="behavior contract")
    if value["active_behavior_contract"]["sha256"] != (
        CONDITIONWISE_CFG_BEHAVIOR_SHA256
    ):
        raise SLatTwoCohortRuntimeError("component behavior contract differs")
    _validate_identity(value["frozen_two_cohort_plan"], label="frozen v2 plan")
    _validate_conditionwise_cfg_identity(value["conditionwise_cfg_identity"])
    upstream_ref = dict(value["upstream_condition_expectation"])
    upstream_semantic = upstream_ref.pop("identity_sha256", None)
    upstream_path = _validate_identity(upstream_ref, label="upstream conditioner")
    upstream, _ = _read_identity_json(
        upstream_path,
        schema="condition_runtime_expectation_v1",
        expected_file_sha256=upstream_ref["sha256"],
    )
    if upstream["identity_sha256"] != upstream_semantic:
        raise SLatTwoCohortRuntimeError("upstream conditioner semantic identity differs")
    if set(value["released"]) != {"config", "raw_checkpoint"}:
        raise SLatTwoCohortRuntimeError("released inventory differs")
    _validate_identity(value["released"]["config"], label="released config")
    _validate_identity(value["released"]["raw_checkpoint"], label="released RAW")
    if value["network_policy"] != "local-files-only; no torch.hub or network access":
        raise SLatTwoCohortRuntimeError("network policy differs")
    return dict(value)


def _validate_join(path: Path) -> dict[str, Any]:
    value, _ = _read_identity_json(path, schema=JOIN_ROOT_SCHEMA)
    if (
        value.get("status") != "complete"
        or value.get("row_schema_version") != JOIN_ROW_SCHEMA
        or value.get("canonical_encoding") != CANONICAL_ENCODING
        or value.get("publication_protocol")
        != "same-fs-fsync-audit-and-rows-root-last-renameat2-noreplace-parent-fsync-v2"
    ):
        raise SLatTwoCohortRuntimeError("completed v2 join literals differ")
    rows = value.get("rows_file", {})
    if not isinstance(rows, Mapping) or set(rows) != {
        "relative_path", "size_bytes", "sha256"
    }:
        raise SLatTwoCohortRuntimeError("v2 rows reference differs")
    rows_path = path.parent / str(rows["relative_path"])
    rows_identity = _identity(rows_path)
    if (
        rows_identity["size_bytes"] != int(rows["size_bytes"])
        or rows_identity["sha256"] != rows["sha256"]
        or rows["sha256"] != value.get("ordered_row_sha256")
    ):
        raise SLatTwoCohortRuntimeError("v2 rows bytes differ")
    return value


def build_final_runtime_expectation(
    *,
    output_path: str | Path,
    component_expectation_path: str | Path,
    completed_join_manifest_path: str | Path,
) -> dict[str, Any]:
    component = validate_component_runtime_expectation(component_expectation_path)
    join_path = Path(completed_join_manifest_path).resolve(strict=True)
    join = _validate_join(join_path)
    body = {
        "schema_version": FINAL_RUNTIME_SCHEMA,
        "canonical_encoding": CANONICAL_ENCODING,
        "component_expectation": {
            **_identity(component_expectation_path),
            "identity_sha256": component["identity_sha256"],
        },
        "completed_join_manifest": {
            **_identity(join_path),
            "identity_sha256": join["identity_sha256"],
        },
        "schedule_identity_sha256": join["schedule"]["identity_sha256"],
        "audit_identity_sha256": join["complete_audit_file"]["identity_sha256"],
        "conditionwise_cfg_identity": component[
            "conditionwise_cfg_identity"
        ],
        "execution_profiles": {
            "artifact_test": {
                "requires_cuda": False, "world_size": 1,
                "physical_gpu_ids": [], "batch_size_per_gpu": 1,
                "batch_split": 1,
            },
            "gpu0_smoke": {
                "requires_cuda": True, "world_size": 1,
                "physical_gpu_ids": [0], "batch_size_per_gpu": 1,
                "batch_split": 1,
            },
            "production": {
                "requires_cuda": True, "world_size": 4,
                "physical_gpu_ids": [4, 5, 6, 7], "batch_size_per_gpu": 4,
                "batch_split": 2,
            },
        },
    }
    return _publish(Path(output_path), body)


def validate_final_runtime_expectation(
    path: str | Path,
    *,
    expected_file_sha256: str,
    expected_join_identity_sha256: str,
    expected_semantic_topology_sha256: str | None = None,
    execution_profile: str | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    value, _ = _read_identity_json(
        path,
        schema=FINAL_RUNTIME_SCHEMA,
        expected_file_sha256=expected_file_sha256,
    )
    if set(value) != {
        "schema_version", "canonical_encoding", "component_expectation",
        "completed_join_manifest", "schedule_identity_sha256",
        "audit_identity_sha256", "execution_profiles", "identity_sha256",
        "conditionwise_cfg_identity",
    }:
        raise SLatTwoCohortRuntimeError("v2 final runtime fields differ")
    component_ref = dict(value["component_expectation"])
    component_semantic = component_ref.pop("identity_sha256", None)
    component_path = _validate_identity(component_ref, label="v2 component")
    component = validate_component_runtime_expectation(
        component_path, expected_file_sha256=component_ref["sha256"]
    )
    if component["identity_sha256"] != component_semantic:
        raise SLatTwoCohortRuntimeError("v2 component semantic identity differs")
    if value["conditionwise_cfg_identity"] != component[
        "conditionwise_cfg_identity"
    ]:
        raise SLatTwoCohortRuntimeError("v2 final CFG identity differs")
    _validate_conditionwise_cfg_identity(value["conditionwise_cfg_identity"])
    join_ref = dict(value["completed_join_manifest"])
    join_semantic = join_ref.pop("identity_sha256", None)
    join_path = _validate_identity(join_ref, label="v2 join")
    join = _validate_join(join_path)
    if (
        join_semantic != join["identity_sha256"]
        or join_semantic != _require_sha256(
            expected_join_identity_sha256, label="expected v2 join"
        )
        or value["schedule_identity_sha256"]
        != join["schedule"]["identity_sha256"]
        or value["audit_identity_sha256"]
        != join["complete_audit_file"]["identity_sha256"]
    ):
        raise SLatTwoCohortRuntimeError("v2 join closure differs")
    if expected_semantic_topology_sha256 is not None:
        _require_sha256(expected_semantic_topology_sha256, label="semantic topology")
    if execution_profile is not None:
        profiles = value["execution_profiles"]
        if execution_profile not in profiles:
            raise SLatTwoCohortRuntimeError("unknown v2 execution profile")
        profile = profiles[execution_profile]
        if world_size is not None and int(world_size) != int(profile["world_size"]):
            raise SLatTwoCohortRuntimeError("v2 execution world size differs")
        if profile["requires_cuda"]:
            try:
                visible = [
                    int(item.strip())
                    for item in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
                    if item.strip()
                ]
            except (KeyError, ValueError) as exc:
                raise SLatTwoCohortRuntimeError("CUDA mapping is invalid") from exc
            if visible != profile["physical_gpu_ids"]:
                raise SLatTwoCohortRuntimeError("physical GPU profile differs")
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
    """Validate the v2 materialized recipe before output/CUDA/W&B mutation."""
    marker = config.get(CONFIG_IDENTITY_KEY)
    if not isinstance(marker, Mapping) or marker.get("schema_version") != LAUNCH_BINDING_SCHEMA:
        return None
    expected_marker = {
        "schema_version", "repository_root", "join_root",
        "join_identity_sha256", "audit_identity_sha256",
        "component_expectation_path", "component_expectation_sha256",
        "final_runtime_path", "final_runtime_sha256",
        "semantic_topology_path", "semantic_topology_sha256",
        "active_behavior_sha256", "planning_freeze_sha256",
        "conditionwise_cfg_identity",
        "environment_file", "execution_profile", "config_preimage_sha256",
        "identity_sha256",
    }
    if set(marker) != expected_marker:
        raise SLatTwoCohortRuntimeError("v2 config marker fields differ")
    body = dict(marker)
    claimed = body.pop("identity_sha256")
    if claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest():
        raise SLatTwoCohortRuntimeError("v2 config marker identity differs")
    repository = Path(repository_root).resolve(strict=True)
    if Path(str(marker["repository_root"])) != repository:
        raise SLatTwoCohortRuntimeError("v2 config repository differs")
    if Path(data_dir).resolve(strict=True) != Path(str(marker["join_root"])):
        raise SLatTwoCohortRuntimeError("v2 CLI data root differs")
    profile = str(marker["execution_profile"])
    expected_cfg_identity = _validate_cfg_profile(
        marker["conditionwise_cfg_identity"],
        profile=profile,
        config=config,
    )
    if config_snapshot.sha256 != _identity(config_path)["sha256"]:
        raise SLatTwoCohortRuntimeError("v2 config changed after parse")
    preimage = json.loads(config_snapshot.payload.decode("utf-8"))
    preimage_marker = dict(preimage[CONFIG_IDENTITY_KEY])
    preimage_marker["config_preimage_sha256"] = "0" * 64
    preimage_marker_body = dict(preimage_marker)
    preimage_marker_body.pop("identity_sha256", None)
    preimage_marker["identity_sha256"] = hashlib.sha256(
        canonical_json_bytes(preimage_marker_body)
    ).hexdigest()
    preimage[CONFIG_IDENTITY_KEY] = preimage_marker
    pretty_preimage = (
        json.dumps(
            preimage, indent=4, ensure_ascii=False, sort_keys=True,
            allow_nan=False,
        ) + "\n"
    ).encode("utf-8")
    if hashlib.sha256(pretty_preimage).hexdigest() != marker["config_preimage_sha256"]:
        raise SLatTwoCohortRuntimeError("v2 config preimage differs")
    runtime = validate_final_runtime_expectation(
        marker["final_runtime_path"],
        expected_file_sha256=marker["final_runtime_sha256"],
        expected_join_identity_sha256=marker["join_identity_sha256"],
        expected_semantic_topology_sha256=marker["semantic_topology_sha256"],
        execution_profile=marker["execution_profile"],
        world_size=int(num_gpus),
    )
    production_cfg_identity = _validate_cfg_profile(
        runtime["conditionwise_cfg_identity"], profile="production"
    )
    if profile == "production" and production_cfg_identity != expected_cfg_identity:
        raise SLatTwoCohortRuntimeError("launch/final condition-wise CFG differs")
    topology_identity = _identity(marker["semantic_topology_path"])
    if topology_identity["sha256"] != marker["semantic_topology_sha256"]:
        raise SLatTwoCohortRuntimeError("v2 semantic topology bytes differ")
    topology = validate_semantic_topology_manifest(
        marker["semantic_topology_path"],
        expected_file_sha256=marker["semantic_topology_sha256"],
    )
    if topology.get("conditionwise_cfg_identity") != production_cfg_identity:
        raise SLatTwoCohortRuntimeError(
            "semantic topology condition-wise CFG identity differs"
        )
    _validate_identity(marker["environment_file"], label="v2 .env")
    if profile == "production":
        if not use_wandb or wandb_resume not in {"never", "must"} or not wandb_project:
            raise SLatTwoCohortRuntimeError("v2 production W&B arguments differ")
        if wandb_resume == "must" and (not wandb_id or not wandb_entity):
            raise SLatTwoCohortRuntimeError("v2 resume W&B identity is incomplete")
    binding_body = {
        "schema_version": LAUNCH_BINDING_SCHEMA,
        "config_path": str(Path(config_path).resolve(strict=True)),
        "config_sha256": config_snapshot.sha256,
        "runtime_identity_sha256": runtime["identity_sha256"],
        "join_identity_sha256": marker["join_identity_sha256"],
        "audit_identity_sha256": marker["audit_identity_sha256"],
        "schedule_identity_sha256": runtime["schedule_identity_sha256"],
        "semantic_topology_sha256": marker["semantic_topology_sha256"],
        "conditionwise_cfg_identity": expected_cfg_identity,
        "execution_profile": profile,
    }
    return {
        **binding_body,
        "identity_sha256": hashlib.sha256(
            canonical_json_bytes(binding_body)
        ).hexdigest(),
    }


__all__ = [
    "COMPONENT_SCHEMA", "CONFIG_IDENTITY_KEY", "FINAL_RUNTIME_SCHEMA",
    "LAUNCH_BINDING_SCHEMA", "SOURCE_SEEDS", "SLatTwoCohortRuntimeError",
    "build_component_runtime_expectation", "build_final_runtime_expectation",
    "validate_component_runtime_expectation", "validate_final_runtime_expectation",
    "validate_materialized_training_launch",
]
