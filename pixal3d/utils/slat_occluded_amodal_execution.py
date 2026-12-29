"""Immutable per-run hardware/runtime receipt for active Shape-SLat."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping

import torch
import torch.distributed as dist

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from ..modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    SHAPE_SLAT_FAMILY,
    normalize_conditionwise_cfg,
    shape_slat_active_groups,
)
from ..modules.slat_surface_field import SurfaceInteractionSpec
from .slat_occluded_amodal_contract import canonical_json_bytes
from .slat_occluded_amodal_runtime import CONFIG_IDENTITY_KEY


EXECUTION_RECEIPT_SCHEMA = "pixal3d_slat_occluded_amodal_execution_receipt_v1"
EXECUTION_BINDING_SCHEMA = "pixal3d_slat_occluded_amodal_execution_binding_v1"
TWO_COHORT_EXECUTION_RECEIPT_SCHEMA = (
    "pixal3d_slat_two_cohort_execution_receipt_v2"
)
TWO_COHORT_EXECUTION_BINDING_SCHEMA = (
    "pixal3d_slat_two_cohort_execution_binding_v2"
)
TWO_COHORT_LAUNCH_BINDING_SCHEMA = (
    "pixal3d_slat_two_cohort_launch_binding_v2"
)
WANDB_IDENTITY_SCHEMA = "pixal3d_slat_occluded_amodal_wandb_identity_v1"


class SLatOccludedAmodalExecutionError(RuntimeError):
    """Raised before model allocation when ranks/runtime hardware disagree."""


def _require_sha256(value: Any, *, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise SLatOccludedAmodalExecutionError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise SLatOccludedAmodalExecutionError(
            f"{label} is not SHA-256"
        ) from exc
    return text


def _validate_two_cohort_cfg_identity(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SLatOccludedAmodalExecutionError(
            "two-cohort execution receipt lacks condition-wise CFG identity"
        )
    try:
        interaction = SurfaceInteractionSpec()
        p_uncond = value.get("p_uncond")
        if p_uncond == 0.1:
            probabilities = {
                "image": 0.05,
                "surface_usdf": 0.05,
                "surface_direction": 0.05,
                "surface_normal": 0.05,
                "interaction_type": 0.0,
            }
        elif p_uncond == 1.0:
            probabilities = {
                "image": 0.0,
                "surface_usdf": 0.0,
                "surface_direction": 0.0,
                "surface_normal": 0.0,
                "interaction_type": 0.0,
            }
        else:
            raise ValueError("unsupported two-cohort CFG profile")
        spec = normalize_conditionwise_cfg(
            mode=CFG_ALL_CONDITIONS,
            model_family=SHAPE_SLAT_FAMILY,
            p_uncond=p_uncond,
            independent_probabilities=probabilities,
            active_groups=shape_slat_active_groups(interaction),
        )
    except (TypeError, ValueError) as exc:
        raise SLatOccludedAmodalExecutionError(
            "two-cohort condition-wise CFG identity is invalid"
        ) from exc
    expected = {
        **spec.semantic_payload(),
        "identity_sha256": spec.identity_sha256,
    }
    if dict(value) != expected:
        raise SLatOccludedAmodalExecutionError(
            "two-cohort condition-wise CFG identity differs"
        )
    return expected


def _validate_execution_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate every literal before accepting a checkpoint/run binding."""

    common_expected = {
        "schema_version",
        "profile_id",
        "final_runtime_identity_sha256",
        "component_expectation_sha256",
        "final_runtime_file_sha256",
        "join_identity_sha256",
        "config_sha256",
        "semantic_topology_sha256",
        "environment_file",
        "world_size",
        "physical_gpu_ids",
        "rank_records",
        "runtime",
        "training_topology",
        "identity_sha256",
    }
    schema = value.get("schema_version") if isinstance(value, Mapping) else None
    is_two_cohort = schema == TWO_COHORT_EXECUTION_RECEIPT_SCHEMA
    expected = common_expected | (
        {
            "conditionwise_cfg_identity",
            "launch_binding_identity_sha256",
        }
        if is_two_cohort
        else set()
    )
    if not isinstance(value, Mapping) or set(value) != expected:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt literal schema differs"
        )
    if schema not in {
        EXECUTION_RECEIPT_SCHEMA,
        TWO_COHORT_EXECUTION_RECEIPT_SCHEMA,
    } or value["profile_id"] not in {"gpu0_smoke_v1", "gpu4567_ddp_v1"}:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt schema/profile differs"
        )
    if is_two_cohort:
        cfg_identity = _validate_two_cohort_cfg_identity(
            value["conditionwise_cfg_identity"]
        )
        expected_p = (
            1.0 if value["profile_id"] == "gpu0_smoke_v1" else 0.1
        )
        if cfg_identity["p_uncond"] != expected_p:
            raise SLatOccludedAmodalExecutionError(
                "two-cohort execution profile/CFG identity differs"
            )
    for key in (
        "final_runtime_identity_sha256",
        "component_expectation_sha256",
        "final_runtime_file_sha256",
        "join_identity_sha256",
        "config_sha256",
        "semantic_topology_sha256",
        *(
            ("launch_binding_identity_sha256",)
            if is_two_cohort
            else ()
        ),
    ):
        _require_sha256(value[key], label=f"execution receipt {key}")
    environment = value["environment_file"]
    if not isinstance(environment, Mapping) or set(environment) != {
        "path",
        "size_bytes",
        "sha256",
        "st_dev",
    }:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt environment identity differs"
        )
    _require_sha256(environment["sha256"], label="execution receipt .env")
    world_size = int(value["world_size"])
    physical = value["physical_gpu_ids"]
    rows = value["rank_records"]
    if (
        world_size <= 0
        or not isinstance(physical, list)
        or not isinstance(rows, list)
        or len(physical) != world_size
        or len(rows) != world_size
        or len(set(int(item) for item in physical)) != world_size
    ):
        raise SLatOccludedAmodalExecutionError(
            "execution receipt world/GPU inventory differs"
        )
    rank_fields = {
        "rank",
        "local_rank",
        "logical_cuda_index",
        "physical_gpu_index",
        "gpu_uuid",
        "gpu_name",
        "compute_capability",
        "driver_version",
        "total_memory_bytes",
        "bf16_supported",
    }
    for expected_rank, row in enumerate(rows):
        if (
            not isinstance(row, Mapping)
            or set(row) != rank_fields
            or int(row["rank"]) != expected_rank
            or int(row["local_rank"]) != expected_rank
            or int(row["logical_cuda_index"]) != expected_rank
            or int(row["physical_gpu_index"]) != int(physical[expected_rank])
            or not all(
                isinstance(row[key], str) and bool(row[key])
                for key in (
                    "gpu_uuid",
                    "gpu_name",
                    "compute_capability",
                    "driver_version",
                )
            )
            or int(row["total_memory_bytes"]) <= 0
            or not isinstance(row["bf16_supported"], bool)
        ):
            raise SLatOccludedAmodalExecutionError(
                "execution receipt rank record differs"
            )
    runtime = value["runtime"]
    if not isinstance(runtime, Mapping) or set(runtime) != {
        "python_version",
        "python_implementation",
        "python_executable",
        "torch_version",
        "torch_cuda_build",
        "cudnn_version",
        "nccl_version",
        "distributed_backend",
        "determinism",
    }:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt runtime schema differs"
        )
    determinism = runtime["determinism"]
    if not isinstance(determinism, Mapping) or set(determinism) != {
        "deterministic_algorithms",
        "deterministic_warn_only",
        "cudnn_deterministic",
        "cudnn_benchmark",
        "cublas_workspace_config",
    }:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt determinism schema differs"
        )
    topology = value["training_topology"]
    if not isinstance(topology, Mapping) or set(topology) != {
        "batch_size_per_gpu",
        "batch_split",
        "global_batch_size",
        "mixed_precision_mode",
        "mixed_precision_dtype",
    }:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt training topology differs"
        )
    if (
        int(topology["batch_size_per_gpu"]) <= 0
        or int(topology["batch_split"]) <= 0
        or int(topology["batch_size_per_gpu"])
        % int(topology["batch_split"])
        or int(topology["global_batch_size"])
        != int(topology["batch_size_per_gpu"]) * world_size
    ):
        raise SLatOccludedAmodalExecutionError(
            "execution receipt batch arithmetic differs"
        )
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest():
        raise SLatOccludedAmodalExecutionError(
            "execution receipt identity preimage differs"
        )
    return dict(value)


def _nvidia_smi_row(physical_index: int) -> dict[str, str]:
    command = [
        "nvidia-smi",
        f"--id={int(physical_index)}",
        "--query-gpu=index,uuid,name,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        raise SLatOccludedAmodalExecutionError(
            f"cannot query physical GPU {physical_index}"
        ) from exc
    rows = [row.strip() for row in completed.stdout.splitlines() if row.strip()]
    if len(rows) != 1:
        raise SLatOccludedAmodalExecutionError(
            f"physical GPU {physical_index} query returned {len(rows)} rows"
        )
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 5 or int(fields[0]) != int(physical_index):
        raise SLatOccludedAmodalExecutionError("nvidia-smi GPU row schema differs")
    return {
        "physical_index": fields[0],
        "uuid": fields[1],
        "name": fields[2],
        "compute_capability": fields[3],
        "driver_version": fields[4],
    }


def _rank_runtime_row(
    *, rank: int, local_rank: int, physical_index: int
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SLatOccludedAmodalExecutionError("CUDA is unavailable for active run")
    current = int(torch.cuda.current_device())
    if current != int(local_rank):
        raise SLatOccludedAmodalExecutionError(
            f"logical CUDA device differs: {current} != {local_rank}"
        )
    properties = torch.cuda.get_device_properties(current)
    smi = _nvidia_smi_row(physical_index)
    torch_cc = f"{int(properties.major)}.{int(properties.minor)}"
    if properties.name.strip() != smi["name"].strip() or torch_cc != smi[
        "compute_capability"
    ]:
        raise SLatOccludedAmodalExecutionError(
            "Torch device properties differ from physical nvidia-smi mapping"
        )
    torch_uuid = getattr(properties, "uuid", None)
    def normalized_uuid(value: Any) -> str:
        text = str(value)
        if text.upper().startswith("GPU-"):
            text = text[4:]
        return text.casefold()

    if (
        torch_uuid is not None
        and normalized_uuid(torch_uuid) != normalized_uuid(smi["uuid"])
    ):
        raise SLatOccludedAmodalExecutionError(
            "Torch GPU UUID differs from physical nvidia-smi mapping"
        )
    return {
        "rank": int(rank),
        "local_rank": int(local_rank),
        "logical_cuda_index": current,
        "physical_gpu_index": int(physical_index),
        "gpu_uuid": smi["uuid"],
        "gpu_name": smi["name"],
        "compute_capability": smi["compute_capability"],
        "driver_version": smi["driver_version"],
        "total_memory_bytes": int(properties.total_memory),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def _runtime_identity() -> dict[str, Any]:
    nccl_version = None
    try:
        value = torch.cuda.nccl.version()
        nccl_version = list(value) if isinstance(value, tuple) else value
    except Exception:
        nccl_version = None
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": str(Path(sys.executable).resolve(strict=True)),
        "torch_version": str(torch.__version__),
        "torch_cuda_build": str(torch.version.cuda),
        "cudnn_version": torch.backends.cudnn.version(),
        "nccl_version": nccl_version,
        "distributed_backend": (
            str(dist.get_backend()) if dist.is_initialized() else "single-process"
        ),
        "determinism": {
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "deterministic_warn_only": bool(
                torch.is_deterministic_algorithms_warn_only_enabled()
            ),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cublas_workspace_config": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG", ""
            ),
        },
    }


def validate_execution_binding(
    value: Mapping[str, Any],
    *,
    expected_launch_binding_identity_sha256: str | None = None,
) -> dict[str, Any]:
    common_expected = {
        "schema_version",
        "path",
        "size_bytes",
        "file_sha256",
        "identity_sha256",
        "profile_id",
    }
    binding_schema = value.get("schema_version") if isinstance(
        value, Mapping
    ) else None
    is_two_cohort = binding_schema == TWO_COHORT_EXECUTION_BINDING_SCHEMA
    expected = common_expected | (
        {"launch_binding_identity_sha256"} if is_two_cohort else set()
    )
    if not isinstance(value, Mapping) or set(value) != expected:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt binding schema differs"
        )
    if binding_schema not in {
        EXECUTION_BINDING_SCHEMA,
        TWO_COHORT_EXECUTION_BINDING_SCHEMA,
    }:
        raise SLatOccludedAmodalExecutionError(
            "execution receipt binding version differs"
        )
    _require_sha256(value["file_sha256"], label="execution receipt file")
    _require_sha256(value["identity_sha256"], label="execution receipt identity")
    if is_two_cohort:
        launch_identity = _require_sha256(
            value["launch_binding_identity_sha256"],
            label="execution receipt launch binding",
        )
        if (
            expected_launch_binding_identity_sha256 is not None
            and launch_identity
            != _require_sha256(
                expected_launch_binding_identity_sha256,
                label="expected live launch binding",
            )
        ):
            raise SLatOccludedAmodalExecutionError(
                "execution receipt launch binding differs from live launch"
            )
    elif expected_launch_binding_identity_sha256 is not None:
        raise SLatOccludedAmodalExecutionError(
            "legacy execution binding cannot bind a v2 launch identity"
        )
    snapshot = read_stable_regular_file(value["path"])
    if (
        snapshot.size_bytes != int(value["size_bytes"])
        or snapshot.sha256 != value["file_sha256"]
    ):
        raise SLatOccludedAmodalExecutionError(
            "execution receipt bytes changed"
        )
    try:
        receipt = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalExecutionError(
            "cannot parse execution receipt"
        ) from exc
    receipt = _validate_execution_receipt(receipt)
    expected_receipt_schema = (
        TWO_COHORT_EXECUTION_RECEIPT_SCHEMA
        if binding_schema == TWO_COHORT_EXECUTION_BINDING_SCHEMA
        else EXECUTION_RECEIPT_SCHEMA
    )
    if (
        canonical_json_bytes(receipt) != snapshot.payload
        or receipt["schema_version"] != expected_receipt_schema
        or receipt["identity_sha256"] != value["identity_sha256"]
        or receipt["profile_id"] != value["profile_id"]
        or (
            is_two_cohort
            and receipt["launch_binding_identity_sha256"]
            != value["launch_binding_identity_sha256"]
        )
    ):
        raise SLatOccludedAmodalExecutionError(
            "execution receipt semantic identity differs"
        )
    return dict(value)


def publish_or_validate_execution_receipt(
    cfg,
    *,
    rank: int,
    local_rank: int,
    world_size: int,
) -> dict[str, Any] | None:
    """Collect all-rank runtime evidence and publish one immutable receipt."""

    marker = cfg.get(CONFIG_IDENTITY_KEY, None)
    if not isinstance(marker, Mapping):
        return None
    profile_name = str(marker["execution_profile"])
    profile_ids = {
        "gpu0_smoke": "gpu0_smoke_v1",
        "production": "gpu4567_ddp_v1",
    }
    if profile_name not in profile_ids:
        raise SLatOccludedAmodalExecutionError("unsupported active execution profile")
    try:
        physical_ids = [
            int(value.strip())
            for value in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            if value.strip()
        ]
    except (KeyError, ValueError) as exc:
        raise SLatOccludedAmodalExecutionError(
            "CUDA_VISIBLE_DEVICES is absent or non-numeric"
        ) from exc
    if len(physical_ids) != int(world_size) or not 0 <= int(local_rank) < len(
        physical_ids
    ):
        raise SLatOccludedAmodalExecutionError(
            "physical/logical GPU mapping length differs"
        )
    local = _rank_runtime_row(
        rank=rank,
        local_rank=local_rank,
        physical_index=physical_ids[local_rank],
    )
    if dist.is_initialized():
        gathered: list[dict[str, Any] | None] = [None] * int(world_size)
        dist.all_gather_object(gathered, local)
        rank_rows = [dict(value) for value in gathered if value is not None]
    else:
        rank_rows = [local]
    rank_rows.sort(key=lambda value: int(value["rank"]))
    if [int(value["rank"]) for value in rank_rows] != list(range(world_size)):
        raise SLatOccludedAmodalExecutionError("all-rank receipt inventory differs")
    runtime = _runtime_identity()
    runtime_digests = [None] * int(world_size)
    runtime_sha = hashlib.sha256(canonical_json_bytes(runtime)).hexdigest()
    if dist.is_initialized():
        dist.all_gather_object(runtime_digests, runtime_sha)
    else:
        runtime_digests = [runtime_sha]
    if any(value != runtime_sha for value in runtime_digests):
        raise SLatOccludedAmodalExecutionError("rank runtime identities differ")
    trainer = cfg["trainer"]["args"]
    launch_binding = cfg.get("slat_occlusion_launch_binding")
    if not isinstance(launch_binding, Mapping):
        raise SLatOccludedAmodalExecutionError(
            "validated parent launch binding is missing"
        )
    is_two_cohort = (
        launch_binding.get("schema_version")
        == TWO_COHORT_LAUNCH_BINDING_SCHEMA
    )
    receipt_schema = (
        TWO_COHORT_EXECUTION_RECEIPT_SCHEMA
        if is_two_cohort
        else EXECUTION_RECEIPT_SCHEMA
    )
    binding_schema = (
        TWO_COHORT_EXECUTION_BINDING_SCHEMA
        if is_two_cohort
        else EXECUTION_BINDING_SCHEMA
    )
    body = {
        "schema_version": receipt_schema,
        "profile_id": profile_ids[profile_name],
        "final_runtime_identity_sha256": launch_binding[
            "runtime_identity_sha256"
        ],
        "component_expectation_sha256": marker[
            "component_expectation_sha256"
        ],
        "final_runtime_file_sha256": marker["final_runtime_sha256"],
        "join_identity_sha256": marker["join_identity_sha256"],
        "config_sha256": launch_binding["config_sha256"],
        "semantic_topology_sha256": launch_binding[
            "semantic_topology_sha256"
        ],
        "environment_file": dict(marker["environment_file"]),
        "world_size": int(world_size),
        "physical_gpu_ids": physical_ids,
        "rank_records": rank_rows,
        "runtime": runtime,
        "training_topology": {
            "batch_size_per_gpu": int(trainer["batch_size_per_gpu"]),
            "batch_split": int(trainer["batch_split"]),
            "global_batch_size": int(trainer["batch_size_per_gpu"])
            * int(world_size),
            "mixed_precision_mode": str(trainer["mix_precision_mode"]),
            "mixed_precision_dtype": str(trainer["mix_precision_dtype"]),
        },
    }
    if is_two_cohort:
        body["launch_binding_identity_sha256"] = _require_sha256(
            launch_binding.get("identity_sha256"),
            label="live v2 launch binding",
        )
        body["conditionwise_cfg_identity"] = (
            _validate_two_cohort_cfg_identity(
                launch_binding.get("conditionwise_cfg_identity")
            )
        )
    receipt = {
        **body,
        "identity_sha256": hashlib.sha256(canonical_json_bytes(body)).hexdigest(),
    }
    payload = canonical_json_bytes(receipt)
    path = Path(cfg.output_dir) / (
        "slat_two_cohort_execution_receipt_v2.json"
        if is_two_cohort
        else "slat_occlusion_execution_receipt_v1.json"
    )
    if rank == 0:
        if path.exists() or path.is_symlink():
            snapshot = read_stable_regular_file(path)
            if snapshot.payload != payload:
                raise SLatOccludedAmodalExecutionError(
                    "existing execution receipt differs from current runtime"
                )
        else:
            atomic_write_bytes_noreplace(path, payload)
    if dist.is_initialized():
        dist.barrier()
    snapshot = read_stable_regular_file(path)
    if snapshot.payload != payload:
        raise SLatOccludedAmodalExecutionError(
            "published execution receipt differs across ranks"
        )
    binding = {
        "schema_version": binding_schema,
        "path": str(path.resolve(strict=True)),
        "size_bytes": snapshot.size_bytes,
        "file_sha256": snapshot.sha256,
        "identity_sha256": receipt["identity_sha256"],
        "profile_id": profile_ids[profile_name],
    }
    if is_two_cohort:
        binding["launch_binding_identity_sha256"] = body[
            "launch_binding_identity_sha256"
        ]
    return validate_execution_binding(
        binding,
        expected_launch_binding_identity_sha256=(
            launch_binding["identity_sha256"] if is_two_cohort else None
        ),
    )


def validate_wandb_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "schema_version",
        "entity",
        "project",
        "run_id",
        "mode",
        "config_sha256",
        "execution_receipt_sha256",
        "environment_file_sha256",
        "identity_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise SLatOccludedAmodalExecutionError("active W&B identity schema differs")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if (
        value["schema_version"] != WANDB_IDENTITY_SCHEMA
        or any(
            not isinstance(value[key], str) or not value[key]
            for key in ("entity", "project", "run_id")
        )
        or str(value["mode"]).lower() != "online"
        or claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    ):
        raise SLatOccludedAmodalExecutionError("active W&B identity differs")
    for key in (
        "config_sha256",
        "execution_receipt_sha256",
        "environment_file_sha256",
    ):
        _require_sha256(value[key], label=f"active W&B {key}")
    return dict(value)


def read_wandb_identity(output_dir: str | Path) -> dict[str, Any]:
    path = Path(output_dir) / "slat_occlusion_wandb_identity_v1.json"
    snapshot = read_stable_regular_file(path)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatOccludedAmodalExecutionError(
            "cannot parse active W&B identity"
        ) from exc
    if canonical_json_bytes(value) != snapshot.payload:
        raise SLatOccludedAmodalExecutionError(
            "active W&B identity bytes are not canonical"
        )
    return validate_wandb_identity(value)


def validate_resume_wandb_cli(
    value: Mapping[str, Any],
    *,
    entity: str,
    project: str,
    run_id: str,
    resume: str,
    use_wandb: bool,
    config_sha256: str,
    environment_file_sha256: str,
    execution_binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate native-resume CLI/run provenance before trainer creation."""

    identity = validate_wandb_identity(value)
    execution = validate_execution_binding(execution_binding)
    expected = {
        "entity": str(entity),
        "project": str(project),
        "run_id": str(run_id),
        "mode": "online",
        "config_sha256": _require_sha256(
            config_sha256, label="resume config"
        ),
        "execution_receipt_sha256": execution["file_sha256"],
        "environment_file_sha256": _require_sha256(
            environment_file_sha256, label="resume environment"
        ),
    }
    if (
        use_wandb is not True
        or str(resume) != "must"
        or execution["profile_id"] != "gpu4567_ddp_v1"
        or any(not expected[key] for key in ("entity", "project", "run_id"))
        or any(identity[key] != expected[key] for key in expected)
    ):
        raise SLatOccludedAmodalExecutionError(
            "native-resume W&B CLI/execution identity differs"
        )
    return identity


def publish_or_validate_wandb_identity(
    cfg,
    *,
    rank: int,
    wandb_run,
    execution_binding: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Seal the actual online W&B run and distribute it to every rank."""

    marker = cfg.get(CONFIG_IDENTITY_KEY, None)
    if (
        not isinstance(marker, Mapping)
        or marker.get("execution_profile") != "production"
    ):
        return None
    execution = validate_execution_binding(execution_binding)
    value = None
    if rank == 0:
        if wandb_run is None:
            raise SLatOccludedAmodalExecutionError(
                "production rank zero lacks an initialized W&B run"
            )
        body = {
            "schema_version": WANDB_IDENTITY_SCHEMA,
            "entity": str(getattr(wandb_run, "entity", "")),
            "project": str(getattr(wandb_run, "project", "")),
            "run_id": str(getattr(wandb_run, "id", "")),
            "mode": str(
                getattr(getattr(wandb_run, "settings", None), "mode", "")
            ).lower(),
            "config_sha256": cfg["slat_occlusion_launch_binding"][
                "config_sha256"
            ],
            "execution_receipt_sha256": execution["file_sha256"],
            "environment_file_sha256": marker["environment_file"]["sha256"],
        }
        value = validate_wandb_identity(
            {
                **body,
                "identity_sha256": hashlib.sha256(
                    canonical_json_bytes(body)
                ).hexdigest(),
            }
        )
        path = Path(cfg.output_dir) / "slat_occlusion_wandb_identity_v1.json"
        payload = canonical_json_bytes(value)
        if path.exists() or path.is_symlink():
            existing = read_stable_regular_file(path)
            if existing.payload != payload:
                raise SLatOccludedAmodalExecutionError(
                    "existing active W&B identity differs"
                )
        else:
            atomic_write_bytes_noreplace(path, payload)
    if dist.is_initialized():
        values = [value]
        dist.broadcast_object_list(values, src=0)
        value = values[0]
    if value is None:
        raise SLatOccludedAmodalExecutionError(
            "active W&B identity broadcast is empty"
        )
    return validate_wandb_identity(value)


__all__ = [
    "EXECUTION_BINDING_SCHEMA",
    "EXECUTION_RECEIPT_SCHEMA",
    "SLatOccludedAmodalExecutionError",
    "TWO_COHORT_EXECUTION_BINDING_SCHEMA",
    "TWO_COHORT_EXECUTION_RECEIPT_SCHEMA",
    "WANDB_IDENTITY_SCHEMA",
    "publish_or_validate_execution_receipt",
    "publish_or_validate_wandb_identity",
    "read_wandb_identity",
    "validate_execution_binding",
    "validate_resume_wandb_cli",
    "validate_wandb_identity",
]
