"""Canonical trusted-v3 GPU ownership gates and launch receipts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping

import torch
import torch.distributed as dist

from .contract import (
    BEHAVIOR,
    TrustedV3ContractError,
    canonical_line,
    require_free_space,
    validate_artifact,
    with_self_digest,
)
from .path_io import (
    atomic_write_bytes_noreplace_secure,
    ensure_real_directory,
    ensure_real_subdirectory,
)


GPU_MAP = {
    int(row["physical_gpu_id"]): {
        "uuid": str(row["uuid"]),
        "pci_bus_id": str(row["pci_bus_id"]),
    }
    for row in BEHAVIOR["profiles"]["gpu_map"]
}

_ENV_PREFIX = "PIXAL3D_TRUSTED_V3_"


def _run_nvidia_smi(arguments: list[str]) -> list[str]:
    completed = subprocess.run(
        ["nvidia-smi", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def query_gpu_state() -> dict[int, dict[str, Any]]:
    """Return physical identity and compute PID sets without CUDA mutation."""
    rows: dict[int, dict[str, Any]] = {}
    for line in _run_nvidia_smi([
        "--query-gpu=index,uuid,pci.bus_id",
        "--format=csv,noheader,nounits",
    ]):
        index_text, uuid, bus = [part.strip() for part in line.split(",")]
        index = int(index_text)
        rows[index] = {
            "uuid": uuid,
            "pci_bus_id": bus.upper(),
            "compute_pids": [],
        }
    try:
        process_lines = _run_nvidia_smi([
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ])
    except subprocess.CalledProcessError as exc:
        if exc.stdout.strip() or exc.stderr.strip():
            raise
        process_lines = []
    by_uuid = {row["uuid"]: row for row in rows.values()}
    for line in process_lines:
        uuid, pid_text = [part.strip() for part in line.split(",")]
        if uuid not in by_uuid or not pid_text.isdigit():
            raise TrustedV3ContractError("nvidia-smi compute row differs")
        by_uuid[uuid]["compute_pids"].append(int(pid_text))
    for row in rows.values():
        row["compute_pids"] = sorted(set(row["compute_pids"]))
    return rows


def preflight_gpu_ownership(
    *,
    profile: str,
    physical_gpu: int | None,
) -> dict[int, list[int]]:
    state = query_gpu_state()
    if profile == "smoke" and physical_gpu not in GPU_MAP:
        raise TrustedV3ContractError("trusted smoke physical GPU differs")
    selected = sorted(GPU_MAP)
    result = {}
    for gpu in selected:
        if gpu not in GPU_MAP or gpu not in state:
            raise TrustedV3ContractError(f"trusted physical GPU is absent: {gpu}")
        expected = GPU_MAP[gpu]
        observed = state[gpu]
        if (
            observed["uuid"] != expected["uuid"]
            or observed["pci_bus_id"].upper() != expected["pci_bus_id"]
        ):
            raise TrustedV3ContractError(f"trusted physical GPU identity differs: {gpu}")
        pids = list(observed["compute_pids"])
        if pids:
            raise TrustedV3ContractError(
                f"trusted physical GPU {gpu} is busy: {pids}"
            )
        result[gpu] = pids
    return result


def install_launch_environment(
    *,
    profile: str,
    config_sha256: str,
    output_dir: str | Path,
    physical_gpu: int | None,
    preflight_pids: Mapping[int, list[int]],
    max_optimizer_steps: int | None,
) -> None:
    values = {
        "PROFILE": profile,
        "CONFIG_SHA256": config_sha256,
        "OUTPUT_DIR": str(Path(output_dir)),
        "PHYSICAL_GPU": "" if physical_gpu is None else str(physical_gpu),
        "PREFLIGHT_PIDS": json.dumps(
            {str(key): value for key, value in preflight_pids.items()},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "MAX_OPTIMIZER_STEPS": (
            "" if max_optimizer_steps is None else str(max_optimizer_steps)
        ),
    }
    for suffix, value in values.items():
        os.environ[_ENV_PREFIX + suffix] = value
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"


def _activate_cuda_pid_visibility(local_ordinal: int) -> torch.Tensor:
    """Create the minimal context needed for NVML to report this worker PID."""
    try:
        probe = torch.empty(1, dtype=torch.uint8, device=f"cuda:{local_ordinal}")
        torch.cuda.synchronize(local_ordinal)
        return probe
    except Exception as exc:
        raise TrustedV3ContractError(
            "trusted CUDA ownership probe failed"
        ) from exc


def _required_environment(name: str) -> str:
    value = os.environ.get(_ENV_PREFIX + name)
    if value is None:
        raise TrustedV3ContractError(f"trusted launch environment is absent: {name}")
    return value


def validate_and_publish_post_init(
    *,
    profile: str,
    index_identity_sha256: str,
) -> dict[str, Any]:
    """Cross-check rank/GPU/PID ownership and publish only after convergence."""
    if _required_environment("PROFILE") != profile:
        raise TrustedV3ContractError("launch profile environment differs")
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    expected_world = 1 if profile == "smoke" else 4
    if world_size != expected_world:
        raise TrustedV3ContractError("trusted launch world size differs")
    physical_gpu = (
        int(_required_environment("PHYSICAL_GPU"))
        if profile == "smoke"
        else 4 + rank
    )
    expected_visible = str(physical_gpu) if profile == "smoke" else "4,5,6,7"
    if cuda_visible != expected_visible:
        raise TrustedV3ContractError("CUDA_VISIBLE_DEVICES differs post-init")
    local_ordinal = 0 if profile == "smoke" else rank
    if torch.cuda.current_device() != local_ordinal:
        raise TrustedV3ContractError("local CUDA ordinal differs")

    ownership_probe = _activate_cuda_pid_visibility(local_ordinal)
    if dist.is_initialized():
        dist.barrier()
    state = query_gpu_state()
    observed = state.get(physical_gpu)
    expected = GPU_MAP[physical_gpu]
    pid = os.getpid()
    if observed is None or (
        observed["uuid"] != expected["uuid"]
        or observed["pci_bus_id"].upper() != expected["pci_bus_id"]
        or observed["compute_pids"] != [pid]
    ):
        raise TrustedV3ContractError("post-init GPU identity/PID ownership differs")
    local = {
        "rank": rank,
        "physical_gpu_id": physical_gpu,
        "pid": pid,
        "compute_pids": list(observed["compute_pids"]),
    }
    gathered = [None for _ in range(world_size)]
    if dist.is_initialized():
        dist.all_gather_object(gathered, local)
    else:
        gathered[0] = local
    if sorted(int(row["rank"]) for row in gathered) != list(range(world_size)):
        raise TrustedV3ContractError("post-init rank coverage differs")
    for row in gathered:
        mapped_gpu = physical_gpu if profile == "smoke" else 4 + int(row["rank"])
        if (
            int(row["physical_gpu_id"]) != mapped_gpu
            or row["compute_pids"] != [int(row["pid"])]
            or state[mapped_gpu]["compute_pids"] != [int(row["pid"])]
        ):
            raise TrustedV3ContractError("post-init cross-rank PID mapping differs")

    preflight = json.loads(_required_environment("PREFLIGHT_PIDS"))
    if (
        not isinstance(preflight, dict)
        or set(preflight) != {str(gpu) for gpu in sorted(GPU_MAP)}
        or any(preflight[str(gpu)] != [] for gpu in sorted(GPU_MAP))
    ):
        raise TrustedV3ContractError("trusted preflight GPU coverage differs")
    max_text = _required_environment("MAX_OPTIMIZER_STEPS")
    receipt = {
        "schema_version": "pixal3d_slat_trusted_launch_receipt_v3",
        "profile": profile,
        "cuda_visible_devices": cuda_visible,
        "world_size": world_size,
        "rank": rank,
        "local_cuda_ordinal": local_ordinal,
        "physical_gpu_id": physical_gpu,
        "uuid": expected["uuid"],
        "pci_bus_id": expected["pci_bus_id"],
        "pid": pid,
        "preflight_compute_pids": list(preflight[str(physical_gpu)]),
        "post_init_compute_pids": list(observed["compute_pids"]),
        "synthetic_invalid": profile == "smoke",
        "max_optimizer_steps": None if not max_text else int(max_text),
        "index_identity_sha256": index_identity_sha256,
        "config_sha256": _required_environment("CONFIG_SHA256"),
    }
    receipt = with_self_digest("launch_receipt", receipt, "identity_sha256")
    receipt = validate_artifact("launch_receipt", receipt)

    receipts = [None for _ in range(world_size)]
    if dist.is_initialized():
        dist.all_gather_object(receipts, receipt)
    else:
        receipts[0] = receipt
    if rank == 0:
        run_root = ensure_real_directory(_required_environment("OUTPUT_DIR"))
        require_free_space(run_root)
        output = ensure_real_subdirectory(run_root, "trusted_v3_launch_receipts")
        for item in receipts:
            item = validate_artifact("launch_receipt", item)
            item_rank = int(item["rank"])
            item_pid = int(item["pid"])
            path = output / f"rank-{item_rank:04d}-pid-{item_pid:010d}.json"
            atomic_write_bytes_noreplace_secure(path, canonical_line(item))
    del ownership_probe
    return receipt


__all__ = [
    "GPU_MAP",
    "install_launch_environment",
    "preflight_gpu_ownership",
    "query_gpu_state",
    "validate_and_publish_post_init",
]
