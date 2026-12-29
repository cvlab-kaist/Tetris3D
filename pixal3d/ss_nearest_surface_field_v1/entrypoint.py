"""Fresh-process registration boundary for the nearest-surface successor."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ENV_PREFIX = "PIXAL3D_SS_NEAREST_SURFACE_V1_"
CONFIG_SCHEMA = "pixal3d_ss_nearest_surface_training_config_v1"


class SSNearestSurfaceEntrypointError(RuntimeError):
    """Raised before legacy factories consume a malformed recipe."""


def register_runtime() -> None:
    from pixal3d import datasets, models, trainers
    from pixal3d.exact_depth_floor_v1.entrypoint import (
        register_runtime as register_exact_runtime,
    )
    from .datasets import (
        ComobStage2NearestSurfaceFieldOnlySparseStructureDataset,
        ComobStage2NearestSurfaceFieldSparseStructureDataset,
        ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset,
        ComobTwoStageNearestSurfaceFieldSparseStructureDataset,
    )
    from .models import (
        SSNearestSurfaceFieldOnlySparseStructureFlowModel,
        SSNearestSurfaceFieldSparseStructureFlowModel,
    )
    from .multicorpus import (
        ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset,
        ComobMultiCorpusNearestSurfaceFieldSparseStructureDataset,
    )
    from .trainers import (
        SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer,
        SSNearestSurfaceFieldSSFlowMatchingCFGTrainer,
    )

    register_exact_runtime()
    additions = (
        (
            datasets,
            "ComobStage2NearestSurfaceFieldOnlySparseStructureDataset",
            ComobStage2NearestSurfaceFieldOnlySparseStructureDataset,
        ),
        (
            datasets,
            "ComobStage2NearestSurfaceFieldSparseStructureDataset",
            ComobStage2NearestSurfaceFieldSparseStructureDataset,
        ),
        (
            datasets,
            "ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset",
            ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset,
        ),
        (
            datasets,
            "ComobTwoStageNearestSurfaceFieldSparseStructureDataset",
            ComobTwoStageNearestSurfaceFieldSparseStructureDataset,
        ),
        (
            datasets,
            "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset",
            ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset,
        ),
        (
            datasets,
            "ComobMultiCorpusNearestSurfaceFieldSparseStructureDataset",
            ComobMultiCorpusNearestSurfaceFieldSparseStructureDataset,
        ),
        (
            models,
            "SSNearestSurfaceFieldOnlySparseStructureFlowModel",
            SSNearestSurfaceFieldOnlySparseStructureFlowModel,
        ),
        (
            models,
            "SSNearestSurfaceFieldSparseStructureFlowModel",
            SSNearestSurfaceFieldSparseStructureFlowModel,
        ),
        (
            trainers,
            "SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer",
            SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer,
        ),
        (
            trainers,
            "SSNearestSurfaceFieldSSFlowMatchingCFGTrainer",
            SSNearestSurfaceFieldSSFlowMatchingCFGTrainer,
        ),
    )
    for namespace, name, value in additions:
        if name in vars(namespace):
            raise SSNearestSurfaceEntrypointError(
                f"refusing to replace runtime registration: {name}"
            )
        setattr(namespace, name, value)


def _required(name: str) -> str:
    value = os.environ.get(ENV_PREFIX + name)
    if value is None:
        raise SSNearestSurfaceEntrypointError(
            f"nearest-surface worker environment is absent: {name}"
        )
    return value


def _decode_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    config_path = os.environ.get(ENV_PREFIX + "CONFIG_PATH")
    if config_path is None:
        payload = base64.b64decode(_required("CONFIG_B64"), validate=True)
    else:
        try:
            payload = Path(config_path).read_bytes()
        except OSError as exc:
            raise SSNearestSurfaceEntrypointError(
                f"nearest-surface config snapshot cannot be read: {config_path}"
            ) from exc
    if hashlib.sha256(payload).hexdigest() != _required("CONFIG_SHA256"):
        raise SSNearestSurfaceEntrypointError(
            "nearest-surface config payload differs"
        )
    try:
        config = json.loads(payload.decode("utf-8"))
        options = json.loads(_required("OPTIONS_JSON"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SSNearestSurfaceEntrypointError(
            "nearest-surface worker payload cannot decode"
        ) from exc
    marker = config.get("_ss_nearest_surface_field_v1")
    if not isinstance(marker, dict) or marker.get("schema_version") != CONFIG_SCHEMA:
        raise SSNearestSurfaceEntrypointError(
            "nearest-surface config marker differs"
        )
    if not isinstance(options, dict):
        raise SSNearestSurfaceEntrypointError(
            "nearest-surface options are malformed"
        )
    return config, options


def _config_with_runtime_options(
    config: dict[str, Any], runtime_options: dict[str, Any]
):
    """Return a recipe whose launch-time paths override parent provenance."""
    from easydict import EasyDict as edict

    cfg = edict(config)
    cfg.update(runtime_options)
    return cfg


def _build_cfg(config: dict[str, Any], options: dict[str, Any]):
    import train as legacy_train
    from pixal3d.modules.spatial_control.config import (
        resolve_and_inject_training_conditioning,
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != int(options["num_gpus"]) or not 0 <= local_rank < world_size:
        raise SSNearestSurfaceEntrypointError("torchrun rank topology differs")
    runtime_options = {
        "config": str(options["config"]),
        "output_dir": str(options["output_dir"]),
        "load_dir": str(options["load_dir"]),
        "ckpt": str(options["ckpt"]),
        "data_dir": str(options["data_dir"]),
        "auto_retry": 0,
        "tryrun": bool(options["tryrun"]),
        "profile": False,
        "num_nodes": 1,
        "node_rank": 0,
        "num_gpus": world_size,
        "master_addr": os.environ.get("MASTER_ADDR", "127.0.0.1"),
        "master_port": os.environ.get("MASTER_PORT", "12741"),
        "use_wandb": bool(options["use_wandb"]),
        "wandb_project": str(options["wandb_project"]),
        "wandb_entity": str(options["wandb_entity"]),
        "wandb_name": str(options["wandb_name"]),
        "wandb_id": str(options["wandb_id"]),
        "wandb_resume": str(options["wandb_resume"]),
    }
    cfg = _config_with_runtime_options(config, runtime_options)
    resolve_and_inject_training_conditioning(cfg)
    cfg = legacy_train.find_ckpt(cfg)
    return legacy_train, cfg, local_rank


def _publish_resolved(cfg) -> Path:
    payload = (
        json.dumps(cfg.__dict__, indent=2, default=str, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    path = Path(cfg.output_dir) / "config_resolved.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        current = dict(cfg.__dict__)
        stable = ("models", "trainer", "dataset", "data_dir", "load_dir")
        if any(previous.get(name) != current.get(name) for name in stable):
            raise SSNearestSurfaceEntrypointError(
                "existing resolved config differs in scientific fields"
            )
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    return path


def main() -> None:
    register_runtime()
    config, options = _decode_inputs()
    legacy_train, cfg, local_rank = _build_cfg(config, options)
    if local_rank == 0:
        print(
            "[SS-NEAREST-SURFACE] resolved config: "
            f"{_publish_resolved(cfg)}",
            flush=True,
        )
    legacy_train.main(local_rank, cfg)


if __name__ == "__main__":
    main()


__all__ = ["CONFIG_SCHEMA", "ENV_PREFIX", "main", "register_runtime"]
