"""Fresh-process entrypoint for exact-depth/floor V1 training."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ENV_PREFIX = "PIXAL3D_EXACT_DEPTH_FLOOR_V1_"
CONFIG_SCHEMA = "pixal3d_exact_depth_floor_training_config_v1"


class ExactDepthFloorEntrypointError(RuntimeError):
    """Raised before legacy factories consume an invalid successor recipe."""


def register_runtime() -> None:
    """Register predecessor support, then the exact-depth/floor SS names."""
    from pixal3d import datasets, models, trainers
    from pixal3d.amodal_robustness_v1.entrypoint import (
        register_runtime as register_amodal_runtime,
    )
    from .datasets import ExactDepthFloorFixedGridDataset
    from pixal3d.datasets.exact_depth_floor_sidecar import (
        ExactDepthFloorSidecarFixedGridDataset,
    )
    from .models import ExactDepthFloorSparseStructureFlowModel
    from .trainers import ExactDepthFloorSSFlowMatchingCFGTrainer

    register_amodal_runtime()
    additions = (
        (datasets, "ExactDepthFloorFixedGridDataset", ExactDepthFloorFixedGridDataset),
        (
            datasets,
            "ExactDepthFloorSidecarFixedGridDataset",
            ExactDepthFloorSidecarFixedGridDataset,
        ),
        (
            models,
            "ExactDepthFloorSparseStructureFlowModel",
            ExactDepthFloorSparseStructureFlowModel,
        ),
        (
            trainers,
            "ExactDepthFloorSSFlowMatchingCFGTrainer",
            ExactDepthFloorSSFlowMatchingCFGTrainer,
        ),
    )
    for namespace, name, value in additions:
        if name in vars(namespace):
            raise ExactDepthFloorEntrypointError(
                f"refusing to replace runtime registration: {name}"
            )
        setattr(namespace, name, value)


def _required(name: str) -> str:
    value = os.environ.get(ENV_PREFIX + name)
    if value is None:
        raise ExactDepthFloorEntrypointError(
            f"successor worker environment is absent: {name}"
        )
    return value


def _decode_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    payload = base64.b64decode(_required("CONFIG_B64"), validate=True)
    if hashlib.sha256(payload).hexdigest() != _required("CONFIG_SHA256"):
        raise ExactDepthFloorEntrypointError("successor config payload differs")
    try:
        config = json.loads(payload.decode("utf-8"))
        options = json.loads(_required("OPTIONS_JSON"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExactDepthFloorEntrypointError(
            "successor worker payload cannot decode"
        ) from exc
    marker = config.get("_exact_depth_floor_v1")
    if not isinstance(marker, dict) or marker.get("schema_version") != CONFIG_SCHEMA:
        raise ExactDepthFloorEntrypointError("successor config marker differs")
    if not isinstance(options, dict):
        raise ExactDepthFloorEntrypointError("successor options are malformed")
    return config, options


def _build_cfg(config: dict[str, Any], options: dict[str, Any]):
    from easydict import EasyDict as edict
    import train as legacy_train
    from pixal3d.modules.spatial_control.config import (
        resolve_and_inject_training_conditioning,
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != int(options["num_gpus"]) or not 0 <= local_rank < world_size:
        raise ExactDepthFloorEntrypointError("torchrun rank topology differs")
    cfg = edict(
        {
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
            "master_port": os.environ.get("MASTER_PORT", "12686"),
            "use_wandb": bool(options["use_wandb"]),
            "wandb_project": str(options["wandb_project"]),
            "wandb_entity": str(options["wandb_entity"]),
            "wandb_name": str(options["wandb_name"]),
            "wandb_id": str(options["wandb_id"]),
            "wandb_resume": str(options["wandb_resume"]),
        }
    )
    cfg.update(config)
    resolve_and_inject_training_conditioning(cfg)
    cfg = legacy_train.find_ckpt(cfg)
    return legacy_train, cfg, local_rank


def _publish_resolved(cfg) -> Path:
    payload = (
        json.dumps(cfg.__dict__, indent=2, default=str, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    path = Path(cfg.output_dir) / "config_resolved.json"
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExactDepthFloorEntrypointError(
                "existing resolved config cannot decode"
            ) from exc
        current = dict(cfg.__dict__)
        stable = ("models", "trainer", "dataset", "data_dir", "load_dir")
        if any(previous.get(name) != current.get(name) for name in stable):
            raise ExactDepthFloorEntrypointError(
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
        print(f"[EXACT-DEPTH-FLOOR-V1] resolved config: {_publish_resolved(cfg)}")
    legacy_train.main(local_rank, cfg)


if __name__ == "__main__":
    main()


__all__ = ["CONFIG_SCHEMA", "ENV_PREFIX", "main", "register_runtime"]
