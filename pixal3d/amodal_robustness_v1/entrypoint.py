"""Fresh-process entrypoint for the isolated amodal-robustness successor."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ENV_PREFIX = "PIXAL3D_AMODAL_ROBUSTNESS_V1_"
CONFIG_SCHEMA = "pixal3d_amodal_robustness_training_config_v1"
COMOB_RUNTIME_PROFILE_UPDATE_ENV = (
    "PIXAL3D_COMOB_ALLOW_RUNTIME_PROFILE_UPDATE"
)


class AmodalRobustnessEntrypointError(RuntimeError):
    """Raised before legacy factories consume an invalid successor recipe."""


def register_runtime() -> None:
    """Register only new names inside every fresh torchrun child."""
    from pixal3d import datasets, models, trainers
    from .datasets import (
        AmodalRobustFixedGridDataset,
        AmodalRobustSLatTwoCohortDataset,
        AmodalRobustTrustedV3Dataset,
    )
    from pixal3d.datasets.comob_stage2_slat import (
        ComobTwoStageSLatDataset,
    )
    from .models import (
        AmodalRobustElasticSLatFlowModel,
        AmodalRobustSLatFlowModel,
        AmodalRobustSparseStructureFlowModel,
    )
    from .trainers import (
        AmodalRobustSLatFlowMatchingCFGTrainer,
        AmodalRobustSSFlowMatchingCFGTrainer,
        ComobSLatStage1FlowMatchingCFGTrainer,
    )
    from .checkpoint_semantics import install_successor_checkpoint_semantics

    additions = (
        (datasets, "AmodalRobustFixedGridDataset", AmodalRobustFixedGridDataset),
        (datasets, "AmodalRobustSLatTwoCohortDataset", AmodalRobustSLatTwoCohortDataset),
        (datasets, "AmodalRobustTrustedV3Dataset", AmodalRobustTrustedV3Dataset),
        (datasets, "ComobTwoStageSLatDataset", ComobTwoStageSLatDataset),
        (models, "AmodalRobustSparseStructureFlowModel", AmodalRobustSparseStructureFlowModel),
        (models, "AmodalRobustSLatFlowModel", AmodalRobustSLatFlowModel),
        (models, "AmodalRobustElasticSLatFlowModel", AmodalRobustElasticSLatFlowModel),
        (trainers, "AmodalRobustSSFlowMatchingCFGTrainer", AmodalRobustSSFlowMatchingCFGTrainer),
        (trainers, "AmodalRobustSLatFlowMatchingCFGTrainer", AmodalRobustSLatFlowMatchingCFGTrainer),
        (trainers, "ComobSLatStage1FlowMatchingCFGTrainer", ComobSLatStage1FlowMatchingCFGTrainer),
    )
    for namespace, name, value in additions:
        if name in vars(namespace):
            raise AmodalRobustnessEntrypointError(
                f"refusing to replace existing runtime registration: {name}"
            )
        setattr(namespace, name, value)
    install_successor_checkpoint_semantics()


def _required(name: str) -> str:
    value = os.environ.get(ENV_PREFIX + name)
    if value is None:
        raise AmodalRobustnessEntrypointError(
            f"successor worker environment is absent: {name}"
        )
    return value


def _config_transport_environment(payload: bytes, config_path: Path) -> dict[str, str]:
    """Keep large multi-corpus configs below exec's per-environment-string limit.

    Small/legacy recipes retain the inline protocol. Large recipes travel by
    their attempt-local file path, with the same exact payload SHA checked by
    every rank before any model or dataset is created.
    """
    encoded = base64.b64encode(payload).decode("ascii")
    result = {ENV_PREFIX + "CONFIG_SHA256": hashlib.sha256(payload).hexdigest()}
    if len(encoded) <= 64 * 1024:
        result[ENV_PREFIX + "CONFIG_B64"] = encoded
    else:
        result[ENV_PREFIX + "CONFIG_PATH"] = str(config_path.resolve(strict=True))
    return result


def _decode_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    config_path = os.environ.get(ENV_PREFIX + "CONFIG_PATH")
    if config_path is not None:
        try:
            payload = Path(config_path).read_bytes()
        except OSError as exc:
            raise AmodalRobustnessEntrypointError(
                "successor config file cannot be read"
            ) from exc
    else:
        payload = base64.b64decode(_required("CONFIG_B64"), validate=True)
    if hashlib.sha256(payload).hexdigest() != _required("CONFIG_SHA256"):
        raise AmodalRobustnessEntrypointError("successor config payload differs")
    try:
        config = json.loads(payload.decode("utf-8"))
        options = json.loads(_required("OPTIONS_JSON"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AmodalRobustnessEntrypointError(
            "successor worker payload cannot decode"
        ) from exc
    marker = config.get("_amodal_robustness_v1")
    if not isinstance(marker, dict) or marker.get("schema_version") != CONFIG_SCHEMA:
        raise AmodalRobustnessEntrypointError("successor config marker differs")
    if not isinstance(options, dict):
        raise AmodalRobustnessEntrypointError("successor options are malformed")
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
        raise AmodalRobustnessEntrypointError("torchrun rank topology differs")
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
            "master_port": os.environ.get("MASTER_PORT", "12666"),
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


def _is_comob_slat_recipe(value: object) -> bool:
    """Recognize the two CoMoB recipes without admitting unrelated trainers."""
    if not isinstance(value, dict):
        return False
    marker = value.get("_comob_slat_two_stage_v1")
    trainer = value.get("trainer")
    if not isinstance(marker, dict) or not isinstance(trainer, dict):
        return False
    return (marker.get("stage"), trainer.get("name")) in (
        (1, "ComobSLatStage1FlowMatchingCFGTrainer"),
        (2, "AmodalRobustSLatFlowMatchingCFGTrainer"),
    )


def _comob_models_profile_projection(value: object) -> object | None:
    """Checkpoint recomputation is an execution choice, not a weight shape."""
    if not isinstance(value, dict):
        return None
    projected = copy.deepcopy(value)
    denoiser = projected.get("denoiser")
    args = denoiser.get("args") if isinstance(denoiser, dict) else None
    if not isinstance(args, dict) or type(args.get("use_checkpoint")) is not bool:
        return None
    args["use_checkpoint"] = "<runtime-profile>"
    return projected


def _comob_trainer_profile_projection(value: object) -> object | None:
    """Exclude hardware-specific fields when comparing ComOb configurations."""

    if not isinstance(value, dict):
        return None
    projected = copy.deepcopy(value)
    args = projected.get("args")
    if not isinstance(args, dict):
        return None
    for name in ("batch_size_per_gpu", "batch_split", "num_workers"):
        if name not in args:
            return None
        args[name] = "<runtime-profile>"
    elastic = args.get("elastic")
    if (
        not isinstance(elastic, dict)
        or elastic.get("name") != "LinearMemoryController"
        or not isinstance(elastic.get("args"), dict)
        or "update_every" not in elastic["args"]
    ):
        return None
    elastic["args"]["update_every"] = "<runtime-profile>"
    return projected


def _comob_config_profile_projection(value: object) -> object | None:
    """One execution-only equivalence policy for launcher and worker."""
    if not _is_comob_slat_recipe(value):
        return None
    projected = copy.deepcopy(value)
    trainer = _comob_trainer_profile_projection(projected.get("trainer"))
    models = _comob_models_profile_projection(projected.get("models"))
    if trainer is None or models is None:
        return None
    projected["trainer"] = trainer
    projected["models"] = models
    return projected


def _replace_resolved_atomic(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.profile-{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_resolved(
    cfg, config: dict[str, Any] | None = None
) -> Path:
    """Publish the exact recipe consumed by W&B and checkpoint receipts.

    CoMoB may also change execution profile, but canonical bytes remain intact
    for existing checkpoint receipts. Scientific model/trainer fields stay bound.
    """
    payload = (
        json.dumps(cfg.__dict__, indent=2, default=str, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    path = Path(cfg.output_dir) / "config_resolved.json"
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AmodalRobustnessEntrypointError(
                "existing resolved successor recipe cannot decode"
            ) from exc
        current = dict(cfg.__dict__)
        if _is_comob_slat_recipe(current):
            stable = (
                "dataset",
                "data_dir",
                "_amodal_robustness_v1",
                "_comob_slat_two_stage_v1",
                "_comob_ablation_v1",
            )
            previous_trainer = _comob_trainer_profile_projection(
                previous.get("trainer")
            )
            current_trainer = _comob_trainer_profile_projection(
                current.get("trainer")
            )
            previous_models = _comob_models_profile_projection(previous.get("models"))
            current_models = _comob_models_profile_projection(current.get("models"))
            if (
                not _is_comob_slat_recipe(previous)
                or previous_models is None
                or current_models is None
                or previous_models != current_models
                or previous_trainer is None
                or current_trainer is None
                or previous_trainer != current_trainer
                or any(
                    previous.get(name) != current.get(name)
                    for name in stable
                )
            ):
                raise AmodalRobustnessEntrypointError(
                    "existing CoMoB recipe differs in scientific fields"
                )
            runtime_changed = (
                previous.get("trainer") != current.get("trainer")
                or previous.get("models") != current.get("models")
                or previous.get("num_gpus") != current.get("num_gpus")
            )
            if runtime_changed:
                if os.environ.get(COMOB_RUNTIME_PROFILE_UPDATE_ENV) != "1":
                    raise AmodalRobustnessEntrypointError(
                        "CoMoB runtime-profile update lacks the handoff guard"
                    )
                print(
                    "[COMOB-RUNTIME-PROFILE] accepted execution-only change; "
                    "preserved canonical config_resolved.json"
                )
        else:
            stable = ("models", "trainer", "dataset", "data_dir", "load_dir")
            if any(previous.get(name) != current.get(name) for name in stable):
                raise AmodalRobustnessEntrypointError(
                    "existing resolved successor recipe differs in scientific fields"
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
        resolved = _publish_resolved(cfg, config)
        print(f"[AMODAL-ROBUSTNESS-V1] resolved config: {resolved}")
    legacy_train.main(local_rank, cfg)


if __name__ == "__main__":
    main()


__all__ = ["CONFIG_SCHEMA", "main", "register_runtime"]
