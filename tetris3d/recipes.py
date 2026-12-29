"""Resolve a public SS or Shape-SLat recipe into trainer and dataset arguments."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from tetris3d.corpora import load_descriptor

MODELS = {
    ("SS", 1): "SSNearestSurfaceFieldOnlySparseStructureFlowModel",
    ("SS", 2): "LateConditioningSSFlowModel",
    ("Shape-SLat", 1): "AmodalRobustElasticSLatFlowModel",
    ("Shape-SLat", 2): "AmodalRobustElasticSLatFlowModel",
}


def read_recipe(path: Path) -> dict:
    """Check the fixed input schedules and the stage-specific model topology."""
    recipe = json.loads(path.read_text())
    model, stage = recipe["model"], recipe["stage"]
    if recipe["denoiser"]["name"] != MODELS.get((model, stage)):
        raise ValueError("Invalid model or stage")
    variants = [1, 0, 0] if stage == 1 else [0.25, 0.25, 0.5]
    if recipe["data"]["input_fractions"] != dict(zip(("complete", "synthetic", "natural"), variants)):
        raise ValueError("The selected dataset requires the stage-specific input fractions")
    if recipe["dataset_args"]["input_variant_recipe"] != ("stage1_complete" if stage == 1 else "stage2_25_25_50"):
        raise ValueError("Input recipe does not match the training stage")
    if model == "SS" and stage == 2:
        data = recipe["data"]
        if data["corpus_fractions"] != {"comob": 0.5, "3d_front": 0.25, "legacy": 0.25}:
            raise ValueError("Ordered training requires a 4:2:2 corpus mix")
        if data["context"] != "previous_objects_only" or not data["encode_latents_online"]:
            raise ValueError("Ordered training requires previous objects and online latents")
        if recipe["training"]["global_batch_size"] % 8:
            raise ValueError("Ordered training requires complete groups of eight samples")
    initialization = recipe["initialization"]
    if initialization["weights"] != "raw" or not initialization["model_only"]:
        raise ValueError("Stages start from raw model weights with a fresh optimizer")
    attention = recipe["denoiser"]["args"]["amodal_completion_attention"]
    if attention["enabled"] != (stage == 2):
        raise ValueError("Only Stage 2 uses amodal completion attention")
    return recipe


def build_config(recipe: dict, data: Path, *, world_size: int, micro: int, workers: int,
                 check: bool = False, resume: bool = False) -> dict:
    """Bind paths relative to the descriptor and split the global batch across ranks."""
    from pixal3d.icon3d_runtime.config import relocate_ss_dino

    model, stage = recipe["model"], recipe["stage"]
    schedule = recipe["training"]
    total = schedule["global_batch_size"]
    if min(micro, world_size, total) < 1 or workers < 0 or total % (world_size * micro):
        raise ValueError("Global batch must be divisible by world size times microbatch")
    per_rank = total // world_size
    data = data.resolve(strict=True)
    descriptor = json.loads(data.read_text())
    paths = descriptor.pop("assets", {})
    root, corpora = load_descriptor(data, descriptor=descriptor)

    def asset(key, *, prefix=False):
        if not paths.get(key):
            raise ValueError(f"Specify assets.{key} in {data}")
        path = (data.parent / Path(paths[key]).expanduser()).resolve(strict=not prefix)
        return str(path)

    dino = asset("dino")
    denoiser = deepcopy(recipe["denoiser"])
    denoiser["args"]["use_checkpoint"] = schedule["gradient_checkpointing"]
    trainer = deepcopy(recipe["trainer_args"])
    trainer.update(
        max_steps=schedule["max_steps"], batch_size_per_gpu=per_rank,
        batch_split=per_rank // micro, num_workers=workers, optimizer=schedule["optimizer"],
        lr_scheduler=schedule.get("lr_scheduler"), ema_rate=schedule["ema_rate"],
        i_save=schedule["save_every"], checkpoint_keep_last=schedule["keep_last"],
        p_uncond=recipe["conditioning"]["unconditional_probability"],
    )
    if not (check or resume):
        source = Path(asset(recipe["initialization"]["source"]))
        if not source.is_file() or "ema" in source.name.lower():
            raise ValueError(f"Expected a raw checkpoint file at {source}")
        trainer["finetune_ckpt"] = {"denoiser": str(source)}
    if stage == 2 or model == "SS":
        trainer["successor_warmstart"] = {
            "mode": "strict_raw_successor_v1" if stage == 2 else "released_proj_to_spatial_successor_v1",
            "checkpoint_kind": "raw", "expected_source_sha256": None,
        }
    child = deepcopy(recipe["dataset_args"])
    cfg = {
        "models": {"denoiser": denoiser},
        "dataset": {"args": {"corpora": corpora, "child_args": child}},
        "trainer": {"args": trainer}, "data_dir": str(root),
    }
    if model == "SS":
        trainer["image_cond_model"] = deepcopy(trainer["conditioning"]["image_cond_model"])
        relocate_ss_dino(cfg, child, Path(dino))
        cfg["trainer"]["name"] = "SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer"
        cfg["dataset"]["name"] = "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset"
        if stage == 2:
            cfg = ordered_config(cfg, recipe, asset("ss_encoder", prefix=True), asset("ordered_index"))
    else:
        from pixal3d.inference.dino_features import validate_local_dino_snapshot

        validate_local_dino_snapshot(Path(dino))
        child["online_dino_runtime_identity"] = {
            "schema_version": "comob-portable-dino-stat-v1", "snapshot": dino,
        }
        trainer["image_cond_model"]["args"]["dino_snapshot"] = dino
        trainer["image_cond_model"]["args"]["naf_target_size"] = recipe["conditioning"]["naf_target_size"]
        cfg["dataset"]["name"] = "ComobMultiCorpusSLatDataset"
        cfg["trainer"]["name"] = (
            "ShapeStage1Trainer" if stage == 1 else "AmodalRobustSLatFlowMatchingCFGTrainer"
        )
    return cfg


def ordered_config(cfg: dict, recipe: dict, encoder: str, index: str) -> dict:
    """Use the same online encoder, crop policy and previous-object sampler as SS training."""
    from pixal3d.ss_interaction_crop_v2.entrypoint import materialize_config
    from pixal3d.ss_nearest_surface_field_v1.entrypoint import CONFIG_SCHEMA
    from pixal3d.tetris_crop_runtime.config import (
        TRAINER, configure_depth_evidence, configure_depth_perturbation,
    )

    aug = recipe["augmentation"]
    cfg["_ss_nearest_surface_field_v1"] = {"schema_version": CONFIG_SCHEMA}
    model = cfg["models"]["denoiser"]
    cfg["models"]["denoiser"] = dict(model, name=MODELS[("SS", 1)])
    cfg = materialize_config(cfg, dict(aug["crop"], encoder=encoder))
    cfg["models"]["denoiser"] = model
    cfg = configure_depth_evidence(cfg, aug["depth"])
    cfg = configure_depth_perturbation(cfg, aug["depth_position"])
    if not aug["depth"]["enabled"]:
        from pixal3d.tetris_crop_runtime.config import DEPTH_DATASET
        cfg["dataset"]["name"] = DEPTH_DATASET
        cfg["dataset"]["args"]["child_args"]["depth_evidence_augmentation"] = aug["depth"]
    args = cfg["dataset"]["args"]
    args.update(ordered_index=index, nearby=recipe["data"]["room_neighbors"],
                corpus_repeats={c["name"]: 1 for c in args["corpora"]})
    cfg["trainer"]["name"] = TRAINER
    cfg["trainer"]["args"].update(
        icon3d_finetune_lr=recipe["training"]["optimizer"]["args"]["lr"],
        icon3d_finetune_resume_origin="own", icon3d_sampler_resume="exact",
    )
    return cfg


def register(cfg: dict) -> None:
    """Register only the model family selected by the recipe."""
    name = cfg["models"]["denoiser"]["name"]
    if name == MODELS[("SS", 2)]:
        from pixal3d.ss_late_conditioning.entrypoint import register as register_ordered
        register_ordered(cfg)
        return
    from pixal3d import datasets, models, trainers
    from pixal3d.amodal_robustness_v1.checkpoint_semantics import install_successor_checkpoint_semantics

    install_successor_checkpoint_semantics()
    if name == MODELS[("SS", 1)]:
        from pixal3d.ss_nearest_surface_field_v1.models import SSNearestSurfaceFieldOnlySparseStructureFlowModel
        from pixal3d.ss_nearest_surface_field_v1.multicorpus import ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset
        from pixal3d.ss_nearest_surface_field_v1.trainers import SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer

        setattr(models, name, SSNearestSurfaceFieldOnlySparseStructureFlowModel)
        setattr(datasets, cfg["dataset"]["name"], ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset)
        setattr(trainers, cfg["trainer"]["name"], SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer)
    else:
        from pixal3d.amodal_robustness_v1.models import AmodalRobustElasticSLatFlowModel
        from pixal3d.amodal_robustness_v1.trainers import AmodalRobustSLatFlowMatchingCFGTrainer
        from .shape_training import ShapeStage1Trainer

        setattr(models, name, AmodalRobustElasticSLatFlowModel)
        trainers.ShapeStage1Trainer = ShapeStage1Trainer
        trainers.AmodalRobustSLatFlowMatchingCFGTrainer = AmodalRobustSLatFlowMatchingCFGTrainer


def set_depth_options(aug: dict, reliable: bool | None, ratio: float | None) -> None:
    """Preserve the stochastic training recipe unless the caller requests a depth policy."""
    if reliable is None and ratio is None:
        return
    if ratio is not None and not 0 < ratio <= 1:
        raise ValueError("depth ratio must be in (0, 1]")
    if reliable is False:
        aug.update(interior_apply_probability=0.0, uniform_keep=1.0 if ratio is None else ratio)
    else:
        ratio = 0.5 if ratio is None else ratio
        aug.update(interior_apply_probability=1.0, interior_keep_min=ratio, interior_keep_max=ratio)
