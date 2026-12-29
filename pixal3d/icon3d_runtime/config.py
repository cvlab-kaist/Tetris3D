"""Local configuration transport and explicit runtime-only adaptation."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path


EXECUTION_KEYS = {
    "config", "output_dir", "load_dir", "load_ckpt", "ckpt", "num_nodes",
    "node_rank", "num_gpus", "master_addr", "master_port", "use_wandb",
    "wandb_project", "wandb_entity", "wandb_name", "wandb_id", "wandb_resume",
    "auto_retry", "tryrun", "profile",
}


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def batch_profile(gpus, global_batch=16, maximum_micro=8):
    if gpus < 1 or global_batch < 1 or global_batch % gpus or maximum_micro < 1:
        raise ValueError("global batch must be positive and divisible by GPU count")
    per_gpu = global_batch // gpus
    split = math.ceil(per_gpu / maximum_micro)
    while per_gpu % split:
        split += 1
    return per_gpu, split


def ss_multicorpus_name(name):
    name = name.removeprefix("Icon3DWeighted")
    if name == "Amodal3RMultiCorpusSSDataset":
        return name
    for fragment, target in (
        ("NearestSurfaceFieldOnly", "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset"),
        ("NearestSurfaceField", "ComobMultiCorpusNearestSurfaceFieldSparseStructureDataset"),
        ("InnerShell", "ComobMultiCorpusInnerShellExactDepthSparseStructureDataset"),
        ("ExactDepth", "ComobMultiCorpusExactDepthSparseStructureDataset"),
    ):
        if name.startswith("Comob") and fragment in name:
            return target
    raise ValueError(f"SS dataset relocation is not implemented for {name}; retain its source recipe")


def relocate_ss_dino(config, child, snapshot):
    """Relocate the same pinned provider, without changing its content/ABI."""
    from ..inference.dino_features import validate_local_dino_snapshot

    trainer = config["trainer"]["args"]
    image = trainer.get("image_cond_model", {})
    if image.get("name") != "OccludedAmodalLocalDinoFeatureExtractor":
        raise ValueError("SS conditioner needs an explicit path adapter: " + str(image.get("name")))
    actual = validate_local_dino_snapshot(snapshot)
    previous = image["args"]["expected_identity"]
    for key in ("model_id", "revision", "config_sha256", "weights_sha256", "weights_size_bytes"):
        if previous.get(key) != actual[key]:
            raise ValueError(f"local SS DINO content differs from source: {key}")
    image["args"].update(snapshot=str(snapshot), expected_identity=deepcopy(actual))
    conditioning = trainer.get("conditioning", {})
    if "image_cond_model" in conditioning:
        conditioning["image_cond_model"] = deepcopy(image)
    runtime = child.get("online_dino_runtime_identity", {})
    if runtime.get("provider") != previous:
        raise ValueError("SS dataset and conditioner source DINO identities differ")
    runtime["provider"] = deepcopy(actual)


def make_config(settings, descriptor_path, *, gpus, dino_snapshot):
    from tetris3d.corpora import load_descriptor

    descriptor_root, corpora = load_descriptor(Path(descriptor_path))
    mode = settings["mode"]
    if mode != "ss-resume":
        raise ValueError(f"Unsupported fine-tuning mode: {mode}")
    cfg = deepcopy(read_json(settings["source_config"]))
    dataset_name = ss_multicorpus_name(cfg["dataset"]["name"])
    source_args = cfg["dataset"]["args"]
    child = deepcopy(source_args.get("child_args", source_args))
    for key in ("corpora", "pair_index_path", "raw_root_override", "artifact_roots",
                "artifact_run_roots", "exact_depth_root", "surface_field_root",
                "expected_manifest_sha256", "expected_exact_depth_manifest_sha256",
                "simulation_relation_index_path", "expected_simulation_relation_index_sha256"):
        child.pop(key, None)
    if "input_variant_recipe" not in child:
        if child.get("condition_image_mode") == "complete":
            child["input_variant_recipe"] = "stage1_complete"
        else:
            raise ValueError("SS source has no explicit input recipe; do not guess its stage")
    source_trainer = cfg["trainer"]["name"]
    for prefix in ("Icon3DRemoteFinetune", "Icon3DRemote"):
        if source_trainer.startswith(prefix):
            source_trainer = source_trainer.removeprefix(prefix)
            break
    cfg["trainer"]["name"] = "Icon3DRemote" + source_trainer
    cfg["trainer"]["args"]["icon3d_sampler_resume"] = settings.get("sampler_resume", "restart")
    relocate_ss_dino(cfg, child, dino_snapshot)
    child["allow_stale_appearance_size_metadata"] = True
    cfg["dataset"] = {"name": dataset_name, "args": {"corpora": corpora, "child_args": child}}
    cfg["data_dir"] = str(descriptor_root)
    for name in EXECUTION_KEYS:
        cfg.pop(name, None)
    trainer = cfg["trainer"]["args"]
    per_gpu, split = batch_profile(gpus, settings.get("global_batch", 16), settings.get("maximum_micro", 8))
    trainer.update(batch_size_per_gpu=per_gpu, batch_split=split,
                   num_workers=int(settings.get("workers_per_rank", 4)),
                   checkpoint_keep_last=1_000_000, i_save=int(settings.get("save_every", 500)))
    trainer.pop("batch_size", None)
    if "max_steps" in settings:
        trainer["max_steps"] = int(settings["max_steps"])
    if "grad_checkpointing" in settings:
        cfg["models"]["denoiser"]["args"]["use_checkpoint"] = bool(settings["grad_checkpointing"])
    if "elastic_update_every" in settings and isinstance(trainer.get("elastic"), dict):
        trainer["elastic"]["args"]["update_every"] = int(settings["elastic_update_every"])
    if trainer["num_workers"] < 0 or trainer["i_save"] < 1 or trainer["max_steps"] < 1:
        raise ValueError("invalid worker/save/max-step setting")
    cfg["_icon3d_remote"] = {
        "mode": mode, "run_name": settings["run_name"],
        "sampler_resume": settings.get("sampler_resume", "restart"),
        "corpus_descriptor": str(descriptor_path), "corpus_children": len(corpora),
        "source_config": settings.get("source_config", settings.get("base_config")),
    }
    if "ss_finetune" in settings:
        from .ss_finetune import configure_finetune
        configure_finetune(cfg, settings)
    from easydict import EasyDict
    from ..modules.spatial_control.config import resolve_and_inject_training_conditioning
    resolved = EasyDict(cfg)
    resolve_and_inject_training_conditioning(resolved)
    return dict(resolved)


def scientific_identity(config):
    """Only model/learning semantics bind a run, not its machine or data path."""
    models = deepcopy(config["models"])
    for model in models.values():
        model["args"].pop("use_checkpoint", None)
    args = deepcopy(config["trainer"]["args"])
    for name in ("batch_size", "batch_size_per_gpu", "batch_split", "num_workers",
                 "max_steps", "checkpoint_keep_last", "i_save", "i_log", "i_print",
                 "i_sample", "prefetch_data", "finetune_ckpt", "surface_field_finetune",
                 "icon3d_sampler_resume", "sampler_resume_policy",
                 "icon3d_finetune_resume_origin"):
        args.pop(name, None)
    if isinstance(args.get("elastic"), dict):
        args["elastic"]["args"].pop("update_every", None)
    image = args.get("image_cond_model", {}).get("args", {})
    for key in ("dino_snapshot", "allow_model_download"):
        image.pop(key, None)
    return {"models": models, "trainer": {"name": config["trainer"]["name"], "args": args}}
