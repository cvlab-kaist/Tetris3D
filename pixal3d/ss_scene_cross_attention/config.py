"""Opt-in overlay; omitted/disabled is an exact parent-config no-op."""

from copy import deepcopy

from ..ss_late_conditioning.config import make_config as make_parent_config
from ..tetris_crop_runtime.config import DATASET as PARENT_DATASET, DEPTH_DATASET, TRAINER as PARENT_TRAINER
from .policy import SceneCrossAttentionSpec


MODEL = "SceneCrossAttentionSSFlowModel"
TRAINER = "SceneCrossAttentionSSTrainer"
DATASET = "SceneCrossAttentionSSDataset"


def configure(config: dict, policy: dict | None, *, parent_transition: bool = False) -> dict:
    """Select the new version without altering any legacy scientific setting."""
    spec = SceneCrossAttentionSpec.from_mapping(policy)
    if not spec.enabled:
        return config
    result = deepcopy(config)
    if result["dataset"]["name"] not in {PARENT_DATASET, DEPTH_DATASET} or result["trainer"]["name"] != PARENT_TRAINER:
        raise ValueError("scene CA expects the existing adaptive online-GT native SS path")
    model, trainer = result["models"]["denoiser"], result["trainer"]["args"]
    if model["name"] != "LateConditioningSSFlowModel":
        raise ValueError("scene CA overlay expects the reviewed LateConditioning SS parent")
    semantics = trainer.get("cfg_conditioning_semantics", {})
    if (trainer.get("cfg_conditioning_mode") != "all_conditions"
            or semantics.get("coupled_dropout_groups", {}).get("image") != ["global_image", "rayfill"]
            or semantics.get("image_drop_behavior") != "unconditional_no_occlusion"):
        raise ValueError("scene CA requires the existing coupled, occlusion-free image CFG")
    model["name"] = MODEL
    model["args"]["scene_cross_attention"] = spec.to_dict()
    result["dataset"]["name"] = DATASET
    result["dataset"]["args"]["child_args"]["scene_cross_attention"] = spec.to_dict()
    result["trainer"]["name"] = TRAINER
    trainer["scene_ca_parent_transition"] = parent_transition
    result["_ss_scene_cross_attention_v1"] = {
        "policy": spec.to_dict(), "previous_dataset": config["dataset"]["name"],
        "rayfill": "unchanged-segmented-parent-path",
        "dino_forward_count_total": 3, "ca_token_count": 10,
        "initial_sampler": "explicit-restart-new-conditioning-experiment",
        "own_sampler": "restore-parent-native-cursor",
    }
    return result


def make_config(settings: dict, descriptor, *, gpus: int, dino_snapshot) -> dict:
    """Compose the existing remote Late70 recipe with the CA-only opt-in."""
    parent = make_parent_config(settings, descriptor, gpus=gpus, dino_snapshot=dino_snapshot)
    return configure(parent, settings.get("scene_cross_attention"),
                     parent_transition=settings.get("scene_ca_parent_transition", False))
