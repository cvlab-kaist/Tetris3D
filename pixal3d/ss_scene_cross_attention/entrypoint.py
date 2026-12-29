"""Separate selectors; old job registrations and default classes stay intact."""

from copy import deepcopy

from ..ss_late_conditioning.entrypoint import register as parent_register
from ..tetris_crop_runtime.entrypoint import main as parent_main
from ..tetris_crop_runtime.config import TRAINER as PARENT_TRAINER
from .config import DATASET, MODEL, TRAINER


def register(config: dict) -> None:
    """Register once in a fresh worker; never replace existing class names."""
    if "_ss_scene_cross_attention_v1" not in config:
        return parent_register(config)
    from .. import datasets, models, trainers
    from .datasets import SceneCrossAttentionSSDataset
    from .models import SceneCrossAttentionSSFlowModel
    from .trainers import SceneCrossAttentionSSTrainer

    if (config["dataset"]["name"], config["trainer"]["name"], config["models"]["denoiser"]["name"]) != (DATASET, TRAINER, MODEL):
        raise ValueError("scene CA dataset/trainer/model selectors disagree")
    parent = deepcopy(config)
    parent["dataset"]["name"] = config["_ss_scene_cross_attention_v1"]["previous_dataset"]
    parent["trainer"]["name"] = PARENT_TRAINER
    parent_register(parent)
    setattr(datasets, DATASET, SceneCrossAttentionSSDataset)
    setattr(models, MODEL, SceneCrossAttentionSSFlowModel)
    setattr(trainers, TRAINER, SceneCrossAttentionSSTrainer)


if __name__ == "__main__":
    parent_main(register_fn=register)
