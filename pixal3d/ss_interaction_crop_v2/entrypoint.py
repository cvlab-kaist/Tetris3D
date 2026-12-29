"""Process-local opt-in registration; no legacy/v1 registry name is replaced."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..ss_crop_aug_v1.entrypoint import materialize_config as materialize_encoder_parent
from .config import InteractionCropSpec, SCHEMA


ENV_PREFIX = "PIXAL3D_SS_INTERACTION_CROP_V2_"
DATASETS = {
    "CropAugStage2SSDataset": "InteractionCropStage2SSDataset",
    "CropAugTwoStageSSDataset": "InteractionCropTwoStageSSDataset",
    "CropAugMultiCorpusSSDataset": "InteractionCropMultiCorpusSSDataset",
}


def materialize_config(parent, spec_mapping):
    spec = InteractionCropSpec.from_mapping(spec_mapping)
    if "_ss_crop_aug_v1" in parent or "_ss_interaction_crop_v2" in parent:
        raise ValueError("supply an unaugmented parent recipe")
    config = materialize_encoder_parent(parent, spec.encoder_spec().to_dict())
    config["dataset"]["name"] = DATASETS[config["dataset"]["name"]]
    args = config["dataset"]["args"]
    child = args["child_args"] if "MultiCorpus" in config["dataset"]["name"] else args
    if (child["ss_nearest_surface_field"].get("use_nearest_surface_relation") is not True
            or child["exact_depth_floor"].get("use_physical_relation") is not True):
        raise ValueError("v2 training requires an explicit relation-enabled field-only recipe")
    child["crop_augmentation"] = spec.to_dict()
    config["trainer"]["name"] = "InteractionCropSSFlowMatchingCFGTrainer"
    del config["_ss_crop_aug_v1"]
    config["_ss_interaction_crop_v2"] = dict(schema=SCHEMA, identity=spec.identity(),
                                            legacy_source_policy="new-files-only; preserve v1")
    return config


def register_runtime():
    from .. import datasets, trainers
    from ..ss_nearest_surface_field_v1.entrypoint import register_runtime as register_parent
    from . import datasets as new_datasets
    from .trainers import InteractionCropSSFlowMatchingCFGTrainer

    names = list(DATASETS.values())
    if any(name in vars(datasets) for name in names) or "InteractionCropSSFlowMatchingCFGTrainer" in vars(trainers):
        raise RuntimeError("refusing to replace an existing v2 registration")
    register_parent()
    for name in names:
        setattr(datasets, name, getattr(new_datasets, name))
    setattr(trainers, InteractionCropSSFlowMatchingCFGTrainer.__name__, InteractionCropSSFlowMatchingCFGTrainer)


def main():
    from ..ss_nearest_surface_field_v1.entrypoint import _build_cfg, _publish_resolved

    payload = Path(os.environ[ENV_PREFIX + "CONFIG_PATH"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != os.environ[ENV_PREFIX + "CONFIG_SHA256"]:
        raise ValueError("v2 config changed after launch")
    config = json.loads(payload)
    if config.get("_ss_interaction_crop_v2", {}).get("schema") != SCHEMA:
        raise ValueError("missing v2 config identity")
    options = json.loads(os.environ[ENV_PREFIX + "OPTIONS_JSON"])
    register_runtime()
    legacy_train, cfg, local_rank = _build_cfg(config, options)
    if local_rank == 0:
        print(f"[SS-INTERACTION-CROP-V2] {_publish_resolved(cfg)}", flush=True)
    legacy_train.main(local_rank, cfg)


if __name__ == "__main__":
    main()
