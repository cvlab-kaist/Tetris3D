"""New-process registration only; no existing factory is replaced."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from .config import CropAugSpec, SCHEMA

ENV_PREFIX = "PIXAL3D_SS_CROP_AUG_V1_"
DATASETS = {
    "ComobStage2NearestSurfaceFieldOnlySparseStructureDataset": "CropAugStage2SSDataset",
    "ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset": "CropAugTwoStageSSDataset",
    "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset": "CropAugMultiCorpusSSDataset",
}


def materialize_config(parent, spec_mapping):
    from ..ss_nearest_surface_field_v1.entrypoint import CONFIG_SCHEMA

    if parent.get("_ss_nearest_surface_field_v1", {}).get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("requires an explicit nearest-surface SS recipe")
    config = copy.deepcopy(parent)
    spec = CropAugSpec.from_mapping(spec_mapping)
    spec.verify_encoder()
    old_name = config["dataset"]["name"]
    if old_name not in DATASETS:
        raise ValueError("unsupported parent dataset; requires field-only SS")
    if config["trainer"]["name"] != "SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer":
        raise ValueError("unsupported parent trainer")
    if config["models"]["denoiser"]["name"] != "SSNearestSurfaceFieldOnlySparseStructureFlowModel":
        raise ValueError("unsupported parent model")
    attention = config["models"]["denoiser"]["args"].get("amodal_completion_attention", {})
    if (attention.get("enabled") is not True
            or attention.get("visibility_source") != "projected_dino_validity_v2"):
        raise ValueError("crop augmentation requires projected-DINO amodal attention")
    config["dataset"]["name"] = DATASETS[old_name]
    args = config["dataset"]["args"]
    child = args["child_args"] if old_name.startswith("ComobMultiCorpus") else args
    exact = child.get("exact_depth_floor", {})
    field = child.get("ss_nearest_surface_field", {})
    if (exact.get("use_floor") is not False or exact.get("use_continuous_depth") is not True
            or field.get("use_legacy_preoccupied_geometry") is not False
            or field.get("use_legacy_inner_shell") is not False
            or field.get("use_nearest_surface_field") is not True):
        raise ValueError("requires explicit continuous-depth field-only dataset switches")
    if "crop_augmentation" in child:
        raise ValueError("parent already contains augmentation")
    child["crop_augmentation"] = spec.to_dict()
    config["trainer"]["name"] = "CropAugSSFlowMatchingCFGTrainer"
    config["_ss_crop_aug_v1"] = {"schema": SCHEMA, "identity": spec.identity(),
                               "legacy_source_policy": "new-files-only"}
    return config


def register_runtime():
    from .. import datasets, trainers
    from ..ss_nearest_surface_field_v1.entrypoint import register_runtime as register_parent
    from . import datasets as added_datasets
    from .trainers import CropAugSSFlowMatchingCFGTrainer

    register_parent()
    for name in DATASETS.values():
        if name in vars(datasets):
            raise RuntimeError(f"refusing to replace dataset {name}")
        setattr(datasets, name, getattr(added_datasets, name))
    name = CropAugSSFlowMatchingCFGTrainer.__name__
    if name in vars(trainers):
        raise RuntimeError(f"refusing to replace trainer {name}")
    setattr(trainers, name, CropAugSSFlowMatchingCFGTrainer)


def main():
    from ..ss_nearest_surface_field_v1.entrypoint import _build_cfg, _publish_resolved

    payload = Path(os.environ[ENV_PREFIX + "CONFIG_PATH"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != os.environ[ENV_PREFIX + "CONFIG_SHA256"]:
        raise ValueError("crop-aug config changed after launch")
    config = json.loads(payload)
    if config.get("_ss_crop_aug_v1", {}).get("schema") != SCHEMA:
        raise ValueError("missing crop-aug recipe identity")
    options = json.loads(os.environ[ENV_PREFIX + "OPTIONS_JSON"])
    register_runtime()
    legacy_train, cfg, local_rank = _build_cfg(config, options)
    if local_rank == 0:
        print(f"[SS-CROP-AUG] {_publish_resolved(cfg)}", flush=True)
    legacy_train.main(local_rank, cfg)


if __name__ == "__main__":
    main()
