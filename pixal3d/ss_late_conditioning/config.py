"""Compose the existing adaptive/depth recipe and one explicit model policy."""

from copy import deepcopy

from ..tetris_crop_runtime.config import make_config as make_base_config
from .policy import LateConditioningSpec


MODEL = "LateConditioningSSFlowModel"


def configure(config, policy):
    result = deepcopy(config)
    spec = LateConditioningSpec.from_mapping(policy)
    model = result["models"]["denoiser"]
    if model["name"] != "SSNearestSurfaceFieldOnlySparseStructureFlowModel":
        raise ValueError("late conditioning version expects the full-condition SS parent")
    model["name"] = MODEL
    model["args"]["late_conditioning"] = spec.to_dict()
    return result


def make_config(settings, descriptor, *, gpus, dino_snapshot):
    config = make_base_config(settings, descriptor, gpus=gpus, dino_snapshot=dino_snapshot)
    result = configure(config, settings["late_conditioning"])
    spec = LateConditioningSpec.from_mapping(settings["late_conditioning"])
    count = result["models"]["denoiser"]["args"]["num_blocks"]
    print(f"[SS-LATE70] null/V2I active blocks=0..{spec.first_disabled_block(count)-1}; "
          f"total={count}; masked evidence, depth, field, relation unchanged", flush=True)
    return result
