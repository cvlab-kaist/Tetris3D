"""Compose existing remote resume with the unchanged upstream crop recipe."""

from copy import deepcopy
from pathlib import Path

from ..icon3d_runtime.config import make_config as make_parent_config, read_json
from ..icon3d_runtime.entrypoint import publish as publish_parent
from ..ss_interaction_crop_v2.entrypoint import materialize_config


DATASET = "TetrisWeightedInteractionCropSSDataset"
DEPTH_DATASET = "TetrisDepthEvidenceInteractionCropSSDataset"
TRAINER = "TetrisNativeInteractionCropSSTrainer"


def adapt_config(parent, crop_spec):
    """Keep native learning state/weighting; select upstream online GT losses."""
    config = deepcopy(parent)
    if config["dataset"]["name"] != (
        "Icon3DWeightedComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset"
    ):
        raise ValueError("this new runner expects the full-condition weighted SS parent")
    if config["trainer"]["name"] != (
        "Icon3DRemoteFinetuneSSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer"
    ):
        raise ValueError("this new runner expects native SS finetune transport")
    repeats = config["dataset"]["args"].pop("corpus_repeats")
    config["dataset"]["name"] = "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset"
    config["trainer"]["name"] = "SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer"
    config = materialize_config(config, crop_spec)
    config["dataset"]["name"] = DATASET
    config["dataset"]["args"]["corpus_repeats"] = repeats
    config["trainer"]["name"] = TRAINER
    config["_icon3d_remote"]["crop_transition"] = {
        "policy": "upstream-ss-interaction-crop-v2",
        "initial_load": "native-RAW-EMA-optimizer-step; restart sampler only",
        "own_resume": "native state and crop-aware sampler cursor",
        "gt_latent": "online frozen SS encoder; sample_posterior=False",
    }
    return config


def make_config(settings, descriptor, *, gpus, dino_snapshot):
    parent = make_parent_config(settings, descriptor, gpus=gpus, dino_snapshot=dino_snapshot)
    config = adapt_config(parent, read_json(settings["interaction_crop_spec"]))
    config = configure_depth_evidence(config, settings.get("depth_evidence_augmentation"))
    config = configure_depth_perturbation(config, settings.get("exact_depth_position_perturbation"))
    if "resume_lr_transition" in settings:
        config["_tetris_resume_lr_transition_v1"] = deepcopy(settings["resume_lr_transition"])
    return config


def configure_depth_perturbation(config, mapping=None):
    """Opt-in overrides of the existing depth-only trainer augmentation.

    In particular, changing the drop probability preserves the saved Gaussian
    parameters/seed and does not add a second raw-image pixel dropout stage.
    """
    if mapping is None:
        return config
    from ..exact_depth_floor_v1.config import ExactDepthPositionPerturbationSpec

    previous = config["trainer"]["args"]["exact_depth_position_perturbation"]
    merged = {**previous, **mapping}
    validated = ExactDepthPositionPerturbationSpec.from_mapping(merged).to_dict()
    config["trainer"]["args"]["exact_depth_position_perturbation"] = {
        key: validated[key] for key in merged
    }
    return config


def configure_depth_evidence(config, mapping=None):
    """Absent/disabled leaves legacy bytes/registration untouched."""
    from .depth_evidence import DepthEvidenceSpec

    spec = DepthEvidenceSpec.from_mapping(mapping)
    if spec.enabled:
        config["dataset"]["name"] = DEPTH_DATASET
        config["dataset"]["args"]["child_args"]["depth_evidence_augmentation"] = spec.to_dict()
        config["_tetris_depth_evidence_v1"] = spec.to_dict()
    return config


def publish(config, options):
    """A crop-policy change needs a separate run, not an exact self-resume."""
    canonical = Path(config["output_dir"]) / "config_resolved.json"
    if canonical.exists():
        saved = read_json(canonical)
        previous = saved.get("_ss_interaction_crop_v2")
        if previous != config.get("_ss_interaction_crop_v2"):
            raise ValueError("this run already has a different crop policy; use a new run name")
        if saved.get("_tetris_depth_evidence_v1") != config.get("_tetris_depth_evidence_v1"):
            raise ValueError("depth evidence policy changed; use a new run name")
        if "_tetris_resume_lr_transition_v1" in config:
            from .lr_transition import publish_lr_transition
            publish_lr_transition(saved, config, options)
            return
    publish_parent(config, options)
