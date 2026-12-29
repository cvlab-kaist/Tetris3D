"""Separate torchrun entrypoint; old job registrations/defaults are untouched."""

import hashlib
import json
import os
from pathlib import Path

from .config import DATASET, DEPTH_DATASET, TRAINER


def register(config):
    from .. import datasets, models, trainers
    from ..amodal_robustness_v1.checkpoint_semantics import install_successor_checkpoint_semantics
    from ..ss_nearest_surface_field_v1.models import SSNearestSurfaceFieldOnlySparseStructureFlowModel
    from .runtime import TetrisWeightedInteractionCropSSDataset, TetrisNativeInteractionCropSSTrainer

    if config["dataset"]["name"] not in {DATASET, DEPTH_DATASET} or config["trainer"]["name"] != TRAINER:
        raise ValueError("adaptive entrypoint requires its online-GT dataset and trainer")
    install_successor_checkpoint_semantics()
    setattr(models, "SSNearestSurfaceFieldOnlySparseStructureFlowModel",
            SSNearestSurfaceFieldOnlySparseStructureFlowModel)
    setattr(datasets, DATASET, TetrisWeightedInteractionCropSSDataset)
    if config["dataset"]["name"] == DEPTH_DATASET:
        from .depth_dataset import TetrisDepthEvidenceInteractionCropSSDataset
        setattr(datasets, DEPTH_DATASET, TetrisDepthEvidenceInteractionCropSSDataset)
    setattr(trainers, TRAINER, TetrisNativeInteractionCropSSTrainer)


def main(*, register_fn=register):
    path = Path(os.environ["ICON3D_CONFIG_PATH"])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != os.environ["ICON3D_CONFIG_SHA256"]:
        raise ValueError("attempt config changed between launcher and worker")
    config = json.loads(payload)
    options = json.loads(os.environ["ICON3D_OPTIONS_JSON"])
    register_fn(config)
    from easydict import EasyDict
    from tetris3d import training as train
    from ..modules.spatial_control.config import resolve_and_inject_training_conditioning

    cfg = EasyDict({**config, **options})
    cfg.num_nodes, cfg.node_rank = 1, 0
    cfg.master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    cfg.master_port = os.environ.get("MASTER_PORT", "29500")
    cfg.auto_retry, cfg.tryrun, cfg.profile = 0, False, False
    resolve_and_inject_training_conditioning(cfg)
    cfg.load_ckpt = int(options["ckpt"])
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if rank == 0:
        crop = config["_ss_interaction_crop_v2"]["identity"]
        print(f"[TETRIS-ADAPTIVE] policy={crop['policy']} online_GT=True "
              f"p_gt={crop['p_gt']} p_primitive={crop['p_primitive']} "
              f"p_visible25={crop['p_visible25']} encoder={crop['encoder']}", flush=True)
        print(f"[TETRIS-ADAPTIVE] actual config: {Path(options['attempt_dir']) / 'config_resolved.json'}",
              flush=True)
        if "_tetris_depth_evidence_v1" in config:
            print("[TETRIS-DEPTH-EVIDENCE] " + json.dumps(config["_tetris_depth_evidence_v1"], sort_keys=True), flush=True)
    train.main(rank, cfg)


if __name__ == "__main__":
    main()
