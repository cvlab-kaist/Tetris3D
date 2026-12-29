"""Train SS or Shape-SLat in two stages, or validate the dataset on CPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tetris3d.recipes import build_config, read_recipe, register


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Stage recipe JSON")
    parser.add_argument("--data", type=Path, required=True, help="Local corpus and asset descriptor")
    parser.add_argument("--output", type=Path, required=True, help="Run directory")
    parser.add_argument("--micro", type=int, default=1, help="Samples per GPU before accumulation")
    parser.add_argument("--workers", type=int, default=1, help="DataLoader workers per GPU")
    parser.add_argument("--reliable-depth", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the SS Stage 2 interior depth filter")
    parser.add_argument("--depth-ratio", type=float, help="Fraction of eligible depth pixels to keep")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Validate data and read samples without a denoiser")
    modes.add_argument("--resume", type=int, metavar="STEP", help="Resume a saved step in the same output")
    return parser.parse_args()


def check_samples(cfg) -> None:
    from pixal3d import datasets

    dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **cfg.dataset.args)
    verify = getattr(dataset, "validate_before_model_construction", None)
    if callable(verify):
        verify()
    if not len(dataset):
        raise ValueError("Empty training dataset")
    count = 8 if "ordered_index" in cfg.dataset.args else 1
    for index in range(count):
        sample = dataset[index]
        if not sample:
            raise ValueError(f"Empty training sample at index {index}")
    print(f"Checked {count} samples from {len(dataset):,} entries in {cfg.dataset.name}")


def main() -> None:
    args = arguments()
    recipe = read_recipe(args.config)
    if args.reliable_depth is not None or args.depth_ratio is not None:
        if (recipe["model"], recipe["stage"]) != ("SS", 2):
            raise ValueError("Depth sampling overrides apply to SS Stage 2")
        from tetris3d.recipes import set_depth_options
        set_depth_options(recipe["augmentation"]["depth"], args.reliable_depth, args.depth_ratio)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if world != int(os.environ.get("LOCAL_WORLD_SIZE", world)) or rank >= world:
        raise ValueError("Only single-node training is supported")
    output = args.output.resolve()
    if args.resume is not None:
        if args.resume <= 0 or not (output / "ckpts" / f"denoiser_step{args.resume:07d}.pt").is_file():
            raise ValueError("Missing checkpoint in the requested run")
    elif not args.check and rank == 0 and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory or pass --resume STEP")
    config = build_config(recipe, args.data, world_size=world, micro=args.micro, workers=args.workers,
                          check=args.check, resume=args.resume is not None)
    register(config)
    from easydict import EasyDict
    from pixal3d.modules.spatial_control.config import resolve_and_inject_training_conditioning

    cfg = EasyDict(config)
    resolve_and_inject_training_conditioning(cfg)
    cfg.update(
        output_dir=str(output), load_dir=str(output) if args.resume else None,
        load_ckpt=args.resume, num_nodes=1, node_rank=0, num_gpus=world,
        master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
        master_port=int(os.environ.get("MASTER_PORT", 29500)), tryrun=False, profile=False,
    )
    if args.check:
        check_samples(cfg)
        return
    import torch
    from tetris3d import training

    if not torch.cuda.is_available() or world > torch.cuda.device_count():
        raise RuntimeError("Select one visible CUDA device per local process")
    torch.cuda.set_device(rank)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        record = "config_resolved.json" if not args.resume else f"resume_{args.resume:07d}.json"
        (output / record).write_text(json.dumps(cfg, indent=2) + "\n")
    training.main(rank, cfg)


if __name__ == "__main__":
    main()
