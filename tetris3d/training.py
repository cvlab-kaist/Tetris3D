"""Distributed SS fine-tuning worker called by the training launcher."""

import os
import random

import numpy as np
import torch

from pixal3d import datasets, models, trainers
from pixal3d.utils.dist_utils import setup_dist


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def format_params(num):
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    else:
        return f"{num:,}"


def get_model_summary(model):
    num_params = 0
    num_trainable_params = 0

    for name, param in model.named_parameters():
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()

    model_summary = f"Number of parameters: {format_params(num_params)}\n"
    model_summary += (
        f"Number of trainable parameters: "
        f"{format_params(num_trainable_params)}\n"
    )

    return model_summary


def main(local_rank, cfg):
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus

    if cfg.num_nodes != 1:
        raise ValueError("Training supports one node")

    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    print(f"[Rank {rank}/{world_size}] GPU {local_rank}", flush=True)
    setup_rng(rank)

    dataset_kwargs = dict(cfg.dataset.args)
    dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **dataset_kwargs)
    validate_before_model = getattr(
        dataset, "validate_before_model_construction", None
    )
    if callable(validate_before_model):
        validate_before_model()

    if rank == 0:
        size_summary = getattr(dataset, 'startup_size_summary', None)
        if callable(size_summary):
            print(f'\n{size_summary()}\n')
        else:
            print(f'\nDataset: {cfg.dataset.name}, Number of samples: {len(dataset):,}\n')

    model_dict = {
        name: getattr(models, model.name)(**model.args).cuda()
        for name, model in cfg.models.items()
    }

    if rank == 0:
        for name, backbone in model_dict.items():
            model_summary = get_model_summary(backbone)
            print(f'\n\nBackbone: {name}\n' + model_summary)
            with open(os.path.join(cfg.output_dir, f'{name}_model_summary.txt'), 'w') as fp:
                print(model_summary, file=fp)

    trainer = getattr(trainers, cfg.trainer.name)(
        model_dict, dataset,
        **cfg.trainer.args,
        output_dir=cfg.output_dir,
        load_dir=cfg.load_dir,
        step=cfg.load_ckpt,
    )

    if not cfg.tryrun:
        if cfg.profile:
            trainer.profile()
        else:
            trainer.run()
