"""Rank-local frozen encoder and epoch-aware data transport."""
from __future__ import annotations

import copy

import torch
from torch.utils.data import Dataset, get_worker_info

from ..utils.data_utils import ResumableSampler
from .config import CropAugSpec


class EpochResumableSampler(ResumableSampler):
    def __iter__(self):
        epoch = self.epoch
        return iter((index, epoch) for index in super().__iter__())


class FrozenSSEncoder:
    """Not an nn.Module owned by the trainer's optimizer or DDP model map."""

    def __init__(self, spec: CropAugSpec, device):
        if get_worker_info() is not None:
            raise RuntimeError("online SS encoding must run in the training rank")
        from .. import models

        spec.verify_encoder()
        self.device = torch.device(device)
        devices = ([self.device.index if self.device.index is not None
                    else torch.cuda.current_device()]
                   if self.device.type == "cuda" else [])
        with torch.random.fork_rng(devices=devices):
            self.model = models.from_pretrained(spec.encoder).to(self.device)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, occupancy):
        if get_worker_info() is not None:
            raise RuntimeError("online SS encoding cannot run in a DataLoader worker")
        if occupancy.dtype != torch.bool or tuple(occupancy.shape[1:]) != (1, 64, 64, 64):
            raise ValueError("SS support must be bool [B,1,64,64,64]")
        if not bool(occupancy.flatten(1).any(dim=1).all()):
            raise ValueError("empty online SS support")
        with torch.autocast(device_type=self.device.type, enabled=False):
            z = self.model(occupancy.to(device=self.device, dtype=torch.float32),
                           sample_posterior=False).float()
        if tuple(z.shape[1:]) != (8, 16, 16, 16) or not bool(torch.isfinite(z).all()):
            raise ValueError("invalid online SS latent")
        return z


class EncodedSnapshotDataset(Dataset):
    """Existing snapshot loaders use num_workers=0 and consume real z."""

    def __init__(self, dataset, encode, epoch):
        self.dataset = dataset
        self.encode = encode
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        if name in {"dataset", "encode", "epoch"}:
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitem__(self, index):
        if get_worker_info() is not None:
            raise RuntimeError("encoded snapshots require num_workers=0")
        sample = dict(self.dataset[(index, self.epoch)])
        support = sample.pop("crop_aug_occupancy")
        sample["x_0"] = self.encode(support.unsqueeze(0))[0]
        return sample

    def __deepcopy__(self, memo):
        return type(self)(copy.deepcopy(self.dataset, memo), self.encode, self.epoch)
