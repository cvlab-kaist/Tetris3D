"""Opt-in online latent preparation; denoiser and SLat training stay unchanged."""
from __future__ import annotations

from contextlib import contextmanager
import os

import torch
from torch.utils.data import DataLoader

from ..amodal_robustness_v1.attention import (
    pack_amodal_ddp_condition, projected_dino_token_roles, unpack_amodal_ddp_condition,
)
from ..ss_nearest_surface_field_v1.trainers import SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer
from ..utils.data_utils import cycle
from .online import EncodedSnapshotDataset, EpochResumableSampler, FrozenSSEncoder
from .support import prepare_support_runtime_for_workers


class CropAugSSFlowMatchingCFGTrainer(SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer):
    def prepare_dataloader(self, **kwargs):
        prepare_support_runtime_for_workers()
        self.data_sampler = EpochResumableSampler(
            self.dataset, shuffle=True, resume_policy=self.sampler_resume_policy)
        self.data_sampler.set_resume_context(batch_size_per_gpu=self.batch_size_per_gpu,
            batch_split=self.batch_split, dataloader_drop_last=True)
        workers = self.num_workers
        if workers in (None, -1):
            workers = max(1, ((os.cpu_count() or 1) - 16)
                          // max(1, torch.cuda.device_count()))
        self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size_per_gpu,
            num_workers=workers, pin_memory=True, drop_last=True,
            persistent_workers=workers > 0, sampler=self.data_sampler,
            multiprocessing_context="fork" if workers > 0 else None,
            collate_fn=getattr(self.dataset, "collate_fn", None))
        self.data_iterator = cycle(self.dataloader)

    def _encode_support(self, support):
        if not hasattr(self, "_online_ss_encoder"):
            self._online_ss_encoder = FrozenSSEncoder(self.dataset.crop_aug_spec, self.device)
        return self._online_ss_encoder(support)

    def training_losses(self, x_0, cond=None, **kwargs):
        support = kwargs.pop("crop_aug_occupancy", None)
        if support is None:
            raise ValueError("crop-aug training requires regenerated GT support")
        return super().training_losses(self._encode_support(support), cond=cond, **kwargs)

    @staticmethod
    def _take_exact_kwargs(kwargs):
        target_weight = kwargs.pop("crop_aug_target_image_valid_weight", None)
        raw, audit = SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer._take_exact_kwargs(kwargs)
        audit["crop_aug_target_image_valid_weight"] = target_weight
        return raw, audit

    def _extend_condition(self, condition, *, exact_raw, audit, **kwargs):
        packed = super()._extend_condition(condition, exact_raw=exact_raw, audit=audit, **kwargs)
        values, visible, invisible, visibility_drop, completion_drop = unpack_amodal_ddp_condition(packed)
        weight = audit.get("crop_aug_target_image_valid_weight")
        if visible is None or invisible is None:
            raise ValueError("crop augmentation requires projected target amodal roles")
        if not isinstance(weight, torch.Tensor) or weight.shape != (*visible.shape, 1):
            raise ValueError("target image validity must be [B,4096,1]")
        visible, invisible = projected_dino_token_roles(
            weight.to(device=visible.device), active_mask=visible | invisible)
        self._last_amodal_visibility = visible.detach()
        self._last_amodal_invisibility = invisible.detach()
        return pack_amodal_ddp_condition(values, amodal_visible_token_mask=visible,
            amodal_invisible_token_mask=invisible,
            visibility_depth_dropped=visibility_drop, amodal_completion_dropped=completion_drop)

    @contextmanager
    def _encoded_snapshots(self):
        original = self.dataset
        self.dataset = EncodedSnapshotDataset(original, self._encode_support,
            getattr(self.data_sampler, "epoch", 0))
        try:
            yield
        finally:
            self.dataset = original

    def run_snapshot(self, *args, **kwargs):
        with self._encoded_snapshots():
            return super().run_snapshot(*args, **kwargs)

    def snapshot_dataset(self, *args, **kwargs):
        with self._encoded_snapshots():
            return super().snapshot_dataset(*args, **kwargs)
