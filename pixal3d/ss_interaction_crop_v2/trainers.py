import torch

from ..ss_crop_aug_v1.trainers import CropAugSSFlowMatchingCFGTrainer
from .config import MODES


class InteractionCropSSFlowMatchingCFGTrainer(CropAugSSFlowMatchingCFGTrainer):
    def training_losses(self, x_0, cond=None, **kwargs):
        requested = kwargs.pop("interaction_crop_requested_mode", None)
        effective = kwargs.pop("interaction_crop_effective_mode", None)
        fallback = kwargs.pop("interaction_crop_fallback", None)
        clipped = kwargs.pop("interaction_crop_target_outside_fraction", None)
        if not all(isinstance(x, torch.Tensor) for x in (requested, effective, fallback, clipped)):
            raise ValueError("v2 batches must include requested/effective modes and fallback audit")
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        for name, code in MODES.items():
            status[f"interaction_crop_requested_{name}_fraction"] = (requested == code).float().mean()
            status[f"interaction_crop_effective_{name}_fraction"] = (effective == code).float().mean()
        status["interaction_crop_fallback_fraction"] = fallback.float().mean()
        status["interaction_crop_target_outside_fraction"] = clipped.float().mean()
        return terms, status
