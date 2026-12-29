"""Module-level dataset/trainer adapters, safe for DataLoader process import."""

from ..icon3d_runtime.native_ss import ExternalSSNativeResumeMixin
from ..icon3d_runtime.ss_finetune import LogicalCorpusRepeatMixin, SSNativeFinetuneMixin
from ..ss_interaction_crop_v2.datasets import InteractionCropMultiCorpusSSDataset
from ..ss_interaction_crop_v2.trainers import InteractionCropSSFlowMatchingCFGTrainer


class TetrisWeightedInteractionCropSSDataset(
    LogicalCorpusRepeatMixin, InteractionCropMultiCorpusSSDataset
):
    """Repeat original corpus slots while retaining upstream epoch transport."""


class TetrisNativeInteractionCropSSTrainer(
    SSNativeFinetuneMixin,
    ExternalSSNativeResumeMixin,
    InteractionCropSSFlowMatchingCFGTrainer,
):

    def _encode_support(self, support):
        first = not hasattr(self, "_online_ss_encoder")
        latent = super()._encode_support(support)
        if first and self.is_master:
            print(
                f"[TETRIS-ADAPTIVE] first online GT encode: support={tuple(support.shape)} "
                f"latent={tuple(latent.shape)}; frozen encoder; sample_posterior=False",
                flush=True,
            )
        return latent
