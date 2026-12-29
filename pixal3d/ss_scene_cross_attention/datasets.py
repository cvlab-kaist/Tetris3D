"""Extra image only: inherited geometry, recovery, repeats and epoch mapping."""

import torch

from ..tetris_crop_runtime.depth_dataset import (
    DepthEvidenceInteractionCropStage2SSDataset,
    DepthEvidenceInteractionCropTwoStageSSDataset,
    TetrisDepthEvidenceInteractionCropSSDataset,
)
from .images import full_scene_ca_image
from .policy import SceneCrossAttentionSpec


IMAGE_KEY = "full_scene_ca_image"


class SceneImageMixin:
    def __init__(self, *args, scene_cross_attention=None, **kwargs):
        self.scene_ca_spec = SceneCrossAttentionSpec.from_mapping(scene_cross_attention)
        super().__init__(*args, **kwargs)

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        if self.scene_ca_spec.enabled:
            value["scene_cross_attention"] = self.scene_ca_spec.to_dict()
        return value

    def _finalize_image_sample(self, sample, *, appearance_rgb):
        result = super()._finalize_image_sample(sample, appearance_rgb=appearance_rgb)
        if not self.scene_ca_spec.enabled:
            return result
        result = dict(result)
        result[IMAGE_KEY] = torch.from_numpy(full_scene_ca_image(appearance_rgb).copy())
        return result


class SceneCrossAttentionStage2SSDataset(SceneImageMixin, DepthEvidenceInteractionCropStage2SSDataset):
    pass


class SceneCrossAttentionTwoStageSSDataset(SceneImageMixin, DepthEvidenceInteractionCropTwoStageSSDataset):
    pass


class SceneCrossAttentionSSDataset(TetrisDepthEvidenceInteractionCropSSDataset):
    stage1_child_dataset_cls = SceneCrossAttentionStage2SSDataset
    stage2_child_dataset_cls = SceneCrossAttentionTwoStageSSDataset

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        spec = self.children[0].scene_ca_spec
        if spec.enabled:
            value["scene_cross_attention"] = spec.to_dict()
        return value
