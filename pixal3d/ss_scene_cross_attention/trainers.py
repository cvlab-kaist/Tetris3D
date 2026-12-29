"""Reuse the real parent CFG draw; never send scene RGB into camera kwargs."""

import torch

from ..tetris_crop_runtime.runtime import TetrisNativeInteractionCropSSTrainer
from .checkpoints import SceneNativeTransitionMixin
from .conditioning import attach_scene_context
from .datasets import IMAGE_KEY
from .features import extract_scene_tokens


class SceneConditioningMixin:
    def _scene_tokens(self, rgb):
        model = self.models["denoiser"]
        if not model.scene_ca_spec.enabled:
            raise ValueError("scene trainer requires an enabled scene model")
        conditioner = self.image_cond_model
        if not getattr(conditioner, "occluded_amodal_conditioning", False):
            raise ValueError("scene CA requires the existing local frozen DINO conditioner")
        tokens = extract_scene_tokens(conditioner.provider, rgb)
        if not getattr(self, "_scene_forward_logged", False):
            if self.is_master:
                print("[SS-SCENE-CA] segmented crop512 + segmented rayfill1024 UNCHANGED; "
                      "additional full-scene512 DINO forward; CA=5 crop + 5 scene; "
                      "shared image CFG suppresses scene AND source embedding", flush=True)
            self._scene_forward_logged = True
        return tokens

    def get_cond(self, cond, **kwargs):
        rgb = kwargs.pop(IMAGE_KEY, None)
        if rgb is None:
            raise ValueError("enabled scene CA training requires full_scene_ca_image")
        result = super().get_cond(cond, **kwargs)
        schedule = getattr(self, "_last_conditionwise_cfg_schedule", None)
        if schedule is None or schedule.batch_size != result["global"].shape[0]:
            raise ValueError("scene CA needs this batch's actual condition-wise CFG draw")
        keep = ~schedule.effective["global_image"]
        return attach_scene_context(result, self._scene_tokens(rgb), keep)

    def get_inference_cond(self, cond, **kwargs):
        rgb = kwargs.pop(IMAGE_KEY, None)
        if rgb is None:
            raise ValueError("enabled scene CA inference requires full_scene_ca_image")
        result = super().get_inference_cond(cond, **kwargs)
        tokens = self._scene_tokens(rgb)
        keep = torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        return {**result,
                "cond": attach_scene_context(result["cond"], tokens, keep),
                "neg_cond": attach_scene_context(result["neg_cond"], torch.zeros_like(tokens), ~keep)}


class SceneCrossAttentionSSTrainer(SceneConditioningMixin, SceneNativeTransitionMixin,
                                   TetrisNativeInteractionCropSSTrainer):
    pass
