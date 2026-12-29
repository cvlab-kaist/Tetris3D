"""Load the pretrained image-to-shape projection weights for Shape-SLat Stage 1."""
import torch

from pixal3d.amodal_robustness_v1.trainers import ComobSLatStage1FlowMatchingCFGTrainer
from pixal3d.modules.slat_occluded_amodal.checkpoint import (
    _validate_active_target_initialization,
    active_target_only_state_keys,
    validate_native_active_state_before_load,
)
from pixal3d.modules.slat_surface_field.checkpoint import file_sha256
from pixal3d.utils.safetensors_compat import load_file_compatible


class ShapeStage1Trainer(ComobSLatStage1FlowMatchingCFGTrainer):
    """Keep newly initialized surface and occlusion parameters during warm start."""

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        path = finetune_ckpt["denoiser"]
        if file_sha256(path) != "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1":
            raise ValueError("Expected the original 1024 Shape-SLat image-to-shape weights")
        model = self.models["denoiser"]
        target = model.state_dict()
        new_parameters, new_buffers = active_target_only_state_keys(target)
        shared = target.keys() - new_parameters - new_buffers
        source = load_file_compatible(path, device="cpu")
        if source.keys() != shared:
            raise ValueError("Pretrained Shape-SLat keys do not match the shared backbone")
        for name in new_parameters:
            _validate_active_target_initialization(name, target[name])
        for name, tensor in source.items():
            dest = target[name]
            if tensor.shape != dest.shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid tensor in pretrained weights: {name}")
            if tensor.dtype != dest.dtype and (tensor.dtype, dest.dtype) != (torch.float32, torch.bfloat16):
                raise ValueError(f"Incompatible precision for {name}")
            target[name] = tensor.to(dtype=dest.dtype)
        validate_native_active_state_before_load(target, model, label="Shape-SLat Stage 1")
        model.load_state_dict(target, strict=True)
        model._validate_surface_field_parameter_invariants(expect_zero_gate=True)
        states = {"denoiser": model.state_dict()}
        self._state_dicts_to_master_params(self.master_params, states)
        if self.is_master:
            for params in self.ema_params:
                self._state_dicts_to_master_params(params, states)
