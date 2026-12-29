"""Opt-in external SS native resume, never a model-only warm-start fallback."""

import os
from pathlib import Path

import torch


def validate_model_state(state, expected, label):
    """Check all keys, shapes, finite tensors and semantic digest buffers."""
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError(f"{label}: model keys differ")
    for name, value in state.items():
        target = expected[name]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape:
            raise ValueError(f"{label}: tensor shape differs: {name}")
        if value.dtype != target.dtype:
            raise ValueError(f"{label}: tensor dtype differs: {name}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{label}: non-finite tensor: {name}")
        if name.endswith("contract_digest") and not torch.equal(value.cpu(), target.cpu()):
            raise ValueError(f"{label}: semantic digest differs: {name}")


class ExternalSSNativeResumeMixin:
    """Retain BasicTrainer's entire learning state; choose only sampler policy.

    ``restart`` is explicit for changed corpus/mount/DDP layouts, not an exact
    data-order resume. ``exact`` delegates the original identity/cursor checks.
    Neither policy changes RAW, EMA, optimizer, scheduler, scaler or step.
    """

    def __init__(self, *args, icon3d_sampler_resume="restart", **kwargs):
        if icon3d_sampler_resume not in {"restart", "exact"}:
            raise ValueError("icon3d_sampler_resume must be restart or exact")
        self.icon3d_sampler_resume = icon3d_sampler_resume
        super().__init__(*args, **kwargs)

    def _prepare_data_sampler_checkpoint_load(self, misc_ckpt):
        if self.icon3d_sampler_resume == "exact":
            return super()._prepare_data_sampler_checkpoint_load(misc_ckpt)
        self._pending_dataset_extension_resume_receipt = None
        if self.is_master:
            print("[ICON3D-SS-RESUME] explicit sampler restart for remote data/DDP; "
                  "RAW/EMA/optimizer/step/scaler/scheduler/elastic/grad-clip use native load",
                  flush=True)
        return False

    def load(self, load_dir, step=0):
        root = Path(load_dir) / "ckpts"
        self._native_ss_local_mmap = os.environ.get("PIXAL3D_SS_LOCAL_MMAP") == "1"
        io_options = {"mmap": True} if self._native_ss_local_mmap else {}
        if self._native_ss_local_mmap and self.is_master:
            print("[ICON3D-SS-RESUME] local checkpoint mmap enabled", flush=True)
        error = None
        try:
            for name, model in self.models.items():
                expected = model.state_dict()
                filenames = [f"{name}_step{step:07d}.pt"]
                if self.is_master:
                    filenames += [f"{name}_ema{rate}_step{step:07d}.pt" for rate in self.ema_rate]
                for filename in filenames:
                    state = torch.load(root / filename, map_location="cpu", weights_only=True, **io_options)
                    state = self._prepare_native_model_checkpoint(name, state, is_ema="_ema" in filename)
                    validate_model_state(state, expected, filename)
                    del state
            misc = torch.load(root / f"misc_step{step:07d}.pt", map_location="cpu", weights_only=False, **io_options)
            misc = self._prepare_native_misc_checkpoint(misc)
            required = {"step", "optimizer"}
            if self.lr_scheduler_config is not None:
                required.add("lr_scheduler")
            if self.elastic_controller_config is not None:
                required.add("elastic_controller")
            if self.grad_clip is not None and not isinstance(self.grad_clip, float):
                required.add("grad_clip")
            if self.mix_precision_dtype == torch.float16:
                if self.mix_precision_mode == "amp":
                    required.add("scaler")
                elif self.mix_precision_mode == "inflat_all":
                    required.add("log_scale")
            if not isinstance(misc, dict) or not required.issubset(misc) or misc["step"] != step:
                raise ValueError(f"native SS misc is incomplete or step differs; required={sorted(required)}")
            if not isinstance(misc["optimizer"], dict):
                raise ValueError("native SS optimizer is missing")
            del misc
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = [error]
        if self.world_size > 1:
            errors = [None] * self.world_size
            torch.distributed.all_gather_object(errors, error)
        if any(value is not None for value in errors):
            raise RuntimeError(f"external SS native preflight failed before live mutation: {errors}")
        super().load(load_dir, step)
        if self.is_master:
            sampler = self.data_sampler
            print(f"[ICON3D-SS-RESUME] COMPLETE native step={self.step} "
                  f"sampler_epoch={sampler.epoch} sampler_index={sampler.idx}", flush=True)
