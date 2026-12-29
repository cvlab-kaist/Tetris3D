"""Training/CFG/checkpoint integration for the SS inner-shell successor."""

from __future__ import annotations

import faulthandler
import os
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..amodal_robustness_v1.attention import (
    pack_amodal_ddp_condition,
    unpack_amodal_ddp_condition,
)
from ..amodal_robustness_v1.trainers import _base_cfg_masks
from ..exact_depth_floor_v1.trainers import (
    ExactDepthFloorSSFlowMatchingCFGTrainer,
    ExactDepthFloorTrainerError,
    _flatten_exact_payload,
)
from ..trainers.flow_matching.flow_matching import (
    ImageConditionedProjFlowMatchingCFGTrainer,
)
from ..utils.data_utils import ResumableSampler, cycle
from .attention import INNER_SHELL_KEY
from .config import SSInnerShellSpec
from .geometry import INNER_SHELL_STAT_NAMES


class SSInnerShellTrainerError(ExactDepthFloorTrainerError):
    """Stable failure for inner-shell trainer/model/data disagreement."""


def _initialize_inner_shell_worker(_worker_id: int) -> None:
    """Expose a native traceback if a geometry backend kills a loader worker."""
    faulthandler.enable(all_threads=True)


def _flatten_inner_mask(
    value: Any, *, resolution: int
) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.bool
        or value.ndim != 4
        or tuple(value.shape[1:]) != (resolution,) * 3
    ):
        raise SSInnerShellTrainerError(
            f"{INNER_SHELL_KEY} must be bool [B,{resolution},{resolution},{resolution}]"
        )
    return value.reshape(value.shape[0], resolution**3, 1).contiguous()


class SSInnerShellExactDepthFloorSSFlowMatchingCFGTrainer(
    ExactDepthFloorSSFlowMatchingCFGTrainer
):
    """Tie surface geometry/relation/inner to one effective occupancy draw."""

    def __init__(
        self,
        *args,
        ss_inner_shell: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self.ss_inner_shell_spec = SSInnerShellSpec.from_mapping(ss_inner_shell)
        super().__init__(*args, **kwargs)
        model = self.models["denoiser"]
        if getattr(model, "ss_inner_shell_spec", None) != self.ss_inner_shell_spec:
            raise SSInnerShellTrainerError("trainer/model inner-shell specs differ")
        if (
            getattr(self.dataset, "ss_inner_shell_spec", None)
            != self.ss_inner_shell_spec
        ):
            raise SSInnerShellTrainerError("trainer/dataset inner-shell specs differ")
        probabilities = self.conditionwise_cfg_spec.probability_map
        if probabilities.get("occupancy_normal", 0.0) != 0.0:
            raise SSInnerShellTrainerError(
                "inner-shell recipe bundles occupied flag/normal/relation; "
                "occupancy_normal independent dropout must be zero"
            )

    def prepare_dataloader(self, **kwargs) -> None:
        """Build workers with ``spawn`` so native geometry state is not forked."""
        del kwargs
        self.data_sampler = ResumableSampler(
            self.dataset,
            shuffle=True,
            resume_policy=self.sampler_resume_policy,
        )
        self.data_sampler.set_resume_context(
            batch_size_per_gpu=self.batch_size_per_gpu,
            batch_split=self.batch_split,
            dataloader_drop_last=True,
        )
        if self.num_workers is None or self.num_workers == -1:
            num_workers = max(
                1,
                int(
                    np.ceil(
                        (os.cpu_count() - 16) / torch.cuda.device_count()
                    )
                ),
            )
        else:
            num_workers = int(self.num_workers)
        if num_workers < 0:
            raise SSInnerShellTrainerError("num_workers cannot be negative")

        worker_options: dict[str, Any] = {}
        if num_workers > 0:
            worker_options = {
                "multiprocessing_context": "spawn",
                "worker_init_fn": _initialize_inner_shell_worker,
            }
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            collate_fn=(
                self.dataset.collate_fn
                if hasattr(self.dataset, "collate_fn")
                else None
            ),
            sampler=self.data_sampler,
            **worker_options,
        )
        self.data_iterator = cycle(self.dataloader)
        if not torch.distributed.is_initialized() or (
            torch.distributed.get_rank() == 0
        ):
            method = "spawn" if num_workers > 0 else "synchronous"
            print(
                "[SS-INNER-SHELL-WORKER-SAFETY] "
                f"workers={num_workers} start_method={method} "
                f"faulthandler={num_workers > 0}",
                flush=True,
            )

    @staticmethod
    def _take_exact_kwargs(
        kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        inner = kwargs.pop(INNER_SHELL_KEY, None)
        statistics = kwargs.pop("ss_inner_shell_statistics", None)
        raw, audit = ExactDepthFloorSSFlowMatchingCFGTrainer._take_exact_kwargs(
            kwargs
        )
        raw[INNER_SHELL_KEY] = inner
        audit["ss_inner_shell_statistics"] = statistics
        return raw, audit

    def _extend_condition(
        self,
        condition: Mapping[str, torch.Tensor],
        *,
        exact_raw: Mapping[str, torch.Tensor],
        audit: Mapping[str, Any],
        training: bool,
        sample_keys: list[str] | tuple[str, ...] = (),
        occurrence: int = 0,
    ):
        parent = super()._extend_condition(
            condition,
            exact_raw=exact_raw,
            audit=audit,
            training=training,
            sample_keys=sample_keys,
            occurrence=occurrence,
        )
        values, visible, invisible, visibility_drop, completion_drop = (
            unpack_amodal_ddp_condition(parent)
        )
        model = self.models["denoiser"]
        raw_inner = _flatten_inner_mask(
            exact_raw.get(INNER_SHELL_KEY), resolution=int(model.resolution)
        )
        device = values["global"].device
        raw_inner = raw_inner.to(device=device)
        batch_size = int(raw_inner.shape[0])
        if training:
            joint, effective = _base_cfg_masks(self, batch_size, device)
            occupancy_drop = effective.get(
                "occupancy", torch.zeros_like(joint)
            )
            coupled_drop = joint | occupancy_drop
        else:
            coupled_drop = torch.zeros(
                batch_size, dtype=torch.bool, device=device
            )
        keep = ~coupled_drop[:, None, None]
        post_cfg_inner = raw_inner & keep

        values["preoccupied_surface_normal"] = (
            values["preoccupied_surface_normal"]
            * keep.to(values["preoccupied_surface_normal"].dtype)
        ).contiguous()
        values["occupied_normal_valid_mask"] = (
            values["occupied_normal_valid_mask"] & keep
        ).contiguous()
        values["physical_relation_cfg_mask"] = (
            values["physical_relation_cfg_mask"] & keep
        ).contiguous()
        values[INNER_SHELL_KEY] = post_cfg_inner.contiguous()
        if tuple(values) != model.inner_shell_condition_keys:
            raise SSInnerShellTrainerError(
                "inner-shell condition insertion order differs from model ABI"
            )

        statistics = audit.get("ss_inner_shell_statistics")
        if statistics is not None:
            if (
                not isinstance(statistics, torch.Tensor)
                or statistics.dtype != torch.int64
                or statistics.shape != (batch_size, len(INNER_SHELL_STAT_NAMES))
            ):
                raise SSInnerShellTrainerError(
                    "ss_inner_shell_statistics must be int64 [B,8]"
                )
            self._last_ss_inner_shell_statistics = statistics.detach()
        else:
            self._last_ss_inner_shell_statistics = None
        self._last_ss_inner_shell_raw_mask = raw_inner.detach()
        self._last_ss_inner_shell_mask = post_cfg_inner.detach()
        self._last_ss_inner_shell_cfg_drop = coupled_drop.detach()

        if model.amodal_completion_spec.enabled:
            if visible is None or invisible is None:
                raise SSInnerShellTrainerError(
                    "enabled amodal attention lost its DDP carrier"
                )
            return pack_amodal_ddp_condition(
                values,
                amodal_visible_token_mask=visible,
                amodal_invisible_token_mask=invisible,
                visibility_depth_dropped=visibility_drop,
                amodal_completion_dropped=completion_drop,
            )
        return values

    def get_inference_cond(self, cond, **kwargs):
        """Build a negative with an explicit all-zero inner-shell mask."""
        exact_raw, audit = self._take_exact_kwargs(kwargs)
        result = ImageConditionedProjFlowMatchingCFGTrainer.get_inference_cond(
            self, cond, **kwargs
        )
        positive = self._extend_condition(
            result["cond"],
            exact_raw=exact_raw,
            audit=audit,
            training=False,
        )
        negative_values = self._make_ss_unconditional_occlusion_free(
            result["neg_cond"]
        )
        model = self.models["denoiser"]
        exact = _flatten_exact_payload(
            exact_raw, resolution=int(model.resolution)
        )
        positive_values, positive_visible, positive_invisible, _, _ = (
            unpack_amodal_ddp_condition(positive)
        )
        reference = positive_values["depth_valid_mask"]
        negative_values["depth_valid_mask"] = torch.zeros_like(reference)
        negative_values.update(
            {
                "surface_offset_cells": torch.zeros_like(
                    exact["surface_offset_cells"], device=reference.device
                ),
                "ray_direction_local": torch.zeros_like(
                    exact["ray_direction_local"], device=reference.device
                ),
                "floor_surface_mask": torch.zeros_like(
                    exact["floor_surface_mask"], device=reference.device
                ),
                "physical_attribute_ids": exact["physical_attribute_ids"].to(
                    device=reference.device
                ),
                "physical_attribute_valid_mask": torch.zeros_like(
                    exact["physical_attribute_valid_mask"],
                    device=reference.device,
                ),
                "physical_relation_cfg_mask": torch.zeros_like(
                    exact["physical_attribute_valid_mask"],
                    device=reference.device,
                ),
                INNER_SHELL_KEY: torch.zeros_like(
                    _flatten_inner_mask(
                        exact_raw.get(INNER_SHELL_KEY),
                        resolution=int(model.resolution),
                    ),
                    device=reference.device,
                ),
            }
        )
        if tuple(negative_values) != model.inner_shell_condition_keys:
            raise SSInnerShellTrainerError("negative inner-shell ABI differs")
        if model.amodal_completion_spec.enabled:
            if positive_visible is None or positive_invisible is None:
                raise SSInnerShellTrainerError(
                    "positive amodal carrier is absent at inference"
                )
            negative = pack_amodal_ddp_condition(
                negative_values,
                amodal_visible_token_mask=torch.zeros_like(positive_visible),
                amodal_invisible_token_mask=torch.zeros_like(positive_invisible),
            )
        else:
            negative = negative_values
        return {**result, "cond": positive, "neg_cond": negative}

    def training_losses(self, x_0, cond=None, **kwargs):
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        raw = getattr(self, "_last_ss_inner_shell_raw_mask", None)
        active = getattr(self, "_last_ss_inner_shell_mask", None)
        dropped = getattr(self, "_last_ss_inner_shell_cfg_drop", None)
        if isinstance(raw, torch.Tensor):
            status["inner_shell_raw_cell_fraction"] = raw.float().mean()
        if isinstance(active, torch.Tensor):
            status["inner_shell_post_cfg_cell_fraction"] = active.float().mean()
        if isinstance(dropped, torch.Tensor):
            status["inner_shell_cfg_drop_fraction"] = dropped.float().mean()
        statistics = getattr(self, "_last_ss_inner_shell_statistics", None)
        if isinstance(statistics, torch.Tensor):
            for index, name in enumerate(INNER_SHELL_STAT_NAMES):
                status[f"inner_shell_data/{name}_mean"] = (
                    statistics[:, index].float().mean()
                )
        gates = self.models["denoiser"].inner_shell_gate_values()
        if gates:
            stacked = torch.stack(list(gates.values()))
            status["inner_shell_gate_mean"] = stacked.mean()
            status["inner_shell_gate_absmax"] = stacked.abs().max()
            for block_index, gate in gates.items():
                status[f"inner_shell_gate_block_{block_index:02d}"] = gate
        return terms, status


__all__ = [
    "SSInnerShellExactDepthFloorSSFlowMatchingCFGTrainer",
    "SSInnerShellTrainerError",
]
