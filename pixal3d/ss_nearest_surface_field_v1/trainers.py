"""Training, CFG, warm-start, and W&B integration for the R16 field."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch

from ..amodal_robustness_v1.attention import (
    pack_amodal_ddp_condition,
    unpack_amodal_ddp_condition,
)
from ..amodal_robustness_v1.trainers import (
    _base_cfg_masks,
    _bool_batch_draw,
)
from ..exact_depth_floor_v1.trainers import (
    ExactDepthFloorSSFlowMatchingCFGTrainer,
    ExactDepthFloorTrainerError,
)
from ..ss_inner_shell_v1.attention import inner_shell_state_keys
from ..ss_inner_shell_v1.trainers import (
    SSInnerShellExactDepthFloorSSFlowMatchingCFGTrainer,
    SSInnerShellTrainerError,
)
from .config import SSNearestSurfaceFieldSpec
from .geometry import (
    SURFACE_CFG_KEEP_KEY,
    SURFACE_DIRECTION_KEY,
    SURFACE_FIELD_STAT_NAMES,
    SURFACE_NORMAL_KEY,
    SURFACE_USDF_KEY,
)
from .models import (
    FRESH_BASE_SUCCESSOR,
    INITIALIZATION_MODES,
    WARMSTART_INNER_SHELL,
)
from .vector_policy import UnitVectorSamplerResumeMixin


class SSNearestSurfaceFieldTrainerError(SSInnerShellTrainerError):
    """Stable failure for a model/data/trainer field disagreement."""


class SSNearestSurfaceFieldOnlyTrainerError(ExactDepthFloorTrainerError):
    """Stable failure for the released-checkpoint field-only family."""


def _source_keys_and_inner_digest(
    path: Path,
) -> tuple[set[str], torch.Tensor | None]:
    """Inspect a multi-GiB source without reading its payload twice."""
    digest_key = "ss_inner_shell_contract_digest"
    if path.name.casefold().endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            digest = (
                handle.get_tensor(digest_key).detach().cpu().clone()
                if digest_key in keys
                else None
            )
        return keys, digest
    try:
        source = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except (RuntimeError, TypeError):
        source = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(source, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in source.items()
    ):
        raise SSNearestSurfaceFieldTrainerError(
            "nearest-surface source must be a flat tensor state dict"
        )
    keys = set(source)
    digest = (
        source[digest_key].detach().cpu().clone()
        if digest_key in source
        else None
    )
    del source
    return keys, digest


def _flatten_surface_field(
    raw: Mapping[str, Any], *, resolution: int
) -> dict[str, torch.Tensor]:
    usdf = raw.get(SURFACE_USDF_KEY)
    direction = raw.get(SURFACE_DIRECTION_KEY)
    normal = raw.get(SURFACE_NORMAL_KEY)
    shape = (resolution,) * 3
    if (
        not isinstance(usdf, torch.Tensor)
        or not torch.is_floating_point(usdf)
        or usdf.ndim != 4
        or tuple(usdf.shape[1:]) != shape
    ):
        raise SSNearestSurfaceFieldTrainerError(
            f"{SURFACE_USDF_KEY} must be floating [B,{resolution},{resolution},{resolution}]"
        )
    batch_size = int(usdf.shape[0])
    if (
        not isinstance(direction, torch.Tensor)
        or not torch.is_floating_point(direction)
        or direction.shape != (batch_size, *shape, 3)
        or not isinstance(normal, torch.Tensor)
        or not torch.is_floating_point(normal)
        or normal.shape != (batch_size, *shape, 3)
    ):
        raise SSNearestSurfaceFieldTrainerError(
            "nearest-surface direction/normal dense tensor contract differs"
        )
    tokens = resolution**3
    values = {
        SURFACE_USDF_KEY: usdf.reshape(batch_size, tokens, 1).contiguous(),
        SURFACE_DIRECTION_KEY: direction.reshape(
            batch_size, tokens, 3
        ).contiguous(),
        SURFACE_NORMAL_KEY: normal.reshape(batch_size, tokens, 3).contiguous(),
    }
    if (
        not bool(torch.isfinite(values[SURFACE_USDF_KEY]).all())
        or not bool(torch.isfinite(values[SURFACE_DIRECTION_KEY]).all())
        or not bool(torch.isfinite(values[SURFACE_NORMAL_KEY]).all())
        or bool(
            (
                (values[SURFACE_USDF_KEY] < 0.0)
                | (values[SURFACE_USDF_KEY] > 1.0)
            ).any()
        )
    ):
        raise SSNearestSurfaceFieldTrainerError(
            "nearest-surface descriptors are non-finite or out of range"
        )
    return values


class SSNearestSurfaceFieldSSFlowMatchingCFGTrainer(
    UnitVectorSamplerResumeMixin,
    SSInnerShellExactDepthFloorSSFlowMatchingCFGTrainer
):
    """Append field tensors using the already-realized occupancy CFG draw."""

    def __init__(
        self,
        *args,
        ss_nearest_surface_field: Mapping[str, Any] | None = None,
        nearest_surface_initialization_mode: str = WARMSTART_INNER_SHELL,
        **kwargs,
    ) -> None:
        self.ss_nearest_surface_field_spec = (
            SSNearestSurfaceFieldSpec.from_mapping(ss_nearest_surface_field)
        )
        if nearest_surface_initialization_mode not in INITIALIZATION_MODES:
            raise SSNearestSurfaceFieldTrainerError(
                "unsupported nearest-surface initialization mode"
            )
        self.nearest_surface_initialization_mode = str(
            nearest_surface_initialization_mode
        )
        super().__init__(
            *args,
            _allow_relation_without_floor=(
                self.ss_nearest_surface_field_spec.use_nearest_surface_relation
            ),
            **kwargs,
        )
        model = self.models["denoiser"]
        if (
            getattr(model, "ss_nearest_surface_field_spec", None)
            != self.ss_nearest_surface_field_spec
        ):
            raise SSNearestSurfaceFieldTrainerError(
                "trainer/model nearest-surface specs differ"
            )
        if (
            getattr(self.dataset, "ss_nearest_surface_field_spec", None)
            != self.ss_nearest_surface_field_spec
        ):
            raise SSNearestSurfaceFieldTrainerError(
                "trainer/dataset nearest-surface specs differ"
            )
        if (
            getattr(model, "nearest_surface_initialization_mode", None)
            != self.nearest_surface_initialization_mode
        ):
            raise SSNearestSurfaceFieldTrainerError(
                "trainer/model initialization modes differ"
            )

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        """Distinguish a complete V1 source from a true released/base source."""
        if set(finetune_ckpt) != {"denoiser"}:
            raise SSNearestSurfaceFieldTrainerError(
                "nearest-surface migration requires exactly one RAW denoiser"
            )
        path = Path(str(finetune_ckpt["denoiser"])).expanduser().resolve(
            strict=True
        )
        if "ema" in path.name.casefold():
            raise SSNearestSurfaceFieldTrainerError(
                "nearest-surface migration requires RAW, not EMA"
            )
        source_keys, source_inner_digest = _source_keys_and_inner_digest(path)
        model = self.models["denoiser"]
        required_inner = set(inner_shell_state_keys(int(model.num_blocks))) | {
            "ss_inner_shell_contract_digest"
        }
        present_inner = required_inner & source_keys
        if self.nearest_surface_initialization_mode == WARMSTART_INNER_SHELL:
            missing_inner = required_inner - source_keys
            if missing_inner:
                raise SSNearestSurfaceFieldTrainerError(
                    "warm-start source is not a complete inner-shell V1 family: "
                    f"{sorted(missing_inner)[:8]}"
                )
            target = model.state_dict()
            if source_inner_digest is None or not torch.equal(
                source_inner_digest,
                target["ss_inner_shell_contract_digest"].detach().cpu(),
            ):
                raise SSNearestSurfaceFieldTrainerError(
                    "warm-start inner-shell semantic digest differs"
                )
        elif present_inner:
            raise SSNearestSurfaceFieldTrainerError(
                "fresh-base source contains a partial or complete inner-shell "
                "family; select warmstart_inner_shell_v1_complete instead"
            )
        result = super().finetune_from(
            finetune_ckpt, projection_policy=projection_policy
        )
        if self.is_master:
            receipt = {
                "schema_version": "pixal3d-ss-nearest-surface-init-v1",
                "initialization_mode": self.nearest_surface_initialization_mode,
                "source_path": str(path),
                "optimizer_ema_sampler_step": "fresh",
                "legacy_inner_required": (
                    self.nearest_surface_initialization_mode
                    == WARMSTART_INNER_SHELL
                ),
            }
            payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(
                "utf-8"
            )
            receipt_path = (
                Path(self.output_dir) / "ss_nearest_surface_initialization_v1.json"
            )
            if receipt_path.exists():
                if receipt_path.read_bytes() != payload:
                    raise SSNearestSurfaceFieldTrainerError(
                        "existing nearest-surface initialization receipt differs"
                    )
            else:
                with receipt_path.open("xb") as handle:
                    handle.write(payload)
            print(
                "[SS-NEAREST-SURFACE] model-only initialization complete "
                f"mode={self.nearest_surface_initialization_mode} "
                f"receipt={receipt_path}",
                flush=True,
            )
        return result

    @staticmethod
    def _take_exact_kwargs(
        kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        field = {
            key: kwargs.pop(key, None)
            for key in (
                SURFACE_USDF_KEY,
                SURFACE_DIRECTION_KEY,
                SURFACE_NORMAL_KEY,
            )
        }
        statistics = kwargs.pop("ss_nearest_surface_field_statistics", None)
        raw, audit = (
            SSInnerShellExactDepthFloorSSFlowMatchingCFGTrainer._take_exact_kwargs(
                kwargs
            )
        )
        raw.update(field)
        audit["ss_nearest_surface_field_statistics"] = statistics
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
        raw = _flatten_surface_field(
            exact_raw, resolution=int(model.resolution)
        )
        device = values["global"].device
        raw = {key: value.to(device=device) for key, value in raw.items()}
        batch_size = int(raw[SURFACE_USDF_KEY].shape[0])
        coupled_drop = getattr(self, "_last_ss_inner_shell_cfg_drop", None)
        if (
            not isinstance(coupled_drop, torch.Tensor)
            or coupled_drop.dtype != torch.bool
            or coupled_drop.shape != (batch_size,)
        ):
            raise SSNearestSurfaceFieldTrainerError(
                "nearest surface lost the realized occupancy CFG draw"
            )
        keep = (~coupled_drop).reshape(batch_size, 1, 1)
        values[SURFACE_USDF_KEY] = raw[SURFACE_USDF_KEY]
        values[SURFACE_DIRECTION_KEY] = raw[SURFACE_DIRECTION_KEY]
        values[SURFACE_NORMAL_KEY] = raw[SURFACE_NORMAL_KEY]
        values[SURFACE_CFG_KEEP_KEY] = keep.contiguous()
        if tuple(values) != model.nearest_surface_condition_keys:
            raise SSNearestSurfaceFieldTrainerError(
                "nearest-surface condition insertion order differs from model ABI"
            )
        statistics = audit.get("ss_nearest_surface_field_statistics")
        if statistics is not None:
            if (
                not isinstance(statistics, torch.Tensor)
                or statistics.dtype != torch.int64
                or statistics.shape
                != (batch_size, len(SURFACE_FIELD_STAT_NAMES))
            ):
                raise SSNearestSurfaceFieldTrainerError(
                    "nearest-surface statistics must be int64 [B,S]"
                )
            self._last_nearest_surface_statistics = statistics.detach()
        else:
            self._last_nearest_surface_statistics = None
        raw_active = (
            (raw[SURFACE_NORMAL_KEY].abs().sum(dim=-1, keepdim=True) > 0)
            | (raw[SURFACE_DIRECTION_KEY].abs().sum(dim=-1, keepdim=True) > 0)
            | (raw[SURFACE_USDF_KEY] > 0)
        )
        self._last_nearest_surface_raw_active = raw_active.detach()
        self._last_nearest_surface_keep = keep.detach()
        if model.amodal_completion_spec.enabled:
            if visible is None or invisible is None:
                raise SSNearestSurfaceFieldTrainerError(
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
        """Keep positive geometry but projection-mask the negative branch."""
        result = super().get_inference_cond(cond, **kwargs)
        positive_values, positive_visible, positive_invisible, _, _ = (
            unpack_amodal_ddp_condition(result["cond"])
        )
        negative_values, _, _, _, _ = unpack_amodal_ddp_condition(
            result["neg_cond"]
        )
        for key in (
            SURFACE_USDF_KEY,
            SURFACE_DIRECTION_KEY,
            SURFACE_NORMAL_KEY,
        ):
            negative_values[key] = positive_values[key]
        negative_values[SURFACE_CFG_KEEP_KEY] = torch.zeros_like(
            positive_values[SURFACE_CFG_KEEP_KEY]
        )
        model = self.models["denoiser"]
        if tuple(negative_values) != model.nearest_surface_condition_keys:
            raise SSNearestSurfaceFieldTrainerError(
                "negative nearest-surface ABI differs"
            )
        if model.amodal_completion_spec.enabled:
            assert positive_visible is not None and positive_invisible is not None
            negative = pack_amodal_ddp_condition(
                negative_values,
                amodal_visible_token_mask=torch.zeros_like(positive_visible),
                amodal_invisible_token_mask=torch.zeros_like(
                    positive_invisible
                ),
            )
        else:
            negative = negative_values
        return {**result, "neg_cond": negative}

    def training_losses(self, x_0, cond=None, **kwargs):
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        active = getattr(self, "_last_nearest_surface_raw_active", None)
        keep = getattr(self, "_last_nearest_surface_keep", None)
        if isinstance(active, torch.Tensor):
            status["nearest_surface_raw_active_cell_fraction"] = (
                active.float().mean()
            )
        if isinstance(keep, torch.Tensor):
            status["nearest_surface_cfg_keep_fraction"] = keep.float().mean()
            if isinstance(active, torch.Tensor):
                status["nearest_surface_post_cfg_active_cell_fraction"] = (
                    (active & keep).float().mean()
                )
        statistics = getattr(self, "_last_nearest_surface_statistics", None)
        if isinstance(statistics, torch.Tensor):
            for index, name in enumerate(SURFACE_FIELD_STAT_NAMES):
                status[f"nearest_surface_data/{name}_mean"] = (
                    statistics[:, index].float().mean()
                )
        gates = self.models["denoiser"].nearest_surface_gate_values()
        if gates:
            stacked = torch.stack(list(gates.values()))
            status["nearest_surface_gate_mean"] = stacked.mean()
            status["nearest_surface_gate_absmax"] = stacked.abs().max()
            for block_index, gate in gates.items():
                status[f"nearest_surface_gate_block_{block_index:02d}"] = gate
        return terms, status


class SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer(
    UnitVectorSamplerResumeMixin,
    ExactDepthFloorSSFlowMatchingCFGTrainer
):
    """Inject only T-uSDF/direction/normal with an independent CFG draw."""

    def _publish_relation_type_statistics_once(self) -> None:
        """Publish successor semantics instead of the legacy floor flag.

        This method is dynamically dispatched from the exact-depth parent
        constructor.  The object-edge statistics still come from the same
        read-only SQLite index, while analytic-floor ONTO is owned by the
        nearest-surface winner rather than ``ExactDepthFloorSpec.use_floor``.
        """
        if not self.is_master:
            return
        relation_index = getattr(
            self.dataset, "simulation_relation_index", None
        )
        spec = self.ss_nearest_surface_field_spec
        floor_onto_enabled = bool(
            spec.use_nearest_surface_relation
            and spec.include_analytic_floor
            and self.exact_depth_floor_spec.use_physical_relation
        )
        metrics: dict[str, int | float] = {
            "data/relation_index_enabled": int(relation_index is not None),
            "data/floor_onto_enabled": int(floor_onto_enabled),
            "data/nearest_surface_relation_enabled": int(
                spec.use_nearest_surface_relation
            ),
        }
        if relation_index is None:
            print(
                "[SS-NEAREST-RELATION-STATS] simulation index absent",
                flush=True,
            )
        else:
            statistics = relation_index.relation_type_statistics()
            counts = statistics["counts"]
            fractions = statistics["fractions"]
            metrics["data/relation_index_row_count"] = int(
                statistics["relation_row_count"]
            )
            fields = []
            for name in ("none", "onto", "contact", "contain", "lean"):
                count = int(counts[name])
                fraction = float(fractions[name])
                metrics[f"data/relation_count/{name}"] = count
                metrics[f"data/relation_fraction/{name}"] = fraction
                fields.append(f"{name}={count:,} ({fraction:.2%})")
            print(
                "[SS-NEAREST-RELATION-STATS] object-edge rows: "
                + ", ".join(fields)
                + f"; nearest-floor ONTO={int(floor_onto_enabled)}",
                flush=True,
            )
        wandb_run = getattr(self, "wandb_run", None)
        if wandb_run is not None:
            wandb_run.log(metrics, step=int(self.step))
            for name, value in metrics.items():
                wandb_run.summary[name] = value

    def __init__(
        self,
        *args,
        ss_nearest_surface_field: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self.ss_nearest_surface_field_spec = (
            SSNearestSurfaceFieldSpec.from_mapping(ss_nearest_surface_field)
        )
        spec = self.ss_nearest_surface_field_spec
        if spec.use_legacy_preoccupied_geometry or spec.use_legacy_inner_shell:
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "field-only trainer rejects occupancy and inner-shell inputs"
            )
        if (
            spec.cfg_policy
            != "independent_nearest_surface_projection_then_keep_v1"
        ):
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "field-only trainer requires independent nearest-surface CFG"
            )
        super().__init__(
            *args,
            _allow_relation_without_floor=spec.use_nearest_surface_relation,
            **kwargs,
        )
        model = self.models["denoiser"]
        if getattr(model, "ss_nearest_surface_field_spec", None) != spec:
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "trainer/model nearest-surface specs differ"
            )
        if getattr(self.dataset, "ss_nearest_surface_field_spec", None) != spec:
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "trainer/dataset nearest-surface specs differ"
            )
        if (
            spec.use_nearest_surface_relation
            != self.exact_depth_floor_spec.use_physical_relation
        ):
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "nearest relation and physical relation branch differ"
            )
        probabilities = self.conditionwise_cfg_spec.probability_map
        for name in ("occupancy", "occupancy_normal"):
            if probabilities.get(name, 0.0) != 0.0:
                raise SSNearestSurfaceFieldOnlyTrainerError(
                    f"field-only recipe requires {name} CFG probability zero"
                )

    @staticmethod
    def _take_exact_kwargs(
        kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        field = {
            key: kwargs.pop(key, None)
            for key in (
                SURFACE_USDF_KEY,
                SURFACE_DIRECTION_KEY,
                SURFACE_NORMAL_KEY,
            )
        }
        statistics = kwargs.pop("ss_nearest_surface_field_statistics", None)
        relation_counts = kwargs.pop(
            "ss_nearest_surface_relation_counts", None
        )
        raw, audit = ExactDepthFloorSSFlowMatchingCFGTrainer._take_exact_kwargs(
            kwargs
        )
        raw.update(field)
        audit["ss_nearest_surface_field_statistics"] = statistics
        audit["ss_nearest_surface_relation_counts"] = relation_counts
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
        raw = _flatten_surface_field(
            exact_raw, resolution=int(model.resolution)
        )
        device = values["global"].device
        raw = {key: value.to(device=device) for key, value in raw.items()}
        batch_size = int(raw[SURFACE_USDF_KEY].shape[0])

        zero_keys = (
            "preoccupied_mask",
            "preoccupied_surface_normal",
            "occupied_embedding_valid_mask",
            "occupied_normal_valid_mask",
            "floor_surface_mask",
        )
        for key in zero_keys:
            value = values.get(key)
            if not isinstance(value, torch.Tensor) or bool(value.bool().any()):
                raise SSNearestSurfaceFieldOnlyTrainerError(
                    f"field-only legacy condition is nonzero: {key}"
                )

        if training:
            joint, _ = _base_cfg_masks(self, batch_size, device)
        else:
            joint = torch.zeros(batch_size, dtype=torch.bool, device=device)
        independent_drop = torch.zeros_like(joint)
        if training:
            independent_drop = _bool_batch_draw(
                self,
                batch_size=batch_size,
                probability=(
                    self.ss_nearest_surface_field_spec.cfg_dropout_probability
                ),
                purpose="cfg_independent_dropout/nearest_surface_field",
                device=device,
            )
        effective_drop = joint | independent_drop
        keep = (~effective_drop).reshape(batch_size, 1, 1)
        active = (
            (raw[SURFACE_NORMAL_KEY].abs().sum(dim=-1, keepdim=True) > 0)
            | (raw[SURFACE_DIRECTION_KEY].abs().sum(dim=-1, keepdim=True) > 0)
            | (raw[SURFACE_USDF_KEY] > 0)
        )
        relation_valid = values["physical_attribute_valid_mask"]
        relation_cfg = values["physical_relation_cfg_mask"]
        relation_ids = values["physical_attribute_ids"]
        if self.ss_nearest_surface_field_spec.use_nearest_surface_relation:
            if (
                not torch.equal(relation_valid, active)
                or bool((relation_cfg & ~relation_valid).any())
                or bool((relation_ids[~relation_valid[..., 0]] != 0).any())
            ):
                raise SSNearestSurfaceFieldOnlyTrainerError(
                    "nearest relation tensors differ from the active field"
                )
            values["physical_relation_cfg_mask"] = (
                relation_cfg & keep
            ).contiguous()
            parent_relation_drop = getattr(
                self, "_last_physical_relation_drop", None
            )
            if isinstance(parent_relation_drop, torch.Tensor):
                self._last_physical_relation_drop = (
                    parent_relation_drop | effective_drop
                ).detach()
        elif bool(relation_valid.any()) or bool(relation_cfg.any()):
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "disabled nearest relation received active tensors"
            )
        values[SURFACE_USDF_KEY] = raw[SURFACE_USDF_KEY]
        values[SURFACE_DIRECTION_KEY] = raw[SURFACE_DIRECTION_KEY]
        values[SURFACE_NORMAL_KEY] = raw[SURFACE_NORMAL_KEY]
        values[SURFACE_CFG_KEEP_KEY] = keep.contiguous()
        if tuple(values) != model.nearest_surface_condition_keys:
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "field-only nearest-surface insertion order differs"
            )

        statistics = audit.get("ss_nearest_surface_field_statistics")
        if statistics is not None:
            if (
                not isinstance(statistics, torch.Tensor)
                or statistics.dtype != torch.int64
                or statistics.shape
                != (batch_size, len(SURFACE_FIELD_STAT_NAMES))
            ):
                raise SSNearestSurfaceFieldOnlyTrainerError(
                    "nearest-surface statistics must be int64 [B,S]"
                )
            self._last_nearest_surface_statistics = statistics.detach()
        else:
            self._last_nearest_surface_statistics = None
        relation_counts = audit.get("ss_nearest_surface_relation_counts")
        if relation_counts is not None:
            if (
                not isinstance(relation_counts, torch.Tensor)
                or relation_counts.dtype != torch.int64
                or relation_counts.shape != (batch_size, 5)
            ):
                raise SSNearestSurfaceFieldOnlyTrainerError(
                    "nearest relation counts must be int64 [B,5]"
                )
            self._last_nearest_surface_relation_counts = (
                relation_counts.detach()
            )
        else:
            self._last_nearest_surface_relation_counts = None
        self._last_nearest_surface_raw_active = active.detach()
        self._last_nearest_surface_keep = keep.detach()
        self._last_nearest_surface_independent_drop = independent_drop.detach()
        self._last_nearest_surface_effective_drop = effective_drop.detach()
        if model.amodal_completion_spec.enabled:
            if visible is None or invisible is None:
                raise SSNearestSurfaceFieldOnlyTrainerError(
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
        """Keep the positive field and remove it from the CFG negative."""
        result = super().get_inference_cond(cond, **kwargs)
        positive_values, positive_visible, positive_invisible, _, _ = (
            unpack_amodal_ddp_condition(result["cond"])
        )
        negative_values, _, _, _, _ = unpack_amodal_ddp_condition(
            result["neg_cond"]
        )
        for key in (
            SURFACE_USDF_KEY,
            SURFACE_DIRECTION_KEY,
            SURFACE_NORMAL_KEY,
        ):
            negative_values[key] = positive_values[key]
        negative_values[SURFACE_CFG_KEEP_KEY] = torch.zeros_like(
            positive_values[SURFACE_CFG_KEEP_KEY]
        )
        model = self.models["denoiser"]
        if tuple(negative_values) != model.nearest_surface_condition_keys:
            raise SSNearestSurfaceFieldOnlyTrainerError(
                "negative field-only nearest-surface ABI differs"
            )
        if model.amodal_completion_spec.enabled:
            assert positive_visible is not None and positive_invisible is not None
            negative = pack_amodal_ddp_condition(
                negative_values,
                amodal_visible_token_mask=torch.zeros_like(positive_visible),
                amodal_invisible_token_mask=torch.zeros_like(
                    positive_invisible
                ),
            )
        else:
            negative = negative_values
        return {**result, "neg_cond": negative}

    def training_losses(self, x_0, cond=None, **kwargs):
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        active = getattr(self, "_last_nearest_surface_raw_active", None)
        keep = getattr(self, "_last_nearest_surface_keep", None)
        independent = getattr(
            self, "_last_nearest_surface_independent_drop", None
        )
        effective = getattr(self, "_last_nearest_surface_effective_drop", None)
        if isinstance(active, torch.Tensor):
            status["nearest_surface_raw_active_cell_fraction"] = (
                active.float().mean()
            )
        if isinstance(keep, torch.Tensor):
            status["nearest_surface_cfg_keep_fraction"] = keep.float().mean()
            if isinstance(active, torch.Tensor):
                status["nearest_surface_post_cfg_active_cell_fraction"] = (
                    (active & keep).float().mean()
                )
        if isinstance(independent, torch.Tensor):
            status["nearest_surface_cfg_independent_drop_fraction"] = (
                independent.float().mean()
            )
        if isinstance(effective, torch.Tensor):
            status["nearest_surface_cfg_effective_drop_fraction"] = (
                effective.float().mean()
            )
        statistics = getattr(self, "_last_nearest_surface_statistics", None)
        if isinstance(statistics, torch.Tensor):
            for index, name in enumerate(SURFACE_FIELD_STAT_NAMES):
                status[f"nearest_surface_data/{name}_mean"] = (
                    statistics[:, index].float().mean()
                )
        relation_counts = getattr(
            self, "_last_nearest_surface_relation_counts", None
        )
        if isinstance(relation_counts, torch.Tensor):
            names = ("none", "onto", "contact", "contain", "lean")
            total = relation_counts.sum(dim=1).float().clamp_min(1.0)
            for index, name in enumerate(names):
                status[f"nearest_surface_relation/{name}_cells_mean"] = (
                    relation_counts[:, index].float().mean()
                )
                status[f"nearest_surface_relation/{name}_fraction"] = (
                    relation_counts[:, index].float() / total
                ).mean()
        gates = self.models["denoiser"].nearest_surface_gate_values()
        if gates:
            stacked = torch.stack(list(gates.values()))
            status["nearest_surface_gate_mean"] = stacked.mean()
            status["nearest_surface_gate_absmax"] = stacked.abs().max()
            for block_index, gate in gates.items():
                status[f"nearest_surface_gate_block_{block_index:02d}"] = gate
        return terms, status


__all__ = [
    "SSNearestSurfaceFieldOnlySSFlowMatchingCFGTrainer",
    "SSNearestSurfaceFieldOnlyTrainerError",
    "SSNearestSurfaceFieldSSFlowMatchingCFGTrainer",
    "SSNearestSurfaceFieldTrainerError",
]
