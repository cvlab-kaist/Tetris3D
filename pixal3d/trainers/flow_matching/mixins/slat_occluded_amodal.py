"""Active occluded-amodal Shape-SLat conditioning and CFG ownership."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ....modules import sparse as sp
from ....modules.conditionwise_cfg import CFG_ALL_CONDITIONS
from ....modules.slat_occluded_amodal.checkpoint import (
    MIGRATION_MODE as ACTIVE_MIGRATION_MODE,
    SLatOccludedAmodalCheckpointError,
    canonical_migration_report_bytes,
    migration_report_sha256,
    prepare_released_proj_active_state,
    publish_migration_report_noreplace,
    validate_native_active_state_before_load,
)
from ....modules.slat_surface_field import SLatSurfaceFieldConditionError
from ....modules.slat_surface_field.checkpoint import (
    file_sha256,
    load_checkpoint_state_cpu,
    state_tensor_payload_sha256,
)
from ....utils.storage_guard import run_rank_zero_call
from .slat_occluded_amodal_dino_naf import (
    SLatOccludedAmodalDinoNafFeatureExtractor,
)
from .slat_surface_field import SLatSurfaceFieldConditioningMixin
from .slat_surface_field import _surface_field_consensus_token


ACTIVE_CONTEXT_KEYS = (
    "global",
    "global_image_valid_weight",
    "proj",
    "proj_dino_valid_weight",
    "proj_naf_valid_weight",
    "surface_field",
    "interaction_type_ids",
)

ALL_CONDITION_ACTIVE_CONTEXT_KEYS = (
    "global",
    "global_image_valid_weight",
    "proj",
    "proj_dino_valid_weight",
    "proj_naf_valid_weight",
    "surface_field",
    "surface_component_valid_mask",
    "interaction_type_ids",
)


class SLatOccludedAmodalConditioningMixin(SLatSurfaceFieldConditioningMixin):

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        model = self.models["denoiser"]
        if getattr(model, "slat_occlusion_capability", None) != (
            "masked_dual_null_v1"
        ):
            raise SLatSurfaceFieldConditionError(
                "active trainer requires masked_dual_null_v1"
            )
        module = getattr(self, "_image_cond_module", self.image_cond_model)
        if not isinstance(module, SLatOccludedAmodalDinoNafFeatureExtractor):
            raise SLatSurfaceFieldConditionError(
                "active trainer requires its online DINO+NAF conditioner"
            )
        if any(parameter.requires_grad for parameter in module.parameters()):
            raise SLatSurfaceFieldConditionError("DINO/NAF must remain frozen")
        trainable_ids = {
            id(parameter)
            for owned_model in self.models.values()
            for parameter in owned_model.parameters()
        }
        if trainable_ids & {id(parameter) for parameter in module.parameters()}:
            raise SLatSurfaceFieldConditionError(
                "frozen conditioner leaked into model/optimizer ownership"
            )

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        config = self.surface_field_finetune_config
        allowed = {
            "mode",
            "source_config_path",
            "source_config_sha256",
            "source_checkpoint_sha256",
            "checkpoint_kind",
            "uniform_wrapper_prefix",
            "semantic_topology_path",
            "semantic_topology_sha256",
        }
        portable_allowed = allowed | {
            "semantic_topology_dependency_overrides",
            "semantic_topology_sealed_dependencies",
        }
        is_portable = (
            isinstance(config, Mapping) and set(config) == portable_allowed
        )
        if (
            not isinstance(config, Mapping)
            or set(config) not in (allowed, portable_allowed)
            or config.get("mode") != ACTIVE_MIGRATION_MODE
            or set(finetune_ckpt) != {"denoiser"}
            or set(self.models) != {"denoiser"}
        ):
            raise SLatOccludedAmodalCheckpointError(
                "active released migration policy/schema differs"
            )
        portable_overrides = config.get("semantic_topology_dependency_overrides")
        portable_sealed = config.get("semantic_topology_sealed_dependencies")
        if is_portable and (
            not isinstance(portable_overrides, Mapping)
            or not isinstance(portable_sealed, list)
            or set(portable_overrides) != {
                "active_behavior_contract",
                "planning_freeze_receipt",
                "released_config",
                "released_raw_checkpoint",
                "reviewed_topology_v1",
            }
            or set(portable_sealed) != {
                "completed_join_manifest",
                "component_expectation",
                "final_runtime_expectation",
            }
        ):
            raise SLatOccludedAmodalCheckpointError(
                "active portable dependency relocation policy differs"
            )
        expected_checkpoint_sha = str(config["source_checkpoint_sha256"])
        expected_config_sha = str(config["source_config_sha256"])
        topology_sha = str(config["semantic_topology_sha256"])
        model = self.models["denoiser"]
        report_path = Path(self.output_dir) / (
            f"slat_occlusion_migration_{expected_checkpoint_sha[:12]}.json"
        )
        complete = None
        report = None
        source_path = None
        source_config_path = None
        topology_path = None
        try:
            source_raw = Path(finetune_ckpt["denoiser"])
            config_raw = Path(str(config["source_config_path"]))
            topology_raw = Path(str(config["semantic_topology_path"]))
            if any(path.is_symlink() for path in (source_raw, config_raw, topology_raw)):
                raise SLatOccludedAmodalCheckpointError(
                    "active migration inputs cannot be symlinks"
                )
            source_path = source_raw.resolve(strict=True)
            source_config_path = config_raw.resolve(strict=True)
            topology_path = topology_raw.resolve(strict=True)
            if (
                file_sha256(source_path) != expected_checkpoint_sha
                or file_sha256(source_config_path) != expected_config_sha
                or file_sha256(topology_path) != topology_sha
            ):
                raise SLatOccludedAmodalCheckpointError(
                    "active migration source/config/topology SHA differs"
                )
            source_config = json.loads(
                source_config_path.read_text(encoding="utf-8")
            )
            source_state = load_checkpoint_state_cpu(source_path)
            complete, report = prepare_released_proj_active_state(
                source_state,
                model,
                source_config=source_config,
                source_config_sha256=expected_config_sha,
                source_checkpoint_sha256=expected_checkpoint_sha,
                semantic_topology_path=topology_path,
                semantic_topology_sha256=topology_sha,
                semantic_topology_dependency_overrides=config.get(
                    "semantic_topology_dependency_overrides"
                ),
                semantic_topology_sealed_dependencies=tuple(
                    config.get("semantic_topology_sealed_dependencies", ())
                ),
                checkpoint_kind=str(config["checkpoint_kind"]),
                uniform_wrapper_prefix=str(config["uniform_wrapper_prefix"]),
            )
            local = {
                "error": None,
                "source_checkpoint_sha256": expected_checkpoint_sha,
                "source_config_sha256": expected_config_sha,
                "semantic_topology_sha256": topology_sha,
                "complete_state_payload_sha256": report[
                    "target_state_payload_sha256"
                ],
                "report_sha256": migration_report_sha256(report),
            }
        except Exception as exc:
            local = {
                "error": f"{type(exc).__name__}: {str(exc)[:2000]}",
                "source_checkpoint_sha256": None,
                "source_config_sha256": None,
                "semantic_topology_sha256": None,
                "complete_state_payload_sha256": None,
                "report_sha256": None,
            }
        statuses = [None for _ in range(self.world_size)]
        if self.world_size > 1:
            torch.distributed.all_gather_object(statuses, local)
        else:
            statuses[0] = local
        preflight_token = _surface_field_consensus_token(
            statuses,
            required_equal_fields=(
                "source_checkpoint_sha256",
                "source_config_sha256",
                "semantic_topology_sha256",
                "complete_state_payload_sha256",
                "report_sha256",
            ),
            label="active Shape-SLat released migration preflight",
        )
        assert complete is not None and report is not None
        assert source_path is not None and source_config_path is not None
        assert topology_path is not None
        expected_report_sha = migration_report_sha256(report)

        def publish_report() -> str:
            if (
                file_sha256(source_path) != expected_checkpoint_sha
                or file_sha256(source_config_path) != expected_config_sha
                or file_sha256(topology_path) != topology_sha
            ):
                raise SLatOccludedAmodalCheckpointError(
                    "active migration input changed before publication"
                )
            return publish_migration_report_noreplace(report_path, report)

        report_sha = run_rank_zero_call(
            publish_report,
            context="active Shape-SLat migration report publication",
        )
        try:
            report_bytes = report_path.resolve(strict=True).read_bytes()
            if (
                report_sha != expected_report_sha
                or hashlib.sha256(report_bytes).hexdigest() != expected_report_sha
                or report_bytes != canonical_migration_report_bytes(report)
            ):
                raise SLatOccludedAmodalCheckpointError(
                    "published active migration report differs"
                )
            model.load_state_dict(complete, strict=True)
            validate_native_active_state_before_load(
                model.state_dict(), model, label="migrated live active denoiser"
            )
            model._validate_surface_field_parameter_invariants(
                expect_zero_gate=True
            )
            model_states = {"denoiser": model.state_dict()}
            self._state_dicts_to_master_params(self.master_params, model_states)
            if self.is_master:
                for index, _ in enumerate(self.ema_rate):
                    self._state_dicts_to_master_params(
                        self.ema_params[index], model_states
                    )
            loaded_payload = state_tensor_payload_sha256(model.state_dict())
            mutation = {
                "error": None,
                "preflight_token": preflight_token,
                "report_sha256": report_sha,
                "model_payload_sha256": loaded_payload,
            }
        except BaseException as exc:
            self._surface_field_resume_invalid = True
            mutation = {
                "error": f"{type(exc).__name__}: {str(exc)[:2000]}",
                "preflight_token": None,
                "report_sha256": None,
                "model_payload_sha256": None,
            }
        mutation_statuses = [None for _ in range(self.world_size)]
        if self.world_size > 1:
            torch.distributed.all_gather_object(mutation_statuses, mutation)
        else:
            mutation_statuses[0] = mutation
        commit = _surface_field_consensus_token(
            mutation_statuses,
            required_equal_fields=(
                "preflight_token", "report_sha256", "model_payload_sha256"
            ),
            label="active Shape-SLat released migration commit",
        )
        if self.is_master:
            print(
                "Loaded released RAW projection checkpoint via "
                f"{ACTIVE_MIGRATION_MODE}; topology={topology_sha} "
                f"report={report_path} sha256={report_sha} commit={commit}"
            )
        if self.world_size > 1:
            torch.distributed.barrier()
            self.check_ddp()

    def _preflight_native_checkpoint_family(self, load_dir, step):
        """Extend the inherited family preflight with active digest checks."""
        prepared = super()._preflight_native_checkpoint_family(load_dir, step)
        normal, ema_states, misc, digest = prepared
        self._validate_slat_execution_resume(misc)
        self._validate_slat_wandb_resume(misc)
        model = self.models["denoiser"]
        validate_native_active_state_before_load(
            normal, model, label="native active normal denoiser"
        )
        for rate, ema in zip(self.ema_rate, ema_states):
            validate_native_active_state_before_load(
                ema, model, label=f"native active EMA {rate} denoiser"
            )
        active_preflight = {
            "surface_preflight_sha256": digest,
            "execution_receipt": misc.get(
                "slat_occlusion_execution_receipt"
            ),
            "wandb_identity": misc.get("slat_occlusion_wandb_identity"),
        }
        active_digest = hashlib.sha256(
            json.dumps(
                active_preflight,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return normal, ema_states, misc, active_digest

    def load(self, load_dir, step=0):
        """Restore the sampler-derived cumulative 3:7 diagnostics exactly."""
        super().load(load_dir, step)
        dataset_identity = getattr(
            self.dataset, "surface_field_dataset_identity", {}
        )
        if dataset_identity.get("schema_version") == (
            "pixal3d_comob_slat_dataset_identity_v1"
        ):
            self._slat_occlusion_cumulative_complete = 0
            self._slat_occlusion_cumulative_partial = 0
            if self.is_master:
                print(
                    "[COMOB-SLAT] native weights/optimizer/sampler resumed; "
                    "diagnostic-only cumulative variant counters reset",
                    flush=True,
                )
            return
        receipt = self.data_sampler.state_dict().get("active_cursor_receipt")
        if not isinstance(receipt, Mapping):
            raise SLatOccludedAmodalCheckpointError(
                "native active resume lacks sampler cursor receipt"
            )
        is_two_cohort = callable(
            getattr(self.data_sampler, "global_consumed_cohort_counts", None)
        )
        counts_key = (
            "global_consumed_variant_counts"
            if is_two_cohort
            else "global_consumed_variant_count"
        )
        counts = receipt.get(counts_key)
        if not isinstance(counts, Mapping) or set(counts) != {
            "complete", "partial"
        }:
            raise SLatOccludedAmodalCheckpointError(
                "native active resume variant counts differ"
            )
        self._slat_occlusion_cumulative_complete = int(counts["complete"])
        self._slat_occlusion_cumulative_partial = int(counts["partial"])
        if is_two_cohort:
            sampler_state = self.data_sampler.state_dict()
            cohort_counts = sampler_state.get("consumed_cohort_counts")
            if not isinstance(cohort_counts, Mapping) or set(cohort_counts) != {
                "complete_shared", "complete_only", "partial"
            }:
                raise SLatOccludedAmodalCheckpointError(
                    "native v2 resume cohort counts differ"
                )
            self._slat_two_cohort_cumulative = {
                key: int(value) for key, value in cohort_counts.items()
            }

    @staticmethod
    def _require_active_rows(
        coords: torch.Tensor,
        *values: sp.SparseTensor,
    ) -> None:
        if coords.dtype != torch.int32 or not coords.is_contiguous():
            raise SLatSurfaceFieldConditionError(
                "active latent coords must be contiguous int32"
            )
        for value in values:
            if (
                not isinstance(value, sp.SparseTensor)
                or value.coords.dtype != torch.int32
                or not value.coords.is_contiguous()
                or not torch.equal(coords, value.coords)
            ):
                raise SLatSurfaceFieldConditionError(
                    "active latent/query/surface rows differ"
                )

    def _prepare_surface_condition(
        self,
        cond,
        *,
        kwargs: dict[str, Any],
        training: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        surface_field = kwargs.pop("surface_field", None)
        interaction_type_ids = kwargs.pop("interaction_type_ids", None)
        projection_queries = kwargs.pop("projection_queries", None)
        projection_front_mask = kwargs.pop("projection_front_mask", None)
        projection_in_crop_mask = kwargs.pop("projection_in_crop_mask", None)
        coords = kwargs.pop("coords", None)
        surface_digest = kwargs.pop("surface_field_contract_digest", None)
        runtime_resolution = kwargs.pop("stage_runtime_grid_resolution", None)
        for label in (
            "pair_key",
            "sample_key",
            "variant",
            "cohort",
            "variant_occurrence",
            "logical_epoch",
            "logical_index",
            "visible_fraction",
            "surface_field_logical_key",
            "view_idx",
            "_dataset_name",
            "_sha256",
        ):
            kwargs.pop(label, None)
        if not isinstance(surface_field, sp.SparseTensor) or not isinstance(
            projection_queries, sp.SparseTensor
        ):
            raise SLatSurfaceFieldConditionError(
                "active surface/query conditions must be sparse"
            )
        if not isinstance(coords, torch.Tensor):
            raise SLatSurfaceFieldConditionError("active latent coords are missing")
        self._require_active_rows(coords, surface_field, projection_queries)
        rows = int(coords.shape[0])
        if (
            not isinstance(projection_front_mask, torch.Tensor)
            or projection_front_mask.dtype != torch.bool
            or projection_front_mask.shape != (rows,)
            or not isinstance(projection_in_crop_mask, torch.Tensor)
            or projection_in_crop_mask.dtype != torch.bool
            or projection_in_crop_mask.shape != (rows,)
            or not isinstance(interaction_type_ids, torch.Tensor)
            or interaction_type_ids.dtype != torch.int64
            or interaction_type_ids.shape != (rows,)
            or not interaction_type_ids.is_contiguous()
        ):
            raise SLatSurfaceFieldConditionError(
                "active projection masks/type IDs are not row aligned"
            )
        model = self.models["denoiser"]
        batch_size = int(surface_field.shape[0])
        self._require_digest_batch(
            surface_digest, model.surface_field_spec.digest_hex, batch_size
        )
        runtime_values = torch.as_tensor(runtime_resolution).reshape(-1)
        if runtime_values.numel() != batch_size or not bool(
            (runtime_values == 64).all()
        ):
            raise SLatSurfaceFieldConditionError("active runtime grid must be R64")
        model.surface_field_spec.validate_runtime_resolution(
            64,
            nominal_grid_resolution=model.resolution,
            pe_mode=model.pe_mode,
        )
        if surface_field.feats.dtype != torch.float32:
            raise SLatSurfaceFieldConditionError(
                "active surface descriptor must remain FP32"
            )

        module = getattr(self, "_image_cond_module", self.image_cond_model)
        (
            global_payload,
            global_weight,
            projected,
            dino_weight,
            naf_weight,
        ) = module(
            cond,
            projection_queries,
            projection_front_mask=projection_front_mask,
            projection_in_crop_mask=projection_in_crop_mask,
        )
        self._require_active_rows(
            coords, projected, dino_weight, naf_weight, surface_field
        )
        if (
            global_payload.dtype != torch.float32
            or global_weight.dtype != torch.float32
            or projected.feats.dtype != torch.float32
            or dino_weight.feats.dtype != torch.float32
            or naf_weight.feats.dtype != torch.float32
        ):
            raise SLatSurfaceFieldConditionError(
                "active image payload/validity must remain FP32"
            )

        if (
            getattr(getattr(self, "conditionwise_cfg_spec", None), "mode", None)
            == CFG_ALL_CONDITIONS
        ):
            positive, negative = self._prepare_all_condition_slat_context(
                image_context={
                    "global": global_payload,
                    "global_image_valid_weight": global_weight,
                    "proj": projected,
                    "proj_dino_valid_weight": dino_weight,
                    "proj_naf_valid_weight": naf_weight,
                },
                surface_field=surface_field,
                interaction_type_ids=interaction_type_ids,
                batch_size=batch_size,
                training=training,
            )
            if tuple(positive) != ALL_CONDITION_ACTIVE_CONTEXT_KEYS or tuple(
                negative
            ) != ALL_CONDITION_ACTIVE_CONTEXT_KEYS:
                raise AssertionError(
                    "all-condition active context insertion order drifted"
                )
            if training:
                dropped = self._last_conditionwise_cfg_schedule.effective[
                    "image"
                ].detach()
            else:
                dropped = torch.zeros(
                    batch_size, device=coords.device, dtype=torch.bool
                )
            self._last_slat_occlusion_cfg_dropped = dropped
            self._last_slat_occlusion_context = positive
            return positive, negative, {
                **kwargs,
                "stage_runtime_grid_resolution": runtime_resolution,
            }

        negative_projected = projected.replace(torch.zeros_like(projected.feats))
        negative_dino_weight = dino_weight.replace(
            torch.ones_like(dino_weight.feats)
        )
        negative_naf_weight = naf_weight.replace(
            torch.ones_like(naf_weight.feats)
        )
        positive: dict[str, Any] = {
            "global": global_payload,
            "global_image_valid_weight": global_weight,
            "proj": projected,
            "proj_dino_valid_weight": dino_weight,
            "proj_naf_valid_weight": naf_weight,
            "surface_field": surface_field,
            "interaction_type_ids": interaction_type_ids,
        }
        negative: dict[str, Any] = {
            "global": torch.zeros_like(global_payload),
            "global_image_valid_weight": torch.ones_like(global_weight),
            "proj": negative_projected,
            "proj_dino_valid_weight": negative_dino_weight,
            "proj_naf_valid_weight": negative_naf_weight,
            "surface_field": surface_field,
            "interaction_type_ids": interaction_type_ids,
        }
        if tuple(positive) != ACTIVE_CONTEXT_KEYS or tuple(negative) != (
            ACTIVE_CONTEXT_KEYS
        ):
            raise AssertionError("active context insertion order drifted")
        if (
            positive["surface_field"] is not negative["surface_field"]
            or positive["interaction_type_ids"] is not negative[
                "interaction_type_ids"
            ]
        ):
            raise AssertionError("CFG changed common geometry object identity")

        dropped = torch.zeros(batch_size, device=coords.device, dtype=torch.bool)
        if training and self.p_uncond > 0:
            random_helper = getattr(self, "_training_random_values", None)
            random_values = (
                random_helper(batch_size, purpose="cfg_dropout")
                if callable(random_helper)
                else np.random.rand(batch_size)
            )
            dropped = torch.as_tensor(
                random_values < self.p_uncond,
                device=coords.device,
                dtype=torch.bool,
            )
            global_selector = dropped[:, None, None]
            positive["global"] = torch.where(
                global_selector, negative["global"], positive["global"]
            )
            positive["global_image_valid_weight"] = torch.where(
                global_selector,
                negative["global_image_valid_weight"],
                positive["global_image_valid_weight"],
            )
            row_selector = dropped[coords[:, 0].long()].reshape(-1, 1)
            for payload_key in ("proj",):
                old = positive[payload_key]
                positive[payload_key] = old.replace(
                    torch.where(
                        row_selector,
                        negative[payload_key].feats,
                        old.feats,
                    ).contiguous()
                )
            for weight_key in (
                "proj_dino_valid_weight",
                "proj_naf_valid_weight",
            ):
                old = positive[weight_key]
                positive[weight_key] = old.replace(
                    torch.where(
                        row_selector,
                        negative[weight_key].feats,
                        old.feats,
                    ).contiguous()
                )
        self._last_slat_occlusion_cfg_dropped = dropped.detach()
        self._last_slat_occlusion_context = positive
        return positive, negative, {
            **kwargs,
            "stage_runtime_grid_resolution": runtime_resolution,
        }


__all__ = [
    "ACTIVE_CONTEXT_KEYS",
    "ALL_CONDITION_ACTIVE_CONTEXT_KEYS",
    "SLatOccludedAmodalConditioningMixin",
]
