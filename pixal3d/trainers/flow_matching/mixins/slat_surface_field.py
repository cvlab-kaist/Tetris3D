"""Shape-SLat surface-field conditioning and explicit sparse CFG policy."""

from __future__ import annotations

import json
import os
import copy
import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ....modules import sparse as sp
from ....modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    apply_shape_slat_dropout,
    make_slat_all_condition_negative,
    make_slat_component_mask,
)
from ....modules.slat_surface_field import (
    SURFACE_FIELD_MODE,
    SLatSurfaceFieldConditionError,
)
from ....modules.slat_surface_field.checkpoint import (
    MIGRATION_MODE,
    SLatSurfaceFieldCheckpointError,
    canonical_migration_report_bytes,
    checkpoint_tree_schema_sha256,
    file_sha256,
    load_checkpoint_state_cpu,
    migration_report_sha256,
    normalize_json_receipt_identity,
    prepare_legacy_proj_surface_field_state,
    publish_migration_report_noreplace,
    state_tensor_payload_sha256,
    validate_native_surface_field_state_before_load,
    validate_surface_field_model_semantic_config,
)
from ....utils.storage_guard import run_rank_zero_call
from ....modules.spatial_control.state_validation import state_schema_sha256


def _surface_field_consensus_token(
    statuses: list[Mapping[str, Any]],
    *,
    required_equal_fields: tuple[str, ...],
    label: str,
) -> str:
    """Fail closed unless every rank reports one identical complete preflight."""
    if not statuses or any(not isinstance(status, Mapping) for status in statuses):
        raise SLatSurfaceFieldCheckpointError(f"{label}: invalid rank statuses")
    errors = [status.get("error") for status in statuses]
    if any(error is not None for error in errors):
        raise SLatSurfaceFieldCheckpointError(
            f"{label} failed without commit: {list(statuses)}"
        )
    for field in required_equal_fields:
        values = [status.get(field) for status in statuses]
        if any(value is None for value in values) or len({str(value) for value in values}) != 1:
            raise SLatSurfaceFieldCheckpointError(
                f"{label} disagreed across ranks for {field}: {values}"
            )
    payload = json.dumps(
        [dict(status) for status in statuses],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SLatSurfaceFieldConditioningMixin:
    """Own new-mode train/inference conditions without generic dense CFG.

    Image global/projection features are dropped together per sample. Geometry
    remains a common condition, and positive/negative dictionaries reference
    the exact same once-prepared ``surface_field`` object.
    """

    def __init__(
        self,
        *args,
        surface_field_finetune: Mapping[str, Any] | None = None,
        **kwargs,
    ):
        self.surface_field_finetune_config = (
            None if surface_field_finetune is None else dict(surface_field_finetune)
        )
        self._surface_field_resume_invalid = False
        dataset = args[1] if len(args) >= 2 else kwargs.get("dataset")
        dataset_identity = getattr(
            dataset, "surface_field_dataset_identity", None
        )
        if not isinstance(dataset_identity, Mapping):
            raise ValueError("surface-field trainer requires a sealed dataset identity")
        self.surface_field_dataset_identity = dict(dataset_identity)
        super().__init__(*args, **kwargs)
        if self.image_attn_mode != SURFACE_FIELD_MODE:
            raise ValueError(
                "SLatSurfaceFieldConditioningMixin requires proj_sdf_control"
            )
        denoiser = self.models.get("denoiser")
        if denoiser is None or getattr(denoiser, "surface_field_spec", None) is None:
            raise ValueError("surface-field trainer requires a matching denoiser")
        dataset_identity = getattr(self.dataset, "surface_field_dataset_identity", None)
        if not isinstance(dataset_identity, Mapping):
            raise ValueError("surface-field trainer requires a sealed dataset identity")
        if dataset_identity.get("field_contract_digest") != (
            denoiser.surface_field_spec.digest_hex
        ):
            raise ValueError("dataset/model surface-field digest mismatch")
        if int(dataset_identity.get("model_nominal_grid_resolution", -1)) != int(
            denoiser.resolution
        ) or dataset_identity.get("model_pe_mode") != denoiser.pe_mode:
            raise ValueError("dataset/model positional lattice semantics mismatch")
        if dict(dataset_identity) != self.surface_field_dataset_identity:
            raise ValueError("surface-field dataset identity drifted during startup")

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        config = self.surface_field_finetune_config
        if config is None:
            raise SLatSurfaceFieldCheckpointError(
                "surface-field finetune requires surface_field_finetune policy"
            )
        allowed = {
            "mode",
            "source_config_path",
            "source_config_sha256",
            "source_checkpoint_sha256",
            "checkpoint_kind",
            "uniform_wrapper_prefix",
        }
        unknown = set(config) - allowed
        if unknown or config.get("mode") != MIGRATION_MODE:
            raise SLatSurfaceFieldCheckpointError(
                f"invalid surface-field migration policy: unknown={sorted(unknown)}"
            )
        if set(finetune_ckpt) != {"denoiser"} or set(self.models) != {"denoiser"}:
            raise SLatSurfaceFieldCheckpointError(
                "v1 migration requires exactly one denoiser source/target"
            )
        expected_checkpoint_sha = str(config["source_checkpoint_sha256"])
        expected_config_sha = str(config["source_config_sha256"])
        model = self.models["denoiser"]
        report_path = Path(self.output_dir) / (
            f"slat_surface_field_migration_{expected_checkpoint_sha[:12]}.json"
        )
        complete = None
        report = None
        source_path = None
        source_config_path = None
        local_error = None
        try:
            source_raw = Path(finetune_ckpt["denoiser"])
            config_raw = Path(config["source_config_path"])
            if source_raw.is_symlink() or config_raw.is_symlink():
                raise SLatSurfaceFieldCheckpointError(
                    "released migration inputs cannot be symlinks"
                )
            source_path = source_raw.resolve(strict=True)
            source_config_path = config_raw.resolve(strict=True)
            actual_checkpoint_sha = file_sha256(source_path)
            actual_config_sha = file_sha256(source_config_path)
            if actual_checkpoint_sha != expected_checkpoint_sha:
                raise SLatSurfaceFieldCheckpointError(
                    "released source checkpoint SHA-256 mismatch"
                )
            if actual_config_sha != expected_config_sha:
                raise SLatSurfaceFieldCheckpointError(
                    "released source config SHA-256 mismatch"
                )
            source_config = json.loads(
                source_config_path.read_text(encoding="utf-8")
            )
            source_state = load_checkpoint_state_cpu(source_path)
            complete, report = prepare_legacy_proj_surface_field_state(
                source_state,
                model,
                source_config=source_config,
                source_config_sha256=expected_config_sha,
                source_checkpoint_sha256=expected_checkpoint_sha,
                checkpoint_kind=str(config.get("checkpoint_kind", "normal")),
                uniform_wrapper_prefix=str(
                    config.get("uniform_wrapper_prefix", "")
                ),
            )
            local_preflight = {
                "error": None,
                "source_checkpoint_sha256": actual_checkpoint_sha,
                "source_config_sha256": actual_config_sha,
                "complete_state_schema_sha256": state_schema_sha256(complete),
                "complete_state_payload_sha256": (
                    report["target_state_payload_sha256"]
                ),
                "report_sha256": migration_report_sha256(report),
                "model_semantic_topology_sha256": report[
                    "target_model_semantic_topology_sha256"
                ],
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {str(exc)[:2000]}"
            local_preflight = {
                "error": local_error,
                "source_checkpoint_sha256": None,
                "source_config_sha256": None,
                "complete_state_schema_sha256": None,
                "complete_state_payload_sha256": None,
                "report_sha256": None,
                "model_semantic_topology_sha256": None,
            }
        statuses = [None for _ in range(self.world_size)]
        if self.world_size > 1:
            torch.distributed.all_gather_object(statuses, local_preflight)
        else:
            statuses[0] = local_preflight
        preflight_token = _surface_field_consensus_token(
            statuses,
            required_equal_fields=(
                "source_checkpoint_sha256",
                "source_config_sha256",
                "complete_state_schema_sha256",
                "complete_state_payload_sha256",
                "report_sha256",
                "model_semantic_topology_sha256",
            ),
            label="released surface-field migration preflight",
        )
        assert complete is not None and report is not None
        assert source_path is not None and source_config_path is not None
        expected_report_sha = migration_report_sha256(report)

        def publish_report() -> str:
            if (
                file_sha256(source_path) != expected_checkpoint_sha
                or file_sha256(source_config_path) != expected_config_sha
            ):
                raise SLatSurfaceFieldCheckpointError(
                    "migration source/config changed before report publication"
                )
            report_sha = publish_migration_report_noreplace(report_path, report)
            if report_sha != expected_report_sha:
                raise SLatSurfaceFieldCheckpointError(
                    "published migration report digest is not canonical"
                )
            if (
                file_sha256(source_path) != expected_checkpoint_sha
                or file_sha256(source_config_path) != expected_config_sha
            ):
                raise SLatSurfaceFieldCheckpointError(
                    "migration source/config changed after report publication"
                )
            return report_sha

        report_sha = run_rank_zero_call(
            publish_report,
            context="Shape-SLat surface-field migration report pre-commit",
        )
        try:
            if report_path.is_symlink():
                raise SLatSurfaceFieldCheckpointError(
                    "migration report cannot be a symlink"
                )
            published_bytes = report_path.resolve(strict=True).read_bytes()
            published_sha = hashlib.sha256(published_bytes).hexdigest()
            if (
                published_sha != report_sha
                or published_sha != expected_report_sha
                or published_bytes != canonical_migration_report_bytes(report)
            ):
                raise SLatSurfaceFieldCheckpointError(
                    "published migration report bytes differ across preflight"
                )
            if (
                file_sha256(source_path) != expected_checkpoint_sha
                or file_sha256(source_config_path) != expected_config_sha
            ):
                raise SLatSurfaceFieldCheckpointError(
                    "migration source/config changed before commit token"
                )
            commit_local = {
                "error": None,
                "preflight_token": preflight_token,
                "report_sha256": published_sha,
                "source_checkpoint_sha256": expected_checkpoint_sha,
                "source_config_sha256": expected_config_sha,
            }
        except Exception as exc:
            commit_local = {
                "error": f"{type(exc).__name__}: {str(exc)[:2000]}",
                "preflight_token": None,
                "report_sha256": None,
                "source_checkpoint_sha256": None,
                "source_config_sha256": None,
            }
        commit_statuses = [None for _ in range(self.world_size)]
        if self.world_size > 1:
            torch.distributed.all_gather_object(commit_statuses, commit_local)
        else:
            commit_statuses[0] = commit_local
        commit_token = _surface_field_consensus_token(
            commit_statuses,
            required_equal_fields=(
                "preflight_token",
                "report_sha256",
                "source_checkpoint_sha256",
                "source_config_sha256",
            ),
            label="released surface-field migration report commit",
        )

        mutation_error = None
        loaded_payload_sha = None
        try:
            model.load_state_dict(complete, strict=True)
            loaded_state = model.state_dict()
            loaded_payload_sha = state_tensor_payload_sha256(loaded_state)
            if loaded_payload_sha != report["target_state_payload_sha256"]:
                raise SLatSurfaceFieldCheckpointError(
                    "post-commit model tensor payload differs from preflight"
                )
            model._validate_surface_field_parameter_invariants(
                expect_zero_gate=True
            )
            model_states = {"denoiser": loaded_state}
            self._state_dicts_to_master_params(self.master_params, model_states)
            if self.is_master:
                for index, _ in enumerate(self.ema_rate):
                    self._state_dicts_to_master_params(
                        self.ema_params[index], model_states
                    )
        except BaseException as exc:
            self._surface_field_resume_invalid = True
            mutation_error = f"{type(exc).__name__}: {str(exc)[:2000]}"
        mutation_status = {
            "error": mutation_error,
            "commit_token": commit_token if mutation_error is None else None,
            "model_payload_sha256": loaded_payload_sha,
        }
        mutation_statuses = [None for _ in range(self.world_size)]
        if self.world_size > 1:
            torch.distributed.all_gather_object(
                mutation_statuses, mutation_status
            )
        else:
            mutation_statuses[0] = mutation_status
        try:
            _surface_field_consensus_token(
                mutation_statuses,
                required_equal_fields=(
                    "commit_token", "model_payload_sha256"
                ),
                label="released surface-field migration live commit",
            )
        except Exception:
            self._surface_field_resume_invalid = True
            raise
        if self.is_master:
            print(
                "Loaded released proj checkpoint via "
                f"{MIGRATION_MODE}; report={report_path} sha256={report_sha} "
                f"commit={commit_token}"
            )
        if self.world_size > 1:
            torch.distributed.barrier()
            self.check_ddp()

    @staticmethod
    def _available_host_bytes() -> int:
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES")) * int(
                os.sysconf("SC_PAGE_SIZE")
            )
        except (ValueError, OSError, AttributeError):
            raise SLatSurfaceFieldCheckpointError(
                "cannot determine available host memory for family preflight"
            )

    def _validate_optimizer_preflight(self, saved: Mapping[str, Any]) -> None:
        if not isinstance(saved, Mapping) or set(saved) != {"state", "param_groups"}:
            raise SLatSurfaceFieldCheckpointError("optimizer state schema is invalid")
        current_groups = self.optimizer.param_groups
        saved_groups = saved["param_groups"]
        if len(saved_groups) != len(current_groups):
            raise SLatSurfaceFieldCheckpointError("optimizer param-group count differs")
        parameter_by_saved_id: dict[int, torch.Tensor] = {}
        for saved_group, current_group in zip(saved_groups, current_groups):
            saved_ids = saved_group.get("params")
            current_params = current_group.get("params")
            if not isinstance(saved_ids, list) or len(saved_ids) != len(current_params):
                raise SLatSurfaceFieldCheckpointError(
                    "optimizer parameter inventory differs"
                )
            saved_options = {key: value for key, value in saved_group.items() if key != "params"}
            current_options = {key: value for key, value in current_group.items() if key != "params"}
            if saved_options != current_options:
                raise SLatSurfaceFieldCheckpointError(
                    "optimizer hyperparameter groups differ"
                )
            for saved_id, parameter in zip(saved_ids, current_params):
                if saved_id in parameter_by_saved_id:
                    raise SLatSurfaceFieldCheckpointError(
                        "optimizer saved parameter ID is duplicated"
                    )
                parameter_by_saved_id[int(saved_id)] = parameter
        if not set(saved["state"]).issubset(parameter_by_saved_id):
            raise SLatSurfaceFieldCheckpointError(
                "optimizer state references an unknown parameter"
            )
        for saved_id, state in saved["state"].items():
            parameter = parameter_by_saved_id[int(saved_id)]
            if not isinstance(state, Mapping):
                raise SLatSurfaceFieldCheckpointError(
                    "optimizer parameter state must be a mapping"
                )
            for name, value in state.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if value.numel() > 1 and value.shape != parameter.shape:
                    raise SLatSurfaceFieldCheckpointError(
                        f"optimizer tensor shape mismatch for {name}"
                    )
                if torch.is_floating_point(value) and not bool(
                    torch.isfinite(value).all()
                ):
                    raise SLatSurfaceFieldCheckpointError(
                        f"optimizer tensor {name} is non-finite"
                    )

    def _dry_run_non_model_state_loads(self, misc: Mapping[str, Any]) -> None:
        """Load every mutable misc component into a non-live shadow owner."""
        shadow_parameters = [
            torch.empty_like(parameter, device="meta")
            for parameter in self.master_params
        ]
        shadow_groups = []
        offset = 0
        for group in self.optimizer.param_groups:
            count = len(group["params"])
            shadow_group = {
                key: copy.deepcopy(value)
                for key, value in group.items()
                if key != "params"
            }
            shadow_group["params"] = shadow_parameters[offset : offset + count]
            offset += count
            shadow_groups.append(shadow_group)
        if offset != len(shadow_parameters):
            raise SLatSurfaceFieldCheckpointError(
                "optimizer shadow parameter inventory is incomplete"
            )
        try:
            shadow_optimizer = type(self.optimizer)(shadow_groups)
            shadow_optimizer.load_state_dict(misc["optimizer"])

            shadow_sampler = copy.copy(self.data_sampler)
            shadow_sampler._resume_migration_history = copy.deepcopy(
                getattr(self.data_sampler, "_resume_migration_history", [])
            )
            shadow_sampler.load_state_dict(copy.deepcopy(misc["data_sampler"]))

            if self.lr_scheduler_config is not None:
                shadow_scheduler = copy.copy(self.lr_scheduler)
                shadow_scheduler.optimizer = shadow_optimizer
                shadow_scheduler.load_state_dict(
                    copy.deepcopy(misc["lr_scheduler"])
                )
            if self.elastic_controller_config is not None:
                shadow_elastic = copy.copy(self.elastic_controller)
                shadow_elastic.load_state_dict(
                    copy.deepcopy(misc["elastic_controller"])
                )
            if self.grad_clip is not None and not isinstance(self.grad_clip, float):
                shadow_grad_clip = copy.copy(self.grad_clip)
                shadow_grad_clip.load_state_dict(copy.deepcopy(misc["grad_clip"]))
            if (
                self.mix_precision_mode == "amp"
                and self.mix_precision_dtype == torch.float16
            ):
                shadow_scaler = copy.copy(self.scaler)
                shadow_scaler.load_state_dict(copy.deepcopy(misc["scaler"]))
        except Exception as exc:
            raise SLatSurfaceFieldCheckpointError(
                f"shadow misc load failed without live mutation: {exc}"
            ) from exc

    def _preflight_native_checkpoint_family(self, load_dir, step):
        root_input = Path(load_dir)
        if root_input.is_symlink():
            raise SLatSurfaceFieldCheckpointError("native run root cannot be a symlink")
        root = root_input.resolve(strict=True)
        if Path(self.output_dir).resolve() != root:
            raise SLatSurfaceFieldCheckpointError(
                "native resume must commit into the same immutable run root"
            )
        checkpoint_root = root / "ckpts"
        receipt_path = checkpoint_root / (
            f"surface_field_family_step{int(step):07d}.receipt.json"
        )
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise SLatSurfaceFieldCheckpointError(
                "native resume lacks the complete-family receipt"
            )
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes.decode("utf-8"))
        if receipt.get("schema_version") != (
            "slat_surface_field_checkpoint_family_v1"
        ) or int(receipt.get("step", -1)) != int(step):
            raise SLatSurfaceFieldCheckpointError("family receipt schema/step mismatch")
        if receipt.get("run_root") != str(root):
            raise SLatSurfaceFieldCheckpointError("family receipt run root differs")
        config_path = root / "config_resolved.json"
        if config_path.is_symlink() or not config_path.is_file() or file_sha256(
            config_path
        ) != receipt.get("config_resolved_sha256"):
            raise SLatSurfaceFieldCheckpointError(
                "materialized config bytes differ from family receipt"
            )
        try:
            resolved_config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SLatSurfaceFieldCheckpointError(
                "cannot parse native-resume resolved config"
            ) from exc
        model = self.models["denoiser"]
        model_semantics, model_semantics_sha = (
            validate_surface_field_model_semantic_config(
                resolved_config, model
            )
        )
        if (
            receipt.get("model_semantic_topology") != model_semantics
            or receipt.get("model_semantic_topology_sha256")
            != model_semantics_sha
        ):
            raise SLatSurfaceFieldCheckpointError(
                "native receipt/model semantic topology differs"
            )
        if receipt.get("ema_rates") != list(self.ema_rate):
            raise SLatSurfaceFieldCheckpointError("configured EMA inventory differs")
        expected_names = {
            f"denoiser_step{int(step):07d}.pt",
            f"misc_step{int(step):07d}.pt",
            *{
                f"denoiser_ema{rate}_step{int(step):07d}.pt"
                for rate in self.ema_rate
            },
        }
        artifacts = receipt.get("artifacts")
        if not isinstance(artifacts, list):
            raise SLatSurfaceFieldCheckpointError("family artifact inventory is invalid")
        by_name = {str(row.get("name")): row for row in artifacts}
        if len(by_name) != len(artifacts) or set(by_name) != expected_names:
            raise SLatSurfaceFieldCheckpointError(
                "family artifact inventory has missing/extra/duplicate entries"
            )
        total_bytes = 0
        artifact_paths: dict[str, Path] = {}
        for name, row in by_name.items():
            raw_path = checkpoint_root / name
            if raw_path.is_symlink():
                raise SLatSurfaceFieldCheckpointError(
                    f"family artifact cannot be a symlink: {name}"
                )
            path = raw_path.resolve(strict=True)
            if path.parent != checkpoint_root.resolve(strict=True):
                raise SLatSurfaceFieldCheckpointError("family path escapes ckpt root")
            size = path.stat().st_size
            total_bytes += size
            if size != int(row.get("size_bytes", -1)) or file_sha256(path) != row.get(
                "sha256"
            ):
                raise SLatSurfaceFieldCheckpointError(
                    f"family artifact bytes changed: {name}"
                )
            artifact_paths[name] = path
        discovered_ema = {
            path.name
            for path in checkpoint_root.glob(
                f"denoiser_ema*_step{int(step):07d}.pt"
            )
        }
        expected_ema = {
            name for name in expected_names if name.startswith("denoiser_ema")
        }
        if discovered_ema != expected_ema:
            raise SLatSurfaceFieldCheckpointError(
                "undeclared/missing EMA artifact exists at the selected step"
            )
        required_capacity = int(total_bytes * 1.35)
        available = self._available_host_bytes()
        if available < required_capacity:
            from ....modules.slat_surface_field.checkpoint import (
                SLatSurfaceFieldCheckpointCapacityError,
            )

            raise SLatSurfaceFieldCheckpointCapacityError(
                f"native family preflight needs {required_capacity} host bytes; "
                f"available={available}"
            )
        misc_name = f"misc_step{int(step):07d}.pt"
        misc = torch.load(
            artifact_paths[misc_name], map_location="cpu", weights_only=False
        )
        self._validate_conditionwise_cfg_resume(misc)
        active_execution = misc.get("slat_occlusion_execution_receipt")
        active_wandb = misc.get("slat_occlusion_wandb_identity")
        if active_execution is not None or (
            "slat_occlusion_execution_receipt" in receipt
        ):
            if (
                receipt.get("slat_occlusion_execution_receipt")
                != active_execution
                or receipt.get("slat_occlusion_wandb_identity")
                != active_wandb
            ):
                raise SLatSurfaceFieldCheckpointError(
                    "family/misc active execution or W&B provenance differs"
                )
        expected_identity = {
            "schema_version": "slat_surface_field_checkpoint_identity_v1",
            "field_contract_digest": self.models[
                "denoiser"
            ].surface_field_spec.digest_hex,
            "model_nominal_grid_resolution": self.models["denoiser"].resolution,
            "allowed_runtime_grid_resolutions": list(
                self.models[
                    "denoiser"
                ].surface_field_spec.allowed_runtime_grid_resolutions
            ),
            "model_semantic_topology": model_semantics,
            "model_semantic_topology_sha256": model_semantics_sha,
            "dataset": copy.deepcopy(self.surface_field_dataset_identity),
        }
        if misc.get("slat_surface_field_identity") != expected_identity:
            raise SLatSurfaceFieldCheckpointError(
                "misc dataset/model surface-field identity differs"
            )
        if receipt.get("field_identity") != normalize_json_receipt_identity(
            expected_identity
        ):
            raise SLatSurfaceFieldCheckpointError(
                "family receipt field identity differs"
            )
        dataset_schema = self.surface_field_dataset_identity.get("schema_version")
        if dataset_schema == "pixal3d_vanguard_portable_slat_dataset_v1":
            validate_resume_bytes = getattr(
                self.dataset, "validate_resume_bytes", None
            )
            if not callable(validate_resume_bytes):
                raise SLatSurfaceFieldCheckpointError(
                    "portable native resume requires byte validation"
                )
            try:
                validated_identity = validate_resume_bytes()
            except Exception as exc:
                raise SLatSurfaceFieldCheckpointError(
                    "portable dataset byte validation failed"
                ) from exc
            if validated_identity != self.surface_field_dataset_identity:
                raise SLatSurfaceFieldCheckpointError(
                    "portable dataset identity changed before native resume"
                )
        else:
            index = getattr(self.dataset, "surface_field_index", None)
            if index is None:
                raise SLatSurfaceFieldCheckpointError(
                    "native resume requires the sealed dataset index"
                )
            index.validate_current_bytes(include_sidecars=True)
        if self.dataset.resume_identity() != self.surface_field_dataset_identity:
            raise SLatSurfaceFieldCheckpointError(
                "sealed dataset bytes changed before native resume"
            )
        self._validate_paired_training_rng_resume(misc)
        if int(misc.get("step", -1)) != int(step):
            raise SLatSurfaceFieldCheckpointError("misc saved step differs")
        self._validate_optimizer_preflight(misc.get("optimizer"))
        sampler_state = misc.get("data_sampler")
        if not isinstance(sampler_state, Mapping) or sampler_state.get(
            "resume_identity"
        ) != self.data_sampler.resume_identity():
            raise SLatSurfaceFieldCheckpointError(
                "sampler/dataset resume identity differs"
            )
        for name in ("epoch", "idx"):
            value = sampler_state.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SLatSurfaceFieldCheckpointError(
                    f"sampler {name} is invalid"
                )
        if self.lr_scheduler_config is not None and "lr_scheduler" not in misc:
            raise SLatSurfaceFieldCheckpointError("misc lacks lr_scheduler")
        if self.elastic_controller_config is not None and "elastic_controller" not in misc:
            raise SLatSurfaceFieldCheckpointError("misc lacks elastic_controller")
        if self.grad_clip is not None and not isinstance(self.grad_clip, float) and (
            "grad_clip" not in misc
        ):
            raise SLatSurfaceFieldCheckpointError("misc lacks grad_clip")
        if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16 and (
            "scaler" not in misc
        ):
            raise SLatSurfaceFieldCheckpointError("misc lacks AMP scaler")

        normal_name = f"denoiser_step{int(step):07d}.pt"
        normal = load_checkpoint_state_cpu(artifact_paths[normal_name])
        validate_native_surface_field_state_before_load(
            normal, model, label="native normal denoiser"
        )
        schema = state_schema_sha256(normal)
        if schema != receipt.get("normal_state_schema_sha256") or schema != receipt.get(
            "model_topology_digest"
        ):
            raise SLatSurfaceFieldCheckpointError(
                "normal/model topology schema differs from family receipt"
            )
        ema_states = []
        for rate in self.ema_rate:
            ema_name = f"denoiser_ema{rate}_step{int(step):07d}.pt"
            ema = load_checkpoint_state_cpu(artifact_paths[ema_name])
            validate_native_surface_field_state_before_load(
                ema, model, label=f"native EMA {rate} denoiser"
            )
            if state_schema_sha256(ema) != schema:
                raise SLatSurfaceFieldCheckpointError(
                    "normal and EMA state schemas differ"
                )
            if state_schema_sha256(ema) != receipt.get(
                "ema_state_schema_sha256", {}
            ).get(str(rate)):
                raise SLatSurfaceFieldCheckpointError(
                    f"EMA {rate} schema differs from family receipt"
                )
            ema_states.append(ema)
        if checkpoint_tree_schema_sha256(misc) != receipt.get(
            "misc_state_schema_sha256"
        ):
            raise SLatSurfaceFieldCheckpointError(
                "misc state schema differs from family receipt"
            )
        runtime_policy = {
            "model_nominal_grid_resolution": model.resolution,
            "allowed_runtime_grid_resolutions": list(
                model.surface_field_spec.allowed_runtime_grid_resolutions
            ),
            "allow_runtime_grid_override": (
                model.surface_field_spec.allow_runtime_grid_override
            ),
        }
        runtime_policy_sha = hashlib.sha256(
            json.dumps(
                runtime_policy,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if runtime_policy_sha != receipt.get("runtime_resolution_policy_sha256"):
            raise SLatSurfaceFieldCheckpointError(
                "runtime-resolution policy differs from family receipt"
            )
        self._dry_run_non_model_state_loads(misc)
        preflight = {
            "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
            "normal_schema_sha256": schema,
            "artifact_sha256": {
                name: by_name[name]["sha256"] for name in sorted(by_name)
            },
            "field_identity": expected_identity,
            "model_semantic_topology_sha256": model_semantics_sha,
        }
        preflight_digest = hashlib.sha256(
            json.dumps(
                preflight,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return normal, ema_states, misc, preflight_digest

    def load(self, load_dir, step=0):
        """Native complete-family preflight, all-rank consensus, then commit."""
        local_error = None
        prepared = None
        try:
            prepared = self._preflight_native_checkpoint_family(load_dir, step)
            local_digest = prepared[3]
        except Exception as exc:
            local_digest = None
            local_error = f"{type(exc).__name__}: {str(exc)[:1000]}"
        if self.world_size > 1:
            statuses = [None for _ in range(self.world_size)]
            torch.distributed.all_gather_object(
                statuses,
                {"digest": local_digest, "error": local_error},
            )
        else:
            statuses = [{"digest": local_digest, "error": local_error}]
        if any(status["error"] is not None for status in statuses):
            raise SLatSurfaceFieldCheckpointError(
                f"native checkpoint preflight failed without commit: {statuses}"
            )
        if len({status["digest"] for status in statuses}) != 1:
            raise SLatSurfaceFieldCheckpointError(
                "native checkpoint preflight disagreed across ranks"
            )
        assert prepared is not None
        normal, ema_states, misc, preflight_digest = prepared
        model = self.models["denoiser"]
        try:
            model.load_state_dict(normal, strict=True)
            model._validate_surface_field_parameter_invariants(expect_zero_gate=None)
            self._state_dicts_to_master_params(
                self.master_params, {"denoiser": model.state_dict()}
            )
            if self.is_master:
                for index, ema in enumerate(ema_states):
                    self._state_dicts_to_master_params(
                        self.ema_params[index], {"denoiser": ema}
                    )
            self.optimizer.load_state_dict(misc["optimizer"])
            self.data_sampler.load_state_dict(misc["data_sampler"])
            if (
                self.mix_precision_mode == "amp"
                and self.mix_precision_dtype == torch.float16
            ):
                self.scaler.load_state_dict(misc["scaler"])
            elif (
                self.mix_precision_mode == "inflat_all"
                and self.mix_precision_dtype == torch.float16
            ):
                self.log_scale = misc["log_scale"]
            if self.lr_scheduler_config is not None:
                self.lr_scheduler.load_state_dict(misc["lr_scheduler"])
            if self.elastic_controller_config is not None:
                self.elastic_controller.load_state_dict(misc["elastic_controller"])
            if self.grad_clip is not None and not isinstance(self.grad_clip, float):
                self.grad_clip.load_state_dict(misc["grad_clip"])
            self.step = int(misc["step"])
        except BaseException:
            self._surface_field_resume_invalid = True
            raise
        if self.world_size > 1:
            torch.distributed.barrier()
            self.check_ddp()
        if self.is_master:
            print(
                "Loaded native proj_sdf_control checkpoint family: "
                f"step={self.step} preflight={preflight_digest}"
            )

    def run_step(self, data_list):
        """Never permit an optimizer update after a failed resume commit."""
        if self._surface_field_resume_invalid:
            raise SLatSurfaceFieldCheckpointError(
                "surface-field trainer is invalid after resume commit failure"
            )
        return super().run_step(data_list)

    @staticmethod
    def _require_digest_batch(value: Any, expected: str, batch_size: int) -> None:
        if isinstance(value, str):
            values = [value]
        else:
            values = list(value)
        if len(values) != batch_size or any(item != expected for item in values):
            raise SLatSurfaceFieldConditionError(
                "batch surface-field contract digest mismatch"
            )

    def _prepare_all_condition_slat_context(
        self,
        *,
        image_context: Mapping[str, Any],
        surface_field: sp.SparseTensor,
        interaction_type_ids: torch.Tensor | None,
        batch_size: int,
        training: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build and optionally drop the canonical all-condition SLat ABI.

        This helper is deliberately called only from the opt-in mode.  Legacy
        routes retain their original dictionary construction, RNG purpose, and
        shared-geometry behavior below each call site.
        """
        if self.conditionwise_cfg_spec.mode != CFG_ALL_CONDITIONS:
            raise SLatSurfaceFieldConditionError(
                "all-condition SLat context requested in image_only mode"
            )
        model = self.models["denoiser"]
        interaction_spec = model.surface_interaction_spec
        rows = int(surface_field.feats.shape[0])
        if interaction_type_ids is None:
            interaction_type_ids = torch.full(
                (rows,),
                int(interaction_spec.generic_interaction_type_id),
                device=surface_field.feats.device,
                dtype=torch.int64,
            ).contiguous()
        if (
            interaction_type_ids.dtype != torch.int64
            or interaction_type_ids.shape != (rows,)
            or interaction_type_ids.device != surface_field.feats.device
            or not interaction_type_ids.is_contiguous()
            or (
                interaction_type_ids.numel() > 0
                and (
                    bool((interaction_type_ids < 0).any())
                    or bool(
                        (
                            interaction_type_ids
                            >= interaction_spec.num_interaction_types
                        ).any()
                    )
                )
            )
        ):
            raise SLatSurfaceFieldConditionError(
                "all-condition interaction IDs must be valid contiguous int64 [T]"
            )
        positive: dict[str, Any] = {
            **dict(image_context),
            "surface_field": surface_field,
            "surface_component_valid_mask": make_slat_component_mask(
                surface_field, interaction_spec
            ),
            "interaction_type_ids": interaction_type_ids,
        }
        negative = make_slat_all_condition_negative(
            positive, interaction_spec
        )
        if training:
            schedule = self._sample_conditionwise_cfg(
                batch_size,
                device=surface_field.feats.device,
            )
            positive = apply_shape_slat_dropout(
                positive,
                negative,
                schedule,
                interaction_spec,
            )
        return positive, negative

    def _prepare_surface_condition(
        self,
        cond,
        *,
        kwargs: dict[str, Any],
        training: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        surface_field = kwargs.pop("surface_field", None)
        interaction_type_ids = kwargs.pop("interaction_type_ids", None)
        digest_batch = kwargs.pop("surface_field_contract_digest", None)
        runtime_resolution = kwargs.pop("stage_runtime_grid_resolution", None)
        kwargs.pop("surface_field_logical_key", None)
        kwargs.pop("view_idx", None)
        if not isinstance(surface_field, sp.SparseTensor):
            raise SLatSurfaceFieldConditionError(
                "surface_field batch must be a SparseTensor"
            )
        camera_info = self._extract_camera_info(kwargs)
        if camera_info is None or camera_info.get("coords") is None:
            raise SLatSurfaceFieldConditionError(
                "surface-field projection requires camera data and final coords"
            )
        coords = camera_info["coords"]
        if coords.dtype != torch.int32 or not coords.is_contiguous():
            raise SLatSurfaceFieldConditionError(
                "final sparse coords must be contiguous torch.int32"
            )
        if not torch.equal(coords, surface_field.coords):
            raise SLatSurfaceFieldConditionError(
                "latent and surface-field rows differ before conditioning"
            )
        model = self.models["denoiser"]
        batch_size = int(surface_field.shape[0])
        self._require_digest_batch(
            digest_batch,
            model.surface_field_spec.digest_hex,
            batch_size,
        )
        if runtime_resolution is None:
            raise SLatSurfaceFieldConditionError("runtime R batch is missing")
        runtime_values = torch.as_tensor(runtime_resolution).reshape(-1)
        if runtime_values.numel() != batch_size or not bool(
            (runtime_values == runtime_values[0]).all()
        ):
            raise SLatSurfaceFieldConditionError(
                "one batch must declare one runtime R for every sample"
            )
        runtime = int(runtime_values[0].item())
        model.surface_field_spec.validate_runtime_resolution(
            runtime,
            nominal_grid_resolution=model.resolution,
            pe_mode=model.pe_mode,
        )
        image_module = getattr(self, "_image_cond_module", None)
        if image_module is None:
            image_module = self.image_cond_model
        dino_runtime = getattr(image_module, "grid_resolution", None)
        expected_dino = self.surface_field_dataset_identity.get(
            "dino_projection_grid_resolution"
        )
        if dino_runtime is None or int(dino_runtime) != runtime or int(
            expected_dino
        ) != runtime:
            raise SLatSurfaceFieldConditionError(
                "DINO projection/model/dataset runtime grid resolutions differ"
            )

        positive, negative = self.encode_image_proj(
            cond,
            camera_angle_x=camera_info.get("camera_angle_x"),
            distance=camera_info.get("distance"),
            mesh_scale=camera_info.get("mesh_scale"),
            transform_matrix=camera_info.get("transform_matrix"),
            coords=coords,
        )
        if set(positive) != {"global", "proj"} or set(negative) != {
            "global", "proj"
        }:
            raise SLatSurfaceFieldConditionError(
                "surface-field v1 requires the legacy DINO projection pair"
            )
        target_dtype = model.dtype
        proj_features = positive["proj"].to(
            device=coords.device, dtype=target_dtype
        ).contiguous()
        neg_proj_features = negative["proj"].to(
            device=coords.device, dtype=target_dtype
        ).contiguous()
        proj_sparse = sp.SparseTensor(feats=proj_features, coords=coords)
        neg_proj_sparse = sp.SparseTensor(feats=neg_proj_features, coords=coords)
        if surface_field.device != coords.device:
            raise SLatSurfaceFieldConditionError(
                "surface field must already be on the final model device"
            )
        if surface_field.feats.dtype != target_dtype:
            surface_field = surface_field.replace(
                surface_field.feats.to(dtype=target_dtype).contiguous()
            )
        elif not surface_field.feats.is_contiguous():
            raise SLatSurfaceFieldConditionError(
                "surface field features must be contiguous"
            )
        if interaction_type_ids is not None and (
            not isinstance(interaction_type_ids, torch.Tensor)
            or interaction_type_ids.dtype != torch.int64
            or interaction_type_ids.shape != (coords.shape[0],)
            or interaction_type_ids.device != coords.device
            or not interaction_type_ids.is_contiguous()
        ):
            raise SLatSurfaceFieldConditionError(
                "interaction_type_ids must be row-aligned contiguous int64 [T]"
            )
        if (
            getattr(getattr(self, "conditionwise_cfg_spec", None), "mode", None)
            == CFG_ALL_CONDITIONS
        ):
            positive_cond, negative_cond = (
                self._prepare_all_condition_slat_context(
                    image_context={
                        "global": positive["global"],
                        "proj": proj_sparse,
                    },
                    surface_field=surface_field,
                    interaction_type_ids=interaction_type_ids,
                    batch_size=batch_size,
                    training=training,
                )
            )
            return positive_cond, negative_cond, {
                **kwargs,
                "stage_runtime_grid_resolution": runtime_resolution,
            }
        positive_cond = {
            "global": positive["global"],
            "proj": proj_sparse,
            "surface_field": surface_field,
        }
        negative_cond = {
            "global": negative["global"],
            "proj": neg_proj_sparse,
            "surface_field": surface_field,
        }
        if interaction_type_ids is not None:
            positive_cond["interaction_type_ids"] = interaction_type_ids
            negative_cond["interaction_type_ids"] = interaction_type_ids
        if positive_cond["surface_field"] is not negative_cond["surface_field"]:
            raise AssertionError("cond/negative field identity was not preserved")
        if positive_cond.get("interaction_type_ids") is not negative_cond.get(
            "interaction_type_ids"
        ):
            raise AssertionError(
                "cond/negative interaction type identity was not preserved"
            )

        if training and self.p_uncond > 0:
            random_helper = getattr(self, "_training_random_values", None)
            random_values = (
                random_helper(batch_size, purpose="cfg_dropout")
                if callable(random_helper)
                else np.random.rand(batch_size)
            )
            drop = torch.as_tensor(
                random_values < self.p_uncond,
                device=coords.device,
                dtype=torch.bool,
            )
            global_positive = positive_cond["global"]
            global_negative = negative_cond["global"]
            global_mask = drop.reshape(
                batch_size, *([1] * (global_positive.ndim - 1))
            )
            positive_cond["global"] = torch.where(
                global_mask, global_negative, global_positive
            )
            row_mask = drop[coords[:, 0].long()].reshape(-1, 1)
            positive_cond["proj"] = proj_sparse.replace(
                torch.where(
                    row_mask,
                    neg_proj_sparse.feats,
                    proj_sparse.feats,
                )
            )
        return positive_cond, negative_cond, {
            **kwargs,
            "stage_runtime_grid_resolution": runtime_resolution,
        }

    def get_cond(self, cond, **kwargs):
        """Return training condition directly; generic CFG cannot handle sparse rows."""
        positive, _, _ = self._prepare_surface_condition(
            cond,
            kwargs=dict(kwargs),
            training=True,
        )
        return positive

    def get_inference_cond(self, cond, **kwargs):
        """Return positive/negative dicts sharing one prepared field object."""
        positive, negative, remaining = self._prepare_surface_condition(
            cond,
            kwargs=dict(kwargs),
            training=False,
        )
        return {"cond": positive, "neg_cond": negative, **remaining}


__all__ = ["SLatSurfaceFieldConditioningMixin"]
