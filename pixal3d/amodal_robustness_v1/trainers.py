"""Additive SS/Shape-SLat trainers for the V1 robustness successor."""

from __future__ import annotations

from collections import Counter
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..trainers.flow_matching.flow_matching import (
    ImageConditionedProjFlowMatchingCFGTrainer,
)
from ..trainers.flow_matching.mixins.spatial_control import (
    prepare_spatial_finetune_state_dict,
)
from ..trainers.flow_matching.sparse_flow_matching import (
    ThreeDFrontSLatOccludedAmodalSparseFlowMatchingCFGTrainer,
)
from ..modules.spatial_control.config import normalize_projection_finetune_policy
from ..modules.slat_surface_field.checkpoint import (
    POLICY_SUCCESSOR_MODE,
    SLatSurfaceFieldCheckpointError,
    prepare_surface_field_policy_successor_state,
)
from ..utils.data_utils import ResumableSampler, cycle
from ..utils.slat_two_cohort_sampler import (
    SLatTwoCohortBalancedResumableSampler,
)
from .attention import (
    amodal_state_key_prefixes,
    pack_amodal_ddp_condition,
    projected_dino_token_roles,
)
from .config import (
    LEGACY_DEPTH_VISIBILITY_SOURCE,
    PROJECTED_DINO_VISIBILITY_SOURCE,
    DepthPerturbationSpec,
)
from .cfg_semantics import (
    LEGACY_IMAGE_DROP,
    UNCONDITIONAL_NO_OCCLUSION,
    AmodalCfgSemanticsSpec,
    bind_slat_relation_to_surface_geometry,
    extend_conditionwise_identity,
    image_absent_mask,
    no_op_amodal_roles,
    sample_coupled_drop_schedule,
    suppress_ss_occlusion_for_absent_image,
)
from .depth_jitter import (
    apply_depth_embedding_jitter,
    depth_queries_from_feature_queries_ndc,
    source_pixel_ids_from_ndc,
)


COMOB_SLAT_DATASET_IDENTITY_SCHEMA = (
    "pixal3d_comob_slat_dataset_identity_v1"
)


class AmodalRobustnessTrainerError(RuntimeError):
    """Stable error for successor-only trainer/checkpoint contract failures."""


STRICT_RAW_SUCCESSOR_MODE = "strict_raw_successor_v1"
RELEASED_PROJ_WARMSTART_MODE = "released_proj_to_spatial_successor_v1"


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    header = (
        f"{tensor.dtype}|{tuple(tensor.shape)}|".encode("ascii")
    )
    tensor_bytes = tensor.reshape(-1).view(torch.uint8)
    return hashlib.sha256(
        header + tensor_bytes.numpy().tobytes(order="C")
    ).hexdigest()


def _load_raw_state_dict_local(path: Path) -> Mapping[str, torch.Tensor]:
    """Load directly on each rank; never broadcast a multi-GiB Python blob."""
    if path.name.casefold().endswith(".safetensors"):
        from ..utils.safetensors_compat import load_file_compatible

        return load_file_compatible(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def _normalize_raw_warmstart(value: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = {} if value is None else value
    allowed = {
        "mode",
        "checkpoint_kind",
        "expected_source_sha256",
        "surface_field_policy_transition",
        "allow_same_topology",
    }
    if not isinstance(raw, Mapping) or set(raw) - allowed:
        raise AmodalRobustnessTrainerError(
            "successor_warmstart has an unknown schema"
        )
    result = {
        "mode": raw.get("mode", STRICT_RAW_SUCCESSOR_MODE),
        "checkpoint_kind": raw.get("checkpoint_kind", "raw"),
        "expected_source_sha256": raw.get("expected_source_sha256"),
        "surface_field_policy_transition": raw.get(
            "surface_field_policy_transition"
        ),
        "allow_same_topology": raw.get("allow_same_topology", False),
    }
    if result["mode"] not in {
        STRICT_RAW_SUCCESSOR_MODE,
        RELEASED_PROJ_WARMSTART_MODE,
    }:
        raise AmodalRobustnessTrainerError("unsupported successor warm-start mode")
    if result["checkpoint_kind"] != "raw":
        raise AmodalRobustnessTrainerError(
            "successor warm-start accepts RAW model weights only"
        )
    if not isinstance(result["allow_same_topology"], bool):
        raise AmodalRobustnessTrainerError("allow_same_topology must be bool")
    if result["allow_same_topology"] and result["mode"] != STRICT_RAW_SUCCESSOR_MODE:
        raise AmodalRobustnessTrainerError(
            "same-topology model-only warmstart requires strict RAW mode"
        )
    expected = result["expected_source_sha256"]
    if expected is not None:
        if not isinstance(expected, str) or len(expected) != 64:
            raise AmodalRobustnessTrainerError(
                "expected_source_sha256 must be null or SHA-256"
            )
        try:
            bytes.fromhex(expected)
        except ValueError as exc:
            raise AmodalRobustnessTrainerError(
                "expected_source_sha256 must be lowercase hexadecimal"
            ) from exc
    transition = result["surface_field_policy_transition"]
    if transition is not None:
        transition_allowed = {
            "mode",
            "source_config_path",
            "source_config_sha256",
        }
        if not isinstance(transition, Mapping) or (
            set(transition) - transition_allowed
        ):
            raise AmodalRobustnessTrainerError(
                "surface_field_policy_transition has an unknown schema"
            )
        transition = dict(transition)
        if transition.get("mode") != POLICY_SUCCESSOR_MODE:
            raise AmodalRobustnessTrainerError(
                "surface-field policy transition mode differs"
            )
        source_config_path = transition.get("source_config_path")
        source_config_sha256 = transition.get("source_config_sha256")
        if not isinstance(source_config_path, str) or not source_config_path:
            raise AmodalRobustnessTrainerError(
                "surface policy transition source_config_path is required"
            )
        if (
            not isinstance(source_config_sha256, str)
            or len(source_config_sha256) != 64
        ):
            raise AmodalRobustnessTrainerError(
                "surface policy transition source config SHA-256 is required"
            )
        try:
            bytes.fromhex(source_config_sha256)
        except ValueError as exc:
            raise AmodalRobustnessTrainerError(
                "surface policy transition config SHA-256 must be hexadecimal"
            ) from exc
        if expected is None:
            raise AmodalRobustnessTrainerError(
                "surface policy transition requires checkpoint SHA-256 binding"
            )
        if result["mode"] != STRICT_RAW_SUCCESSOR_MODE:
            raise AmodalRobustnessTrainerError(
                "surface policy transition requires strict RAW successor mode"
            )
        result["surface_field_policy_transition"] = transition
    return result


def _prepare_released_proj_shared_state(
    source: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Strictly migrate the official `proj` state into a spatial target."""
    policy = normalize_projection_finetune_policy(
        {
            "projection": {
                "mode": "legacy_proj_to_spatial",
                "source_image_attn_mode": "proj",
            },
            "topology_migration": {"mode": "none"},
        }
    )
    report: dict[str, Any] = {}
    migrated = prepare_spatial_finetune_state_dict(
        source,
        target,
        projection_policy=policy,
        target_image_attn_mode="spatial_control",
        migration_report=report,
    )
    initialized = sorted(set(target) - set(source))
    report.update(
        {
            "mode": "released_proj_to_spatial",
            "source_image_attn_mode": "proj",
            "target_image_attn_mode": "spatial_control",
            "source_key_count": len(source),
            "target_key_count": len(target),
            "initialized_key_count": len(initialized),
            "initialized_keys": initialized,
        }
    )
    return migrated, report


def _checkpoint_key_audit(
    source_keys: set[str],
    target_keys: set[str],
) -> dict[str, Any]:
    """Return complete, deterministic missing/unexpected checkpoint keys."""
    missing = sorted(target_keys - source_keys)
    unexpected = sorted(source_keys - target_keys)
    return {
        "source_key_count": len(source_keys),
        "target_key_count": len(target_keys),
        "missing_key_count": len(missing),
        "missing_keys": missing,
        "unexpected_key_count": len(unexpected),
        "unexpected_keys": unexpected,
    }


def _print_checkpoint_key_audit(label: str, audit: Mapping[str, Any]) -> None:
    """Print a compact key audit while retaining complete keys in the report."""
    verbose = os.environ.get(
        "PIXAL3D_CHECKPOINT_KEY_AUDIT_VERBOSE", ""
    ).strip().casefold() in {"1", "true", "yes", "on"}
    if verbose:
        print(
            f"[{label}] CHECKPOINT KEY AUDIT (verbose)\n"
            + json.dumps(dict(audit), indent=2, sort_keys=True),
            flush=True,
        )
        return

    def module_group(key: str) -> str:
        parts = key.split(".")
        normalized = ["*" if part.isdigit() else part for part in parts]
        first_layer = next(
            (index for index, part in enumerate(parts) if part.isdigit()),
            None,
        )
        stop = (
            min(len(parts), first_layer + 2)
            if first_layer is not None
            else min(len(parts), 2)
        )
        prefix = normalized[:stop]
        if prefix and prefix[-1] in {
            "weight",
            "bias",
            "running_mean",
            "running_var",
            "num_batches_tracked",
        }:
            prefix.pop()
        group = ".".join(prefix) or key
        return group + (".*" if stop < len(parts) else "")

    source_count = audit.get("source_key_count")
    target_count = audit.get("target_key_count")
    missing = list(audit.get("missing_keys", ()))
    unexpected = list(audit.get("unexpected_keys", ()))
    allowed = list(audit.get("allowed_missing_keys", ()))
    illegal = list(audit.get("illegal_missing_keys", ()))
    headline = [f"missing={len(missing)}", f"unexpected={len(unexpected)}"]
    if source_count is not None:
        headline.insert(0, f"source={source_count}")
    if target_count is not None:
        headline.insert(
            1 if source_count is not None else 0,
            f"target={target_count}",
        )
    if "allowed_missing_keys" in audit:
        headline.extend(
            [f"allowed_missing={len(allowed)}", f"illegal_missing={len(illegal)}"]
        )
    if "strict" in audit:
        headline.append(f"strict={bool(audit['strict'])}")

    lines = [f"[{label}] CHECKPOINT KEY AUDIT: " + " ".join(headline)]
    fields = (
        (
            ("allowed missing", allowed),
            ("illegal missing", illegal),
            ("unexpected", unexpected),
        )
        if "allowed_missing_keys" in audit
        else (("missing", missing), ("unexpected", unexpected))
    )
    suppressed = False
    for field_label, keys in fields:
        if not keys:
            continue
        groups = Counter(module_group(str(key)) for key in keys)
        ordered = sorted(groups.items(), key=lambda item: (-item[1], item[0]))
        lines.append(
            f"  {field_label}: {len(keys)} keys in {len(groups)} module groups"
        )
        for group, count in ordered[:8]:
            lines.append(f"    {count:4d}  {group}")
        if len(ordered) > 8:
            remainder = ordered[8:]
            lines.append(
                f"    ... {len(remainder)} more groups / "
                f"{sum(count for _, count in remainder)} keys"
            )
        samples = sorted(str(key) for key in keys)[:2]
        lines.append("    examples: " + ", ".join(samples))
        suppressed = suppressed or len(keys) > len(samples)
    if suppressed:
        lines.append(
            "  full key lists suppressed; set "
            "PIXAL3D_CHECKPOINT_KEY_AUDIT_VERBOSE=1 to print them"
        )
    print("\n".join(lines), flush=True)


def _normalize_sample_keys(value: Any, batch_size: int) -> list[str]:
    if isinstance(value, str) and batch_size == 1:
        return [value]
    if not isinstance(value, (list, tuple)) or len(value) != batch_size:
        raise AmodalRobustnessTrainerError(
            "depth jitter requires one string pair_key per sample"
        )
    keys = [str(item) for item in value]
    if any(not item for item in keys):
        raise AmodalRobustnessTrainerError("pair_key cannot be empty")
    return keys


def _bool_batch_draw(
    trainer,
    *,
    batch_size: int,
    probability: float,
    purpose: str,
    device: torch.device,
) -> torch.Tensor:
    if probability <= 0:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)
    helper = getattr(trainer, "_training_random_values", None)
    values = (
        helper(batch_size, purpose=purpose)
        if callable(helper)
        else np.random.rand(batch_size)
    )
    tensor = torch.as_tensor(values, dtype=torch.float64, device=device)
    if tensor.shape != (batch_size,) or not bool(torch.isfinite(tensor).all()):
        raise AmodalRobustnessTrainerError("successor CFG RNG is malformed")
    if bool(((tensor < 0) | (tensor >= 1)).any()):
        raise AmodalRobustnessTrainerError("successor CFG RNG is outside [0,1)")
    return tensor < float(probability)


def _base_cfg_masks(trainer, batch_size: int, device: torch.device):
    schedule = getattr(trainer, "_last_conditionwise_cfg_schedule", None)
    if schedule is None:
        return (
            torch.zeros(batch_size, dtype=torch.bool, device=device),
            {},
        )
    if schedule.joint.shape != (batch_size,):
        raise AmodalRobustnessTrainerError("base CFG schedule batch differs")
    return schedule.joint.to(device=device), {
        key: value.to(device=device) for key, value in schedule.effective.items()
    }


def _ss_projected_dino_roles(
    condition: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dense 3D attention roles from the actual DINO null mix."""
    weight = condition.get("image_valid_weight")
    active = condition.get("ray_valid_mask")
    if not isinstance(weight, torch.Tensor):
        raise AmodalRobustnessTrainerError(
            "DINO-based amodal attention requires image_valid_weight"
        )
    if not isinstance(active, torch.Tensor):
        raise AmodalRobustnessTrainerError(
            "DINO-based amodal attention requires ray_valid_mask"
        )
    try:
        return projected_dino_token_roles(weight, active_mask=active)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise AmodalRobustnessTrainerError(
            "SS projected DINO role contract differs"
        ) from exc


class _AmodalConditionwiseSemanticsMixin:
    """Share coupled CFG and image-drop semantics between SS and Shape-SLat."""

    def __init__(
        self,
        *args,
        cfg_conditioning_semantics: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self._raw_cfg_conditioning_semantics = (
            None
            if cfg_conditioning_semantics is None
            else dict(cfg_conditioning_semantics)
        )
        self._cfg_conditioning_semantics_finalized = False
        self.amodal_cfg_semantics_spec = None
        super().__init__(*args, **kwargs)
        self._ensure_cfg_conditioning_semantics()

    def _ensure_cfg_conditioning_semantics(self) -> None:
        if self._cfg_conditioning_semantics_finalized:
            return
        conditionwise_spec = getattr(self, "conditionwise_cfg_spec", None)
        if conditionwise_spec is None:
            raise AmodalRobustnessTrainerError(
                "CFG semantics initialized before condition-wise CFG"
            )
        semantics = AmodalCfgSemanticsSpec.from_mapping(
            self._raw_cfg_conditioning_semantics,
            conditionwise_spec=conditionwise_spec,
        )
        model = self.models.get("denoiser")
        attention_spec = getattr(model, "amodal_completion_spec", None)
        if (
            semantics.image_drop_behavior == UNCONDITIONAL_NO_OCCLUSION
            and attention_spec is not None
            and bool(attention_spec.enabled)
            and (
                float(attention_spec.cfg_dropout_probability) != 0.0
                or float(
                    attention_spec.visibility_depth_cfg_dropout_probability
                )
                != 0.0
            )
        ):
            raise AmodalRobustnessTrainerError(
                "unconditional_no_occlusion forbids independent occlusion/"
                "amodal-attention dropout"
            )
        if (
            semantics.image_drop_behavior == UNCONDITIONAL_NO_OCCLUSION
            and attention_spec is not None
            and bool(attention_spec.enabled)
            and attention_spec.visibility_source
            != PROJECTED_DINO_VISIBILITY_SOURCE
        ):
            raise AmodalRobustnessTrainerError(
                "unconditional_no_occlusion requires projected DINO visibility"
            )
        if semantics.active:
            base_identity = getattr(self, "conditionwise_cfg_identity", None)
            if not isinstance(base_identity, Mapping):
                raise AmodalRobustnessTrainerError(
                    "active CFG semantics require an all-condition identity"
                )
            self.conditionwise_cfg_identity = extend_conditionwise_identity(
                base_identity, semantics
            )
        self.amodal_cfg_semantics_spec = semantics
        self._cfg_conditioning_semantics_finalized = True

    def _validate_conditionwise_cfg_resume(self, misc_ckpt):
        self._ensure_cfg_conditioning_semantics()
        return super()._validate_conditionwise_cfg_resume(misc_ckpt)

    def _sample_conditionwise_cfg(self, batch_size, *, device):
        self._ensure_cfg_conditioning_semantics()
        semantics = getattr(self, "amodal_cfg_semantics_spec", None)
        if semantics is None or not semantics.coupled_dropout_groups:
            return super()._sample_conditionwise_cfg(
                batch_size, device=device
            )
        random_helper = getattr(self, "_training_random_values", None)
        if not callable(random_helper):
            random_helper = lambda size, *, purpose: np.random.rand(size)
        schedule = sample_coupled_drop_schedule(
            self.conditionwise_cfg_spec,
            semantics,
            batch_size=int(batch_size),
            random_values=random_helper,
            device=device,
        )
        parts = getattr(self, "_conditionwise_cfg_step_count_parts", None)
        if not isinstance(parts, list):
            raise RuntimeError(
                "condition-wise CFG step counter is not initialized"
            )
        parts.append(schedule.count_vector())
        self._last_conditionwise_cfg_schedule = schedule
        return schedule

    def _prepare_all_condition_slat_context(self, *args, **kwargs):
        """Apply the relation-to-surface dependency after the real CFG masks."""
        positive, negative = super()._prepare_all_condition_slat_context(
            *args, **kwargs
        )
        self._ensure_cfg_conditioning_semantics()
        semantics = self.amodal_cfg_semantics_spec
        if not semantics.relation_requires_surface_geometry:
            return positive, negative
        model = self.models.get("denoiser")
        interaction_spec = getattr(model, "surface_interaction_spec", None)
        generic = getattr(interaction_spec, "generic_interaction_type_id", None)
        if isinstance(generic, bool) or not isinstance(generic, int):
            raise AmodalRobustnessTrainerError(
                "SLat relation dependency requires an interaction spec"
            )
        return (
            bind_slat_relation_to_surface_geometry(
                positive,
                generic_interaction_type_id=generic,
            ),
            bind_slat_relation_to_surface_geometry(
                negative,
                generic_interaction_type_id=generic,
            ),
        )

    def _cfg_image_absent_mask(
        self,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        self._ensure_cfg_conditioning_semantics()
        semantics = getattr(self, "amodal_cfg_semantics_spec", None)
        if (
            semantics is None
            or semantics.image_drop_behavior == LEGACY_IMAGE_DROP
        ):
            schedule = getattr(self, "_last_conditionwise_cfg_schedule", None)
            if schedule is None:
                return torch.zeros(
                    batch_size, dtype=torch.bool, device=device
                )
            return schedule.joint.to(device=device)
        return image_absent_mask(
            getattr(self, "_last_conditionwise_cfg_schedule", None),
            batch_size=batch_size,
            device=device,
        )

    def _apply_ss_image_drop_semantics(
        self, condition: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        self._ensure_cfg_conditioning_semantics()
        semantics = getattr(self, "amodal_cfg_semantics_spec", None)
        if (
            semantics is None
            or semantics.image_drop_behavior != UNCONDITIONAL_NO_OCCLUSION
        ):
            return dict(condition)
        reference = condition.get("global")
        if not isinstance(reference, torch.Tensor):
            raise AmodalRobustnessTrainerError(
                "SS image-drop semantics require a global tensor"
            )
        absent = self._cfg_image_absent_mask(
            int(reference.shape[0]), reference.device
        )
        self._last_cfg_image_absent = absent.detach()
        return suppress_ss_occlusion_for_absent_image(condition, absent)

    def _make_ss_unconditional_occlusion_free(
        self, condition: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Normalize the pure inference negative without consuming RNG."""
        self._ensure_cfg_conditioning_semantics()
        semantics = getattr(self, "amodal_cfg_semantics_spec", None)
        if (
            semantics is None
            or semantics.image_drop_behavior != UNCONDITIONAL_NO_OCCLUSION
        ):
            return dict(condition)
        reference = condition.get("global")
        if not isinstance(reference, torch.Tensor):
            raise AmodalRobustnessTrainerError(
                "SS unconditional semantics require a global tensor"
            )
        absent = torch.ones(
            int(reference.shape[0]), dtype=torch.bool, device=reference.device
        )
        return suppress_ss_occlusion_for_absent_image(condition, absent)

    def get_cond(self, *args, **kwargs):
        condition = super().get_cond(*args, **kwargs)
        if (
            getattr(self.conditionwise_cfg_spec, "model_family", None)
            == "sparse_structure"
            and isinstance(condition, Mapping)
        ):
            return self._apply_ss_image_drop_semantics(condition)
        return condition

    def get_inference_cond(self, *args, **kwargs):
        result = super().get_inference_cond(*args, **kwargs)
        if (
            getattr(self.conditionwise_cfg_spec, "model_family", None)
            == "sparse_structure"
            and isinstance(result, Mapping)
            and isinstance(result.get("neg_cond"), Mapping)
        ):
            result = dict(result)
            result["neg_cond"] = self._make_ss_unconditional_occlusion_free(
                result["neg_cond"]
            )
        return result


class _StrictRawWarmstartMixin:
    """Strict shared-key loader with one exact new-branch allowlist."""

    def __init__(
        self,
        *args,
        successor_warmstart: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self.successor_warmstart = _normalize_raw_warmstart(successor_warmstart)
        super().__init__(*args, **kwargs)

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        del projection_policy
        if set(self.models) != {"denoiser"} or set(finetune_ckpt) != {"denoiser"}:
            raise AmodalRobustnessTrainerError(
                "successor warm-start requires exactly one denoiser"
            )
        model = self.models["denoiser"]
        path = Path(str(finetune_ckpt["denoiser"])).expanduser().resolve(strict=True)
        if "ema" in path.name.casefold():
            raise AmodalRobustnessTrainerError(
                "EMA checkpoint cannot be used as successor RAW warm-start"
            )
        warmstart_mode = self.successor_warmstart.get(
            "mode", STRICT_RAW_SUCCESSOR_MODE
        )
        expected_sha = self.successor_warmstart["expected_source_sha256"]
        if self.is_master and expected_sha is not None:
            print(
                "[AMODAL-ROBUSTNESS-V1] verifying warm-start SHA-256: "
                f"{path}",
                flush=True,
            )
        actual_source_sha = (
            None if expected_sha is None else _file_sha256(path)
        )
        if expected_sha is not None and actual_source_sha != expected_sha:
            raise AmodalRobustnessTrainerError("RAW checkpoint SHA-256 differs")
        if self.is_master:
            print(
                "[AMODAL-ROBUSTNESS-V1] loading model-only RAW warm-start "
                f"mode={warmstart_mode}: {path}"
            )

        source = _load_raw_state_dict_local(path)
        if not isinstance(source, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor)
            for key, value in source.items()
        ):
            raise AmodalRobustnessTrainerError(
                "RAW checkpoint must be a flat tensor state dict"
            )
        target = model.state_dict()
        published_source_keys = set(source)
        target_keys = set(target)
        published_key_audit = _checkpoint_key_audit(
            published_source_keys, target_keys
        )
        if self.is_master:
            _print_checkpoint_key_audit(
                "AMODAL-ROBUSTNESS-V1/PUBLISHED-SOURCE", published_key_audit
            )
        unexpected = set(published_key_audit["unexpected_keys"])
        if unexpected:
            raise AmodalRobustnessTrainerError(
                f"RAW checkpoint has unexpected keys: {sorted(unexpected)[:8]}"
            )

        attention_spec = model.amodal_completion_spec
        prefixes = amodal_state_key_prefixes(attention_spec.block_indices)
        branch_keys = {
            key for key in target if key.startswith(prefixes)
        } if prefixes else set()
        semantic_keys = (
            {"amodal_completion_contract_digest"}
            if attention_spec.enabled
            else set()
        )
        successor_keys = branch_keys | semantic_keys
        released_migration: dict[str, Any] | None = None
        surface_policy_transition: dict[str, Any] | None = None
        if warmstart_mode == RELEASED_PROJ_WARMSTART_MODE:
            spatial_target = {
                key: value
                for key, value in target.items()
                if key not in successor_keys
            }
            source, released_migration = _prepare_released_proj_shared_state(
                source, spatial_target
            )
        transition_config = self.successor_warmstart.get(
            "surface_field_policy_transition"
        )
        if transition_config is not None:
            source_config_literal = Path(
                transition_config["source_config_path"]
            ).expanduser()
            if source_config_literal.is_symlink():
                raise AmodalRobustnessTrainerError(
                    "surface policy transition config cannot be a symlink"
                )
            source_config_path = source_config_literal.resolve(strict=True)
            if not source_config_path.is_file():
                raise AmodalRobustnessTrainerError(
                    "surface policy transition config must be a regular file"
                )
            expected_config_sha = transition_config["source_config_sha256"]
            actual_config_sha = _file_sha256(source_config_path)
            if actual_config_sha != expected_config_sha:
                raise AmodalRobustnessTrainerError(
                    "surface policy transition source config SHA-256 differs"
                )
            try:
                source_config = json.loads(
                    source_config_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AmodalRobustnessTrainerError(
                    "surface policy transition source config is not JSON"
                ) from exc
            if not isinstance(source_config, Mapping):
                raise AmodalRobustnessTrainerError(
                    "surface policy transition source config root must be a mapping"
                )
            assert actual_source_sha is not None
            try:
                source, surface_policy_transition = (
                    prepare_surface_field_policy_successor_state(
                        source,
                        model,
                        source_config=source_config,
                        source_config_sha256=actual_config_sha,
                        source_checkpoint_sha256=actual_source_sha,
                    )
                )
            except SLatSurfaceFieldCheckpointError as exc:
                raise AmodalRobustnessTrainerError(
                    f"surface policy transition failed: {exc}"
                ) from exc
        source_keys = set(source)
        missing = target_keys - source_keys
        allowed_missing = successor_keys | ({"rope_phases"} & target_keys)
        illegal_missing = missing - allowed_missing
        post_migration_key_audit = _checkpoint_key_audit(source_keys, target_keys)
        post_migration_key_audit.update(
            {
                "allowed_missing_keys": sorted(missing & allowed_missing),
                "illegal_missing_keys": sorted(illegal_missing),
            }
        )
        if self.is_master:
            _print_checkpoint_key_audit(
                "AMODAL-ROBUSTNESS-V1/POST-MIGRATION",
                post_migration_key_audit,
            )
        if attention_spec.enabled and not successor_keys.issubset(missing):
            raise AmodalRobustnessTrainerError(
                "attention migration source already contains successor keys; "
                "use native resume for a successor checkpoint"
            )
        if illegal_missing:
            raise AmodalRobustnessTrainerError(
                f"RAW checkpoint misses shared keys: {sorted(illegal_missing)[:8]}"
            )
        for key in sorted(source_keys):
            source_value = source[key]
            target_value = target[key]
            if source_value.shape != target_value.shape:
                raise AmodalRobustnessTrainerError(
                    f"shared tensor shape mismatch at {key}: "
                    f"{tuple(source_value.shape)} != {tuple(target_value.shape)}"
                )
            if source_value.dtype != target_value.dtype:
                raise AmodalRobustnessTrainerError(
                    f"shared tensor dtype mismatch at {key}: "
                    f"{source_value.dtype} != {target_value.dtype}"
                )

        merged = dict(target)
        merged.update(source)
        incompatible = model.load_state_dict(merged, strict=True)
        final_missing = list(getattr(incompatible, "missing_keys", ()))
        final_unexpected = list(getattr(incompatible, "unexpected_keys", ()))
        final_load_key_audit = {
            "missing_key_count": len(final_missing),
            "missing_keys": final_missing,
            "unexpected_key_count": len(final_unexpected),
            "unexpected_keys": final_unexpected,
            "strict": True,
        }
        if self.is_master:
            _print_checkpoint_key_audit(
                "AMODAL-ROBUSTNESS-V1/FINAL-STRICT-LOAD",
                final_load_key_audit,
            )
        records = model.reinitialize_amodal_completion_from_backbone()
        final_state = model.state_dict()
        if surface_policy_transition is not None:
            positive_zero = torch.tensor(0.0, dtype=torch.float32)
            gate_keys = [
                key
                for key in final_state
                if key.endswith(".cross_attn.surface_field_gate")
            ]
            if len(gate_keys) != int(model.num_blocks) or any(
                final_state[key].detach().cpu().contiguous().numpy().tobytes()
                != positive_zero.numpy().tobytes()
                for key in gate_keys
            ):
                raise AmodalRobustnessTrainerError(
                    "surface policy successor gates are not all bitwise +0"
                )
        self._state_dicts_to_master_params(
            self.master_params, {"denoiser": final_state}
        )
        if self.is_master:
            for index in range(len(self.ema_rate)):
                self._state_dicts_to_master_params(
                    self.ema_params[index], {"denoiser": final_state}
                )
        if self.optimizer.state:
            raise AmodalRobustnessTrainerError(
                "fresh successor optimizer unexpectedly owns state"
            )
        if int(self.step) != 0:
            raise AmodalRobustnessTrainerError(
                "successor RAW warm-start must begin at logical step zero"
            )

        report = {
            "schema_version": "pixal3d_amodal_robustness_raw_migration_v1",
            "checkpoint_kind": "raw",
            "warmstart_mode": warmstart_mode,
            "source_path": str(path),
            "source_size_bytes": path.stat().st_size,
            "expected_source_sha256": expected_sha,
            "published_source_key_count": len(published_source_keys),
            "shared_key_count": len(source_keys),
            "published_source_key_audit": published_key_audit,
            "post_migration_key_audit": post_migration_key_audit,
            "final_strict_load_key_audit": final_load_key_audit,
            "allowed_missing_keys": sorted(missing),
            "attention_enabled": bool(attention_spec.enabled),
            "attention_blocks": list(attention_spec.block_indices),
            "optimizer_state_entries": 0,
            "logical_step": 0,
            "initialization": [record.__dict__ for record in records],
            "released_proj_migration": released_migration,
            "surface_field_policy_transition": surface_policy_transition,
            "successor_tensor_sha256": {
                key: _tensor_sha256(final_state[key])
                for key in sorted(successor_keys)
            },
        }
        payload = _canonical_bytes(report)
        report_path = Path(self.output_dir) / "amodal_robustness_raw_migration_v1.json"
        if self.is_master:
            if report_path.exists():
                if report_path.read_bytes() != payload:
                    raise AmodalRobustnessTrainerError(
                        "existing successor migration report differs"
                    )
            else:
                with report_path.open("xb") as handle:
                    handle.write(payload)
            print(
                "[AMODAL-ROBUSTNESS-V1] RAW warm-start loaded; "
                f"shared={len(source_keys)} new={len(successor_keys)} "
                f"report={report_path}"
            )
        if self.world_size > 1:
            torch.distributed.barrier()


def _ss_unperturbed_visibility(kwargs: Mapping[str, Any], radius: int):
    required = {
        "scene_in_camera_mask": kwargs.get("scene_in_camera_mask"),
        "cached_depth_delta_cells": kwargs.get("cached_depth_delta_cells"),
        "cached_depth_support_mask": kwargs.get("cached_depth_support_mask"),
        "runtime_visible_depth_support_mask": kwargs.get(
            "runtime_visible_depth_support_mask"
        ),
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise AmodalRobustnessTrainerError(
            "SS visibility evidence is missing: " + ", ".join(missing)
        )
    in_camera = required["scene_in_camera_mask"]
    delta = required["cached_depth_delta_cells"]
    cached = required["cached_depth_support_mask"]
    runtime = required["runtime_visible_depth_support_mask"]
    if any(not isinstance(value, torch.Tensor) for value in required.values()):
        raise AmodalRobustnessTrainerError("SS visibility evidence must be tensors")
    if (
        delta.ndim != 2
        or in_camera.shape != delta.shape
        or cached.shape != delta.shape
        or runtime.shape != delta.shape
        or any(value.dtype != torch.bool for value in (in_camera, cached, runtime))
        or not torch.is_floating_point(delta)
        or not bool(torch.isfinite(delta).all())
    ):
        raise AmodalRobustnessTrainerError("SS visibility tensor contract differs")
    half_width = float(radius) + 0.5 + 1e-6
    visible = in_camera & cached & runtime & (delta.float().abs() <= half_width)
    return visible[..., None].contiguous(), delta, cached, runtime, in_camera


class AmodalRobustSSFlowMatchingCFGTrainer(
    _AmodalConditionwiseSemanticsMixin,
    _StrictRawWarmstartMixin,
    ImageConditionedProjFlowMatchingCFGTrainer,
):
    """R16 successor with SS-only cell jitter and hidden visibility carrier."""

    def __init__(
        self,
        *args,
        depth_perturbation: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self.depth_perturbation_spec = DepthPerturbationSpec.from_mapping(
            depth_perturbation
        )
        kwargs["paired_wandb_audit_mode"] = True
        super().__init__(*args, **kwargs)
        model = self.models["denoiser"]
        attention_spec = model.amodal_completion_spec
        if self.depth_perturbation_spec.active and not model.spatial_control_spec.use_depth:
            raise AmodalRobustnessTrainerError(
                "depth jitter requires enabled SS depth conditioning"
            )
        if attention_spec.enabled:
            if (
                attention_spec.visibility_source
                == LEGACY_DEPTH_VISIBILITY_SOURCE
                and not model.spatial_control_spec.use_depth
            ):
                raise AmodalRobustnessTrainerError(
                    "legacy SS amodal visibility requires physical depth"
                )
            if (
                attention_spec.visibility_source
                == PROJECTED_DINO_VISIBILITY_SOURCE
                and "image_valid_weight"
                not in model.spatial_control_spec.condition_keys
            ):
                raise AmodalRobustnessTrainerError(
                    "DINO visibility requires the occlusion-null validity ABI"
                )
            if self.conditionwise_cfg_spec.mode != "all_conditions":
                raise AmodalRobustnessTrainerError(
                    "enabled amodal attention requires all_conditions CFG"
                )

    def _prepare_successor_ss_condition(
        self,
        condition: Mapping[str, torch.Tensor],
        *,
        kwargs: Mapping[str, Any],
        training: bool,
    ):
        model = self.models["denoiser"]
        attention_spec = model.amodal_completion_spec
        if not self.depth_perturbation_spec.active and not attention_spec.enabled:
            return condition
        result_values = dict(condition)
        need_depth_visibility = self.depth_perturbation_spec.active or (
            attention_spec.enabled
            and attention_spec.visibility_source
            == LEGACY_DEPTH_VISIBILITY_SOURCE
        )
        if need_depth_visibility:
            radius = int(model.spatial_control_spec.depth_band_radius)
            physical, delta, cached, runtime, in_camera = (
                _ss_unperturbed_visibility(kwargs, radius)
            )
            batch_size = int(physical.shape[0])
            device = physical.device
        else:
            physical = delta = cached = runtime = in_camera = None
            reference = result_values.get("global")
            if not isinstance(reference, torch.Tensor):
                raise AmodalRobustnessTrainerError(
                    "SS condition lacks a tensor batch reference"
                )
            batch_size = int(reference.shape[0])
            device = reference.device
        base_joint, base_effective = _base_cfg_masks(
            self, batch_size, device
        )
        base_depth_drop = base_effective.get(
            "depth", torch.zeros_like(base_joint)
        )

        jitter_result = None
        if training and self.depth_perturbation_spec.active:
            assert physical is not None
            assert delta is not None
            assert cached is not None
            assert runtime is not None
            assert in_camera is not None
            radius = int(model.spatial_control_spec.depth_band_radius)
            queries = kwargs.get("scene_feature_queries_ndc")
            if not isinstance(queries, torch.Tensor) or queries.shape != (
                batch_size,
                physical.shape[1],
                2,
            ):
                raise AmodalRobustnessTrainerError(
                    "SS jitter requires scene feature queries [B,R^3,2]"
                )
            depth_queries = depth_queries_from_feature_queries_ndc(
                queries, image_height=768, image_width=768
            )
            source_ids = source_pixel_ids_from_ndc(
                depth_queries, image_height=768, image_width=768
            )
            keys = _normalize_sample_keys(kwargs.get("pair_key"), batch_size)
            occurrence = int(self.step) * int(self.batch_split) + int(
                getattr(self, "_active_microbatch_index", 0)
            )
            jitter_result = apply_depth_embedding_jitter(
                cached_depth_delta_cells=delta,
                cached_depth_support_mask=cached,
                runtime_visible_depth_support_mask=runtime,
                in_camera_mask=in_camera,
                source_pixel_ids=source_ids,
                physical_depth_valid_mask=physical,
                sample_keys=keys,
                occurrences=torch.full(
                    (batch_size,), occurrence, dtype=torch.int64
                ),
                radius=radius,
                spec=self.depth_perturbation_spec,
            )
            jittered = jitter_result.depth_embedding_valid_mask
            jittered = jittered & ~base_depth_drop[:, None, None]
            result_values["depth_valid_mask"] = jittered

        if not attention_spec.enabled:
            self._last_depth_jitter_result = jitter_result
            return result_values

        visibility_depth_drop = torch.zeros_like(base_joint)
        attention_drop = torch.zeros_like(base_joint)
        if training:
            visibility_depth_drop = _bool_batch_draw(
                self,
                batch_size=batch_size,
                probability=(
                    attention_spec.visibility_depth_cfg_dropout_probability
                ),
                purpose="cfg_independent_dropout/visibility_depth",
                device=device,
            )
            attention_drop = _bool_batch_draw(
                self,
                batch_size=batch_size,
                probability=attention_spec.cfg_dropout_probability,
                purpose="cfg_independent_dropout/amodal_completion",
                device=device,
            )
        semantics = getattr(self, "amodal_cfg_semantics_spec", None)
        if (
            semantics is not None
            and semantics.image_drop_behavior
            == UNCONDITIONAL_NO_OCCLUSION
        ):
            no_op = self._cfg_image_absent_mask(batch_size, device)
        else:
            no_op = base_joint | visibility_depth_drop | attention_drop
        if attention_spec.visibility_source == PROJECTED_DINO_VISIBILITY_SOURCE:
            visible, invisible = _ss_projected_dino_roles(result_values)
        else:
            assert physical is not None
            visible = physical[..., 0]
            invisible = ~visible
            no_op = no_op | base_depth_drop
        visible, invisible = no_op_amodal_roles(visible, invisible, no_op)
        self._last_amodal_visibility = visible.detach()
        self._last_amodal_invisibility = invisible.detach()
        self._last_visibility_depth_drop = visibility_depth_drop.detach()
        self._last_amodal_completion_drop = attention_drop.detach()
        self._last_depth_jitter_result = jitter_result
        return pack_amodal_ddp_condition(
            result_values,
            amodal_visible_token_mask=visible,
            amodal_invisible_token_mask=invisible,
            visibility_depth_dropped=visibility_depth_drop,
            amodal_completion_dropped=attention_drop,
        )

    def get_cond(self, cond, **kwargs):
        condition = super().get_cond(cond, **kwargs)
        return self._prepare_successor_ss_condition(
            condition, kwargs=kwargs, training=True
        )

    def get_inference_cond(self, cond, **kwargs):
        result = super().get_inference_cond(cond, **kwargs)
        model = self.models["denoiser"]
        attention_spec = model.amodal_completion_spec
        if not attention_spec.enabled:
            return result
        if attention_spec.visibility_source == PROJECTED_DINO_VISIBILITY_SOURCE:
            visible, invisible = _ss_projected_dino_roles(result["cond"])
        else:
            physical, *_ = _ss_unperturbed_visibility(
                kwargs, int(model.spatial_control_spec.depth_band_radius)
            )
            visible = physical[..., 0].contiguous()
            invisible = (~visible).contiguous()
        positive = pack_amodal_ddp_condition(
            result["cond"],
            amodal_visible_token_mask=visible,
            amodal_invisible_token_mask=invisible,
        )
        negative = pack_amodal_ddp_condition(
            result["neg_cond"],
            amodal_visible_token_mask=torch.zeros_like(visible),
            amodal_invisible_token_mask=torch.zeros_like(invisible),
        )
        return {**result, "cond": positive, "neg_cond": negative}

    def training_losses(self, x_0, cond=None, **kwargs):
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        result = getattr(self, "_last_depth_jitter_result", None)
        if result is not None:
            status["depth_jitter_applied_fraction"] = result.applied.float().mean()
            status["depth_jitter_offset_cells_rms"] = result.source_pixel_offset_cells.float().square().mean().sqrt()
            status["depth_embedding_valid_fraction"] = result.depth_embedding_valid_mask.float().mean()
        visible = getattr(self, "_last_amodal_visibility", None)
        if isinstance(visible, torch.Tensor):
            status["amodal_visible_token_fraction"] = visible.float().mean()
        invisible = getattr(self, "_last_amodal_invisibility", None)
        if isinstance(invisible, torch.Tensor):
            status["amodal_invisible_token_fraction"] = (
                invisible.float().mean()
            )
        image_absent = getattr(self, "_last_cfg_image_absent", None)
        if isinstance(image_absent, torch.Tensor):
            status["cfg_image_absent_no_occlusion_fraction"] = (
                image_absent.float().mean()
            )
        for name, value in (
            ("visibility_depth_cfg_drop_fraction", getattr(self, "_last_visibility_depth_drop", None)),
            ("amodal_completion_cfg_drop_fraction", getattr(self, "_last_amodal_completion_drop", None)),
        ):
            if isinstance(value, torch.Tensor):
                status[name] = value.float().mean()
        for block_index, gate in self.models["denoiser"].amodal_gate_values().items():
            status[f"amodal_completion_gate_block_{block_index:02d}"] = gate
        variants = kwargs.get("amodal_input_variant")
        if isinstance(variants, (list, tuple)) and variants:
            for name in ("complete", "synthetic", "natural"):
                status[f"input_variant_{name}_fraction"] = torch.tensor(
                    sum(value == name for value in variants) / len(variants),
                    device=x_0.device,
                )
        return terms, status


class _ComobSLatDataLoaderMixin:
    """Use the direct minimal-pair stream without a derived load index."""

    def _publish_comob_relation_type_statistics_once(self) -> None:
        if not self._is_comob_slat_dataset() or not self.is_master:
            return
        relation_index = self.dataset.simulation_relation_index
        statistics = relation_index.relation_type_statistics()
        counts = statistics["counts"]
        fractions = statistics["fractions"]
        metrics: dict[str, int | float] = {
            "data/relation_index_row_count": int(
                statistics["relation_row_count"]
            ),
            "data/floor_relation_id": 1,
        }
        fields = []
        for name in ("none", "onto", "contact", "contain", "lean"):
            count = int(counts[name])
            fraction = float(fractions[name])
            metrics[f"data/relation_count/{name}"] = count
            metrics[f"data/relation_fraction/{name}"] = fraction
            fields.append(f"{name}={count:,} ({fraction:.2%})")
        print(
            "[COMOB-SLAT-RELATION-STATS] object-edge rows: "
            + ", ".join(fields)
            + "; virtual floor=ONTO (excluded from SQLite histogram)",
            flush=True,
        )
        wandb_run = getattr(self, "wandb_run", None)
        if wandb_run is not None:
            wandb_run.log(metrics, step=int(self.step))
            for name, value in metrics.items():
                wandb_run.summary[name] = value

    def _is_comob_slat_dataset(self) -> bool:
        identity = getattr(
            self.dataset, "surface_field_dataset_identity", {}
        )
        return identity.get("schema_version") == (
            COMOB_SLAT_DATASET_IDENTITY_SCHEMA
        )

    def _prepare_comob_slat_dataloader(self) -> None:
        self.data_sampler = ResumableSampler(
            self.dataset,
            shuffle=True,
            seed=20260826,
            drop_last=False,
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
                int(np.ceil((os.cpu_count() - 16) / torch.cuda.device_count())),
            )
        else:
            num_workers = int(self.num_workers)
        if num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            collate_fn=functools.partial(
                self.dataset.collate_fn, split_size=self.batch_split
            ),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)


class ComobSLatStage1FlowMatchingCFGTrainer(
    _AmodalConditionwiseSemanticsMixin,
    _ComobSLatDataLoaderMixin,
    ThreeDFrontSLatOccludedAmodalSparseFlowMatchingCFGTrainer,
):
    """Complete-only R64 Stage 1 with no amodal-attention topology."""

    def _prepare_weight_first_resume(self, load_dir, step):
        """Validate only the CoMoB model weights required to resume.

        CoMoB jobs deliberately share a checkpoint lineage across dataset,
        worker, batch, and world-size changes.  Those execution details are
        therefore not resume identities.  The family receipt is used only as
        a checksum manifest for the normal and EMA model artifacts; strict
        state-schema and finite-value checks still prevent unusable weights
        from entering the live model.
        """

        from ..modules.slat_surface_field.checkpoint import (
            SLatSurfaceFieldCheckpointError,
            file_sha256,
            load_checkpoint_state_cpu,
            state_schema_sha256,
            validate_native_surface_field_state_before_load,
        )

        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise SLatSurfaceFieldCheckpointError(
                "CoMoB resume step must be a non-negative integer"
            )
        root = Path(load_dir).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise SLatSurfaceFieldCheckpointError(
                "CoMoB resume root is not a directory"
            )
        checkpoint_root = root / "ckpts"
        receipt_path = checkpoint_root / (
            f"surface_field_family_step{step:07d}.receipt.json"
        )
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SLatSurfaceFieldCheckpointError(
                "CoMoB weight checksum receipt is missing or unreadable"
            ) from exc
        artifacts = receipt.get("artifacts")
        if not isinstance(artifacts, list):
            raise SLatSurfaceFieldCheckpointError(
                "CoMoB weight checksum inventory is invalid"
            )

        normal_name = f"denoiser_step{step:07d}.pt"
        ema_names = [
            f"denoiser_ema{rate}_step{step:07d}.pt"
            for rate in self.ema_rate
        ]
        weight_names = [normal_name, *ema_names]
        artifact_rows = {}
        artifact_paths = {}
        for name in weight_names:
            rows = [
                row
                for row in artifacts
                if isinstance(row, Mapping) and row.get("name") == name
            ]
            if len(rows) != 1:
                raise SLatSurfaceFieldCheckpointError(
                    f"CoMoB checksum receipt must name weight exactly once: {name}"
                )
            row = rows[0]
            path = (checkpoint_root / name).resolve(strict=True)
            if not path.is_file():
                raise SLatSurfaceFieldCheckpointError(
                    f"CoMoB weight is not a regular file: {name}"
                )
            expected_size = row.get("size_bytes")
            expected_sha256 = row.get("sha256")
            if (
                isinstance(expected_size, bool)
                or not isinstance(expected_size, int)
                or expected_size <= 0
                or not isinstance(expected_sha256, str)
                or len(expected_sha256) != 64
                or path.stat().st_size != expected_size
            ):
                raise SLatSurfaceFieldCheckpointError(
                    f"CoMoB weight size/checksum metadata is invalid: {name}"
                )
            if self.is_master and file_sha256(path) != expected_sha256:
                raise SLatSurfaceFieldCheckpointError(
                    f"CoMoB weight bytes are corrupt: {name}"
                )
            artifact_rows[name] = row
            artifact_paths[name] = path

        model = self.models["denoiser"]
        normal = load_checkpoint_state_cpu(artifact_paths[normal_name])
        validate_native_surface_field_state_before_load(
            normal, model, label="CoMoB normal denoiser"
        )
        normal_schema = state_schema_sha256(normal)
        ema_states = []
        for rate, name in zip(self.ema_rate, ema_names):
            ema = load_checkpoint_state_cpu(artifact_paths[name])
            validate_native_surface_field_state_before_load(
                ema, model, label=f"CoMoB EMA {rate} denoiser"
            )
            if state_schema_sha256(ema) != normal_schema:
                raise SLatSurfaceFieldCheckpointError(
                    f"CoMoB normal/EMA weight schema differs: {name}"
                )
            ema_states.append(ema)

        weight_identity = {
            "step": step,
            "normal_state_schema_sha256": normal_schema,
            "weights": {
                name: artifact_rows[name]["sha256"]
                for name in weight_names
            },
        }
        weight_digest = hashlib.sha256(
            json.dumps(
                weight_identity,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

        optimizer_state = None
        optimizer_warning = None
        misc_path = checkpoint_root / f"misc_step{step:07d}.pt"
        try:
            misc = torch.load(
                misc_path, map_location="cpu", weights_only=False
            )
            if not isinstance(misc, Mapping) or int(misc.get("step", -1)) != step:
                raise ValueError("misc step is absent or differs")
            candidate = misc.get("optimizer")
            self._validate_optimizer_preflight(candidate)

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
                shadow_group["params"] = shadow_parameters[
                    offset : offset + count
                ]
                offset += count
                shadow_groups.append(shadow_group)
            if offset != len(shadow_parameters):
                raise ValueError("optimizer parameter inventory is incomplete")
            shadow_optimizer = type(self.optimizer)(shadow_groups)
            shadow_optimizer.load_state_dict(candidate)
            optimizer_state = candidate
        except Exception as exc:
            optimizer_warning = f"{type(exc).__name__}: {str(exc)[:500]}"

        return {
            "normal": normal,
            "ema_states": ema_states,
            "optimizer_state": optimizer_state,
            "optimizer_warning": optimizer_warning,
            "weight_digest": weight_digest,
        }

    def _reset_optimizer_after_resume(self) -> None:
        """Restore a pristine optimizer if optional state loading fails."""

        self.optimizer = type(self.optimizer)(
            self.master_params, **self.optimizer_config["args"]
        )
        if self.lr_scheduler_config is not None:
            self.lr_scheduler = type(self.lr_scheduler)(
                self.optimizer, **self.lr_scheduler_config["args"]
            )

    def load(self, load_dir, step=0):
        """Resume CoMoB from verified weights without execution-identity gates."""

        from ..modules.slat_surface_field.checkpoint import (
            SLatSurfaceFieldCheckpointError,
        )

        prepared = None
        local_error = None
        try:
            prepared = self._prepare_weight_first_resume(load_dir, step)
            local_digest = prepared["weight_digest"]
            optimizer_ready = prepared["optimizer_state"] is not None
            optimizer_warning = prepared["optimizer_warning"]
        except Exception as exc:
            local_digest = None
            optimizer_ready = False
            optimizer_warning = None
            local_error = f"{type(exc).__name__}: {str(exc)[:1000]}"
        local_status = {
            "weight_digest": local_digest,
            "weight_error": local_error,
            "optimizer_ready": optimizer_ready,
            "optimizer_warning": optimizer_warning,
        }
        if self.world_size > 1:
            statuses = [None for _ in range(self.world_size)]
            torch.distributed.all_gather_object(statuses, local_status)
        else:
            statuses = [local_status]
        weight_errors = [
            status["weight_error"]
            for status in statuses
            if status["weight_error"] is not None
        ]
        if weight_errors:
            raise SLatSurfaceFieldCheckpointError(
                "CoMoB weight preflight failed without live mutation: "
                f"{weight_errors}"
            )
        if len({status["weight_digest"] for status in statuses}) != 1:
            raise SLatSurfaceFieldCheckpointError(
                "CoMoB weight identity differs across ranks"
            )
        assert prepared is not None
        restore_optimizer = all(
            status["optimizer_ready"] for status in statuses
        )

        model = self.models["denoiser"]
        try:
            model.load_state_dict(prepared["normal"], strict=True)
            model._validate_surface_field_parameter_invariants(
                expect_zero_gate=None
            )
            self._state_dicts_to_master_params(
                self.master_params, {"denoiser": model.state_dict()}
            )
            if self.is_master:
                for index, ema in enumerate(prepared["ema_states"]):
                    self._state_dicts_to_master_params(
                        self.ema_params[index], {"denoiser": ema}
                    )
        except BaseException:
            self._surface_field_resume_invalid = True
            raise

        optimizer_load_error = None
        if restore_optimizer:
            try:
                self.optimizer.load_state_dict(prepared["optimizer_state"])
            except Exception as exc:
                optimizer_load_error = (
                    f"{type(exc).__name__}: {str(exc)[:500]}"
                )
        if self.world_size > 1:
            optimizer_errors = [None for _ in range(self.world_size)]
            torch.distributed.all_gather_object(
                optimizer_errors, optimizer_load_error
            )
        else:
            optimizer_errors = [optimizer_load_error]
        if not restore_optimizer or any(
            error is not None for error in optimizer_errors
        ):
            self._reset_optimizer_after_resume()
            optimizer_mode = "fresh"
        else:
            optimizer_mode = "restored"

        self.step = int(step)
        if self.world_size > 1:
            torch.distributed.barrier()
            self.check_ddp()
        if self.is_master:
            warnings = [
                status["optimizer_warning"]
                for status in statuses
                if status["optimizer_warning"] is not None
            ]
            print(
                "Loaded CoMoB weight-first checkpoint: "
                f"step={self.step} weights={local_digest} "
                f"optimizer={optimizer_mode}; sampler/RNG/execution state=fresh"
            )
            if warnings or any(error is not None for error in optimizer_errors):
                print(
                    "[WARN] CoMoB optimizer state was not reusable; "
                    "continuing with a fresh optimizer"
                )

    def __init__(self, *args, **kwargs) -> None:
        dataset = args[1] if len(args) > 1 else kwargs.get("dataset")
        identity = getattr(dataset, "surface_field_dataset_identity", None)
        if not isinstance(identity, Mapping) or identity.get(
            "schema_version"
        ) != COMOB_SLAT_DATASET_IDENTITY_SCHEMA:
            raise AmodalRobustnessTrainerError(
                "CoMoB SLat Stage 1 requires its direct-pair dataset"
            )
        if identity.get("emit_amodal_visibility") is not False:
            raise AmodalRobustnessTrainerError(
                "CoMoB SLat Stage 1 must be complete-only"
            )
        kwargs["slat_occlusion_execution_receipt"] = None
        kwargs["slat_occlusion_wandb_identity"] = None
        super().__init__(*args, **kwargs)
        model = self.models["denoiser"]
        if model.amodal_completion_spec.enabled:
            raise AmodalRobustnessTrainerError(
                "CoMoB SLat Stage 1 must not install amodal attention"
            )
        self._publish_comob_relation_type_statistics_once()

    def prepare_dataloader(self, **kwargs):
        del kwargs
        self._prepare_comob_slat_dataloader()


class AmodalRobustSLatFlowMatchingCFGTrainer(
    _AmodalConditionwiseSemanticsMixin,
    _StrictRawWarmstartMixin,
    _ComobSLatDataLoaderMixin,
    ThreeDFrontSLatOccludedAmodalSparseFlowMatchingCFGTrainer,
):
    """R64 sparse successor with independent visibility/amodal CFG groups."""

    def _prepare_weight_first_resume(self, load_dir, step):
        return ComobSLatStage1FlowMatchingCFGTrainer._prepare_weight_first_resume(
            self, load_dir, step
        )

    def _reset_optimizer_after_resume(self) -> None:
        return ComobSLatStage1FlowMatchingCFGTrainer._reset_optimizer_after_resume(self)

    def load(self, load_dir, step=0):
        """CoMoB stages share verified-weight resume across GPU profiles."""
        if self._is_comob_slat_dataset():
            return ComobSLatStage1FlowMatchingCFGTrainer.load(self, load_dir, step)
        return super().load(load_dir, step)

    def __init__(self, *args, **kwargs) -> None:
        dataset = args[1] if len(args) > 1 else kwargs.get("dataset")
        identity = getattr(dataset, "surface_field_dataset_identity", None)
        allowed_schemas = {
            "pixal3d_amodal_robustness_v1_slat_dataset_identity_v1",
            COMOB_SLAT_DATASET_IDENTITY_SCHEMA,
        }
        if not isinstance(identity, Mapping) or identity.get(
            "schema_version"
        ) not in allowed_schemas:
            raise AmodalRobustnessTrainerError(
                "SLat successor requires its versioned dataset identity"
            )
        self._amodal_sampler_identity_sha256 = hashlib.sha256(
            _canonical_bytes(identity)
        ).hexdigest()
        kwargs["slat_occlusion_execution_receipt"] = None
        kwargs["slat_occlusion_wandb_identity"] = None
        super().__init__(*args, **kwargs)
        model = self.models["denoiser"]
        emits_visibility = bool(identity.get("emit_amodal_visibility", False))
        if model.amodal_completion_spec.enabled and not emits_visibility:
            raise AmodalRobustnessTrainerError(
                "enabled SLat attention requires dataset visibility emission"
            )
        if model.amodal_completion_spec.enabled and (
            self.conditionwise_cfg_spec.mode != "all_conditions"
        ):
            raise AmodalRobustnessTrainerError(
                "enabled SLat amodal attention requires all_conditions CFG"
            )
        self._publish_comob_relation_type_statistics_once()

    def _uses_slat_two_cohort(self) -> bool:
        return getattr(
            self.dataset, "surface_field_dataset_identity", {}
        ).get("schema_version") == (
            "pixal3d_amodal_robustness_v1_slat_dataset_identity_v1"
        )

    def prepare_dataloader(self, **kwargs):
        del kwargs
        if self._is_comob_slat_dataset():
            self._prepare_comob_slat_dataloader()
            return
        self.data_sampler = SLatTwoCohortBalancedResumableSampler(
            self.dataset,
            local_batch_size=self.batch_size_per_gpu,
            batch_split=self.batch_split,
            execution_identity_sha256=self._amodal_sampler_identity_sha256,
            shuffle=True,
            seed=20260815,
            drop_last=False,
        )
        if self.num_workers is None or self.num_workers == -1:
            num_workers = max(
                1, int(np.ceil((os.cpu_count() - 16) / torch.cuda.device_count()))
            )
        else:
            num_workers = int(self.num_workers)
        if num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            collate_fn=functools.partial(
                self.dataset.collate_fn, split_size=self.batch_split
            ),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    def _prepare_surface_condition(self, cond, *, kwargs, training):
        values = dict(kwargs)
        legacy_visible = values.pop("amodal_visible_token_mask", None)
        attention_spec = self.models["denoiser"].amodal_completion_spec
        projected_active = None
        if (
            attention_spec.enabled
            and attention_spec.visibility_source
            == PROJECTED_DINO_VISIBILITY_SOURCE
        ):
            queries = values.get("projection_queries")
            front = values.get("projection_front_mask")
            in_crop = values.get("projection_in_crop_mask")
            query_rows = getattr(queries, "feats", None)
            if (
                not isinstance(query_rows, torch.Tensor)
                or query_rows.ndim != 2
                or query_rows.shape[1] != 2
                or not isinstance(front, torch.Tensor)
                or front.dtype != torch.bool
                or front.shape != (query_rows.shape[0],)
                or not isinstance(in_crop, torch.Tensor)
                or in_crop.dtype != torch.bool
                or in_crop.shape != (query_rows.shape[0],)
            ):
                raise AmodalRobustnessTrainerError(
                    "SLat projected DINO activity contract differs"
                )
            projected_active = (
                torch.isfinite(query_rows).all(dim=-1) & front & in_crop
            ).contiguous()
        positive, negative, remaining = super()._prepare_surface_condition(
            cond, kwargs=values, training=training
        )
        if not attention_spec.enabled:
            return positive, negative, remaining
        surface = positive["surface_field"]
        rows = int(surface.feats.shape[0])
        if attention_spec.visibility_source == PROJECTED_DINO_VISIBILITY_SOURCE:
            dino_weight = positive.get("proj_dino_valid_weight")
            weight_rows = getattr(dino_weight, "feats", None)
            if projected_active is None or not isinstance(
                weight_rows, torch.Tensor
            ):
                raise AmodalRobustnessTrainerError(
                    "SLat DINO visibility payload is missing"
                )
            visible, invisible = projected_dino_token_roles(
                weight_rows,
                active_mask=projected_active,
            )
        else:
            visible = legacy_visible
            if (
                not isinstance(visible, torch.Tensor)
                or visible.dtype != torch.bool
                or visible.shape != (rows,)
                or visible.device != surface.device
                or not visible.is_contiguous()
            ):
                raise AmodalRobustnessTrainerError(
                    "legacy SLat visibility must be contiguous bool [sparse rows]"
                )
            invisible = (~visible).contiguous()
        batch_size = int(surface.shape[0])
        joint, _ = _base_cfg_masks(self, batch_size, surface.device)
        visibility_depth_drop = torch.zeros_like(joint)
        attention_drop = torch.zeros_like(joint)
        if training:
            visibility_depth_drop = _bool_batch_draw(
                self,
                batch_size=batch_size,
                probability=(
                    attention_spec.visibility_depth_cfg_dropout_probability
                ),
                purpose="cfg_independent_dropout/visibility_depth",
                device=surface.device,
            )
            attention_drop = _bool_batch_draw(
                self,
                batch_size=batch_size,
                probability=attention_spec.cfg_dropout_probability,
                purpose="cfg_independent_dropout/amodal_completion",
                device=surface.device,
            )
        semantics = getattr(self, "amodal_cfg_semantics_spec", None)
        if (
            semantics is not None
            and semantics.image_drop_behavior
            == UNCONDITIONAL_NO_OCCLUSION
        ):
            no_op = self._cfg_image_absent_mask(
                batch_size, surface.device
            )
            self._last_cfg_image_absent = no_op.detach()
        else:
            no_op = joint | visibility_depth_drop | attention_drop
        row_no_op = no_op[surface.coords[:, 0].long()]
        positive_visible = (visible & ~row_no_op).contiguous()
        positive_invisible = (invisible & ~row_no_op).contiguous()

        positive_surface = positive["surface_field"]
        negative_surface = negative["surface_field"]
        if negative_surface is positive_surface:
            negative_surface = negative_surface.replace(negative_surface.feats)
            negative["surface_field"] = negative_surface
        setattr(
            positive_surface,
            "_amodal_visible_token_mask",
            positive_visible,
        )
        setattr(
            positive_surface,
            "_amodal_invisible_token_mask",
            positive_invisible,
        )
        setattr(
            negative_surface,
            "_amodal_visible_token_mask",
            torch.zeros_like(visible),
        )
        setattr(
            negative_surface,
            "_amodal_invisible_token_mask",
            torch.zeros_like(invisible),
        )
        self._last_amodal_visibility = positive_visible.detach()
        self._last_amodal_invisibility = positive_invisible.detach()
        self._last_visibility_depth_drop = visibility_depth_drop.detach()
        self._last_amodal_completion_drop = attention_drop.detach()
        return positive, negative, remaining

    def training_losses(self, x_0, cond=None, **kwargs):
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        visible = getattr(self, "_last_amodal_visibility", None)
        if isinstance(visible, torch.Tensor):
            status["amodal_visible_token_fraction"] = visible.float().mean()
        invisible = getattr(self, "_last_amodal_invisibility", None)
        if isinstance(invisible, torch.Tensor):
            status["amodal_invisible_token_fraction"] = (
                invisible.float().mean()
            )
        image_absent = getattr(self, "_last_cfg_image_absent", None)
        if isinstance(image_absent, torch.Tensor):
            status["cfg_image_absent_no_occlusion_fraction"] = (
                image_absent.float().mean()
            )
        for name, value in (
            ("visibility_depth_cfg_drop_fraction", getattr(self, "_last_visibility_depth_drop", None)),
            ("amodal_completion_cfg_drop_fraction", getattr(self, "_last_amodal_completion_drop", None)),
        ):
            if isinstance(value, torch.Tensor):
                status[name] = value.float().mean()
        for block_index, gate in self.models["denoiser"].amodal_gate_values().items():
            status[f"amodal_completion_gate_block_{block_index:02d}"] = gate
        variants = kwargs.get("amodal_input_variant")
        if isinstance(variants, (list, tuple)) and variants:
            for name in ("complete", "synthetic", "natural"):
                status[f"input_variant_{name}_fraction"] = torch.tensor(
                    sum(value == name for value in variants) / len(variants),
                    device=x_0.device,
                )
        return terms, status


__all__ = [
    "AmodalRobustSSFlowMatchingCFGTrainer",
    "AmodalRobustSLatFlowMatchingCFGTrainer",
    "AmodalRobustnessTrainerError",
    "ComobSLatStage1FlowMatchingCFGTrainer",
]
