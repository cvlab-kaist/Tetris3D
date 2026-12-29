"""Reusable sparse-structure generation for live spatial conditions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from ..modules.spatial_control.state_validation import validate_strict_state_dict
from .checkpoint import (
    ValidatedSpatialReceipt,
    require_validated_spatial_receipt,
    validate_receipt_file_identity,
)
from .dino_features import PreparedSpatialCondition


@dataclass(frozen=True)
class SparseStructureGeneration:
    """SS latent and decoded R64/R32 occupancy before stochastic SLat stages."""

    condition: PreparedSpatialCondition
    initial_noise: torch.Tensor
    latent_r16: torch.Tensor
    occupancy_r64: torch.Tensor
    occupancy_r32: torch.Tensor
    coords_r32: torch.Tensor
    audit: dict[str, object]
    raw_occupancy_r64: torch.Tensor | None = None
    verified_material_mask_r64: torch.Tensor | None = None


@dataclass(frozen=True)
class SceneObjectGeneration:

    sparse_structure: SparseStructureGeneration
    cascade: object | None


@torch.inference_mode()
def generate_scene_object(
    condition: PreparedSpatialCondition,
    *,
    ss_model,
    ss_decoder,
    initial_noise: torch.Tensor,
    receipt: ValidatedSpatialReceipt,
    allow_development_posthoc: bool,
    sampler_params: Mapping[str, object] | None = None,
    cascade: Callable[[SparseStructureGeneration], object] | None = None,
) -> SceneObjectGeneration:
    """Run SS and optionally an injected released-cascade callable."""
    value = require_validated_spatial_receipt(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    expected_digest = value["receipt_sha256"]
    for label, module in (("SS denoiser", ss_model), ("SS decoder", ss_decoder)):
        if getattr(module, "_spatial_inference_receipt_sha256", None) != expected_digest:
            raise RuntimeError(
                f"{label} is not bound to the validated checkpoint receipt"
            )
    if condition.prepared.spec.variant != value["variant"]:
        raise RuntimeError("condition variant differs from validated receipt")
    sparse = generate_sparse_structure(
        condition,
        ss_model=ss_model,
        ss_decoder=ss_decoder,
        initial_noise=initial_noise,
        sampler_params=sampler_params,
    )
    downstream = cascade(sparse) if cascade is not None else None
    return SceneObjectGeneration(sparse_structure=sparse, cascade=downstream)


def _tensor_sha256(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().float().cpu().numpy(), dtype="<f4")
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _validate_condition_device(
    values: Mapping[str, object],
    *,
    device: torch.device,
    branch: str,
) -> None:
    """Validate model condition tensors while preserving optional carriers."""
    from ..amodal_robustness_v1.attention import (
        AMODAL_COMPLETION_DROPPED_KEY,
        AMODAL_VISIBILITY_DEPTH_DROPPED_KEY,
    )

    optional_none_keys = {
        AMODAL_VISIBILITY_DEPTH_DROPPED_KEY,
        AMODAL_COMPLETION_DROPPED_KEY,
    }
    for name, value in values.items():
        if value is None:
            if name not in optional_none_keys:
                raise TypeError(
                    f"{branch} condition {name!r} cannot be None"
                )
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{branch} condition {name!r} must be a tensor or an "
                "approved optional carrier"
            )
        if value.device != device:
            raise ValueError(
                f"{branch} condition {name!r} and SS model must share a device"
            )


def make_dense_ss_noise(
    *,
    seed: int,
    device: torch.device | str,
    shape: tuple[int, int, int, int, int] = (1, 8, 16, 16, 16),
) -> torch.Tensor:
    """Create one explicit dense noise tensor reusable across perturbations."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("production SS noise must be created on CUDA")
    return _make_seeded_cpu_ss_noise(seed=seed, shape=shape).to(target)


def _make_seeded_cpu_ss_noise(
    *,
    seed: int,
    shape: tuple[int, int, int, int, int],
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def _predict_velocity(
    model,
    x_t: torch.Tensor,
    t: float,
    cond: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    timestep = torch.full(
        (x_t.shape[0],),
        1000.0 * float(t),
        device=x_t.device,
        dtype=torch.float32,
    )
    return model(x_t, timestep, cond)


def _pred_to_xstart(
    x_t: torch.Tensor,
    t: float,
    pred: torch.Tensor,
    sigma_min: float,
) -> torch.Tensor:
    return (1.0 - sigma_min) * x_t - (
        sigma_min + (1.0 - sigma_min) * t
    ) * pred


def _xstart_to_pred(
    x_t: torch.Tensor,
    t: float,
    x_0: torch.Tensor,
    sigma_min: float,
) -> torch.Tensor:
    return ((1.0 - sigma_min) * x_t - x_0) / (
        sigma_min + (1.0 - sigma_min) * t
    )


@torch.inference_mode()
def sample_sparse_structure_latent(
    model,
    noise: torch.Tensor,
    *,
    cond: Mapping[str, torch.Tensor],
    neg_cond: Mapping[str, torch.Tensor],
    steps: int = 12,
    sigma_min: float = 1e-5,
    guidance_strength: float = 7.5,
    guidance_rescale: float = 0.7,
    guidance_interval: tuple[float, float] = (0.6, 1.0),
    rescale_t: float = 5.0,
) -> torch.Tensor:
    """Exact functional equivalent of FlowEulerGuidanceIntervalSampler."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if not (0 <= guidance_interval[0] <= guidance_interval[1] <= 1):
        raise ValueError("guidance_interval must lie inside [0,1]")
    sequence = np.linspace(1.0, 0.0, steps + 1)
    sequence = rescale_t * sequence / (1.0 + (rescale_t - 1.0) * sequence)
    sample = noise
    for t_value, previous_value in zip(sequence[:-1], sequence[1:]):
        t = float(t_value)
        t_previous = float(previous_value)
        inside = guidance_interval[0] <= t <= guidance_interval[1]
        strength = guidance_strength if inside else 1.0
        if strength == 1.0:
            prediction = _predict_velocity(model, sample, t, cond)
        elif strength == 0.0:
            prediction = _predict_velocity(model, sample, t, neg_cond)
        else:
            positive = _predict_velocity(model, sample, t, cond)
            negative = _predict_velocity(model, sample, t, neg_cond)
            prediction = strength * positive + (1.0 - strength) * negative
            if guidance_rescale > 0:
                x0_positive = _pred_to_xstart(
                    sample, t, positive, sigma_min
                )
                x0_guided = _pred_to_xstart(
                    sample, t, prediction, sigma_min
                )
                dimensions = tuple(range(1, sample.ndim))
                std_positive = x0_positive.std(dim=dimensions, keepdim=True)
                std_guided = x0_guided.std(dim=dimensions, keepdim=True)
                if not bool((std_guided > 0).all()):
                    raise RuntimeError("CFG rescale encountered zero standard deviation")
                rescaled = x0_guided * (std_positive / std_guided)
                x0 = guidance_rescale * rescaled + (
                    1.0 - guidance_rescale
                ) * x0_guided
                prediction = _xstart_to_pred(
                    sample, t, x0, sigma_min
                )
        sample = sample - (t - t_previous) * prediction
    return sample


def load_sparse_structure_decoder_strict(
    receipt: ValidatedSpatialReceipt,
    *,
    device: torch.device | str,
    allow_development_posthoc: bool,
):
    """Load the receipt-bound released SS decoder with pre/post hash gates."""
    value = require_validated_spatial_receipt(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    try:
        row = value["released_cascade"]["models"]["sparse_structure_decoder"]
        config_row = row["config"]
        weights_row = row["weights"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("receipt has no sparse-structure decoder identity") from exc
    validate_receipt_file_identity(config_row, label="SS decoder config pre-load")
    validate_receipt_file_identity(weights_row, label="SS decoder weights pre-load")
    config_path = Path(str(config_row["path"]))
    state_path = Path(str(weights_row["path"]))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("name") != "SparseStructureDecoder" or not isinstance(
        config.get("args"), dict
    ):
        raise RuntimeError("SS decoder config schema mismatch")
    from safetensors.torch import load_file

    from ..models.sparse_structure_vae import SparseStructureDecoder

    decoder = SparseStructureDecoder(**config["args"])
    state = load_file(state_path, device="cpu")
    validate_strict_state_dict(
        state,
        decoder.state_dict(),
        label="released sparse-structure decoder",
    )
    decoder.load_state_dict(state, strict=True)
    del state
    validate_receipt_file_identity(config_row, label="SS decoder config post-load")
    validate_receipt_file_identity(weights_row, label="SS decoder weights post-load")
    decoder.eval().requires_grad_(False)
    decoder._spatial_inference_receipt_sha256 = value["receipt_sha256"]
    return decoder.to(device)


@torch.inference_mode()
def generate_sparse_structure(
    condition: PreparedSpatialCondition,
    *,
    ss_model,
    ss_decoder,
    initial_noise: torch.Tensor,
    sampler_params: Mapping[str, object] | None = None,
    verified_material_mask_r64: torch.Tensor | np.ndarray | None = None,
    hard_filter_verified_material: bool = False,
) -> SparseStructureGeneration:
    """Run spatial SS sampling, optional R64 hard filter, and R32 max-pool."""
    from .occluded_amodal import (
        PreparedOccludedAmodalCondition,
        validate_occluded_amodal_model_compatibility,
    )

    if isinstance(condition, PreparedOccludedAmodalCondition):
        validate_occluded_amodal_model_compatibility(condition, ss_model)
    device = next(ss_model.parameters()).device
    expected = (1, int(ss_model.in_channels), 16, 16, 16)
    if tuple(initial_noise.shape) != expected or initial_noise.dtype != torch.float32:
        raise ValueError(f"initial_noise must be float32 {expected}")
    if initial_noise.device != device:
        raise ValueError("initial_noise and SS model must share a device")
    _validate_condition_device(condition.cond, device=device, branch="positive")
    _validate_condition_device(
        condition.neg_cond, device=device, branch="negative"
    )
    params = {
        "steps": 12,
        "sigma_min": 1e-5,
        "guidance_strength": 7.5,
        "guidance_rescale": 0.7,
        "guidance_interval": (0.6, 1.0),
        "rescale_t": 5.0,
    }
    if sampler_params is not None:
        unknown = set(sampler_params) - set(params)
        if unknown:
            raise ValueError(f"unknown SS sampler parameters: {sorted(unknown)}")
        params.update(sampler_params)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        latent = sample_sparse_structure_latent(
            ss_model,
            initial_noise,
            cond=condition.cond,
            neg_cond=condition.neg_cond,
            **params,
        )
        logits = ss_decoder(latent)
    raw_occupancy_r64 = logits > 0
    occupancy_r64 = raw_occupancy_r64
    material_tensor = None
    filter_audit: dict[str, object] = {
        "enabled": False,
        "policy": "verified-full-material-r64-only-v1",
        "occupied_before": int(raw_occupancy_r64.sum()),
        "verified_material_cells": 0,
        "removed_cells": 0,
        "occupied_after": int(raw_occupancy_r64.sum()),
    }
    if hard_filter_verified_material and verified_material_mask_r64 is None:
        raise ValueError(
            "hard_filter_verified_material requires its shared-builder mask"
        )
    if verified_material_mask_r64 is not None:
        from ..ss_clearance_material_v2.geometry import (
            apply_verified_material_hard_filter,
        )

        material_tensor = torch.as_tensor(
            verified_material_mask_r64,
            dtype=torch.bool,
            device=raw_occupancy_r64.device,
        )
        if tuple(material_tensor.shape) == (64, 64, 64):
            material_tensor = material_tensor[None, None]
        if tuple(material_tensor.shape) != tuple(raw_occupancy_r64.shape):
            raise ValueError(
                "verified material mask must match decoded R64 occupancy"
            )
        if hard_filter_verified_material:
            filtered, shared_audit = apply_verified_material_hard_filter(
                raw_occupancy_r64[0, 0].detach().cpu().numpy(),
                material_tensor[0, 0].detach().cpu().numpy(),
            )
            occupancy_r64 = torch.from_numpy(filtered).to(
                device=raw_occupancy_r64.device
            )[None, None]
            filter_audit = {"enabled": True, **shared_audit}
        else:
            filter_audit["verified_material_cells"] = int(
                material_tensor.sum()
            )
    occupancy_r32 = F.max_pool3d(
        occupancy_r64.float(), kernel_size=2, stride=2
    ) > 0.5
    coords = torch.argwhere(occupancy_r32)[:, [0, 2, 3, 4]].int()
    audit = {
        "schema_version": "live-spatial-ss-generation-audit-v1",
        "initial_noise_sha256": _tensor_sha256(initial_noise),
        "initial_noise_rng_policy": "local-cpu-generator-then-transfer-v1",
        "latent_r16_sha256": _tensor_sha256(latent),
        "raw_occupancy_r64_count": int(raw_occupancy_r64.sum()),
        "occupancy_r64_count": int(occupancy_r64.sum()),
        "occupancy_r32_count": int(occupancy_r32.sum()),
        "coords_r32_count": int(coords.shape[0]),
        "flatten_order": "xyz-z-fastest-v1",
        "verified_material_hard_filter": filter_audit,
        "sampler": {
            **params,
            "guidance_interval": list(params["guidance_interval"]),
        },
    }
    return SparseStructureGeneration(
        condition=condition,
        initial_noise=initial_noise.detach(),
        latent_r16=latent.detach(),
        occupancy_r64=occupancy_r64.detach(),
        occupancy_r32=occupancy_r32.detach(),
        coords_r32=coords.detach(),
        audit=audit,
        raw_occupancy_r64=raw_occupancy_r64.detach(),
        verified_material_mask_r64=(
            None if material_tensor is None else material_tensor.detach()
        ),
    )


def attach_verified_material_to_generation(
    generation: SparseStructureGeneration,
    verified_material_mask_r64: torch.Tensor | np.ndarray,
    *,
    hard_filter: bool,
) -> SparseStructureGeneration:
    """Attach an occupied-cell material audit and optionally recompute R32.

    This inference-only path lets a shared geometry builder classify exactly
    the decoded occupied R64 coordinates instead of precomputing all 262k
    cells. If filtering is enabled, R32 and coordinates are recomputed from
    the filtered R64 tensor, which is equivalent to filtering immediately
    after thresholding and before the original max-pool.
    """
    from ..ss_clearance_material_v2.geometry import (
        apply_verified_material_hard_filter,
    )

    raw = (
        generation.occupancy_r64
        if generation.raw_occupancy_r64 is None
        else generation.raw_occupancy_r64
    )
    material = torch.as_tensor(
        verified_material_mask_r64,
        dtype=torch.bool,
        device=raw.device,
    )
    if tuple(material.shape) == (64, 64, 64):
        material = material[None, None]
    if tuple(material.shape) != tuple(raw.shape):
        raise ValueError("verified material mask must match decoded R64 occupancy")
    if bool((material & ~raw).any()):
        raise ValueError(
            "occupied-cell material audit contains an unqueried free cell"
        )
    if hard_filter:
        filtered, filter_audit = apply_verified_material_hard_filter(
            raw[0, 0].detach().cpu().numpy(),
            material[0, 0].detach().cpu().numpy(),
        )
        occupancy_r64 = torch.from_numpy(filtered).to(raw.device)[None, None]
        filter_audit = {"enabled": True, **filter_audit}
    else:
        occupancy_r64 = raw
        filter_audit = {
            "enabled": False,
            "policy": "verified-full-material-r64-only-v1",
            "occupied_before": int(raw.sum()),
            "verified_material_cells": int(material.sum()),
            "removed_cells": 0,
            "occupied_after": int(raw.sum()),
        }
    occupancy_r32 = F.max_pool3d(
        occupancy_r64.float(), kernel_size=2, stride=2
    ) > 0.5
    coords = torch.argwhere(occupancy_r32)[:, [0, 2, 3, 4]].int()
    audit = {
        **generation.audit,
        "raw_occupancy_r64_count": int(raw.sum()),
        "occupancy_r64_count": int(occupancy_r64.sum()),
        "occupancy_r32_count": int(occupancy_r32.sum()),
        "coords_r32_count": int(coords.shape[0]),
        "verified_material_hard_filter": filter_audit,
        "verified_material_query_policy": (
            "decoded-occupied-r64-coordinates-only-v1"
        ),
    }
    return replace(
        generation,
        occupancy_r64=occupancy_r64.detach(),
        occupancy_r32=occupancy_r32.detach(),
        coords_r32=coords.detach(),
        audit=audit,
        raw_occupancy_r64=raw.detach(),
        verified_material_mask_r64=material.detach(),
    )


__all__ = [
    "SceneObjectGeneration",
    "SparseStructureGeneration",
    "attach_verified_material_to_generation",
    "generate_scene_object",
    "generate_sparse_structure",
    "load_sparse_structure_decoder_strict",
    "make_dense_ss_noise",
    "sample_sparse_structure_latent",
]
