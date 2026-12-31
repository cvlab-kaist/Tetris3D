from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DECODER_PREFIX = REPOSITORY_ROOT / "ckpts/shape_dec_next_dc_f16c32_fp16"

DEFAULT_PIPELINE_CONFIG = REPOSITORY_ROOT / "pipeline.json"

NORMAL_CHECKPOINT_RE = re.compile(r"denoiser_step(?P<step>[0-9]{7})\.pt")

EMA_CHECKPOINT_RE = re.compile(
    r"denoiser_ema(?P<rate>[0-9]+(?:\.[0-9]+)?)_step"
    r"(?P<step>[0-9]{7})\.pt"
)


@dataclass(frozen=True)
class CheckpointSelection:
    """Resolved native checkpoint family inputs."""

    checkpoint: Path
    resolved_config: Path
    family_receipt: Path | None
    kind: str
    step: int | None
    ema_rate: float | None


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _official_shape_sampler_profile() -> dict[str, Any]:
    """Load the repository's released Shape-SLat sampler recipe."""

    pipeline_path = DEFAULT_PIPELINE_CONFIG.resolve(strict=True)
    pipeline = _read_json(pipeline_path)
    try:
        sampler = pipeline["args"]["shape_slat_sampler"]
        name = str(sampler["name"])
        sigma_min = float(sampler["args"]["sigma_min"])
        params = sampler["params"]
        interval = tuple(float(value) for value in params["guidance_interval"])
        profile = {
            "name": name,
            "sigma_min": sigma_min,
            "steps": int(params["steps"]),
            "guidance_strength": float(params["guidance_strength"]),
            "guidance_rescale": float(params["guidance_rescale"]),
            "guidance_interval": interval,
            "rescale_t": float(params["rescale_t"]),
            "pipeline_config": str(pipeline_path),
            "pipeline_config_sha256": _sha256(pipeline_path),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("pipeline.json has an invalid Shape-SLat sampler") from exc
    if name != "FlowEulerGuidanceIntervalSampler":
        raise ValueError("released Shape-SLat sampler must be FlowEulerGuidanceIntervalSampler")
    if len(interval) != 2 or not 0 <= interval[0] <= interval[1] <= 1:
        raise ValueError("released guidance interval is invalid")
    return profile


def _resolve_sampler_profile(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> dict[str, Any]:
    profile = _official_shape_sampler_profile()
    overrides = {
        "steps": args.steps,
        "guidance_strength": args.guidance_strength,
        "guidance_rescale": args.guidance_rescale,
        "rescale_t": args.rescale_t,
    }
    for name, value in overrides.items():
        if value is not None:
            profile[name] = value
    if args.guidance_interval is not None:
        profile["guidance_interval"] = tuple(args.guidance_interval)
    profile["official_defaults_used"] = all(
        value is None for value in (*overrides.values(), args.guidance_interval)
    )

    trainer_sigma_min = float(config["trainer"]["args"]["sigma_min"])
    if not math.isclose(
        trainer_sigma_min,
        float(profile["sigma_min"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("checkpoint sigma_min differs from the released Shape-SLat recipe")
    interval = tuple(float(value) for value in profile["guidance_interval"])
    profile["guidance_interval"] = interval
    if int(profile["steps"]) <= 0:
        raise ValueError("--steps must be positive")
    for name in ("guidance_strength", "guidance_rescale"):
        value = float(profile[name])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if not math.isfinite(float(profile["rescale_t"])) or float(profile["rescale_t"]) <= 0:
        raise ValueError("--rescale-t must be finite and positive")
    if len(interval) != 2 or not 0 <= interval[0] <= interval[1] <= 1:
        raise ValueError("--guidance-interval must satisfy 0 <= START <= END <= 1")
    return profile


def _resolve_checkpoint(args: argparse.Namespace) -> CheckpointSelection:
    state_only = getattr(args, "checkpoint_validation", "native-family") == "state-dict"
    if state_only and args.resolved_config is None:
        raise ValueError("state-dict inference requires an explicit --resolved-config")
    checkpoint_raw = args.checkpoint.expanduser()
    if checkpoint_raw.is_symlink():
        raise ValueError("--checkpoint cannot be a symlink")
    checkpoint = checkpoint_raw.resolve(strict=True)
    if not checkpoint.is_file():
        raise ValueError("--checkpoint must be a real native checkpoint file")
    if state_only and checkpoint.suffix == ".safetensors":
        config = args.resolved_config.expanduser()
        if config.is_symlink() or not config.is_file():
            raise ValueError("Expected an inference configuration file")
        return CheckpointSelection(
            checkpoint=checkpoint,
            resolved_config=config.resolve(strict=True),
            family_receipt=None,
            kind="normal",
            step=None,
            ema_rate=None,
        )
    normal_match = NORMAL_CHECKPOINT_RE.fullmatch(checkpoint.name)
    ema_match = EMA_CHECKPOINT_RE.fullmatch(checkpoint.name)
    match = normal_match or ema_match
    if match is None:
        raise ValueError(
            "checkpoint name must be denoiser_stepXXXXXXX.pt or denoiser_ema<RATE>_stepXXXXXXX.pt"
        )
    step = int(match.group("step"))
    kind = "ema" if ema_match is not None else "normal"
    ema_rate = float(ema_match.group("rate")) if ema_match is not None else None

    inferred_run_root = (
        checkpoint.parent.parent if checkpoint.parent.name == "ckpts" else checkpoint.parent
    )
    config_raw = args.resolved_config or inferred_run_root / "config_resolved.json"
    receipt_raw = args.family_receipt or (
        checkpoint.parent / f"surface_field_family_step{step:07d}.receipt.json"
    )
    config_raw = config_raw.expanduser()
    receipt_raw = receipt_raw.expanduser()
    if config_raw.is_symlink() or receipt_raw.is_symlink():
        raise ValueError("checkpoint config and family receipt cannot be symlinks")
    resolved_config = config_raw.resolve(strict=True)
    family_receipt = None if state_only else receipt_raw.resolve(strict=True)
    return CheckpointSelection(
        checkpoint=checkpoint,
        resolved_config=resolved_config,
        family_receipt=family_receipt,
        kind=kind,
        step=step,
        ema_rate=ema_rate,
    )


def _sparse_tensor(coords, feats, channels: int, *, device):
    import torch
    from pixal3d.modules import sparse as sp

    coords_tensor = torch.as_tensor(coords, dtype=torch.int32, device=device)
    if coords_tensor.ndim != 2 or coords_tensor.shape[1] != 3:
        raise ValueError("Shape-SLat coordinates must have shape [T,3]")
    rows = int(coords_tensor.shape[0])
    prefix = torch.zeros((rows, 1), dtype=torch.int32, device=device)
    sparse = sp.SparseTensor(
        coords=torch.cat([prefix, coords_tensor], dim=1).contiguous(),
        feats=feats.to(device=device).contiguous(),
    )
    sparse._shape = torch.Size([1, channels])
    sparse.register_spatial_cache("layout", [slice(0, rows)])
    return sparse


def _load_image_conditioner(config, *, allow_model_download, provider=None):
    from pixal3d.trainers.flow_matching.mixins.slat_occluded_amodal_dino_naf import (
        PortableSLatDinoNafFeatureExtractor,
    )

    model_config = config["trainer"]["args"]["image_cond_model"]
    if model_config.get("name") != "PortableSLatDinoNafFeatureExtractor":
        raise ValueError("resolved config does not use the DINO + NAF conditioner")
    conditioner_args = dict(model_config["args"])
    conditioner_args["allow_model_download"] = bool(allow_model_download)
    return PortableSLatDinoNafFeatureExtractor(
        **conditioner_args, shared_dino=provider
    ).eval()


def _extract_image_context(
    sample: dict[str, Any],
    *,
    device,
    conditioner,
    resident: bool,
) -> dict[str, Any]:
    import torch

    if not resident:
        conditioner.to(device)
    coords = sample["coords"]
    queries = _sparse_tensor(
        coords,
        sample["projection_queries"],
        2,
        device=device,
    )
    condition = {
        name: sample["cond"][name].unsqueeze(0).to(device)
        for name in ("image_512", "image_1024", "valid_high")
    }
    front_mask = sample["projection_front_mask"].to(device)
    crop_mask = sample["projection_in_crop_mask"].to(device)
    with torch.no_grad():
        global_payload, global_weight, projected, dino_weight, naf_weight = conditioner(
            condition,
            queries,
            projection_front_mask=front_mask,
            projection_in_crop_mask=crop_mask,
        )
    # Release full-resolution diagnostics before processing another object.
    conditioner._last_active_debug.clear()
    target = device if resident else "cpu"
    result = {
        "global": global_payload.detach().to(target).contiguous(),
        "global_image_valid_weight": (global_weight.detach().to(target).contiguous()),
        "proj": projected.feats.detach().to(target).contiguous(),
        "proj_dino_valid_weight": (dino_weight.feats.detach().to(target).contiguous()),
        "proj_naf_valid_weight": (naf_weight.feats.detach().to(target).contiguous()),
        "dino_calls": int(conditioner.last_dino_call_count),
        "naf_calls": int(conditioner.last_naf_call_count),
    }
    if not resident:
        conditioner.cpu()
    return result


def _load_denoiser(
    config: dict[str, Any],
    selection: CheckpointSelection,
    *,
    device,
    checkpoint_validation="native-family",
):
    import torch
    from pixal3d import models
    from pixal3d.modules.slat_surface_field.checkpoint import (
        load_native_surface_field_model_for_inference,
    )

    model_config = config["models"]["denoiser"]
    if model_config["name"] in {"AmodalRobustSLatFlowModel", "AmodalRobustElasticSLatFlowModel"}:
        from pixal3d.amodal_robustness_v1 import models as amodal_models
        from pixal3d.amodal_robustness_v1.checkpoint_semantics import (
            install_successor_checkpoint_semantics,
        )

        install_successor_checkpoint_semantics()
        model_class = getattr(amodal_models, model_config["name"])
    else:
        model_class = getattr(models, model_config["name"])
    from tetris3d.checkpoint_init import CheckpointInit

    with CheckpointInit():
        model = model_class(**model_config["args"])
    if checkpoint_validation == "state-dict":
        from pixal3d.inference.slat_continuation import load_explicit_slat_state

        load_receipt = load_explicit_slat_state(model, config, selection)
    elif checkpoint_validation == "native-family":
        load_receipt = load_native_surface_field_model_for_inference(
            model,
            checkpoint_path=selection.checkpoint,
            family_receipt_path=selection.family_receipt,
            resolved_config_path=selection.resolved_config,
            checkpoint_kind=selection.kind,
            ema_rate=selection.ema_rate,
        )
    else:
        raise ValueError("unsupported checkpoint validation mode")
    gates = {
        name: float(parameter.detach().float().cpu())
        for name, parameter in model.named_parameters()
        if name.endswith("surface_field_gate")
    }
    if not gates or not all(math.isfinite(value) for value in gates.values()):
        raise RuntimeError("surface-field gates are absent or non-finite")

    model.use_checkpoint = False
    for block in model.blocks:
        block.use_checkpoint = False
    model.requires_grad_(False).to(device).eval()
    torch.cuda.empty_cache()
    return model, load_receipt, gates


def _initial_slat_noise(coords, channels, seed, *, device, initial_noise=None):
    """Keep legacy row-wise RNG unless an inference comparison supplies noise."""
    import torch

    shape = (len(coords), int(channels))
    if initial_noise is None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        value = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)
    else:
        if not isinstance(initial_noise, torch.Tensor) or tuple(initial_noise.shape) != shape:
            raise ValueError("explicit SLat noise must match support rows and model channels")
        if initial_noise.dtype != torch.float32 or not torch.isfinite(initial_noise).all():
            raise ValueError("explicit SLat noise must be finite float32")
        value = initial_noise.detach().contiguous()
    return value.to(device)


def _sample_shape_slat(
    sample: dict[str, Any],
    image_context: dict[str, Any],
    model,
    *,
    sampler_profile: dict[str, Any],
    seed: int,
    device,
    positive_transform=None,
    tqdm_desc: str = "Shape-SLat sampling",
    stats_out: dict | None = None,
    initial_noise=None,
):
    import torch
    from pixal3d.modules.conditionwise_cfg import (
        make_slat_all_condition_negative,
        make_slat_component_mask,
    )
    from pixal3d.pipelines.samplers import FlowEulerGuidanceIntervalSampler

    if getattr(model, "cfg_conditioning_mode", None) != "all_conditions":
        raise ValueError("this runner requires an all_conditions SLat checkpoint")
    coords = sample["coords"]
    projected = _sparse_tensor(coords, image_context["proj"], 2048, device=device)
    dino_weight = projected.replace(image_context["proj_dino_valid_weight"].to(device).contiguous())
    naf_weight = projected.replace(image_context["proj_naf_valid_weight"].to(device).contiguous())
    surface = _sparse_tensor(
        coords,
        sample["surface_field_features"].to(dtype=torch.float32),
        10,
        device=device,
    )
    interaction_ids = sample["interaction_type_ids"].to(device=device, dtype=torch.int64).contiguous()
    positive = {
        "global": image_context["global"].to(device).contiguous(),
        "global_image_valid_weight": (
            image_context["global_image_valid_weight"].to(device).contiguous()
        ),
        "proj": projected,
        "proj_dino_valid_weight": dino_weight,
        "proj_naf_valid_weight": naf_weight,
        "surface_field": surface,
        "surface_component_valid_mask": make_slat_component_mask(
            surface, model.surface_interaction_spec
        ),
        "interaction_type_ids": interaction_ids,
    }
    negative = make_slat_all_condition_negative(positive, model.surface_interaction_spec)
    if positive_transform is not None:
        positive = positive_transform(positive, model.surface_interaction_spec)

    amodal_spec = getattr(model, "amodal_completion_spec", None)
    if bool(getattr(amodal_spec, "enabled", False)):
        from pixal3d.inference.slat_continuation import attach_amodal_roles

        role_stats = attach_amodal_roles(positive, negative, sample, amodal_spec, device=device)
        if stats_out is not None:
            stats_out.update(role_stats)
    elif stats_out is not None:
        stats_out.update({"enabled": False})

    noise_features = _initial_slat_noise(
        coords, int(model.in_channels), seed, device=device, initial_noise=initial_noise
    )
    noise = _sparse_tensor(coords, noise_features, int(model.in_channels), device=device)
    sampler = FlowEulerGuidanceIntervalSampler(float(sampler_profile["sigma_min"]))
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        result = sampler.sample(
            model,
            noise=noise,
            cond=positive,
            neg_cond=negative,
            steps=int(sampler_profile["steps"]),
            guidance_strength=float(sampler_profile["guidance_strength"]),
            guidance_rescale=float(sampler_profile["guidance_rescale"]),
            guidance_interval=tuple(sampler_profile["guidance_interval"]),
            rescale_t=float(sampler_profile["rescale_t"]),
            verbose=True,
            tqdm_desc=tqdm_desc,
            stage_runtime_grid_resolution=64,
        ).samples
    if initial_noise is not None:
        if not torch.equal(result.coords, noise.coords):
            raise ValueError("controlled SLat sampling changed sparse coordinate order")
        if stats_out is not None:
            stats_out["sampled_coordinate_order_exact"] = True
    return result.feats.detach().float().cpu().contiguous()


def _load_decoder(prefix: Path, *, device):
    from pixal3d import models
    from pixal3d.utils.safetensors_compat import load_file_compatible

    config_path = prefix.with_suffix(".json").resolve(strict=True)
    weights_path = prefix.with_suffix(".safetensors").resolve(strict=True)
    config = _read_json(config_path)
    decoder = getattr(models, config["name"])(**config["args"])
    decoder.load_state_dict(load_file_compatible(str(weights_path)), strict=True)
    decoder.set_resolution(1024)
    return decoder.requires_grad_(False).to(device).eval(), weights_path


def _mesh_arrays(mesh_gpu) -> tuple[np.ndarray, np.ndarray]:
    mesh = mesh_gpu.cpu()
    vertices = np.ascontiguousarray(mesh.vertices.numpy(), dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces.numpy(), dtype=np.int32)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(vertices)
        or not len(faces)
        or not np.isfinite(vertices).all()
    ):
        raise RuntimeError("decoded mesh arrays are invalid")
    return vertices, faces
