from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DECODER_CONFIG = REPOSITORY_ROOT / "ckpts/ss_dec_conv3d_16l8_fp16.json"

DEFAULT_DECODER_WEIGHTS = REPOSITORY_ROOT / "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return value


def _ss_checkpoint_metadata(checkpoint: Path) -> dict[str, Any]:
    """Identify the actual SS weight file without aliasing EMA to a RAW name."""
    if checkpoint.suffix == ".safetensors":
        ema = "_ema" in checkpoint.stem
        return dict(checkpoint_kind="ema" if ema else "raw", ema_rate=None, raw_weights=not ema)
    match = re.fullmatch(
        r"denoiser_(?:ema(?P<rate>0\.[0-9]+)_)?step[0-9]{7}\.pt",
        checkpoint.name,
    )
    if match is None:
        raise ValueError(f"invalid SS checkpoint filename: {checkpoint.name}")
    rate = float(match.group("rate")) if match.group("rate") is not None else None
    if rate is not None and not 0 < rate < 1:
        raise ValueError("SS EMA rate must lie strictly between zero and one")
    return dict(
        checkpoint_kind="raw" if rate is None else "ema", ema_rate=rate, raw_weights=rate is None
    )


def _validate_checkpoint_family(bundle) -> dict[str, Any]:
    """Require the current atomic three-artifact checkpoint-family marker."""

    if getattr(bundle, "checkpoint_validation", None) == "state-dict":
        if not bundle.resolved_config.is_file():
            raise FileNotFoundError(bundle.resolved_config)
        if (
            bundle.checkpoint.is_symlink()
            or not bundle.checkpoint.is_file()
            or bundle.checkpoint.stat().st_size <= 0
        ):
            raise RuntimeError("transferred SS weight is not a nonempty regular file")
        return dict(
            checkpoint_validation="state-dict",
            checkpoint=str(bundle.checkpoint),
            config=str(bundle.resolved_config),
            native_family_verified=False,
            note=(
                "Strict parameter keys, shapes and dtypes. Buffers follow the inference config."
                if bundle.checkpoint.suffix == ".safetensors"
                else "Strict model keys/shapes/dtypes/semantic digests checked by runtime load"
            ),
        )

    step = int(bundle.step)
    token = f"{step:07d}"
    marker_path = bundle.checkpoint.parent / (f"checkpoint_family_step{token}.complete.json")
    if marker_path.is_symlink():
        raise RuntimeError("checkpoint family marker cannot be a symlink")
    marker = _read_json(marker_path.resolve(strict=True))
    expected_artifacts = {
        f"denoiser_step{token}.pt",
        f"denoiser_ema0.9999_step{token}.pt",
        f"misc_step{token}.pt",
    }
    if (
        marker.get("schema_version") != "pixal3d-checkpoint-family-complete-v1"
        or marker.get("step") != step
        or set(marker.get("artifacts", ())) != expected_artifacts
    ):
        raise RuntimeError("checkpoint family completion marker differs")
    for name in expected_artifacts:
        path = bundle.checkpoint.parent / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"checkpoint family artifact is invalid: {path}")
    return {"path": str(marker_path.resolve()), **marker}


def _load_decoder(device: str):
    """Strict-load only the released SS decoder; no SLat/cascade allocation."""

    import torch
    from pixal3d.models.sparse_structure_vae import SparseStructureDecoder
    from pixal3d.modules.spatial_control.state_validation import (
        validate_strict_state_dict,
    )
    from safetensors.torch import load_file

    config = _read_json(DEFAULT_DECODER_CONFIG)
    if config.get("name") != "SparseStructureDecoder":
        raise RuntimeError("released SS decoder config name differs")
    decoder = SparseStructureDecoder(**config["args"])
    state = load_file(DEFAULT_DECODER_WEIGHTS, device="cpu")
    validate_strict_state_dict(state, decoder.state_dict(), label="released sparse-structure decoder")
    decoder.load_state_dict(state, strict=True)
    del state
    decoder.eval().requires_grad_(False)
    return decoder.to(torch.device(device))


def _load_runtime(bundle, config: Mapping[str, Any], device: str):
    """Strict-load SS on CPU and its online image provider on CUDA."""
    from tetris3d.checkpoint_init import CheckpointInit

    import torch
    from pixal3d.trainers.flow_matching.mixins.occluded_amodal_local_dino import (
        OccludedAmodalLocalDinoFeatureExtractor,
    )

    model_row = config["models"]["denoiser"]
    model_name = str(model_row["name"])
    if model_name == "ExactDepthFloorSparseStructureFlowModel":
        from pixal3d.exact_depth_floor_v1.models import (
            ExactDepthFloorSparseStructureFlowModel as model_cls,
        )
    elif model_name == "SSInnerShellExactDepthFloorSparseStructureFlowModel":
        from pixal3d.ss_inner_shell_v1.models import (
            SSInnerShellExactDepthFloorSparseStructureFlowModel as model_cls,
        )
    elif model_name == "SSClearanceMaterialSparseStructureFlowModel":
        from pixal3d.ss_clearance_material_v2.models import (
            SSClearanceMaterialSparseStructureFlowModel as model_cls,
        )
    elif model_name == "SSNearestSurfaceFieldOnlySparseStructureFlowModel":
        from pixal3d.ss_nearest_surface_field_v1.models import (
            SSNearestSurfaceFieldOnlySparseStructureFlowModel as model_cls,
        )
    else:
        raise RuntimeError(f"unsupported SS inference model: {model_name}")

    from pixal3d.modules.spatial_control.state_validation import (
        validate_strict_state_dict,
    )

    weight_metadata = _ss_checkpoint_metadata(bundle.checkpoint)
    with CheckpointInit():
        model = model_cls(**model_row["args"])
    if bundle.checkpoint.suffix == ".safetensors":
        from tetris3d.inference_weights import parameter_state

        state = parameter_state(model, bundle.checkpoint)
    else:
        state = torch.load(
            bundle.checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    if not isinstance(state, Mapping):
        raise RuntimeError("SS checkpoint is not a flat state mapping")
    validate_strict_state_dict(
        state,
        model.state_dict(),
        label=f"{model_name} {weight_metadata['checkpoint_kind'].upper()} checkpoint",
    )
    model.load_state_dict(state, strict=True)
    key_count = len(state)
    del state
    model.eval().requires_grad_(False)
    occupied_enabled = bool(model_row["args"]["spatial_control"]["use_occupancy"])
    configured_blocks = 0
    for module in model.modules():
        setter = getattr(module, "set_inference_condition_flags", None)
        if callable(setter):
            setter(occupied=occupied_enabled)
            configured_blocks += 1
    if configured_blocks != int(model.num_blocks):
        raise RuntimeError("not every SS attention block accepted occupancy")
    load_receipt = {
        "schema_version": (
            "ss-raw-strict-load-v2" if weight_metadata["raw_weights"] else "ss-ema-strict-load-v1"
        ),
        **weight_metadata,
        "checkpoint": str(bundle.checkpoint),
        "resolved_config": str(bundle.resolved_config),
        "step": bundle.step,
        "model_name": model_name,
        "strict": True,
        "missing_keys": [],
        "unexpected_keys": [],
        "state_key_count": key_count,
        "configured_spatial_attention_blocks": configured_blocks,
        "occupied_embedding_enabled": occupied_enabled,
        "inner_shell_enabled": hasattr(model, "inner_shell_condition_keys"),
        "clearance_enabled": hasattr(model, "clearance_condition_keys"),
        "nearest_surface_enabled": hasattr(model, "nearest_surface_condition_keys"),
    }
    image_row = config["trainer"]["args"]["conditioning"]["image_cond_model"]
    conditioner = OccludedAmodalLocalDinoFeatureExtractor(**image_row["args"])
    conditioner.eval().requires_grad_(False).cuda(0)
    decoder = _load_decoder("cpu")
    return model, decoder, conditioner, load_receipt


def _activate_conditioner(conditioner, torch) -> None:
    """Move only online DINO to the single visible CUDA device."""

    conditioner.cuda(0)
    conditioner.provider.device = torch.device("cuda:0")


def _offload_conditioner(conditioner, torch) -> None:
    """Move online DINO off CUDA before allocating the SS denoiser."""

    conditioner.cpu()
    conditioner.provider.device = torch.device("cpu")
    torch.cuda.empty_cache()


def _activate_sampler(model, decoder, device: str, torch) -> None:
    """Move only SS denoiser/decoder to CUDA after DINO is offloaded."""

    model.to(device)
    decoder.to(device)
    torch.cuda.empty_cache()


def _offload_sampler(model, decoder, torch) -> None:
    """Return SS weights to CPU before the next online-DINO condition."""

    decoder.cpu()
    model.cpu()
    torch.cuda.empty_cache()


def _validate_config(config: Mapping[str, Any]) -> None:
    """Fail before CUDA allocation when the checkpoint is not this Stage-1 ABI."""

    model = config.get("models", {}).get("denoiser", {})
    model_args = model.get("args", {})
    spatial = model_args.get("spatial_control", {})
    exact = model_args.get("exact_depth_floor", {})
    dataset = config.get("dataset", {})
    dataset_args = dataset.get("args", {})
    trainer_args = config.get("trainer", {}).get("args", {})
    image_model = trainer_args.get("conditioning", {}).get("image_cond_model", {})
    if model.get("name") != "ExactDepthFloorSparseStructureFlowModel":
        raise RuntimeError("checkpoint is not an exact-depth/floor SS model")
    expected_spatial = {
        "depth_band_radius": 0,
        "depth_feature_mode": "embedding",
        "use_rayfill": True,
        "use_depth": True,
        "use_occupancy": True,
        "occlusion_null_capability": "masked_null_mix_v3",
        "occlusion_feature_mode": "off",
        "cfg_conditioning_mode": "all_conditions",
    }
    if spatial != expected_spatial:
        raise RuntimeError("checkpoint spatial-control topology/config differs")
    if not all(
        exact.get(name) is True
        for name in ("use_continuous_depth", "use_floor", "use_physical_relation")
    ):
        raise RuntimeError("checkpoint does not enable the complete exact suite")
    if model_args.get("amodal_completion_attention", {}).get("enabled") is not False:
        raise RuntimeError("Stage-1 complete inference requires amodal attention off")
    if dataset.get("name") != "ComobStage2ExactDepthSparseStructureDataset":
        raise RuntimeError("checkpoint is not the CoMoB Stage-1 exact dataset family")
    if dataset_args.get("condition_image_mode") != "complete":
        raise RuntimeError("checkpoint is not complete-image Stage 1")
    if dataset_args.get("augmentation_enabled") is not False:
        raise RuntimeError("Stage-1 checkpoint unexpectedly enables occlusion")
    if trainer_args.get("cfg_conditioning_mode") != "all_conditions":
        raise RuntimeError("checkpoint does not use all-conditions CFG")
    if image_model.get("name") != "OccludedAmodalLocalDinoFeatureExtractor":
        raise RuntimeError("checkpoint online-DINO conditioner differs")
    if trainer_args.get("exact_depth_floor") != exact:
        raise RuntimeError("trainer/model exact-depth specs differ")
    if dataset_args.get("exact_depth_floor") != exact:
        raise RuntimeError("dataset/model exact-depth specs differ")
