"""Prepare Shape-SLat inputs from the generated 64³ sparse structure.

No dataset/cached GT latent is consumed here. Geometry, visible RGB and masks
come from the preceding SS request; checkpoint-defined learned conditions are
recomputed on its generated sparse rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


def load_explicit_slat_state(model, config, selection) -> dict:
    """Strict inference-only loading when a transferred file has no receipt.

    Both formats require the reference architecture. Native checkpoints carry
    semantic digests. Parameter-only files use buffers from the model config.
    """
    import hashlib
    import torch
    from ..modules.slat_surface_field.checkpoint import (
        load_checkpoint_state_cpu, validate_native_surface_field_state_before_load,
        validate_surface_field_model_semantic_config,
    )

    def sha(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
                digest.update(chunk)
        return digest.hexdigest()

    before = selection.checkpoint.stat()
    checksum = sha(selection.checkpoint)
    parameters_only = selection.checkpoint.suffix == ".safetensors"
    if parameters_only:
        from tetris3d.inference_weights import parameter_state

        state = parameter_state(model, selection.checkpoint)
    else:
        state = load_checkpoint_state_cpu(selection.checkpoint)
    validate_surface_field_model_semantic_config(config, model)
    validate_native_surface_field_state_before_load(state, model, label="explicit inference state")
    target = model.state_dict()
    digests = []
    for name, value in target.items():
        if not parameters_only and name.endswith("contract_digest"):
            if not torch.equal(value.cpu(), state[name].cpu()):
                raise ValueError(f"checkpoint conditioning digest differs: {name}")
            digests.append(name)
    after = selection.checkpoint.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("checkpoint changed while loading")
    result = model.load_state_dict(state, strict=True)
    model._validate_surface_field_parameter_invariants(expect_zero_gate=None)
    mode = "inference_parameters" if parameters_only else "explicit_state_dict"
    return {"validation_mode": mode, "family_authenticated": False,
            "checkpoint_path": str(selection.checkpoint), "checkpoint_sha256": checksum,
            "checkpoint_kind": selection.kind, "ema_rate": selection.ema_rate,
            "reference_config": str(selection.resolved_config),
            "reference_config_sha256": sha(selection.resolved_config),
            "reference_config_assumption": "same architecture and conditioning as supplied config",
            "strict": True, "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys), "matched_contract_digests": digests,
            "field_contract_digest": model.surface_field_spec.digest_hex}


def add_slat_arguments(parser) -> None:
    """Shared optional flags for the existing SS-only entrypoints."""
    from argparse import BooleanOptionalAction
    parser.add_argument("--with-slat", action="store_true")
    parser.add_argument("--slat-checkpoint", type=Path)
    parser.add_argument("--slat-crop-mode", choices=("ss-projected", "ss-input"), default="ss-projected")
    parser.add_argument("--slat-guidance-strength", type=float)
    parser.add_argument("--slat-decimation-target", type=int, default=1000000)
    parser.add_argument("--slat-cuda-memory-gib", type=float, default=13)
    parser.add_argument("--slat-remesh", action=BooleanOptionalAction, default=True)
    parser.add_argument("--slat-remesh-band", type=float, default=1.0)
    parser.add_argument("--slat-remesh-project", type=float, default=0.0)


def exec_slat_continuation(args, run_root: Path) -> None:
    """Release the completed SS process before starting optional Shape-SLat."""
    if not getattr(args, "with_slat", False):
        return
    import os
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts/continue_ss_to_slat.py"
    command = [sys.executable, str(script), "--ss-run-root", str(run_root),
               "--output-root", str(run_root / "slat"), "--gpu", str(args.gpu),
               "--crop-mode", args.slat_crop_mode,
               "--decimation-target", str(args.slat_decimation_target),
               "--cuda-memory-gib", str(args.slat_cuda_memory_gib)]
    if args.slat_checkpoint is not None:
        command += ["--slat-checkpoint", str(args.slat_checkpoint)]
    if args.slat_guidance_strength is not None:
        command += ["--guidance-strength", str(args.slat_guidance_strength)]
    command.append("--remesh" if args.slat_remesh else "--no-remesh")
    command += ["--remesh-band", str(args.slat_remesh_band),
                "--remesh-project", str(args.slat_remesh_project)]
    os.execv(command[0], command)


def coords_from_ss_occupancy(occupancy: np.ndarray) -> np.ndarray:
    """Keep generated R64 xyz support; never downsample through the R32 GLB."""
    value = np.asarray(occupancy)
    if value.shape == (1, 1, 64, 64, 64):
        value = value[0, 0]
    elif value.shape == (1, 64, 64, 64):
        value = value[0]
    if value.shape != (64, 64, 64) or not np.isin(value, [0, 1]).all():
        raise ValueError("generated SS occupancy must be binary R64 xyz")
    coords = np.ascontiguousarray(np.argwhere(value), dtype=np.int32)
    if not len(coords):
        raise ValueError("generated R64 SS is empty")
    return coords


def generated_crop_affine(
    coords: np.ndarray, *, local_to_world: np.ndarray,
    cam2world: np.ndarray, intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate the training amodal crop with generated endpoint-cell support.

    This extends the existing R32 generated-SS crop convention to R64. It is
    only a 2D crop: neither the SS cube nor generated 3D coordinates move.
    """
    coords = np.asarray(coords)
    if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords):
        raise ValueError("crop requires nonempty R64 xyz coords")
    centers = coords.astype(np.float64) / 63.0 - 0.5
    offsets = np.array([[x, y, z] for x in (-0.5/63, 0.5/63)
                        for y in (-0.5/63, 0.5/63) for z in (-0.5/63, 0.5/63)])
    corners = np.clip(centers[:, None] + offsets[None], -0.5, 0.5).reshape(-1, 3)
    transform = np.linalg.inv(cam2world) @ local_to_world
    camera = corners @ transform[:3, :3].T + transform[:3, 3]
    depth = -camera[:, 2]
    front = np.isfinite(camera).all(1) & (depth > 0)
    if front.sum() < 8:
        raise ValueError("generated SS has insufficient front-camera crop support")
    camera, depth = camera[front], depth[front]
    pixels = np.stack([intrinsics[0, 0]*camera[:, 0]/depth+intrinsics[0, 2],
                       -intrinsics[1, 1]*camera[:, 1]/depth+intrinsics[1, 2]], axis=1)
    lower, upper = pixels.min(0), pixels.max(0)
    side = max(float((upper-lower).max()), 1.0) * 1.2
    center = (lower+upper)/2
    box = np.concatenate([center-side/2, center+side/2])
    scale = 512.0/side
    affine = np.array([[scale, 0, -scale*box[0]], [0, scale, -scale*box[1]], [0, 0, 1]])
    return np.ascontiguousarray(box), np.ascontiguousarray(affine)


def attach_amodal_roles(positive, negative, sample, spec, *, device) -> dict:
    """Use the projected DINO features defined during Stage 2 training."""
    import torch
    from ..amodal_robustness_v1.attention import projected_dino_token_roles

    if spec.visibility_source != "projected_dino_validity_v2":
        raise ValueError("unsupported SLAT amodal visibility source")
    queries = sample["projection_queries"].to(device)
    front = sample["projection_front_mask"].to(device=device, dtype=torch.bool)
    in_crop = sample["projection_in_crop_mask"].to(device=device, dtype=torch.bool)
    if queries.shape != (len(front), 2) or front.shape != in_crop.shape:
        raise ValueError("SLAT projection/mask row mismatch")
    active = (torch.isfinite(queries).all(-1) & front & in_crop).contiguous()
    visible, invisible = projected_dino_token_roles(
        positive["proj_dino_valid_weight"].feats, active_mask=active
    )
    pos, neg = positive["surface_field"], negative["surface_field"]
    if pos is neg:
        neg = neg.replace(neg.feats)
        negative["surface_field"] = neg
    pos._amodal_visible_token_mask = visible.contiguous()
    pos._amodal_invisible_token_mask = invisible.contiguous()
    neg._amodal_visible_token_mask = torch.zeros_like(visible)
    neg._amodal_invisible_token_mask = torch.zeros_like(invisible)
    return {"enabled": True, "visibility_source": spec.visibility_source,
            "token_count": len(front), "active_tokens": int(active.sum()),
            "visible_tokens": int(visible.sum()), "invisible_tokens": int(invisible.sum()),
            "negative_roles": "all_false"}


def floor_source(local_to_world: np.ndarray, floor_z_world: float, tau_cells: float):
    from ..utils.slat_surface_field_geometry import SurfaceSourceMesh

    corners = np.array([[x, y, z] for x in (-0.5, 0.5)
                        for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    world = corners @ local_to_world[:3, :3].T + local_to_world[:3, 3]
    margin = np.linalg.norm(local_to_world[:3, :3], ord=2)*tau_cells/64 + 1e-5
    lo, hi = world[:, :2].min(0)-margin, world[:, :2].max(0)+margin
    vertices = np.array([[lo[0],lo[1],floor_z_world], [hi[0],lo[1],floor_z_world],
                         [hi[0],hi[1],floor_z_world], [lo[0],hi[1],floor_z_world]])
    return SurfaceSourceMesh("__virtual_floor__", vertices,
                             np.array([[0,1,2], [0,2,3]], dtype=np.int64), np.eye(4))


@dataclass
class SLatPreparedInput:
    """CPU inputs and audits; the 3D frame is owned by preceding SS inference."""
    sample: dict[str, Any]
    local_to_world: np.ndarray
    crop_rgb_512: np.ndarray
    crop_box: np.ndarray
    full_to_crop: np.ndarray
    audit: dict[str, Any]


def prepare_slat_input(
    *, coords: np.ndarray, scene_rgb: np.ndarray, segmentation: np.ndarray,
    target_instance_id: int, instance_inventory: Sequence[int], target_id: str,
    local_to_world: np.ndarray, cam2world: np.ndarray, intrinsics: np.ndarray,
    ss_full_to_crop: np.ndarray, sources: Sequence, field_spec,
    crop_mode: str = "ss-projected", complete_rgba: np.ndarray | None = None,
    relation_by_source: Mapping[str, int] | None = None,
    surface_field_builder: Callable | None = None,
) -> SLatPreparedInput:
    """Rebuild the training image/field ABI on generated sparse support."""
    import torch
    from ..utils.occluded_amodal_conditioning import (
        PixelRoles, build_occluded_dino_inputs, derive_pixel_roles,
    )
    from ..utils.slat_3dfront_training import project_sparse_coords_original_camera
    from ..utils.slat_occluded_amodal_contract import resize_dino_input
    from ..utils.slat_surface_field_geometry import build_surface_field

    if crop_mode == "ss-projected":
        box, affine = generated_crop_affine(coords, local_to_world=local_to_world,
            cam2world=cam2world, intrinsics=intrinsics)
    elif crop_mode == "ss-input":
        affine = np.asarray(ss_full_to_crop, dtype=np.float64)
        inverse = np.linalg.inv(affine)
        edges = np.array([[0,0,1], [512,512,1]]) @ inverse.T
        box = edges[:, :2].reshape(4)
    else:
        raise ValueError("crop_mode must be ss-projected or ss-input")
    roles = derive_pixel_roles(segmentation, target_instance_id=target_instance_id,
        instance_inventory=instance_inventory, live_unknown_as_ignore=True)
    rgb = scene_rgb
    if complete_rgba is not None:
        amodal = complete_rgba[..., 3] > 127
        from ..utils.fixed_grid_complete_partial import composite_complete_rgb
        rgb = composite_complete_rgb(scene_rgb, complete_rgba[..., :3], complete_rgba[..., 3])
        roles = PixelRoles(amodal, ~amodal, np.zeros_like(amodal), (), 0)
    images = build_occluded_dino_inputs(rgb, segmentation, roles,
        target_instance_id=target_instance_id, full_to_crop=affine,
        masked=True, effective_role_audit=True)
    crop = images.crop.rgb8
    valid = np.ascontiguousarray((~images.crop.ignore_resample_support).astype(np.float32))
    dino = resize_dino_input(crop)
    projection = project_sparse_coords_original_camera(coords,
        local_to_world=local_to_world, cam2world=cam2world, intrinsics=intrinsics,
        full_to_crop=affine, grid_resolution=64, crop_size=512)
    front = np.isfinite(projection["camera_depth"]) & (projection["camera_depth"] > 0)
    queries = projection["feature_queries_ndc"].copy()
    finite = np.isfinite(queries).all(-1)
    front &= finite
    queries[~finite] = 0
    print(f"[SLAT CONDITION] exact surface query: {len(coords)} R64 rows / {len(sources)} sources", flush=True)
    builder = build_surface_field if surface_field_builder is None else surface_field_builder
    field = builder(target_id=target_id, target_local_to_world=local_to_world,
        sources=sources, coords=coords, runtime_grid_resolution=64,
        spec=field_spec, allow_empty_context=True)
    if not np.array_equal(field.coords, coords) or field.contract_digest != field_spec.digest_hex:
        raise ValueError("inference surface builder changed query rows or model contract")
    mapping = dict(relation_by_source or {})
    ids = np.zeros(len(coords), dtype=np.int64)
    valid_rows = field.features[:, 9] == 1
    for i in np.flatnonzero(valid_rows):
        ids[i] = int(mapping.get(field.source_ids[int(field.source_indices[i])], 0))
    sample = {
        "coords": torch.from_numpy(coords.copy()),
        "projection_queries": torch.from_numpy(np.ascontiguousarray(queries)),
        "projection_front_mask": torch.from_numpy(np.ascontiguousarray(front)),
        "projection_in_crop_mask": torch.from_numpy(projection["in_crop_mask"].astype(bool)),
        "surface_field_features": torch.from_numpy(field.features.copy()),
        "interaction_type_ids": torch.from_numpy(ids),
        "cond": {"image_512": torch.from_numpy(crop.copy()).permute(2,0,1).float()/255,
                 "image_1024": torch.from_numpy(dino.copy()).permute(2,0,1).float()/255,
                 "valid_high": torch.from_numpy(valid)},
    }
    audit = {"topology_source": "generated_ss_occupancy_r64", "r64_token_count": len(coords),
        "crop_mode": crop_mode, "crop_box_pixel_edges": box.tolist(),
        "full_to_crop": affine.tolist(), "local_to_world": local_to_world.tolist(),
        "image_background": "black", "crop_uses_gt_geometry": False,
        "source_ids": list(field.source_ids), "surface_tau_cells": field_spec.tau_cells,
        "surface_rows_by_source": {
            source: int((valid_rows & (field.source_indices == index)).sum())
            for index, source in enumerate(field.source_ids)
        },
        "surface_valid_rows": int(valid_rows.sum()),
        "field_contract_digest": field.contract_digest,
        "relation_counts": {str(int(k)): int((ids==k).sum()) for k in np.unique(ids)},
        "projection_convention": "coord/(R-1)-0.5; training helper",
        "surface_convention": "(coord+0.5)/R-0.5; training helper",
        "valid_pixel_fraction": float(valid.mean())}
    if hasattr(field, "inference_audit"):
        audit["surface_query"] = field.inference_audit
    return SLatPreparedInput(sample, local_to_world, crop, box, affine, audit)
