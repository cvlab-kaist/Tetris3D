"""Training integration for the isolated exact-depth/floor SS successor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from ..amodal_robustness_v1.attention import (
    amodal_state_key_prefixes,
    pack_amodal_ddp_condition,
    projected_dino_token_roles,
    unpack_amodal_ddp_condition,
)
from ..amodal_robustness_v1.config import (
    LEGACY_DEPTH_VISIBILITY_SOURCE,
    PROJECTED_DINO_VISIBILITY_SOURCE,
)
from ..amodal_robustness_v1.cfg_semantics import (
    UNCONDITIONAL_NO_OCCLUSION,
    no_op_amodal_roles,
)
from ..amodal_robustness_v1.rng import normal01, uniform01
from ..amodal_robustness_v1.trainers import (
    AmodalRobustSSFlowMatchingCFGTrainer,
    AmodalRobustnessTrainerError,
    RELEASED_PROJ_WARMSTART_MODE,
    STRICT_RAW_SUCCESSOR_MODE,
    _base_cfg_masks,
    _bool_batch_draw,
    _canonical_bytes,
    _checkpoint_key_audit,
    _file_sha256,
    _load_raw_state_dict_local,
    _normalize_sample_keys,
    _prepare_released_proj_shared_state,
    _print_checkpoint_key_audit,
    _tensor_sha256,
)
from ..trainers.flow_matching.flow_matching import (
    ImageConditionedProjFlowMatchingCFGTrainer,
)
from .attention import exact_state_key_prefixes
from .config import (
    ExactDepthFloorSpec,
    ExactDepthPositionPerturbationSpec,
)


class ExactDepthFloorTrainerError(AmodalRobustnessTrainerError):
    """Stable successor-only trainer/checkpoint failure."""


_EXACT_INPUT_KEYS = (
    "exact_depth_valid_mask",
    "surface_offset_cells",
    "ray_direction_local",
    "floor_surface_mask",
    "physical_attribute_ids",
    "physical_attribute_valid_mask",
)

_EXACT_AUDIT_KEYS = (
    "floor_valid",
    "floor_z_world",
    "target_floor_delta_world",
    "onto_support_label",
    "exact_depth_source_visible_pixel_count",
)


@dataclass(frozen=True)
class ExactDepthPositionJitterResult:
    """Perturbed field plus source-cell accounting for debug/W&B."""

    depth_valid_mask: torch.Tensor
    surface_offset_cells: torch.Tensor
    ray_direction_local: torch.Tensor
    requested_displacement_cells: torch.Tensor
    effective_displacement_cells: torch.Tensor
    source_valid_mask: torch.Tensor
    source_cell_shift: torch.Tensor
    applied: torch.Tensor
    voxel_dropped: torch.Tensor
    collision_fallback: torch.Tensor
    displacement_clipped: torch.Tensor


def apply_exact_depth_position_perturbation(
    *,
    surface_offset_cells: torch.Tensor,
    ray_direction_local: torch.Tensor,
    exact_depth_valid_mask: torch.Tensor,
    source_pixel_ids: torch.Tensor,
    sample_keys: list[str] | tuple[str, ...],
    occurrence: int,
    spec: ExactDepthPositionPerturbationSpec,
) -> ExactDepthPositionJitterResult:
    """Move exact points ray-wise, re-voxelize, and drop depth evidence.

    The 2D visibility and scene-rayfill fields are deliberately not arguments,
    so this operation cannot mutate them.  Only the exact-depth condition is
    returned with a potentially different R16 support.
    """
    if (
        surface_offset_cells.ndim != 3
        or surface_offset_cells.shape[-1] != 3
        or ray_direction_local.shape != surface_offset_cells.shape
        or exact_depth_valid_mask.shape
        != (*surface_offset_cells.shape[:2], 1)
    ):
        raise ExactDepthFloorTrainerError(
            "exact-depth perturbation tensors have incompatible shapes"
        )
    if (
        not torch.is_floating_point(surface_offset_cells)
        or not torch.is_floating_point(ray_direction_local)
        or exact_depth_valid_mask.dtype != torch.bool
    ):
        raise ExactDepthFloorTrainerError(
            "exact-depth perturbation tensor dtypes differ"
        )
    batch_size, token_count, _ = surface_offset_cells.shape
    if (
        not isinstance(source_pixel_ids, torch.Tensor)
        or source_pixel_ids.shape != (batch_size, token_count)
        or source_pixel_ids.dtype != torch.int64
    ):
        raise ExactDepthFloorTrainerError(
            "exact-depth source_pixel_ids must be int64 [B,T]"
        )
    keys = _normalize_sample_keys(sample_keys, batch_size)
    if isinstance(occurrence, bool) or not isinstance(occurrence, int):
        raise ExactDepthFloorTrainerError(
            "exact-depth perturbation occurrence must be an integer"
        )

    source_valid = exact_depth_valid_mask[..., 0]
    zeros = torch.zeros(
        (batch_size, token_count),
        device=surface_offset_cells.device,
        dtype=surface_offset_cells.dtype,
    )
    if not spec.active:
        return ExactDepthPositionJitterResult(
            depth_valid_mask=exact_depth_valid_mask,
            surface_offset_cells=surface_offset_cells,
            ray_direction_local=ray_direction_local,
            requested_displacement_cells=zeros,
            effective_displacement_cells=zeros,
            source_valid_mask=source_valid,
            source_cell_shift=torch.zeros(
                (*surface_offset_cells.shape[:2], 3),
                dtype=torch.int64,
                device=surface_offset_cells.device,
            ),
            applied=torch.zeros(
                batch_size, dtype=torch.bool, device=surface_offset_cells.device
            ),
            voxel_dropped=torch.zeros_like(source_valid),
            collision_fallback=torch.zeros_like(source_valid),
            displacement_clipped=torch.zeros_like(source_valid),
        )

    resolution = round(token_count ** (1.0 / 3.0))
    if resolution**3 != token_count:
        raise ExactDepthFloorTrainerError(
            "exact-depth perturbation requires a cubic token grid"
        )

    gaussian_rows = []
    dropout_rows = []
    applied_values = []
    source_ids_cpu = source_pixel_ids.detach().cpu()
    for batch_index, key in enumerate(keys):
        apply = (
            uniform01(spec.seed, "exact-depth-position/apply", key, occurrence)
            < spec.apply_probability
        )
        applied_values.append(apply)
        ids = source_ids_cpu[batch_index]
        unique_ids = torch.unique(ids[ids >= 0]).tolist()
        gaussian = torch.zeros(token_count, dtype=torch.float32)
        dropout = torch.zeros(token_count, dtype=torch.bool)
        for source_id in unique_ids:
            selector = ids == int(source_id)
            if apply:
                gaussian[selector] = float(
                    normal01(
                        spec.seed,
                        "exact-depth-position/gaussian",
                        key,
                        occurrence,
                        int(source_id),
                    )
                )
            dropout[selector] = (
                uniform01(
                    spec.seed,
                    "exact-depth-position/voxel-drop",
                    key,
                    occurrence,
                    int(source_id),
                )
                < spec.voxel_drop_probability
            )
        gaussian_rows.append(gaussian)
        dropout_rows.append(dropout)
    requested = torch.stack(gaussian_rows, dim=0).to(
        device=surface_offset_cells.device,
        dtype=surface_offset_cells.dtype,
    )
    requested = requested * float(spec.stddev_cells)
    requested = torch.where(
        source_valid, requested, torch.zeros_like(requested)
    )
    dropout_draw = torch.stack(dropout_rows, dim=0).to(
        device=surface_offset_cells.device,
    )
    voxel_dropped = source_valid & dropout_draw
    retained = source_valid & ~voxel_dropped

    source_index = torch.arange(
        token_count, device=surface_offset_cells.device, dtype=torch.int64
    )
    source_x = source_index // (resolution * resolution)
    source_y = (source_index // resolution) % resolution
    source_z = source_index % resolution
    source_cells = torch.stack((source_x, source_y, source_z), dim=-1)
    source_cells = source_cells[None].expand(batch_size, -1, -1)
    source_cells_float = source_cells.to(surface_offset_cells.dtype)
    source_points = source_cells_float + surface_offset_cells

    cell_limit = 0.500001
    neighbor = float(spec.max_neighbor_shift_cells)
    lower_point = torch.maximum(
        torch.full_like(source_points, -cell_limit),
        source_cells_float - neighbor - cell_limit,
    )
    upper_point = torch.minimum(
        torch.full_like(
            source_points, float(resolution - 1) + cell_limit
        ),
        source_cells_float + neighbor + cell_limit,
    )
    ray_epsilon = torch.finfo(ray_direction_local.dtype).eps * 8
    ray_active = ray_direction_local.abs() > ray_epsilon
    safe_ray = torch.where(
        ray_active, ray_direction_local, torch.ones_like(ray_direction_local)
    )
    first = (lower_point - source_points) / safe_ray
    second = (upper_point - source_points) / safe_ray
    negative_inf = torch.full_like(first, float("-inf"))
    positive_inf = torch.full_like(first, float("inf"))
    lower = torch.where(
        ray_active, torch.minimum(first, second), negative_inf
    ).amax(dim=-1)
    upper = torch.where(
        ray_active, torch.maximum(first, second), positive_inf
    ).amin(dim=-1)
    effective = torch.maximum(torch.minimum(requested, upper), lower)
    effective = torch.where(
        source_valid, effective, torch.zeros_like(effective)
    )
    perturbed_points = source_points + effective[..., None] * ray_direction_local
    relative_to_source = perturbed_points - source_cells_float
    shift_magnitude = torch.ceil(
        (relative_to_source.abs() - cell_limit).clamp_min(0.0)
    ).to(torch.int64)
    shift_magnitude = shift_magnitude.clamp(
        max=spec.max_neighbor_shift_cells
    )
    destination_shift = (
        torch.sign(relative_to_source).to(torch.int64) * shift_magnitude
    )
    destination_cells = (source_cells + destination_shift).clamp(
        0, resolution - 1
    )
    proposed_destination_index = (
        (destination_cells[..., 0] * resolution + destination_cells[..., 1])
        * resolution
        + destination_cells[..., 2]
    )

    proposal_count = torch.zeros(
        (batch_size, token_count),
        dtype=torch.int64,
        device=surface_offset_cells.device,
    )
    proposal_count.scatter_add_(
        1, proposed_destination_index, retained.to(torch.int64)
    )
    source_rows = source_index[None].expand(batch_size, -1)
    self_destination = proposed_destination_index == source_rows
    destination_occupied = retained.gather(1, proposed_destination_index)
    unique_proposal = (
        proposal_count.gather(1, proposed_destination_index) == 1
    )
    accepted_proposal = retained & (
        self_destination | (~destination_occupied & unique_proposal)
    )
    collision_fallback = retained & ~accepted_proposal & ~self_destination

    source_lower_point = source_cells_float - cell_limit
    source_upper_point = source_cells_float + cell_limit
    source_first = (source_lower_point - source_points) / safe_ray
    source_second = (source_upper_point - source_points) / safe_ray
    source_lower = torch.where(
        ray_active,
        torch.minimum(source_first, source_second),
        negative_inf,
    ).amax(dim=-1)
    source_upper = torch.where(
        ray_active,
        torch.maximum(source_first, source_second),
        positive_inf,
    ).amin(dim=-1)
    fallback_effective = torch.maximum(
        torch.minimum(requested, source_upper), source_lower
    )
    final_effective = torch.where(
        accepted_proposal, effective, fallback_effective
    )
    final_effective = torch.where(
        source_valid, final_effective, torch.zeros_like(final_effective)
    )
    final_points = source_points + final_effective[..., None] * ray_direction_local
    final_destination_cells = torch.where(
        accepted_proposal[..., None], destination_cells, source_cells
    )
    final_destination_index = (
        (
            final_destination_cells[..., 0] * resolution
            + final_destination_cells[..., 1]
        )
        * resolution
        + final_destination_cells[..., 2]
    )
    final_offsets = final_points - final_destination_cells.to(final_points.dtype)

    sentinel = torch.full_like(source_rows, token_count)
    winner_candidates = torch.where(retained, source_rows, sentinel)
    winner_source = torch.full_like(source_rows, token_count)
    winner_source.scatter_reduce_(
        1,
        final_destination_index,
        winner_candidates,
        reduce="amin",
        include_self=True,
    )
    output_valid = winner_source < token_count
    safe_source = winner_source.clamp(max=token_count - 1)
    gather_vector = safe_source[..., None].expand(-1, -1, 3)
    output_offsets = torch.gather(final_offsets, 1, gather_vector)
    output_rays = torch.gather(ray_direction_local, 1, gather_vector)
    output_offsets = torch.where(
        output_valid[..., None], output_offsets, torch.zeros_like(output_offsets)
    )
    output_rays = torch.where(
        output_valid[..., None], output_rays, torch.zeros_like(output_rays)
    )
    displacement_clipped = source_valid & (
        (final_effective - requested).abs() > 1.0e-7
    )
    return ExactDepthPositionJitterResult(
        depth_valid_mask=output_valid[..., None].contiguous(),
        surface_offset_cells=output_offsets.contiguous(),
        ray_direction_local=output_rays.contiguous(),
        requested_displacement_cells=requested,
        effective_displacement_cells=final_effective,
        source_valid_mask=source_valid,
        source_cell_shift=final_destination_cells - source_cells,
        applied=torch.tensor(
            applied_values,
            dtype=torch.bool,
            device=surface_offset_cells.device,
        ),
        voxel_dropped=voxel_dropped,
        collision_fallback=collision_fallback,
        displacement_clipped=displacement_clipped,
    )


def _flatten_exact_payload(
    values: Mapping[str, torch.Tensor],
    *,
    resolution: int,
) -> dict[str, torch.Tensor]:
    missing = [name for name in _EXACT_INPUT_KEYS if name not in values]
    if missing:
        raise ExactDepthFloorTrainerError(
            "exact-depth/floor batch is missing: " + ", ".join(missing)
        )
    mask = values["exact_depth_valid_mask"]
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 4:
        raise ExactDepthFloorTrainerError(
            "exact_depth_valid_mask must be bool [B,R,R,R]"
        )
    batch_size = mask.shape[0]
    shape = (batch_size, resolution, resolution, resolution)
    if tuple(mask.shape) != shape:
        raise ExactDepthFloorTrainerError(
            f"exact depth grid must have shape {shape}"
        )
    token_count = resolution**3
    offsets = values["surface_offset_cells"]
    rays = values["ray_direction_local"]
    floor = values["floor_surface_mask"]
    ids = values["physical_attribute_ids"]
    relation = values["physical_attribute_valid_mask"]
    if (
        offsets.shape != (*shape, 3)
        or rays.shape != (*shape, 3)
        or not torch.is_floating_point(offsets)
        or not torch.is_floating_point(rays)
    ):
        raise ExactDepthFloorTrainerError(
            "continuous exact-depth tensors must be floating [B,R,R,R,3]"
        )
    if (
        floor.shape != shape
        or relation.shape != shape
        or floor.dtype != torch.bool
        or relation.dtype != torch.bool
        or ids.shape != shape
        or ids.dtype != torch.int64
    ):
        raise ExactDepthFloorTrainerError("floor/relation dense tensor contract differs")
    return {
        "exact_depth_valid_mask": mask.reshape(batch_size, token_count, 1),
        "surface_offset_cells": offsets.reshape(batch_size, token_count, 3),
        "ray_direction_local": rays.reshape(batch_size, token_count, 3),
        "floor_surface_mask": floor.reshape(batch_size, token_count, 1),
        "physical_attribute_ids": ids.reshape(batch_size, token_count),
        "physical_attribute_valid_mask": relation.reshape(
            batch_size, token_count, 1
        ),
    }


class _ExactRawWarmstartMixin:
    """Strictly migrate shared RAW weights while allowing only new V1 state."""

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        del projection_policy
        if set(self.models) != {"denoiser"} or set(finetune_ckpt) != {"denoiser"}:
            raise ExactDepthFloorTrainerError(
                "exact-depth/floor warm-start requires exactly one denoiser"
            )
        model = self.models["denoiser"]
        path = Path(str(finetune_ckpt["denoiser"])).expanduser().resolve(strict=True)
        if "ema" in path.name.casefold():
            raise ExactDepthFloorTrainerError("RAW warm-start cannot use an EMA file")
        warmstart_mode = self.successor_warmstart.get(
            "mode", STRICT_RAW_SUCCESSOR_MODE
        )
        expected_sha = self.successor_warmstart["expected_source_sha256"]
        if self.is_master and expected_sha is not None:
            print(
                "[EXACT-DEPTH-FLOOR-V1] verifying warm-start SHA-256: "
                f"{path}",
                flush=True,
            )
        if expected_sha is not None and _file_sha256(path) != expected_sha:
            raise ExactDepthFloorTrainerError("RAW checkpoint SHA-256 differs")
        if self.is_master:
            print(
                "[EXACT-DEPTH-FLOOR-V1] loading model-only RAW warm-start "
                f"mode={warmstart_mode}: {path}"
            )

        source = _load_raw_state_dict_local(path)
        if not isinstance(source, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor)
            for key, value in source.items()
        ):
            raise ExactDepthFloorTrainerError("RAW checkpoint must be a flat state dict")
        target = model.state_dict()
        published_source_keys = set(source)
        target_keys = set(target)
        published_key_audit = _checkpoint_key_audit(
            published_source_keys, target_keys
        )
        if self.is_master:
            _print_checkpoint_key_audit(
                "EXACT-DEPTH-FLOOR-V1/PUBLISHED-SOURCE", published_key_audit
            )
        unexpected = set(published_key_audit["unexpected_keys"])
        if unexpected:
            raise ExactDepthFloorTrainerError(
                f"RAW checkpoint has unexpected keys: {sorted(unexpected)[:8]}"
            )

        exact_prefixes = exact_state_key_prefixes(int(model.num_blocks))
        exact_keys = {
            key for key in target_keys if key.startswith(exact_prefixes)
        } | {"exact_depth_floor_contract_digest"}
        source_exact = exact_keys & published_source_keys
        if source_exact and source_exact != exact_keys:
            raise ExactDepthFloorTrainerError(
                "source contains a partial exact-depth/floor topology"
            )
        source_exact_loaded = source_exact == exact_keys
        if source_exact_loaded and not torch.equal(
            source["exact_depth_floor_contract_digest"].detach().cpu(),
            target["exact_depth_floor_contract_digest"].detach().cpu(),
        ):
            raise ExactDepthFloorTrainerError(
                "source exact-depth/floor contract differs from target"
            )
        attention_spec = model.amodal_completion_spec
        amodal_prefixes = amodal_state_key_prefixes(attention_spec.block_indices)
        amodal_keys = (
            {key for key in target_keys if key.startswith(amodal_prefixes)}
            if amodal_prefixes
            else set()
        )
        if attention_spec.enabled:
            amodal_keys.add("amodal_completion_contract_digest")
        source_amodal = amodal_keys & published_source_keys
        if source_amodal and source_amodal != amodal_keys:
            raise ExactDepthFloorTrainerError(
                "source contains a partial amodal-attention topology"
            )
        if source_amodal and not torch.equal(
            source["amodal_completion_contract_digest"].detach().cpu(),
            target["amodal_completion_contract_digest"].detach().cpu(),
        ):
            raise ExactDepthFloorTrainerError(
                "source amodal-attention contract differs from target"
            )
        additional_keys = set(
            getattr(model, "additional_successor_state_keys", ())
        )
        if not additional_keys.issubset(target_keys):
            raise ExactDepthFloorTrainerError(
                "declared additional successor keys are absent from target"
            )
        source_additional = additional_keys & published_source_keys
        if source_additional and source_additional != additional_keys:
            raise ExactDepthFloorTrainerError(
                "source contains a partial additional successor topology"
            )
        if source_additional:
            digest_key = "ss_inner_shell_contract_digest"
            if digest_key in additional_keys and not torch.equal(
                source[digest_key].detach().cpu(),
                target[digest_key].detach().cpu(),
            ):
                raise ExactDepthFloorTrainerError(
                    "source SS inner-shell contract differs from target"
                )
        released_migration: dict[str, Any] | None = None
        if warmstart_mode == RELEASED_PROJ_WARMSTART_MODE:
            spatial_target = {
                key: value
                for key, value in target.items()
                if key not in exact_keys
                and key not in amodal_keys
                and key not in additional_keys
            }
            source, released_migration = _prepare_released_proj_shared_state(
                source, spatial_target
            )
        source_keys = set(source)
        missing = target_keys - source_keys
        successor_keys = (
            (exact_keys - source_keys)
            | (amodal_keys - source_keys)
            | (additional_keys - source_keys)
        )
        same_topology_model_only = (
            not successor_keys
            and self.successor_warmstart.get("allow_same_topology", False)
        )
        if not successor_keys and not same_topology_model_only:
            raise ExactDepthFloorTrainerError(
                "RAW source has no new successor topology; use native resume"
            )
        allowed_missing = successor_keys | (
            {"rope_phases"} & target_keys
        )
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
                "EXACT-DEPTH-FLOOR-V1/POST-MIGRATION",
                post_migration_key_audit,
            )
        if illegal_missing:
            raise ExactDepthFloorTrainerError(
                f"RAW checkpoint misses shared keys: {sorted(illegal_missing)[:8]}"
            )
        for key in sorted(source_keys):
            if source[key].shape != target[key].shape:
                raise ExactDepthFloorTrainerError(
                    f"shared tensor shape mismatch at {key}: "
                    f"{tuple(source[key].shape)} != {tuple(target[key].shape)}"
                )
            if source[key].dtype != target[key].dtype:
                raise ExactDepthFloorTrainerError(
                    f"shared tensor dtype mismatch at {key}: "
                    f"{source[key].dtype} != {target[key].dtype}"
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
                "EXACT-DEPTH-FLOOR-V1/FINAL-STRICT-LOAD",
                final_load_key_audit,
            )
        initialization_records = ()
        if attention_spec.enabled and not source_amodal:
            initialization_records = model.reinitialize_amodal_completion_from_backbone()
        final_state = model.state_dict()
        self._state_dicts_to_master_params(
            self.master_params, {"denoiser": final_state}
        )
        if self.is_master:
            for index in range(len(self.ema_rate)):
                self._state_dicts_to_master_params(
                    self.ema_params[index], {"denoiser": final_state}
                )
        if self.optimizer.state or int(self.step) != 0:
            raise ExactDepthFloorTrainerError(
                "successor warm-start requires fresh optimizer/EMA at step zero"
            )
        report = {
            "schema_version": "pixal3d_exact_depth_floor_raw_migration_v1",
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
            "source_exact_depth_floor_loaded": bool(source_exact_loaded),
            "source_amodal_attention_loaded": bool(source_amodal),
            "source_additional_successor_loaded": bool(source_additional),
            "optimizer_state_entries": 0,
            "logical_step": 0,
            "amodal_initialization": [
                record.__dict__ for record in initialization_records
            ],
            "released_proj_migration": released_migration,
            "successor_tensor_sha256": {
                key: _tensor_sha256(final_state[key])
                for key in sorted(successor_keys)
            },
        }
        if same_topology_model_only:
            report["same_topology_model_only"] = True
        payload = _canonical_bytes(report)
        report_path = Path(self.output_dir) / "exact_depth_floor_raw_migration_v1.json"
        if self.is_master:
            if report_path.exists():
                if report_path.read_bytes() != payload:
                    raise ExactDepthFloorTrainerError(
                        "existing exact-depth/floor migration report differs"
                    )
            else:
                with report_path.open("xb") as handle:
                    handle.write(payload)
            print(
                "[EXACT-DEPTH-FLOOR-V1] RAW warm-start loaded; "
                f"shared={len(source_keys)} new={len(successor_keys)} "
                f"report={report_path}"
            )
        if self.world_size > 1:
            torch.distributed.barrier()


class ExactDepthFloorSSFlowMatchingCFGTrainer(
    _ExactRawWarmstartMixin,
    AmodalRobustSSFlowMatchingCFGTrainer,
):
    """Build exact conditions after base DINO/CFG and log every learned gate."""

    def __init__(
        self,
        *args,
        exact_depth_floor: Mapping[str, Any] | None = None,
        exact_depth_position_perturbation: Mapping[str, Any] | None = None,
        _allow_relation_without_floor: bool = False,
        **kwargs,
    ) -> None:
        self.exact_depth_floor_spec = ExactDepthFloorSpec.from_mapping(
            exact_depth_floor,
            allow_relation_without_floor=_allow_relation_without_floor,
        )
        self.exact_depth_position_perturbation_spec = (
            ExactDepthPositionPerturbationSpec.from_mapping(
                exact_depth_position_perturbation
            )
        )
        super().__init__(*args, **kwargs)
        model = self.models["denoiser"]
        if model.exact_depth_floor_spec != self.exact_depth_floor_spec:
            raise ExactDepthFloorTrainerError("trainer/model exact-depth specs differ")
        dataset_spec = getattr(self.dataset, "exact_depth_floor_spec", None)
        if dataset_spec != self.exact_depth_floor_spec:
            raise ExactDepthFloorTrainerError("trainer/dataset exact-depth specs differ")
        if self.depth_perturbation_spec.active:
            raise ExactDepthFloorTrainerError(
                "legacy band jitter is incompatible with exact point splatting"
            )
        if self.conditionwise_cfg_spec.mode != "all_conditions":
            raise ExactDepthFloorTrainerError(
                "exact-depth/floor V1 requires all_conditions CFG"
            )
        self._publish_relation_type_statistics_once()

    def _publish_relation_type_statistics_once(self) -> None:
        """Print and publish the CoMoB relation distribution on rank zero."""
        if not self.is_master:
            return
        relation_index = getattr(
            self.dataset, "simulation_relation_index", None
        )
        metrics: dict[str, int | float] = {
            "data/relation_index_enabled": int(relation_index is not None),
            "data/floor_onto_enabled": int(
                self.exact_depth_floor_spec.use_floor
                and self.exact_depth_floor_spec.use_physical_relation
            ),
        }
        if relation_index is None:
            print(
                "[COMOB-RELATION-STATS] simulation index absent; "
                "only analytic floor ONTO is available",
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
                "[COMOB-RELATION-STATS] object-edge rows: "
                + ", ".join(fields)
                + "; analytic floor ONTO excluded",
                flush=True,
            )
        wandb_run = getattr(self, "wandb_run", None)
        if wandb_run is not None:
            wandb_run.log(metrics, step=int(self.step))
            for name, value in metrics.items():
                wandb_run.summary[name] = value

    @staticmethod
    def _take_exact_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        raw = {name: kwargs.pop(name, None) for name in _EXACT_INPUT_KEYS}
        raw["exact_depth_source_pixel_id"] = kwargs.pop(
            "exact_depth_source_pixel_id", None
        )
        audit = {name: kwargs.pop(name, None) for name in _EXACT_AUDIT_KEYS}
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
        model = self.models["denoiser"]
        exact = _flatten_exact_payload(
            exact_raw, resolution=int(model.resolution)
        )
        values = dict(condition)
        batch_size = int(exact["exact_depth_valid_mask"].shape[0])
        device = values["global"].device
        exact = {key: value.to(device=device) for key, value in exact.items()}
        jitter_result = None
        perturbation_spec = getattr(
            self,
            "exact_depth_position_perturbation_spec",
            ExactDepthPositionPerturbationSpec(),
        )
        if training and perturbation_spec.active:
            source_pixel_ids = exact_raw.get("exact_depth_source_pixel_id")
            if (
                not isinstance(source_pixel_ids, torch.Tensor)
                or source_pixel_ids.shape
                != exact_raw["exact_depth_valid_mask"].shape
                or source_pixel_ids.dtype != torch.int64
            ):
                raise ExactDepthFloorTrainerError(
                    "active exact-depth perturbation requires source pixel IDs"
                )
            jitter_result = apply_exact_depth_position_perturbation(
                surface_offset_cells=exact["surface_offset_cells"],
                ray_direction_local=exact["ray_direction_local"],
                exact_depth_valid_mask=exact["exact_depth_valid_mask"],
                source_pixel_ids=source_pixel_ids.reshape(batch_size, -1),
                sample_keys=sample_keys,
                occurrence=occurrence,
                spec=perturbation_spec,
            )
            exact["exact_depth_valid_mask"] = jitter_result.depth_valid_mask
            exact["surface_offset_cells"] = (
                jitter_result.surface_offset_cells
            )
            exact["ray_direction_local"] = jitter_result.ray_direction_local
        self._last_exact_depth_position_jitter = jitter_result
        if training:
            joint, effective = _base_cfg_masks(self, batch_size, device)
        else:
            joint = torch.zeros(batch_size, dtype=torch.bool, device=device)
            effective = {}
        depth_drop = effective.get("depth", torch.zeros_like(joint))
        occupancy_drop = effective.get("occupancy", torch.zeros_like(joint))
        depth_mask = exact["exact_depth_valid_mask"] & ~(
            joint | depth_drop
        )[:, None, None]
        values["depth_valid_mask"] = depth_mask.contiguous()

        offsets = exact["surface_offset_cells"]
        rays = exact["ray_direction_local"]
        if not self.exact_depth_floor_spec.use_continuous_depth:
            offsets = torch.zeros_like(offsets)
            rays = torch.zeros_like(rays)
        floor = exact["floor_surface_mask"]
        relation_valid = exact["physical_attribute_valid_mask"]
        if not self.exact_depth_floor_spec.use_physical_relation:
            relation_valid = torch.zeros_like(relation_valid)
        relation_draw = torch.zeros_like(joint)
        if training and self.exact_depth_floor_spec.use_physical_relation:
            relation_draw = _bool_batch_draw(
                self,
                batch_size=batch_size,
                probability=(
                    self.exact_depth_floor_spec.relation_cfg_dropout_probability
                ),
                purpose="cfg_independent_dropout/physical_relation",
                device=device,
            )
        relation_drop = joint | occupancy_drop | relation_draw
        relation_cfg = relation_valid & ~relation_drop[:, None, None]

        values.update(
            {
                "surface_offset_cells": offsets.contiguous(),
                "ray_direction_local": rays.contiguous(),
                "floor_surface_mask": floor.contiguous(),
                "physical_attribute_ids": exact[
                    "physical_attribute_ids"
                ].contiguous(),
                "physical_attribute_valid_mask": relation_valid.contiguous(),
                "physical_relation_cfg_mask": relation_cfg.contiguous(),
            }
        )
        if tuple(values) != model.exact_depth_floor_condition_keys:
            raise ExactDepthFloorTrainerError(
                "successor condition insertion order differs from model ABI"
            )

        attention_spec = model.amodal_completion_spec
        if attention_spec.enabled:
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
            if not training:
                no_op = torch.zeros_like(joint)
            elif (
                semantics is not None
                and semantics.image_drop_behavior
                == UNCONDITIONAL_NO_OCCLUSION
            ):
                no_op = self._cfg_image_absent_mask(batch_size, device)
            else:
                no_op = joint | visibility_depth_drop | attention_drop
            if (
                attention_spec.visibility_source
                == PROJECTED_DINO_VISIBILITY_SOURCE
            ):
                weight = values.get("image_valid_weight")
                active = values.get("ray_valid_mask")
                if not isinstance(weight, torch.Tensor) or not isinstance(
                    active, torch.Tensor
                ):
                    raise ExactDepthFloorTrainerError(
                        "DINO visibility requires image/ray validity tensors"
                    )
                try:
                    visible, invisible = projected_dino_token_roles(
                        weight,
                        active_mask=active,
                    )
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise ExactDepthFloorTrainerError(
                        "projected DINO attention roles are malformed"
                    ) from exc
            elif (
                attention_spec.visibility_source
                == LEGACY_DEPTH_VISIBILITY_SOURCE
            ):
                visible = depth_mask[..., 0]
                invisible = ~visible
                no_op = no_op | depth_drop
            else:
                raise ExactDepthFloorTrainerError(
                    "unsupported amodal visibility source"
                )
            visible, invisible = no_op_amodal_roles(
                visible, invisible, no_op
            )
            result = pack_amodal_ddp_condition(
                values,
                amodal_visible_token_mask=visible,
                amodal_invisible_token_mask=invisible,
                visibility_depth_dropped=visibility_depth_drop,
                amodal_completion_dropped=attention_drop,
            )
            self._last_amodal_visibility = visible.detach()
            self._last_amodal_invisibility = invisible.detach()
            self._last_visibility_depth_drop = visibility_depth_drop.detach()
            self._last_amodal_completion_drop = attention_drop.detach()
        else:
            result = values
        self._last_physical_relation_drop = relation_drop.detach()
        self._last_physical_relation_independent_drop = relation_draw.detach()
        self._last_exact_depth_valid_mask = depth_mask.detach()
        self._last_exact_floor_surface_mask = floor.detach()
        self._last_exact_audit = audit
        return result

    def get_cond(self, cond, **kwargs):
        exact_raw, audit = self._take_exact_kwargs(kwargs)
        sample_keys: list[str] | tuple[str, ...] = ()
        occurrence = 0
        if self.exact_depth_position_perturbation_spec.active:
            raw_mask = exact_raw.get("exact_depth_valid_mask")
            if not isinstance(raw_mask, torch.Tensor) or raw_mask.ndim != 4:
                raise ExactDepthFloorTrainerError(
                    "exact-depth perturbation requires a batched depth mask"
                )
            sample_keys = _normalize_sample_keys(
                kwargs.get("pair_key"), int(raw_mask.shape[0])
            )
            occurrence = int(self.step) * int(self.batch_split) + int(
                getattr(self, "_active_microbatch_index", 0)
            )
        condition = ImageConditionedProjFlowMatchingCFGTrainer.get_cond(
            self, cond, **kwargs
        )
        condition = self._apply_ss_image_drop_semantics(condition)
        return self._extend_condition(
            condition,
            exact_raw=exact_raw,
            audit=audit,
            training=True,
            sample_keys=sample_keys,
            occurrence=occurrence,
        )

    def get_inference_cond(self, cond, **kwargs):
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
        exact = _flatten_exact_payload(
            exact_raw, resolution=int(self.models["denoiser"].resolution)
        )
        reference = positive["depth_valid_mask"]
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
                    exact["physical_attribute_valid_mask"], device=reference.device
                ),
                "physical_relation_cfg_mask": torch.zeros_like(
                    exact["physical_attribute_valid_mask"], device=reference.device
                ),
            }
        )
        if tuple(negative_values) != self.models[
            "denoiser"
        ].exact_depth_floor_condition_keys:
            raise ExactDepthFloorTrainerError("negative successor ABI differs")
        if self.models["denoiser"].amodal_completion_spec.enabled:
            (
                _,
                positive_visibility,
                positive_invisibility,
                _,
                _,
            ) = unpack_amodal_ddp_condition(positive)
            if positive_visibility is None or positive_invisibility is None:
                raise ExactDepthFloorTrainerError(
                    "positive amodal DDP carrier is missing"
                )
            negative = pack_amodal_ddp_condition(
                negative_values,
                amodal_visible_token_mask=torch.zeros_like(
                    positive_visibility
                ),
                amodal_invisible_token_mask=torch.zeros_like(
                    positive_invisibility
                ),
            )
        else:
            negative = negative_values
        return {**result, "cond": positive, "neg_cond": negative}

    def training_losses(self, x_0, cond=None, **kwargs):
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        depth_mask = getattr(self, "_last_exact_depth_valid_mask", None)
        floor_mask = getattr(self, "_last_exact_floor_surface_mask", None)
        if isinstance(depth_mask, torch.Tensor):
            status["exact_depth_valid_cell_fraction"] = depth_mask.float().mean()
        if isinstance(floor_mask, torch.Tensor):
            status["floor_surface_cell_fraction"] = floor_mask.float().mean()
        jitter = getattr(self, "_last_exact_depth_position_jitter", None)
        if isinstance(jitter, ExactDepthPositionJitterResult):
            valid_count = jitter.source_valid_mask.float().sum().clamp_min(1.0)
            moved = jitter.source_valid_mask & (
                jitter.source_cell_shift != 0
            ).any(dim=-1)
            two_cell_moved = jitter.source_valid_mask & (
                jitter.source_cell_shift.abs() == 2
            ).any(dim=-1)
            status["exact_depth_perturbation_sample_fraction"] = (
                jitter.applied.float().mean()
            )
            status["exact_depth_perturbation_moved_voxel_fraction"] = (
                moved.float().sum() / valid_count
            )
            status["exact_depth_perturbation_two_cell_move_fraction"] = (
                two_cell_moved.float().sum() / valid_count
            )
            status["exact_depth_perturbation_voxel_drop_fraction"] = (
                jitter.voxel_dropped.float().sum() / valid_count
            )
            status["exact_depth_perturbation_collision_fallback_fraction"] = (
                jitter.collision_fallback.float().sum() / valid_count
            )
            status["exact_depth_perturbation_clipped_fraction"] = (
                jitter.displacement_clipped.float().sum() / valid_count
            )
            status["exact_depth_perturbation_abs_cells"] = (
                jitter.effective_displacement_cells.abs().sum() / valid_count
            )
        for name, value in (
            ("physical_relation_cfg_drop_fraction", getattr(self, "_last_physical_relation_drop", None)),
            ("physical_relation_independent_drop_fraction", getattr(self, "_last_physical_relation_independent_drop", None)),
        ):
            if isinstance(value, torch.Tensor):
                status[name] = value.float().mean()

        gates = self.models["denoiser"].exact_depth_floor_gate_values()
        for family, block_values in gates.items():
            stacked = torch.stack(list(block_values.values()))
            status[f"{family}_gate_mean"] = stacked.mean()
            status[f"{family}_gate_absmax"] = stacked.abs().max()
            for block_index, gate in block_values.items():
                status[f"{family}_gate_block_{block_index:02d}"] = gate
        occupied = []
        occupied_normal = []
        depth_flag = []
        for block in self.models["denoiser"].blocks:
            attention = block.cross_attn
            if attention.occupied_gate is not None:
                occupied.append(attention.occupied_gate.detach().float())
            if attention.occupied_normal_gate is not None:
                occupied_normal.append(
                    attention.occupied_normal_gate.detach().float()
                )
            if attention.depth_gate is not None:
                depth_flag.append(attention.depth_gate.detach().float())
        for family, values in (
            ("depth_flag", depth_flag),
            ("occupied", occupied),
            ("occupied_normal", occupied_normal),
        ):
            if values:
                stacked = torch.stack(values)
                status[f"{family}_gate_mean"] = stacked.mean()
                status[f"{family}_gate_absmax"] = stacked.abs().max()
        return terms, status


__all__ = [
    "ExactDepthPositionJitterResult",
    "ExactDepthFloorSSFlowMatchingCFGTrainer",
    "ExactDepthFloorTrainerError",
    "apply_exact_depth_position_perturbation",
]
