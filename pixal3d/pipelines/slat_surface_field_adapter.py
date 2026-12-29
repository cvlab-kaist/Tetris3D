"""Stage-once Shape-SLat surface-field materialization and sampler adapter."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ..modules import sparse as sp
from ..modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    CFG_IMAGE_ONLY,
    SHAPE_SLAT_FAMILY,
    apply_shape_slat_dropout,
    forced_conditionwise_drop_schedule,
    make_slat_all_condition_negative,
    make_slat_component_mask,
    normalize_cfg_mode,
    normalize_conditionwise_cfg,
    shape_slat_active_groups,
)
from ..modules.slat_surface_field import (
    QueryRuntimeIdentityError,
    SurfaceFieldContractError,
    SurfaceFieldSpec,
    SurfaceInteractionSpec,
    ValidatedSurfaceFieldAudit,
    query_runtime_identity_digest,
    validate_surface_field_audit,
    validate_surface_field_descriptor,
    validate_query_runtime_identity,
)
from ..utils.slat_surface_field_geometry import (
    SurfaceFieldBuildResult,
    SurfaceSourceMesh,
    build_surface_field,
    mesh_source_payload_sha256,
)


class SLatSurfaceFieldStageError(RuntimeError):
    """Raised before sampler entry when a stage field is not immutable/exact."""


@dataclass(frozen=True)
class MaterializedSurfaceFieldStage:
    """One model-facing field object and its frozen stage provenance."""

    stage_id: str
    runtime_grid_resolution: int
    decoder_output_resolution: int
    surface_field: sp.SparseTensor
    coords_payload_sha256: str
    feature_payload_sha256: str
    source_payload_sha256: str
    surface_field_audit: ValidatedSurfaceFieldAudit
    query_runtime_identity_digest: str
    contract_digest: str
    provenance_sha256: str


def _tensor_payload_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(b"|")
    digest.update(",".join(map(str, tensor.shape)).encode("ascii"))
    digest.update(b"|")
    digest.update(
        tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
    )
    return digest.hexdigest()


def _validated_projection_pair(
    projection_condition: Mapping[str, Any],
    *,
    surface_field: sp.SparseTensor,
    require_surface_coordinate_ownership: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the complete direct-adapter ABI before any reconstruction."""
    if not isinstance(projection_condition, Mapping) or tuple(
        projection_condition
    ) != ("cond", "neg_cond"):
        raise SLatSurfaceFieldStageError(
            "projection_condition order must be exactly cond,neg_cond"
        )
    branches: list[dict[str, Any]] = []
    for branch_name in ("cond", "neg_cond"):
        value = projection_condition[branch_name]
        if not isinstance(value, Mapping) or tuple(value) != ("global", "proj"):
            raise SLatSurfaceFieldStageError(
                f"{branch_name} order must be exactly global,proj"
            )
        branch = dict(value)
        global_value = branch["global"]
        proj = branch["proj"]
        if not isinstance(global_value, torch.Tensor):
            raise SLatSurfaceFieldStageError(
                f"{branch_name}.global must be a dense tensor"
            )
        if not torch.is_floating_point(global_value) or not global_value.is_contiguous():
            raise SLatSurfaceFieldStageError(
                f"{branch_name}.global must be contiguous"
            )
        if not isinstance(proj, sp.SparseTensor):
            raise SLatSurfaceFieldStageError(f"{branch_name}.proj must be sparse")
        if (
            proj.feats.ndim != 2
            or not torch.is_floating_point(proj.feats)
            or not proj.feats.is_contiguous()
            or proj.coords.ndim != 2
            or proj.coords.shape[1] != 4
            or proj.coords.dtype != torch.int32
            or not proj.coords.is_contiguous()
            or proj.feats.device != proj.coords.device
        ):
            raise SLatSurfaceFieldStageError(
                f"{branch_name}.proj sparse layout must be contiguous [T,C]/int32 [T,4]"
            )
        branches.append(branch)

    positive, negative = branches
    positive_global = positive["global"]
    negative_global = negative["global"]
    if (
        positive_global.shape != negative_global.shape
        or positive_global.dtype != negative_global.dtype
        or positive_global.device != negative_global.device
    ):
        raise SLatSurfaceFieldStageError(
            "positive/negative global shape,dtype,device must match"
        )
    positive_proj = positive["proj"]
    negative_proj = negative["proj"]
    if (
        positive_proj.feats.shape != negative_proj.feats.shape
        or positive_proj.feats.dtype != negative_proj.feats.dtype
        or positive_proj.feats.device != negative_proj.feats.device
    ):
        raise SLatSurfaceFieldStageError(
            "positive/negative projection shape,dtype,device must match"
        )
    if positive_global.device != positive_proj.device:
        raise SLatSurfaceFieldStageError(
            "dense global and sparse projection devices must match"
        )
    pair_owns_one_coords = (
        positive_proj.coords is negative_proj.coords
        and positive_proj.coords.data_ptr() == negative_proj.coords.data_ptr()
    )
    surface_rows_match = torch.equal(
        positive_proj.coords, surface_field.coords
    )
    surface_owns_same_coords = (
        positive_proj.coords is surface_field.coords
        and positive_proj.coords.data_ptr() == surface_field.coords.data_ptr()
    )
    if (
        not pair_owns_one_coords
        or not surface_rows_match
        or (require_surface_coordinate_ownership and not surface_owns_same_coords)
    ):
        raise SLatSurfaceFieldStageError(
            "positive/negative/surface projection coordinates must share ownership"
        )
    rows = int(surface_field.feats.shape[0])
    if (
        positive_proj.feats.shape[0] != rows
        or surface_field.coords.shape != positive_proj.coords.shape
        or surface_field.device != positive_proj.device
    ):
        raise SLatSurfaceFieldStageError(
            "projection row count/device differs from prepared surface field"
        )

    if positive_proj.feats.dtype != surface_field.feats.dtype:
        positive["proj"] = positive_proj.replace(
            positive_proj.feats.to(
                dtype=surface_field.feats.dtype,
                device=surface_field.device,
            ).contiguous()
        )
        negative["proj"] = negative_proj.replace(
            negative_proj.feats.to(
                dtype=surface_field.feats.dtype,
                device=surface_field.device,
            ).contiguous()
        )
    return positive, negative


def materialize_surface_field_stage(
    *,
    stage_id: str,
    final_coords: torch.Tensor,
    runtime_grid_resolution: int,
    model_nominal_grid_resolution: int,
    model_pe_mode: str,
    dino_projection_grid_resolution: int,
    expected_query_runtime_identity_digest: str,
    decoder_output_resolution: int,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    spec: SurfaceFieldSpec,
    model_device: torch.device | str,
    model_dtype: torch.dtype,
    allow_empty_context: bool = False,
    builder: Callable[..., SurfaceFieldBuildResult] = build_surface_field,
) -> MaterializedSurfaceFieldStage:
    """Call the geometry builder exactly once before a LR or HR sampler stage."""
    if type(allow_empty_context) is not bool:
        raise SLatSurfaceFieldStageError(
            "allow_empty_context must be an exact bool"
        )
    if stage_id not in {"shape_lr", "shape_hr"}:
        raise SLatSurfaceFieldStageError("stage_id must be shape_lr or shape_hr")
    if final_coords.dtype != torch.int32 or final_coords.ndim != 2 or (
        final_coords.shape[1] != 4
    ):
        raise SLatSurfaceFieldStageError(
            "final_coords must be contiguous torch.int32 [T,4]"
        )
    if not final_coords.is_contiguous():
        raise SLatSurfaceFieldStageError("final_coords must be contiguous")
    batch_ids = torch.unique(final_coords[:, 0])
    if batch_ids.numel() != 1 or int(batch_ids[0].item()) != 0:
        raise SLatSurfaceFieldStageError(
            "v1 online builder materializes one target object at a time"
        )
    runtime = int(runtime_grid_resolution)
    nominal = int(model_nominal_grid_resolution)
    dino_resolution = int(dino_projection_grid_resolution)
    spec.validate_runtime_resolution(
        runtime,
        nominal_grid_resolution=nominal,
        pe_mode=str(model_pe_mode),
    )
    if dino_resolution != runtime:
        raise SLatSurfaceFieldStageError(
            "DINO projection R must equal the sparse stage runtime R"
        )
    if int(decoder_output_resolution) != 16 * runtime:
        raise SLatSurfaceFieldStageError(
            "decoder output resolution must equal 16 * runtime R"
        )
    coords_cpu = np.ascontiguousarray(
        final_coords[:, 1:].detach().cpu().numpy(), dtype=np.int32
    ).copy()
    target_transform = np.asarray(target_local_to_world, np.float64).copy()
    staged_sources = tuple(
        SurfaceSourceMesh(
            source_id=source.source_id,
            vertices=np.asarray(source.vertices).copy(),
            faces=np.asarray(source.faces).copy(),
            local_to_world=np.asarray(source.local_to_world).copy(),
        )
        for source in sources
    )
    if not staged_sources and allow_empty_context is not True:
        raise SLatSurfaceFieldStageError(
            "empty source context requires allow_empty_context=true"
        )
    try:
        expected_source_ids = tuple(
            sorted(
                (source.source_id for source in staged_sources),
                key=lambda value: value.encode("utf-8"),
            )
        )
        expected_source_payload = mesh_source_payload_sha256(
            target_id,
            target_transform,
            staged_sources,
        )
    except (AttributeError, TypeError, UnicodeError, ValueError) as exc:
        raise SLatSurfaceFieldStageError(
            "staged source identity/payload cannot be canonicalized"
        ) from exc
    built = builder(
        target_id=target_id,
        target_local_to_world=target_transform,
        sources=staged_sources,
        coords=coords_cpu,
        runtime_grid_resolution=runtime,
        spec=spec,
        allow_empty_context=allow_empty_context,
    )
    try:
        verified_runtime_identity = validate_query_runtime_identity(
            built.query_runtime_identity
        )
        verified_runtime_digest = query_runtime_identity_digest(
            verified_runtime_identity
        )
    except QueryRuntimeIdentityError as exc:
        raise SLatSurfaceFieldStageError(
            f"builder query runtime identity is invalid: {exc}"
        ) from exc
    if (
        built.query_runtime_identity_digest != verified_runtime_digest
        or str(expected_query_runtime_identity_digest) != verified_runtime_digest
    ):
        raise SLatSurfaceFieldStageError(
            "builder query runtime payload/claimed/expected digest differs"
        )
    if built.runtime_grid_resolution != runtime:
        raise SLatSurfaceFieldStageError(
            "builder returned the wrong runtime grid resolution"
        )
    if built.contract_digest != spec.digest_hex:
        raise SLatSurfaceFieldStageError("builder returned the wrong contract digest")
    if (
        not isinstance(built.coords, np.ndarray)
        or built.coords.dtype != np.int32
        or not built.coords.flags.c_contiguous
        or not np.array_equal(built.coords, coords_cpu)
    ):
        raise SLatSurfaceFieldStageError("builder changed sparse row order")
    if built.source_ids != expected_source_ids:
        raise SLatSurfaceFieldStageError(
            "builder source IDs differ from the staged source order"
        )
    if built.source_payload_sha256 != expected_source_payload:
        raise SLatSurfaceFieldStageError(
            "builder source payload digest differs from staged geometry"
        )
    try:
        audit = validate_surface_field_audit(
            source_ids=built.source_ids,
            source_triangle_inventory=built.source_triangle_inventory,
            source_indices=built.source_indices,
            face_indices=built.face_indices,
            nearest_points=built.nearest_points,
            nearest_exists=built.nearest_exists,
            winner_distance2=built.winner_distance2,
            winner_offsets=built.winner_offsets,
            winner_normals=built.winner_normals,
            normal_orientation=spec.normal_orientation,
        )
    except SurfaceFieldContractError as exc:
        raise SLatSurfaceFieldStageError(
            f"builder winner audit is invalid: {exc}"
        ) from exc
    audit_is_empty = len(audit.source_ids) == 0
    if audit_is_empty != (len(staged_sources) == 0):
        raise SLatSurfaceFieldStageError(
            "builder audit empty-context state differs from staged geometry"
        )
    if audit_is_empty and allow_empty_context is not True:
        raise SLatSurfaceFieldStageError(
            "empty builder audit lacks caller authorization"
        )
    staged_by_id = {source.source_id: source for source in staged_sources}
    for inventory in audit.source_triangle_inventory:
        staged_source = staged_by_id[inventory["source_id"]]
        faces = np.asarray(staged_source.faces)
        if faces.ndim != 2 or faces.shape[1:] != (3,) or (
            inventory["total_face_count"] != int(faces.shape[0])
        ):
            raise SLatSurfaceFieldStageError(
                "builder face inventory differs from staged source geometry"
            )
    try:
        validate_surface_field_descriptor(
            coords=built.coords,
            features=built.features,
            runtime_grid_resolution=runtime,
            spec=spec,
            audit=audit,
        )
    except SurfaceFieldContractError as exc:
        raise SLatSurfaceFieldStageError(
            f"builder descriptor is invalid: {exc}"
        ) from exc
    device = torch.device(model_device)
    coords_model = final_coords.to(device=device, non_blocking=False)
    if coords_model.dtype != torch.int32 or not coords_model.is_contiguous():
        raise SLatSurfaceFieldStageError("model-facing coords lost int32 contiguity")
    features_model = torch.from_numpy(built.features.copy()).to(
        device=device,
        dtype=model_dtype,
    ).contiguous()
    features_model.requires_grad_(False)
    field = sp.SparseTensor(feats=features_model, coords=coords_model)
    field._shape = torch.Size([1, features_model.shape[1]])
    coords_hash = _tensor_payload_sha256(coords_model)
    feature_hash = _tensor_payload_sha256(features_model)
    provenance = {
        "stage_id": stage_id,
        "runtime_grid_resolution": runtime,
        "decoder_output_resolution": int(decoder_output_resolution),
        "coords_payload_sha256": coords_hash,
        "feature_payload_sha256": feature_hash,
        "source_payload_sha256": built.source_payload_sha256,
        "surface_field_audit_sha256": audit.payload_sha256,
        "query_runtime_identity_digest": verified_runtime_digest,
        "model_nominal_grid_resolution": nominal,
        "model_pe_mode": str(model_pe_mode),
        "dino_projection_grid_resolution": dino_resolution,
        "contract_digest": built.contract_digest,
    }
    provenance_sha = hashlib.sha256(
        json.dumps(
            provenance,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return MaterializedSurfaceFieldStage(
        stage_id=stage_id,
        runtime_grid_resolution=runtime,
        decoder_output_resolution=int(decoder_output_resolution),
        surface_field=field,
        coords_payload_sha256=coords_hash,
        feature_payload_sha256=feature_hash,
        source_payload_sha256=built.source_payload_sha256,
        surface_field_audit=audit,
        query_runtime_identity_digest=verified_runtime_digest,
        contract_digest=built.contract_digest,
        provenance_sha256=provenance_sha,
    )


def attach_surface_field_to_cfg(
    projection_condition: Mapping[str, Any],
    materialized: MaterializedSurfaceFieldStage,
    *,
    cfg_conditioning_mode: str = CFG_IMAGE_ONLY,
    interaction_spec: SurfaceInteractionSpec | Mapping[str, Any] | None = None,
    interaction_type_ids: torch.Tensor | None = None,
    drop_groups: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Attach one field using either legacy or condition-wise CFG semantics."""
    mode = normalize_cfg_mode(cfg_conditioning_mode)
    if mode == CFG_IMAGE_ONLY and any(
        value is not None
        for value in (interaction_spec, interaction_type_ids, drop_groups)
    ):
        raise SLatSurfaceFieldStageError(
            "image_only does not accept all-condition adapter arguments"
        )
    if mode == CFG_ALL_CONDITIONS and interaction_spec is None:
        raise SLatSurfaceFieldStageError(
            "all_conditions requires an explicit SurfaceInteractionSpec"
        )
    positive, negative = _validated_projection_pair(
        projection_condition,
        surface_field=materialized.surface_field,
        require_surface_coordinate_ownership=(mode == CFG_ALL_CONDITIONS),
    )
    if mode == CFG_IMAGE_ONLY:
        positive["surface_field"] = materialized.surface_field
        negative["surface_field"] = materialized.surface_field
        if positive["surface_field"] is not negative["surface_field"]:
            raise AssertionError("CFG field object identity was not preserved")
    else:
        resolved_interaction = SurfaceInteractionSpec.from_value(
            interaction_spec
        )
        rows = int(materialized.surface_field.feats.shape[0])
        ids = interaction_type_ids
        if ids is None:
            ids = torch.full(
                (rows,),
                int(resolved_interaction.generic_interaction_type_id),
                device=materialized.surface_field.device,
                dtype=torch.int64,
            ).contiguous()
        if (
            not isinstance(ids, torch.Tensor)
            or ids.dtype != torch.int64
            or ids.shape != (rows,)
            or ids.device != materialized.surface_field.device
            or not ids.is_contiguous()
            or (
                ids.numel() > 0
                and (
                    bool((ids < 0).any())
                    or bool(
                        (ids >= resolved_interaction.num_interaction_types).any()
                    )
                )
            )
        ):
            raise SLatSurfaceFieldStageError(
                "interaction_type_ids must be valid contiguous int64 [T]"
            )
        positive = {
            "global": positive["global"],
            "proj": positive["proj"],
            "surface_field": materialized.surface_field,
            "surface_component_valid_mask": make_slat_component_mask(
                materialized.surface_field,
                resolved_interaction,
            ),
            "interaction_type_ids": ids,
        }
        joint_negative = make_slat_all_condition_negative(
            positive, resolved_interaction
        )
        if drop_groups is None:
            negative = joint_negative
        else:
            cfg_spec = normalize_conditionwise_cfg(
                mode=CFG_ALL_CONDITIONS,
                model_family=SHAPE_SLAT_FAMILY,
                p_uncond=0.0,
                independent_probabilities=None,
                active_groups=shape_slat_active_groups(
                    resolved_interaction
                ),
            )
            schedule = forced_conditionwise_drop_schedule(
                cfg_spec,
                batch_size=int(positive["global"].shape[0]),
                drop_groups=drop_groups,
                device=materialized.surface_field.device,
            )
            negative = apply_shape_slat_dropout(
                positive,
                joint_negative,
                schedule,
                resolved_interaction,
            )
        if tuple(positive) != (
            "global",
            "proj",
            "surface_field",
            "surface_component_valid_mask",
            "interaction_type_ids",
        ) or tuple(negative) != tuple(positive):
            raise AssertionError("condition-wise adapter ABI order drifted")
    return {
        "cond": positive,
        "neg_cond": negative,
        "stage_runtime_grid_resolution": materialized.runtime_grid_resolution,
        "surface_field_stage_provenance": materialized,
    }


def sample_shape_surface_field_stage(
    *,
    sampler,
    model,
    noise: sp.SparseTensor,
    projection_condition: Mapping[str, Any],
    sampler_params: Mapping[str, Any],
    stage_id: str,
    runtime_grid_resolution: int,
    dino_projection_grid_resolution: int,
    expected_query_runtime_identity_digest: str,
    decoder_output_resolution: int,
    target_id: str,
    target_local_to_world: np.ndarray,
    sources: Sequence[SurfaceSourceMesh],
    spec: SurfaceFieldSpec,
    allow_empty_context: bool = False,
    builder: Callable[..., SurfaceFieldBuildResult] = build_surface_field,
    interaction_type_ids: torch.Tensor | None = None,
    drop_groups: frozenset[str] | None = None,
):
    """Materialize once, then reuse the same field for every denoising call."""
    materialized = materialize_surface_field_stage(
        stage_id=stage_id,
        final_coords=noise.coords,
        runtime_grid_resolution=runtime_grid_resolution,
        model_nominal_grid_resolution=int(model.resolution),
        model_pe_mode=str(model.pe_mode),
        dino_projection_grid_resolution=dino_projection_grid_resolution,
        expected_query_runtime_identity_digest=(
            expected_query_runtime_identity_digest
        ),
        decoder_output_resolution=decoder_output_resolution,
        target_id=target_id,
        target_local_to_world=target_local_to_world,
        sources=sources,
        spec=spec,
        model_device=noise.device,
        model_dtype=model.dtype,
        allow_empty_context=allow_empty_context,
        builder=builder,
    )
    conditioned = attach_surface_field_to_cfg(
        projection_condition,
        materialized,
        cfg_conditioning_mode=getattr(
            model, "cfg_conditioning_mode", CFG_IMAGE_ONLY
        ),
        interaction_spec=(
            getattr(model, "surface_interaction_spec", None)
            if getattr(model, "cfg_conditioning_mode", CFG_IMAGE_ONLY)
            == CFG_ALL_CONDITIONS
            else None
        ),
        interaction_type_ids=interaction_type_ids,
        drop_groups=drop_groups,
    )
    provenance = conditioned.pop("surface_field_stage_provenance")
    result = sampler.sample(
        model,
        noise,
        **conditioned,
        **dict(sampler_params),
    )
    return result, provenance


__all__ = [
    "MaterializedSurfaceFieldStage",
    "SLatSurfaceFieldStageError",
    "attach_surface_field_to_cfg",
    "materialize_surface_field_stage",
    "sample_shape_surface_field_stage",
]
