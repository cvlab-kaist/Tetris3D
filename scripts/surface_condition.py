from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np


class BatchInferenceError(RuntimeError):
    """Raised when a batch input or generated scene violates the contract."""


def _build_3dfront_nearest_surface_condition(
    prepared,
    dino_provider,
    *,
    device: str,
    exact_config: Mapping[str, Any],
    model,
    nearest_surface_enabled: bool = True,
    floor_z_world: float | None = None,
    relation_by_instance_id: Mapping[int, int | str] | None = None,
    allow_missing_target_mesh: bool = False,
):
    """Build the field-only Stage-1 condition from live 3D-FRONT inputs.

    Positive and negative field descriptors intentionally share identical
    bytes; ``context_surface_cfg_keep`` alone activates them on the positive
    branch.  This matches the training trainer's inference CFG projection.
    """

    import torch

    if not isinstance(nearest_surface_enabled, bool):
        raise TypeError("nearest_surface_enabled must be bool")

    from pixal3d.exact_depth_floor_v1.attention import EXACT_DEPTH_FLOOR_KEYS
    from pixal3d.exact_depth_floor_v1.config import ExactDepthFloorSpec
    from pixal3d.exact_depth_floor_v1.inference import (
        build_exact_depth_floor_inference_field,
    )
    from pixal3d.inference.occluded_amodal import (
        build_occluded_amodal_spatial_condition,
    )
    from pixal3d.modules.spatial_control.condition_builder import (
        build_spatial_control_condition_with_field,
    )
    from pixal3d.modules.spatial_control.config import SpatialControlSpec
    from pixal3d.ss_nearest_surface_field_v1.config import (
        SSNearestSurfaceFieldSpec,
    )
    from pixal3d.ss_nearest_surface_field_v1.geometry import (
        SURFACE_CFG_KEEP_KEY,
        SURFACE_DIRECTION_KEY,
        SURFACE_FIELD_STAT_NAMES,
        SURFACE_NORMAL_KEY,
        SURFACE_USDF_KEY,
    )
    from pixal3d.ss_nearest_surface_field_v1.inference import (
        build_nearest_surface_field_from_world_meshes,
        build_nearest_surface_relation_inference_tensors,
    )

    from scripts.prepared_condition import (
        ExactPreparedCondition,
    )

    target = torch.device(device)
    base = build_occluded_amodal_spatial_condition(prepared, dino_provider, device=device)
    request = prepared.request
    model_args = exact_config["models"]["denoiser"]["args"]
    training_spatial_spec = SpatialControlSpec.from_mapping(model_args["spatial_control"])
    base_cond, base_neg_cond, base_depth_field = build_spatial_control_condition_with_field(
        base.crop_global_native,
        base.projected_features,
        base.geometry,
        depth=None,
        cached_sampled_depth=torch.from_numpy(prepared.cached_sampled_depth).to(target)[None],
        cached_depth_delta_cells=torch.from_numpy(prepared.cached_depth_delta_cells).to(target)[None],
        cached_depth_support_mask=torch.from_numpy(prepared.cached_depth_support_mask).to(target)[None],
        preoccupied_mask=None,
        preoccupied_surface_normal=None,
        global_image_valid_weight=base.cond.get("global_image_valid_weight"),
        image_valid_weight=base.cond.get("image_valid_weight"),
        config=training_spatial_spec,
    )
    base = replace(
        base,
        cond=base_cond,
        neg_cond=base_neg_cond,
        depth_field=base_depth_field,
    )
    exact_spec = ExactDepthFloorSpec.from_mapping(
        model_args["exact_depth_floor"],
        allow_relation_without_floor=True,
    )
    local_to_world = np.ascontiguousarray(
        prepared.geometry.local_to_world.detach().cpu().numpy(),
        dtype=np.float64,
    )
    exact_field = build_exact_depth_floor_inference_field(
        scene_depth=np.ascontiguousarray(request.metric_depth, dtype=np.float32),
        visible_mask=np.ascontiguousarray(
            request.segmentation == request.target_instance_id,
            dtype=np.bool_,
        ),
        intrinsics=np.ascontiguousarray(request.intrinsics, dtype=np.float64),
        cam2world=np.ascontiguousarray(request.cam2world, dtype=np.float64),
        local_to_world=local_to_world,
        physical_relation="none",
        spec=exact_spec,
    )
    field_spec = SSNearestSurfaceFieldSpec.from_mapping(model_args["ss_nearest_surface_field"])
    object_ids = {
        int(mesh.instance_id): f"instance_{int(mesh.instance_id):06d}" for mesh in request.scene_meshes
    }
    context_bottoms = [
        float(np.asarray(mesh.vertices_world)[:, 2].min())
        for mesh in request.scene_meshes
        if int(mesh.instance_id) != int(request.target_instance_id)
    ]
    floor_z = (
        float(floor_z_world)
        if floor_z_world is not None
        else min(context_bottoms)
        if context_bottoms
        else None
    )
    field = build_nearest_surface_field_from_world_meshes(
        spec=field_spec,
        scene_meshes=request.scene_meshes,
        target_instance_id=int(request.target_instance_id),
        object_id_by_instance=object_ids,
        local_to_world=local_to_world,
        floor_z_world=floor_z,
        allow_missing_target_mesh=allow_missing_target_mesh,
    )
    relation_by_object_id = {source_id.split(":", 2)[2]: "none" for source_id in field.source_ids}
    if relation_by_instance_id is not None:
        expected = set(object_ids) - {int(request.target_instance_id)}
        if set(relation_by_instance_id) != expected:
            raise BatchInferenceError("live context/relation inventory differs")
        relation_by_object_id = {
            object_ids[key]: value for key, value in relation_by_instance_id.items()
        }
    relation = build_nearest_surface_relation_inference_tensors(
        field=field,
        relation_by_object_id=relation_by_object_id,
    )
    if not np.array_equal(
        relation["physical_attribute_valid_mask"].reshape(-1),
        field.near_mask,
    ):
        raise BatchInferenceError("nearest relation validity differs from the T-uSDF band")

    token_count = 16**3

    def exact_tensor(name: str, *, trailing: int | None = None):
        value = torch.from_numpy(np.ascontiguousarray(exact_field.tensors[name])).to(target)
        if trailing is None:
            return value.reshape(1, token_count)
        return value.reshape(1, token_count, trailing)

    def field_tensor(value: np.ndarray, trailing: int):
        return (
            torch.from_numpy(np.ascontiguousarray(value))
            .to(target, dtype=torch.float32)
            .reshape(1, token_count, trailing)
        )

    exact_depth = exact_tensor("exact_depth_valid_mask", trailing=1).bool()
    offsets = exact_tensor("surface_offset_cells", trailing=3).float()
    rays = exact_tensor("ray_direction_local", trailing=3).float()
    floor = exact_tensor("floor_surface_mask", trailing=1).bool()
    legacy_geometry_nonzero = (
        bool(base.cond["preoccupied_mask"].any())
        or bool(base.cond["preoccupied_surface_normal"].abs().any())
        or bool(base.cond["occupied_embedding_valid_mask"].any())
        or bool(base.cond["occupied_normal_valid_mask"].any())
    )
    if bool(floor.any()) or legacy_geometry_nonzero:
        raise BatchInferenceError("field-only predecessor unexpectedly carries legacy geometry")
    relation_ids = (
        torch.from_numpy(np.ascontiguousarray(relation["physical_attribute_ids"]))
        .to(target, dtype=torch.int64)
        .reshape(1, token_count)
    )
    relation_valid = (
        torch.from_numpy(np.ascontiguousarray(relation["physical_attribute_valid_mask"]))
        .to(target)
        .reshape(1, token_count, 1)
        .bool()
    )
    active_relation_valid = (
        relation_valid if nearest_surface_enabled else torch.zeros_like(relation_valid)
    )
    field_values = {
        SURFACE_USDF_KEY: field_tensor(field.surface_usdf, 1),
        SURFACE_DIRECTION_KEY: field_tensor(field.surface_direction, 3),
        SURFACE_NORMAL_KEY: field_tensor(field.surface_normal, 3),
    }

    base_order = training_spatial_spec.condition_keys
    positive = dict(base.cond)
    positive["depth_valid_mask"] = exact_depth
    positive = {name: positive[name] for name in base_order}
    successor_positive = {
        "surface_offset_cells": offsets,
        "ray_direction_local": rays,
        "floor_surface_mask": floor,
        "physical_attribute_ids": relation_ids,
        "physical_attribute_valid_mask": active_relation_valid,
        "physical_relation_cfg_mask": active_relation_valid.clone(),
    }
    for name in EXACT_DEPTH_FLOOR_KEYS:
        positive[name] = successor_positive[name]
    positive.update(field_values)
    positive[SURFACE_CFG_KEEP_KEY] = torch.full(
        (1, 1, 1),
        nearest_surface_enabled,
        dtype=torch.bool,
        device=target,
    )

    negative = dict(base.neg_cond)
    negative["depth_valid_mask"] = torch.zeros_like(exact_depth)
    negative = {name: negative[name] for name in base_order}
    successor_negative = {
        "surface_offset_cells": torch.zeros_like(offsets),
        "ray_direction_local": torch.zeros_like(rays),
        "floor_surface_mask": torch.zeros_like(floor),
        "physical_attribute_ids": relation_ids,
        "physical_attribute_valid_mask": torch.zeros_like(relation_valid),
        "physical_relation_cfg_mask": torch.zeros_like(relation_valid),
    }
    for name in EXACT_DEPTH_FLOOR_KEYS:
        negative[name] = successor_negative[name]
    negative.update(field_values)
    negative[SURFACE_CFG_KEEP_KEY] = torch.zeros((1, 1, 1), dtype=torch.bool, device=target)
    expected = tuple(model.nearest_surface_condition_keys)
    if tuple(positive) != expected or tuple(negative) != expected:
        raise BatchInferenceError("3D-FRONT nearest-surface condition key order differs from model")
    statistics = {
        name: int(field.statistics[index]) for index, name in enumerate(SURFACE_FIELD_STAT_NAMES)
    }
    audit = {
        **dict(base.audit),
        "schema_version": "3dfront-nearest-surface-live-condition-v1",
        "condition_key_order": list(positive),
        "negative_condition_key_order": list(negative),
        "exact_depth_valid_cell_count": int(exact_depth.sum()),
        "nearest_surface_active_cell_count": int(field.near_mask.sum()),
        "nearest_surface_floor_winner_count": int(
            np.count_nonzero(field.near_mask & (field.nearest_source_ordinal == -1))
        ),
        "nearest_surface_relation_source_cell_count": int(relation_valid.sum()),
        "nearest_surface_relation_valid_cell_count": int(active_relation_valid.sum()),
        "nearest_surface_relation_source": (
            "explicit-context-relation-plus-analytic-floor-onto-v1"
            if relation_by_instance_id is not None
            else "3dfront-object-none-plus-analytic-floor-onto-v1"
        ),
        "nearest_surface_tau_cells": float(field_spec.tau_cells),
        "nearest_surface_statistics": statistics,
        "nearest_surface_enabled": nearest_surface_enabled,
        "field_cfg_positive_keep": nearest_surface_enabled,
        "field_cfg_negative_keep": False,
        "legacy_preoccupied_geometry": False,
        "legacy_inner_shell": False,
        "floor_z_world": floor_z,
    }
    return ExactPreparedCondition(
        prepared=prepared,
        geometry=base.geometry,
        crop_global_native=base.crop_global_native,
        scene_patch_native=base.scene_patch_native,
        projected_features=base.projected_features,
        cond=positive,
        neg_cond=negative,
        depth_field=base.depth_field,
        exact_field=exact_field,
        audit=audit,
    )
