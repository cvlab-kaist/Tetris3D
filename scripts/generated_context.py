from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from tetris3d.contract import SUPPORT_INSTANCE


def build_generated_field(
    meshes, target_instance, matrix, config, relation_by_instance, *, floor_z_world=None
):
    from pixal3d.ss_nearest_surface_field_v1.config import SSNearestSurfaceFieldSpec
    from pixal3d.ss_nearest_surface_field_v1.inference import (
        build_nearest_surface_field_from_world_meshes,
        build_nearest_surface_relation_inference_tensors,
    )

    spec = SSNearestSurfaceFieldSpec.from_mapping(
        config["models"]["denoiser"]["args"]["ss_nearest_surface_field"]
    )
    mapping = {m.instance_id: f"generated_{m.instance_id:03d}" for m in meshes}
    if (SUPPORT_INSTANCE in mapping) == (floor_z_world is not None):
        raise ValueError("Use exactly one support geometry, either a plane or a quad")
    field = build_nearest_surface_field_from_world_meshes(
        spec=spec,
        scene_meshes=meshes,
        target_instance_id=target_instance,
        object_id_by_instance=mapping,
        local_to_world=matrix,
        floor_z_world=floor_z_world,
        allow_missing_target_mesh=True,
    )
    relation = build_nearest_surface_relation_inference_tensors(
        field=field,
        relation_by_object_id={
            value: relation_by_instance[key] for key, value in mapping.items()
        },
    )
    if floor_z_world is not None:
        # The training helper labels all analytic floor hits as onto. Honor the input plan.
        floor = field.near_mask & (field.nearest_source_ordinal == -1)
        relation["physical_attribute_ids"].reshape(-1)[floor] = relation_by_instance[SUPPORT_INSTANCE]
    return field, relation


def attach_generated_field(condition, field, relation, context_receipts):
    """Replace only field evidence; preserve full-model topology/CFG contracts."""
    import torch
    from pixal3d.ss_nearest_surface_field_v1.geometry import SURFACE_FIELD_STAT_NAMES

    positive, negative = dict(condition.cond), dict(condition.neg_cond)
    device = positive["context_surface_usdf"].device
    for name, value, width in (
        ("context_surface_usdf", field.surface_usdf, 1),
        ("context_surface_direction", field.surface_direction, 3),
        ("context_surface_normal", field.surface_normal, 3),
    ):
        tensor = torch.from_numpy(value.copy()).reshape(1, 4096, width).to(device)
        positive[name] = negative[name] = tensor
    ids = torch.from_numpy(relation["physical_attribute_ids"].copy()).reshape(1, 4096).to(device)
    valid = (
        torch.from_numpy(relation["physical_attribute_valid_mask"].copy())
        .reshape(1, 4096, 1)
        .to(device)
    )
    positive["physical_attribute_ids"] = negative["physical_attribute_ids"] = ids
    positive["physical_attribute_valid_mask"] = valid
    positive["physical_relation_cfg_mask"] = valid.clone()
    negative["physical_attribute_valid_mask"] = torch.zeros_like(valid)
    negative["physical_relation_cfg_mask"] = torch.zeros_like(valid)
    assert positive["context_surface_cfg_keep"].all() and not negative["context_surface_cfg_keep"].any()
    assert tuple(positive) == tuple(condition.cond) and tuple(negative) == tuple(condition.neg_cond)
    support = context_receipts[0]
    if support["instance_id"] != SUPPORT_INSTANCE:
        raise ValueError("Expected support as the first context")
    floor_ordinal = -1 if support["extent"] == "infinite" else 0
    floor_count = int((field.near_mask & (field.nearest_source_ordinal == floor_ordinal)).sum())
    winner_counts = {
        source: int((field.near_mask & (field.nearest_source_ordinal == ordinal)).sum())
        for ordinal, source in enumerate(field.source_ids)
    }
    audit = {
        **condition.audit,
        "context_policy": "support_plus_previous_generated_decimated",
        "context_receipts": context_receipts,
        "floor_z_world": support["floor_z_world"],
        "floor_extent": support["extent"],
        "nearest_surface_active_cell_count": int(field.near_mask.sum()),
        "nearest_surface_floor_winner_count": floor_count,
        "nearest_surface_mesh_winner_counts": winner_counts,
        "nearest_surface_onto_cell_count": int(((ids == 1) & valid.squeeze(-1)).sum()),
        "nearest_surface_relation_source_cell_count": int(valid.sum()),
        "nearest_surface_relation_valid_cell_count": int(valid.sum()),
        "nearest_surface_statistics": dict(zip(SURFACE_FIELD_STAT_NAMES, map(int, field.statistics))),
    }
    return replace(condition, cond=positive, neg_cond=negative, audit=audit)


def publish_prefix_scene(completed: list[dict], path: Path) -> None:
    """Publish even the one-object prefix; the shared composer requires two."""
    from pixal3d.inference.multi_object import compose_glb_scenes

    if not completed:
        raise ValueError("cannot publish an empty generated prefix")
    temporary = path.with_name(path.stem + ".partial.glb")
    if len(completed) == 1:
        shutil.copyfile(completed[0]["decimated_world"], temporary)
    else:
        compose_glb_scenes([(r["object_id"], Path(r["decimated_world"])) for r in completed], temporary)
    temporary.replace(path)
