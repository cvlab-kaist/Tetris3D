from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping


class CompleteSceneInferenceError(RuntimeError):
    """Raised when a scene/primitive contract cannot be reproduced exactly."""


def _validate_training_config(config: Mapping[str, Any], *, inference_mode: str) -> None:
    """Fail before CUDA when checkpoint topology and input mode disagree."""

    from scripts import ss_sampling as ss5

    model = config.get("models", {}).get("denoiser", {})
    model_args = model.get("args", {})
    spatial = model_args.get("spatial_control", {})
    exact = model_args.get("exact_depth_floor", {})
    attention = model_args.get("amodal_completion_attention", {})
    dataset = config.get("dataset", {})
    child = dataset.get("args", {}).get("child_args", {})
    trainer_args = config.get("trainer", {}).get("args", {})
    semantics = trainer_args.get("cfg_conditioning_semantics", {})
    field_only = model.get("name") == "SSNearestSurfaceFieldOnlySparseStructureFlowModel"
    if inference_mode == "complete_stage1" or field_only:
        if model.get("name") != "SSNearestSurfaceFieldOnlySparseStructureFlowModel":
            ss5._validate_config(config)
            return
        natural = inference_mode == "natural_stage2"
        expected_spatial = {
            "depth_band_radius": 0,
            "depth_feature_mode": "embedding",
            "use_rayfill": True,
            "use_depth": True,
            "use_occupancy": False,
            "occlusion_null_capability": "masked_null_mix_v3",
            "occlusion_feature_mode": "masked_null_mix" if natural else "off",
            "cfg_conditioning_mode": "all_conditions",
        }
        field = model_args.get("ss_nearest_surface_field")
        interaction_enabled = (
            field.get("use_nearest_surface_field") if isinstance(field, Mapping) else None
        )
        if spatial != expected_spatial:
            raise CompleteSceneInferenceError("field-only checkpoint spatial-control topology differs")
        if (
            exact.get("use_continuous_depth") is not True
            or exact.get("use_floor") is not False
            or not isinstance(interaction_enabled, bool)
            or exact.get("use_physical_relation") is not interaction_enabled
        ):
            raise CompleteSceneInferenceError("field-only exact-depth/relation topology differs")
        if (
            not isinstance(field, Mapping)
            or field != child.get("ss_nearest_surface_field")
            or field != trainer_args.get("ss_nearest_surface_field")
            or field.get("use_nearest_surface_relation") is not interaction_enabled
            or (not interaction_enabled and field.get("include_analytic_floor") is not False)
            or field.get("use_legacy_preoccupied_geometry") is not False
            or field.get("use_legacy_inner_shell") is not False
        ):
            raise CompleteSceneInferenceError("field-only model/dataset/trainer field specs differ")
        if (
            dataset.get("name") != "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset"
            or child.get("condition_image_mode") != ("partial" if natural else "complete")
            or child.get("input_variant_recipe")
            != ("stage2_25_25_50" if natural else "stage1_complete")
            or child.get("synthetic_occlusion", {}).get("enabled") is not natural
            or not isinstance(attention.get("enabled"), bool)
            or (not natural and attention.get("enabled") is not False)
            or trainer_args.get("cfg_conditioning_mode") != "all_conditions"
        ):
            raise CompleteSceneInferenceError(
                "checkpoint does not match the requested field-only input recipe"
            )
        if natural and (
            semantics.get("image_drop_behavior") != "unconditional_no_occlusion"
            or (
                attention["enabled"]
                and (
                    attention.get("block_indices") != list(range(int(model_args.get("num_blocks", -1))))
                    or attention.get("visibility_source") != "projected_dino_validity_v2"
                    or attention.get("kv_scope") != "visible"
                )
            )
            or (not attention["enabled"] and attention.get("block_indices") != [])
        ):
            raise CompleteSceneInferenceError("field-only Stage-2 attention/CFG semantics differ")
        return
    expected_spatial = {
        "depth_band_radius": 0,
        "depth_feature_mode": "embedding",
        "use_rayfill": True,
        "use_depth": True,
        "use_occupancy": True,
        "occlusion_null_capability": "masked_null_mix_v3",
        "occlusion_feature_mode": "masked_null_mix",
        "cfg_conditioning_mode": "all_conditions",
    }
    model_name = model.get("name")
    supported_models = {
        "ExactDepthFloorSparseStructureFlowModel",
        "SSInnerShellExactDepthFloorSparseStructureFlowModel",
        "SSClearanceMaterialSparseStructureFlowModel",
    }
    if model_name not in supported_models or spatial != expected_spatial:
        raise CompleteSceneInferenceError("checkpoint is not the Stage-2 masked-null exact SS topology")
    if not all(
        exact.get(name) is True
        for name in ("use_continuous_depth", "use_floor", "use_physical_relation")
    ):
        raise CompleteSceneInferenceError("Stage-2 exact/floor suite is incomplete")
    num_blocks = int(model_args.get("num_blocks", -1))
    if (
        attention.get("enabled") is not True
        or attention.get("block_indices") != list(range(num_blocks))
        or attention.get("visibility_source") != "projected_dino_validity_v2"
        or attention.get("kv_scope") != "visible"
    ):
        raise CompleteSceneInferenceError("Stage-2 visible-to-invisible attention topology differs")
    expected_dataset = {
        "ExactDepthFloorSparseStructureFlowModel": ("ComobMultiCorpusExactDepthSparseStructureDataset"),
        "SSInnerShellExactDepthFloorSparseStructureFlowModel": (
            "ComobMultiCorpusInnerShellExactDepthSparseStructureDataset"
        ),
        "SSClearanceMaterialSparseStructureFlowModel": (
            "ComobMultiCorpusClearanceMaterialSparseStructureDataset"
        ),
    }[model_name]
    if (
        dataset.get("name") != expected_dataset
        or child.get("condition_image_mode") != "partial"
        or child.get("input_variant_recipe") != "stage2_25_25_50"
        or child.get("synthetic_occlusion", {}).get("enabled") is not True
    ):
        raise CompleteSceneInferenceError("checkpoint is not the Stage-2 dataset recipe")
    if model_name in {
        "SSInnerShellExactDepthFloorSparseStructureFlowModel",
        "SSClearanceMaterialSparseStructureFlowModel",
    }:
        shell = model_args.get("ss_inner_shell")
        if (
            not isinstance(shell, Mapping)
            or shell != child.get("ss_inner_shell")
            or shell != trainer_args.get("ss_inner_shell")
            or shell.get("use_object_inner_shell") is not True
            or shell.get("use_floor_inner_shell") is not True
        ):
            raise CompleteSceneInferenceError(
                "checkpoint inner-shell model/dataset/trainer specs differ"
            )
    if model_name == "SSClearanceMaterialSparseStructureFlowModel":
        clearance = model_args.get("ss_clearance_material")
        if (
            not isinstance(clearance, Mapping)
            or clearance != child.get("ss_clearance_material")
            or clearance != trainer_args.get("ss_clearance_material")
            or clearance.get("use_clearance_condition") is not True
        ):
            raise CompleteSceneInferenceError("checkpoint clearance model/dataset/trainer specs differ")
    if (
        trainer_args.get("cfg_conditioning_mode") != "all_conditions"
        or semantics.get("image_drop_behavior") != "unconditional_no_occlusion"
    ):
        raise CompleteSceneInferenceError("Stage-2 CFG semantics differ")


def _attach_stage2_amodal_roles(condition, model):
    """Apply the trainer's projected-DINO Q/KV roles to inference CFG.

    Positive roles are exactly ``projected_dino_token_roles(image_valid_weight,
    ray_valid_mask)``.  The unconditional branch has no image, occlusion-null
    mix, or completion roles, matching ``unconditional_no_occlusion``.
    """

    import torch
    from pixal3d.amodal_robustness_v1.attention import (
        pack_amodal_ddp_condition,
        projected_dino_token_roles,
    )
    from pixal3d.amodal_robustness_v1.cfg_semantics import (
        suppress_ss_occlusion_for_absent_image,
    )

    if not model.amodal_completion_spec.enabled:
        spatial = getattr(model, "spatial_control_spec", None)
        if (
            getattr(spatial, "occlusion_feature_mode", None) != "masked_null_mix"
            or getattr(spatial, "cfg_conditioning_mode", None) != "all_conditions"
        ):
            return condition
        reference = condition.neg_cond["global"]
        negative = suppress_ss_occlusion_for_absent_image(
            condition.neg_cond,
            torch.ones(reference.shape[0], dtype=torch.bool, device=reference.device),
        )
        return replace(
            condition,
            neg_cond=negative,
            audit={
                **dict(condition.audit),
                "amodal_attention_enabled": False,
                "negative_occlusion_policy": "unconditional_no_occlusion",
            },
        )
    positive_values = dict(condition.cond)
    visible, invisible = projected_dino_token_roles(
        positive_values["image_valid_weight"],
        active_mask=positive_values["ray_valid_mask"],
    )
    positive = pack_amodal_ddp_condition(
        positive_values,
        amodal_visible_token_mask=visible,
        amodal_invisible_token_mask=invisible,
    )
    negative_values = suppress_ss_occlusion_for_absent_image(
        condition.neg_cond,
        torch.ones(visible.shape[0], dtype=torch.bool, device=visible.device),
    )
    negative = pack_amodal_ddp_condition(
        negative_values,
        amodal_visible_token_mask=torch.zeros_like(visible),
        amodal_invisible_token_mask=torch.zeros_like(invisible),
    )
    audit = {
        **dict(condition.audit),
        "amodal_attention_role_source": "projected_dino_validity_v2",
        "amodal_visible_kv_count": int(visible.sum()),
        "amodal_invisible_query_count": int(invisible.sum()),
        "amodal_inactive_count": int((~(visible | invisible)).sum()),
        "negative_amodal_roles": "empty-unconditional-no-occlusion-v1",
    }
    return replace(condition, cond=positive, neg_cond=negative, audit=audit)


def _move_condition(condition, device: str):
    """Move model tensors while preserving optional amodal carrier sentinels."""

    import torch

    def move(value):
        return value.detach().to(device) if isinstance(value, torch.Tensor) else value

    return replace(
        condition,
        geometry=None,
        crop_global_native=None,
        scene_patch_native=None,
        projected_features=None,
        cond={name: move(value) for name, value in condition.cond.items()},
        neg_cond={name: move(value) for name, value in condition.neg_cond.items()},
        depth_field=None,
        exact_field=None,
    )


def _sample_ss(
    condition,
    *,
    model,
    decoder,
    conditioner,
    device: str,
    seed: int,
    sampler,
    torch,
    verified_material_mask_r64=None,
    hard_filter_verified_material: bool = False,
):
    """Alternate DINO and SS residency without changing any CFG tensor."""

    from pixal3d.inference.generation import (
        generate_sparse_structure,
        make_dense_ss_noise,
    )

    from scripts import ss_sampling as ss5

    condition = _move_condition(condition, "cpu")
    ss5._offload_conditioner(conditioner, torch)
    activated = False
    try:
        ss5._activate_sampler(model, decoder, device, torch)
        activated = True
        condition = _move_condition(condition, device)
        noise = make_dense_ss_noise(seed=seed, device=device)
        generation = generate_sparse_structure(
            condition,
            ss_model=model,
            ss_decoder=decoder,
            initial_noise=noise,
            sampler_params=sampler,
            verified_material_mask_r64=verified_material_mask_r64,
            hard_filter_verified_material=hard_filter_verified_material,
        )
        del noise
    finally:
        if activated:
            ss5._offload_sampler(model, decoder, torch)
        ss5._activate_conditioner(conditioner, torch)
    return generation, condition
