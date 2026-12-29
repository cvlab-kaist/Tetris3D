"""Successor-only Shape-SLat checkpoint semantic extensions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


_INSTALLED = False


def _amodal_payload_from_model(model: Any) -> dict[str, Any]:
    spec = getattr(model, "amodal_completion_spec", None)
    if spec is None or not callable(getattr(spec, "to_dict", None)):
        raise RuntimeError("successor Shape-SLat model lacks amodal semantics")
    return spec.to_dict()


def _amodal_payload_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    from .config import AmodalCompletionAttentionSpec

    model = config.get("models", {}).get("denoiser")
    if not isinstance(model, Mapping) or not isinstance(model.get("args"), Mapping):
        raise RuntimeError("successor config lacks denoiser arguments")
    args = model["args"]
    return AmodalCompletionAttentionSpec.from_mapping(
        args.get("amodal_completion_attention"),
        num_blocks=int(args["num_blocks"]),
    ).to_dict()


def install_successor_checkpoint_semantics() -> None:
    """Extend checkpoint receipts for the two new SLat model names."""
    global _INSTALLED
    if _INSTALLED:
        return

    from ..modules.slat_surface_field import checkpoint as checkpoint_module
    from ..trainers.flow_matching.mixins import slat_surface_field as mixin_module

    original_live = checkpoint_module.surface_field_model_semantic_topology
    original_config = checkpoint_module.surface_field_model_semantic_topology_from_config
    original_validate = checkpoint_module.validate_surface_field_model_semantic_config

    def live(model: Any) -> dict[str, Any]:
        payload = original_live(model)
        if type(model).__name__ not in {
            "AmodalRobustSLatFlowModel",
            "AmodalRobustElasticSLatFlowModel",
        }:
            return payload
        result = dict(payload)
        result["amodal_completion_attention"] = _amodal_payload_from_model(model)
        return result

    def configured(config: Mapping[str, Any]) -> dict[str, Any]:
        model = config.get("models", {}).get("denoiser")
        name = model.get("name") if isinstance(model, Mapping) else None
        aliases = {
            "AmodalRobustSLatFlowModel": "SLatFlowModel",
            "AmodalRobustElasticSLatFlowModel": "ElasticSLatFlowModel",
        }
        if name not in aliases:
            return original_config(config)
        compatible = deepcopy(dict(config))
        compatible["models"]["denoiser"]["name"] = aliases[name]
        result = dict(original_config(compatible))
        result["model_class"] = name
        result["amodal_completion_attention"] = _amodal_payload_from_config(config)
        return result

    def validated(config: Mapping[str, Any], model: Any):
        from .entrypoint import _is_comob_slat_recipe

        if not _is_comob_slat_recipe(config):
            return original_validate(config, model)
        canonical = configured(config)
        adjusted = deepcopy(dict(config))
        adjusted["models"]["denoiser"]["args"]["use_checkpoint"] = bool(
            model.use_checkpoint
        )
        original_validate(adjusted, model)
        return canonical, checkpoint_module.surface_field_model_semantic_topology_digest(
            canonical
        )

    checkpoint_module.surface_field_model_semantic_topology = live
    checkpoint_module.surface_field_model_semantic_topology_from_config = configured
    checkpoint_module.validate_surface_field_model_semantic_config = validated
    mixin_module.validate_surface_field_model_semantic_config = (
        validated
    )
    _INSTALLED = True


__all__ = ["install_successor_checkpoint_semantics"]
