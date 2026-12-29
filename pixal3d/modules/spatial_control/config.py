"""Canonical configuration contracts for depth/ray/occupancy spatial control."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping, Optional

from ..conditionwise_cfg import CFG_ALL_CONDITIONS, CFG_IMAGE_ONLY, normalize_cfg_mode


SPATIAL_CONTROL_MODE = "spatial_control"
SPATIAL_CONDITION_KEYS = (
    "global",
    "proj",
    "depth_valid_mask",
    "ray_valid_mask",
    "preoccupied_mask",
    "preoccupied_surface_normal",
)
MASKED_SPATIAL_CONDITION_KEYS = SPATIAL_CONDITION_KEYS + (
    "image_valid_weight",
)
MASKED_SPATIAL_CONDITION_KEYS_V2 = MASKED_SPATIAL_CONDITION_KEYS
DUAL_MASKED_SPATIAL_CONDITION_KEYS = (
    "global",
    "global_image_valid_weight",
    *SPATIAL_CONDITION_KEYS[1:],
    "image_valid_weight",
)
ALL_SPATIAL_CONDITION_KEYS = (
    "global",
    "proj",
    "depth_valid_mask",
    "ray_valid_mask",
    "preoccupied_mask",
    "occupied_embedding_valid_mask",
    "preoccupied_surface_normal",
    "occupied_normal_valid_mask",
)
ALL_MASKED_SPATIAL_CONDITION_KEYS = ALL_SPATIAL_CONDITION_KEYS + (
    "image_valid_weight",
)
ALL_DUAL_MASKED_SPATIAL_CONDITION_KEYS = (
    "global",
    "global_image_valid_weight",
    *ALL_SPATIAL_CONDITION_KEYS[1:],
    "image_valid_weight",
)
OCCLUSION_NULL_CAPABILITIES = {
    "none",
    "masked_null_mix_v2",
    "masked_null_mix_v3",
}
OCCLUSION_FEATURE_MODES = {"off", "masked_null_mix"}


def _plain(value: Any) -> Any:
    """Return a recursively copied built-in representation for stable comparison."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return copy.deepcopy(value)


@dataclass(frozen=True)
class SpatialControlSpec:
    """Canonical controls for depth, optional rayfill, and occupancy fields."""

    depth_band_radius: int = 1
    use_occupancy: bool = True
    depth_feature_mode: str = "dino"
    use_rayfill: bool = False
    use_depth: bool = True
    occlusion_null_capability: str = "none"
    occlusion_feature_mode: str = "off"
    cfg_conditioning_mode: str = CFG_IMAGE_ONLY

    @classmethod
    def from_mapping(
        cls,
        value: Optional[Mapping[str, Any]],
    ) -> "SpatialControlSpec":
        value = {} if value is None else dict(value)
        unknown = set(value) - {
            "depth_band_radius",
            "use_occupancy",
            "depth_feature_mode",
            "use_rayfill",
            "use_depth",
            "occlusion_null_capability",
            "occlusion_feature_mode",
            "cfg_conditioning_mode",
        }
        if unknown:
            raise ValueError(
                "Unknown spatial_control fields: " + ", ".join(sorted(unknown))
            )

        radius = value.get("depth_band_radius", 1)
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
            raise ValueError("depth_band_radius must be a non-negative integer")

        use_occupancy = value.get("use_occupancy", True)
        if not isinstance(use_occupancy, bool):
            raise ValueError("use_occupancy must be a bool")

        depth_feature_mode = value.get("depth_feature_mode", "dino")
        if (
            not isinstance(depth_feature_mode, str)
            or depth_feature_mode not in {"dino", "embedding"}
        ):
            raise ValueError(
                "depth_feature_mode must be 'dino' or 'embedding'"
            )
        use_rayfill = value.get("use_rayfill", False)
        if not isinstance(use_rayfill, bool):
            raise ValueError("use_rayfill must be a bool")
        use_depth = value.get("use_depth", True)
        if not isinstance(use_depth, bool):
            raise ValueError("use_depth must be a bool")
        if use_depth and depth_feature_mode == "dino" and use_rayfill:
            raise ValueError(
                "depth_feature_mode='dino' cannot be combined with "
                "use_rayfill=True because it duplicates the same mapped DINO field"
            )
        occlusion_null_capability = value.get(
            "occlusion_null_capability", "none"
        )
        if (
            not isinstance(occlusion_null_capability, str)
            or occlusion_null_capability not in OCCLUSION_NULL_CAPABILITIES
        ):
            raise ValueError(
                "occlusion_null_capability must be 'none', "
                "'masked_null_mix_v2', or 'masked_null_mix_v3'"
            )
        occlusion_feature_mode = value.get("occlusion_feature_mode", "off")
        if (
            not isinstance(occlusion_feature_mode, str)
            or occlusion_feature_mode not in OCCLUSION_FEATURE_MODES
        ):
            raise ValueError(
                "occlusion_feature_mode must be 'off' or 'masked_null_mix'"
            )
        if (
            occlusion_feature_mode == "masked_null_mix"
            and occlusion_null_capability
            not in {"masked_null_mix_v2", "masked_null_mix_v3"}
        ):
            raise ValueError(
                "occlusion_feature_mode='masked_null_mix' requires "
                "occlusion_null_capability='masked_null_mix_v2|v3'"
            )
        if occlusion_feature_mode == "masked_null_mix" and not use_rayfill:
            raise ValueError(
                "occlusion_feature_mode='masked_null_mix' requires "
                "use_rayfill=True"
            )
        cfg_conditioning_mode = normalize_cfg_mode(
            value.get("cfg_conditioning_mode")
        )
        return cls(
            depth_band_radius=radius,
            use_occupancy=use_occupancy,
            depth_feature_mode=depth_feature_mode,
            use_rayfill=use_rayfill,
            use_depth=use_depth,
            occlusion_null_capability=occlusion_null_capability,
            occlusion_feature_mode=occlusion_feature_mode,
            cfg_conditioning_mode=cfg_conditioning_mode,
        )

    @property
    def condition_keys(self) -> tuple[str, ...]:
        """Return the exact condition ABI owned by this checkpoint topology."""
        if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS:
            if self.occlusion_null_capability == "masked_null_mix_v2":
                return ALL_MASKED_SPATIAL_CONDITION_KEYS
            if self.occlusion_null_capability == "masked_null_mix_v3":
                return ALL_DUAL_MASKED_SPATIAL_CONDITION_KEYS
            return ALL_SPATIAL_CONDITION_KEYS
        if self.occlusion_null_capability == "masked_null_mix_v2":
            return MASKED_SPATIAL_CONDITION_KEYS
        if self.occlusion_null_capability == "masked_null_mix_v3":
            return DUAL_MASKED_SPATIAL_CONDITION_KEYS
        return SPATIAL_CONDITION_KEYS

    def to_dict(self) -> dict[str, Any]:
        result = {
            "depth_band_radius": self.depth_band_radius,
            "depth_feature_mode": self.depth_feature_mode,
            "use_rayfill": self.use_rayfill,
            "use_depth": self.use_depth,
            "use_occupancy": self.use_occupancy,
        }
        if self.occlusion_null_capability != "none":
            result["occlusion_null_capability"] = self.occlusion_null_capability
            result["occlusion_feature_mode"] = self.occlusion_feature_mode
        if self.cfg_conditioning_mode != CFG_IMAGE_ONLY:
            result["cfg_conditioning_mode"] = self.cfg_conditioning_mode
        return result


@dataclass(frozen=True)
class ConditioningSpec:
    """Normalized canonical trainer-side conditioning configuration."""

    image_attn_mode: str
    spatial_control: SpatialControlSpec
    image_cond_model: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_attn_mode": self.image_attn_mode,
            "spatial_control": self.spatial_control.to_dict(),
            "image_cond_model": _plain(self.image_cond_model),
        }

    def trainer_image_cond_model(self) -> dict[str, Any]:
        result = _plain(self.image_cond_model)
        result["image_attn_mode"] = self.image_attn_mode
        return result


@dataclass(frozen=True)
class ProjectionFinetunePolicy:
    """Typed policy that prevents accidental checkpoint topology repair.

    ``topology_migration_mode`` is deliberately independent from the legacy
    projection import.  A trained spatial checkpoint may add occupancy
    parameters without pretending to be a released ``proj`` checkpoint.
    """

    mode: str = "strict"
    source_image_attn_mode: Optional[str] = None
    topology_migration_mode: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "projection": {
                "mode": self.mode,
                "source_image_attn_mode": self.source_image_attn_mode,
            },
            "topology_migration": {
                "mode": self.topology_migration_mode,
            },
        }


def _normalize_image_cond_model(
    value: Mapping[str, Any],
    expected_mode: str,
) -> dict[str, Any]:
    result = _plain(value)
    if not isinstance(result, dict):
        raise ValueError("image_cond_model must be a mapping")
    if not isinstance(result.get("name"), str) or not result["name"]:
        raise ValueError("image_cond_model.name must be a non-empty string")
    if not isinstance(result.get("args", {}), dict):
        raise ValueError("image_cond_model.args must be a mapping")

    duplicate_mode = result.pop("image_attn_mode", None)
    args_mode = result["args"].pop("image_attn_mode", None)
    for location, mode in (
        ("image_cond_model.image_attn_mode", duplicate_mode),
        ("image_cond_model.args.image_attn_mode", args_mode),
    ):
        if mode is not None and mode != expected_mode:
            raise ValueError(
                f"{location}={mode!r} conflicts with canonical "
                f"image_attn_mode={expected_mode!r}"
            )
    result.setdefault("args", {})
    return result


def resolve_conditioning_spec(value: Mapping[str, Any]) -> ConditioningSpec:
    """Normalize the single canonical `trainer.args.conditioning` block."""
    if not isinstance(value, Mapping):
        raise ValueError("conditioning must be a mapping")
    unknown = set(value) - {
        "image_attn_mode",
        "spatial_control",
        "image_cond_model",
    }
    if unknown:
        raise ValueError("Unknown conditioning fields: " + ", ".join(sorted(unknown)))

    mode = value.get("image_attn_mode")
    if mode != SPATIAL_CONTROL_MODE:
        raise ValueError(
            "The canonical conditioning block currently supports only "
            f"image_attn_mode={SPATIAL_CONTROL_MODE!r}; got {mode!r}"
        )
    if "image_cond_model" not in value:
        raise ValueError("conditioning.image_cond_model is required")

    spatial = SpatialControlSpec.from_mapping(value.get("spatial_control"))
    image_cond_model = _normalize_image_cond_model(
        value["image_cond_model"], expected_mode=mode
    )
    return ConditioningSpec(
        image_attn_mode=mode,
        spatial_control=spatial,
        image_cond_model=image_cond_model,
    )


def normalize_projection_finetune_policy(
    value: Optional[Mapping[str, Any]],
) -> ProjectionFinetunePolicy:
    """Normalize the fail-closed spatial finetune policy."""
    if value is None:
        return ProjectionFinetunePolicy()
    if not isinstance(value, Mapping):
        raise ValueError("finetune_policy must be a mapping")

    structured = "projection" in value or "topology_migration" in value
    if structured:
        unknown_root = set(value) - {"projection", "topology_migration"}
        if unknown_root:
            raise ValueError(
                "Unknown finetune policy fields: "
                + ", ".join(sorted(unknown_root))
            )
        projection = value.get("projection", {})
        topology_migration = value.get("topology_migration", {})
    else:
        projection = value
        topology_migration = {}
    if not isinstance(projection, Mapping):
        raise ValueError("finetune_policy.projection must be a mapping")
    unknown = set(projection) - {"mode", "source_image_attn_mode"}
    if unknown:
        raise ValueError(
            "Unknown projection finetune policy fields: "
            + ", ".join(sorted(unknown))
        )

    mode = projection.get("mode", "strict")
    source_mode = projection.get("source_image_attn_mode")
    if mode not in {"strict", "legacy_proj_to_spatial"}:
        raise ValueError(
            "finetune_policy.projection.mode must be 'strict' or "
            "'legacy_proj_to_spatial'"
        )
    if mode == "strict" and source_mode is not None:
        raise ValueError("strict projection policy must not declare a source mode")
    if mode == "legacy_proj_to_spatial" and source_mode != "proj":
        raise ValueError(
            "legacy_proj_to_spatial requires source_image_attn_mode='proj'"
        )

    if not isinstance(topology_migration, Mapping):
        raise ValueError("finetune_policy.topology_migration must be a mapping")
    unknown_topology = set(topology_migration) - {"mode"}
    if unknown_topology:
        raise ValueError(
            "Unknown topology migration fields: "
            + ", ".join(sorted(unknown_topology))
        )
    topology_mode = topology_migration.get("mode", "none")
    if topology_mode not in {
        "none",
        "spatial_add_occupancy_v1",
        "spatial_add_occlusion_null_mix_v2",
    }:
        raise ValueError(
            "finetune_policy.topology_migration.mode must be 'none', "
            "'spatial_add_occupancy_v1', or "
            "'spatial_add_occlusion_null_mix_v2'"
        )
    if topology_mode != "none" and mode != "strict":
        raise ValueError(
            f"{topology_mode} requires projection.mode='strict'; "
            "its source must already be a spatial-control checkpoint"
        )
    return ProjectionFinetunePolicy(
        mode=mode,
        source_image_attn_mode=source_mode,
        topology_migration_mode=topology_mode,
    )


def resolve_and_inject_training_conditioning(
    config: MutableMapping[str, Any],
) -> Optional[ConditioningSpec]:
    """Resolve canonical conditioning before CUDA model construction.

    Legacy recipes without `trainer.args.conditioning` are returned untouched.
    User-authored duplicate fields are checked before derived values are injected.
    """
    trainer = config.get("trainer")
    if not isinstance(trainer, MutableMapping):
        return None
    trainer_args = trainer.get("args")
    if not isinstance(trainer_args, MutableMapping):
        return None
    canonical = trainer_args.get("conditioning")
    if canonical is None:
        return None

    spec = resolve_conditioning_spec(canonical)
    models = config.get("models")
    if not isinstance(models, MutableMapping) or "denoiser" not in models:
        raise ValueError("Spatial conditioning requires models.denoiser")
    denoiser = models["denoiser"]
    if not isinstance(denoiser, MutableMapping):
        raise ValueError("models.denoiser must be a mapping")
    denoiser_args = denoiser.setdefault("args", {})
    if not isinstance(denoiser_args, MutableMapping):
        raise ValueError("models.denoiser.args must be a mapping")

    duplicate_mode = denoiser_args.get("image_attn_mode")
    if duplicate_mode is not None and duplicate_mode != spec.image_attn_mode:
        raise ValueError(
            "models.denoiser.args.image_attn_mode conflicts with canonical "
            "trainer.args.conditioning"
        )
    if "spatial_control" in denoiser_args:
        duplicate_spatial = SpatialControlSpec.from_mapping(
            denoiser_args["spatial_control"]
        )
        if duplicate_spatial != spec.spatial_control:
            raise ValueError(
                "models.denoiser.args.spatial_control conflicts with canonical "
                "trainer.args.conditioning"
            )

    duplicate_conditioner = trainer_args.get("image_cond_model")
    if duplicate_conditioner is not None:
        normalized_duplicate = _normalize_image_cond_model(
            duplicate_conditioner, expected_mode=spec.image_attn_mode
        )
        if normalized_duplicate != spec.image_cond_model:
            raise ValueError(
                "trainer.args.image_cond_model conflicts with canonical "
                "trainer.args.conditioning.image_cond_model"
            )

    denoiser_args["image_attn_mode"] = spec.image_attn_mode
    denoiser_args["spatial_control"] = spec.spatial_control.to_dict()
    trainer_args["image_cond_model"] = spec.trainer_image_cond_model()
    return spec
