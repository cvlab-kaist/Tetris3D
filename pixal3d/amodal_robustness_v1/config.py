"""Strict configuration contracts for the isolated V1 successor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence


class AmodalRobustnessConfigError(ValueError):
    pass


LEGACY_DEPTH_VISIBILITY_SOURCE = "stage_default_v1"
PROJECTED_DINO_VISIBILITY_SOURCE = "projected_dino_validity_v2"
APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE = (0.10, 0.90)


def _exact_mapping(value: Any, allowed: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AmodalRobustnessConfigError(f"{label} must be a mapping")
    extra = set(value) - allowed
    if extra:
        raise AmodalRobustnessConfigError(
            f"unknown {label} fields: {sorted(extra)}"
        )
    return value


def _probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AmodalRobustnessConfigError(f"{label} must be a probability")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise AmodalRobustnessConfigError(f"{label} must lie in [0,1]")
    return result


def _seed(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**64:
        raise AmodalRobustnessConfigError(f"{label} must be uint64")
    return int(value)


@dataclass(frozen=True)
class DepthPerturbationSpec:
    """SS-only displacement of the depth-embedding band in R16 cell units."""

    enabled: bool = False
    target: str = "ss_depth_embedding_position"
    stddev_cells: float = 0.0
    apply_probability: float = 1.0
    seed: int = 20260818

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, Any]]) -> "DepthPerturbationSpec":
        if value is None:
            return cls()
        row = _exact_mapping(value, set(cls.__dataclass_fields__), "depth_perturbation")
        spec = cls(**row)
        if not isinstance(spec.enabled, bool):
            raise AmodalRobustnessConfigError("depth_perturbation.enabled must be bool")
        if spec.target != "ss_depth_embedding_position":
            raise AmodalRobustnessConfigError("depth perturbation target is fixed")
        if (
            isinstance(spec.stddev_cells, bool)
            or not isinstance(spec.stddev_cells, (int, float))
            or float(spec.stddev_cells) < 0
        ):
            raise AmodalRobustnessConfigError("stddev_cells must be non-negative")
        object.__setattr__(spec, "stddev_cells", float(spec.stddev_cells))
        object.__setattr__(
            spec,
            "apply_probability",
            _probability(spec.apply_probability, "depth apply_probability"),
        )
        object.__setattr__(spec, "seed", _seed(spec.seed, "depth seed"))
        return spec

    @property
    def active(self) -> bool:
        return self.enabled and self.stddev_cells > 0 and self.apply_probability > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SyntheticOcclusionSpec:
    """3D primitive augmentation applied only to the complete-image branch."""

    enabled: bool = False
    probability_given_complete: float = 0.5
    preset: str = "axolotl3d_formula_3dfront_world_v1"
    occluder_count: int = 3
    occluded_fraction_range: Optional[tuple[float, float]] = (
        APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE
    )
    minimum_remaining_fraction: float = 0.10
    minimum_visible_pixels: int = 64
    max_candidates: int = 8
    depth_epsilon_m: float = 1e-6
    seed: int = 20260818

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, Any]]) -> "SyntheticOcclusionSpec":
        if value is None:
            return cls()
        row = dict(_exact_mapping(value, set(cls.__dataclass_fields__), "synthetic_occlusion"))
        fraction_range = row.get("occluded_fraction_range")
        if fraction_range is None:
            row["occluded_fraction_range"] = (
                APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE
            )
        else:
            if not isinstance(fraction_range, Sequence) or len(fraction_range) != 2:
                raise AmodalRobustnessConfigError(
                    "occluded_fraction_range must be [min,max] or legacy null"
                )
            fraction_range = (
                _probability(fraction_range[0], "minimum occluded fraction"),
                _probability(fraction_range[1], "maximum occluded fraction"),
            )
            if fraction_range[0] > fraction_range[1]:
                raise AmodalRobustnessConfigError("occluded fraction range is reversed")
            row["occluded_fraction_range"] = fraction_range
        spec = cls(**row)
        if not isinstance(spec.enabled, bool):
            raise AmodalRobustnessConfigError("synthetic_occlusion.enabled must be bool")
        if spec.preset != "axolotl3d_formula_3dfront_world_v1":
            raise AmodalRobustnessConfigError("unknown synthetic occlusion preset")
        object.__setattr__(
            spec,
            "probability_given_complete",
            _probability(
                spec.probability_given_complete,
                "probability_given_complete",
            ),
        )
        object.__setattr__(
            spec,
            "minimum_remaining_fraction",
            _probability(
                spec.minimum_remaining_fraction,
                "minimum_remaining_fraction",
            ),
        )
        for name in ("occluder_count", "minimum_visible_pixels", "max_candidates"):
            current = getattr(spec, name)
            if isinstance(current, bool) or not isinstance(current, int) or current <= 0:
                raise AmodalRobustnessConfigError(f"{name} must be positive")
        if spec.occluder_count != 3:
            raise AmodalRobustnessConfigError("the V1 paper preset uses exactly 3 occluders")
        if (
            isinstance(spec.depth_epsilon_m, bool)
            or not isinstance(spec.depth_epsilon_m, (int, float))
            or float(spec.depth_epsilon_m) <= 0
        ):
            raise AmodalRobustnessConfigError("depth_epsilon_m must be positive")
        object.__setattr__(spec, "depth_epsilon_m", float(spec.depth_epsilon_m))
        object.__setattr__(spec, "seed", _seed(spec.seed, "synthetic seed"))
        return spec

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AmodalCompletionAttentionSpec:
    """Visible-3D-token KV to invisible-3D-token Q branch policy."""

    enabled: bool = False
    kv_scope: str = "visible"
    block_indices: tuple[int, ...] = ()
    initialization: str = "shape_aware_pretrained_v1"
    initialization_seed: int = 20260818
    visibility_source: str = LEGACY_DEPTH_VISIBILITY_SOURCE
    cfg_dropout_probability: float = 0.0
    visibility_depth_cfg_dropout_probability: float = 0.0

    @classmethod
    def from_mapping(
        cls,
        value: Optional[Mapping[str, Any]],
        *,
        num_blocks: int,
    ) -> "AmodalCompletionAttentionSpec":
        if value is None:
            return cls(enabled=False, block_indices=())
        row = dict(_exact_mapping(value, set(cls.__dataclass_fields__), "amodal_completion_attention"))
        if "block_indices" in row:
            raw = row["block_indices"]
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                raise AmodalRobustnessConfigError("block_indices must be a sequence")
            row["block_indices"] = tuple(raw)
        spec = cls(**row)
        if not isinstance(spec.enabled, bool):
            raise AmodalRobustnessConfigError("attention enabled must be bool")
        if spec.kv_scope not in {"visible", "all"}:
            raise AmodalRobustnessConfigError("kv_scope must be visible or all")
        if spec.initialization != "shape_aware_pretrained_v1":
            raise AmodalRobustnessConfigError("unknown attention initialization")
        if spec.visibility_source not in {
            LEGACY_DEPTH_VISIBILITY_SOURCE,
            PROJECTED_DINO_VISIBILITY_SOURCE,
        }:
            raise AmodalRobustnessConfigError("unknown visibility source")
        indices = tuple(spec.block_indices)
        if spec.enabled and "block_indices" not in row:
            indices = tuple(range(num_blocks))
        if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
            raise AmodalRobustnessConfigError("block indices must be integers")
        if len(set(indices)) != len(indices) or tuple(sorted(indices)) != indices:
            raise AmodalRobustnessConfigError("block indices must be unique and sorted")
        if any(index < 0 or index >= num_blocks for index in indices):
            raise AmodalRobustnessConfigError("block index is outside the denoiser")
        if spec.enabled and not indices:
            raise AmodalRobustnessConfigError("enabled attention needs at least one block")
        if not spec.enabled and indices:
            indices = ()
        object.__setattr__(spec, "block_indices", indices)
        object.__setattr__(
            spec,
            "cfg_dropout_probability",
            _probability(spec.cfg_dropout_probability, "attention CFG probability"),
        )
        object.__setattr__(
            spec,
            "visibility_depth_cfg_dropout_probability",
            _probability(
                spec.visibility_depth_cfg_dropout_probability,
                "visibility-depth CFG probability",
            ),
        )
        object.__setattr__(
            spec,
            "initialization_seed",
            _seed(spec.initialization_seed, "attention initialization seed"),
        )
        if not spec.enabled and (
            spec.cfg_dropout_probability > 0
            or spec.visibility_depth_cfg_dropout_probability > 0
        ):
            raise AmodalRobustnessConfigError(
                "disabled attention cannot own positive CFG dropout"
            )
        return spec

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["block_indices"] = list(self.block_indices)
        return value


__all__ = [
    "APPROVED_SYNTHETIC_OCCLUDED_FRACTION_RANGE",
    "AmodalCompletionAttentionSpec",
    "AmodalRobustnessConfigError",
    "DepthPerturbationSpec",
    "LEGACY_DEPTH_VISIBILITY_SOURCE",
    "PROJECTED_DINO_VISIBILITY_SOURCE",
    "SyntheticOcclusionSpec",
]
