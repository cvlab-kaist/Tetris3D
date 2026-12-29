"""Configuration contract for the exact-depth/floor R16 successor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any, Mapping


class ExactDepthFloorConfigError(ValueError):
    """Raised before model/data construction for an ambiguous V1 recipe."""


def _probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ExactDepthFloorConfigError(f"{label} must be a finite number in [0,1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ExactDepthFloorConfigError(f"{label} must be a finite number in [0,1]")
    return result


def _non_negative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ExactDepthFloorConfigError(f"{label} must be finite and non-negative")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ExactDepthFloorConfigError(f"{label} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class ExactDepthPositionPerturbationSpec:
    """Trainer-only Gaussian noise for the continuous exact-depth position.

    Unlike the legacy inverse-query band jitter, this starts from the exact
    sidecar point.  It moves that point along the stored unit camera ray,
    re-voxelizes it into an adjacent R16 cell when needed, and can independently
    drop depth voxels.  Image/rayfill visibility is never changed.
    """

    schema_version: str = "pixal3d-exact-depth-position-perturbation-v1"
    enabled: bool = False
    stddev_cells: float = 0.0
    apply_probability: float = 1.0
    voxel_drop_probability: float = 0.0
    max_neighbor_shift_cells: int = 2
    seed: int = 20260826

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None
    ) -> "ExactDepthPositionPerturbationSpec":
        row = {} if value is None else dict(value)
        unknown = set(row) - set(cls.__dataclass_fields__)
        if unknown:
            raise ExactDepthFloorConfigError(
                "unknown exact-depth perturbation fields: "
                + ", ".join(sorted(unknown))
            )
        spec = cls(**row)
        if spec.schema_version != cls.schema_version:
            raise ExactDepthFloorConfigError(
                "exact-depth perturbation schema version differs"
            )
        if not isinstance(spec.enabled, bool):
            raise ExactDepthFloorConfigError(
                "exact-depth perturbation enabled must be bool"
            )
        object.__setattr__(
            spec,
            "stddev_cells",
            _non_negative(spec.stddev_cells, "exact-depth perturbation stddev_cells"),
        )
        object.__setattr__(
            spec,
            "apply_probability",
            _probability(
                spec.apply_probability,
                "exact-depth perturbation apply_probability",
            ),
        )
        object.__setattr__(
            spec,
            "voxel_drop_probability",
            _probability(
                spec.voxel_drop_probability,
                "exact-depth perturbation voxel_drop_probability",
            ),
        )
        if (
            isinstance(spec.max_neighbor_shift_cells, bool)
            or not isinstance(spec.max_neighbor_shift_cells, int)
            or spec.max_neighbor_shift_cells not in (1, 2)
        ):
            raise ExactDepthFloorConfigError(
                "exact-depth perturbation max neighbor shift must be 1 or 2"
            )
        if (
            isinstance(spec.seed, bool)
            or not isinstance(spec.seed, int)
            or not 0 <= spec.seed < 2**64
        ):
            raise ExactDepthFloorConfigError(
                "exact-depth perturbation seed must be uint64"
            )
        return spec

    @property
    def active(self) -> bool:
        return (
            self.enabled
            and (
                (
                    self.stddev_cells > 0.0
                    and self.apply_probability > 0.0
                )
                or self.voxel_drop_probability > 0.0
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExactDepthFloorSpec:
    """Scientific switches shared by dataset, trainer, and denoiser.

    The learned topology is fixed even when one of the two new residual
    branches is disabled.  Ablations zero validity masks rather than deleting
    parameters, so native successor checkpoints remain shape-compatible.
    """

    schema_version: str = "pixal3d-exact-depth-floor-spec-v1"
    depth_voxelization_mode: str = "visible_point_nearest_r16_v1"
    use_continuous_depth: bool = True
    use_floor: bool = True
    use_physical_relation: bool = True
    physical_relation_vocab_size: int = 16
    onto_support_id: int = 1
    contact_tolerance_cells: float = 0.5
    penetration_tolerance_cells: float = 0.5
    relation_cfg_dropout_probability: float = 0.05
    initialization_seed: int = 20260819
    floor_normal_merge_policy: str = "floor_priority_v1"

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | None,
        *,
        allow_relation_without_floor: bool = False,
    ) -> "ExactDepthFloorSpec":
        if not isinstance(allow_relation_without_floor, bool):
            raise ExactDepthFloorConfigError(
                "allow_relation_without_floor must be bool"
            )
        row = {} if value is None else dict(value)
        unknown = set(row) - set(cls.__dataclass_fields__)
        if unknown:
            raise ExactDepthFloorConfigError(
                "unknown exact_depth_floor fields: " + ", ".join(sorted(unknown))
            )
        spec = cls(**row)
        if spec.schema_version != cls.schema_version:
            raise ExactDepthFloorConfigError("exact-depth/floor schema version differs")
        if spec.depth_voxelization_mode != "visible_point_nearest_r16_v1":
            raise ExactDepthFloorConfigError("unsupported exact-depth voxelization mode")
        for name in ("use_continuous_depth", "use_floor", "use_physical_relation"):
            if not isinstance(getattr(spec, name), bool):
                raise ExactDepthFloorConfigError(f"{name} must be bool")
        if (
            isinstance(spec.physical_relation_vocab_size, bool)
            or not isinstance(spec.physical_relation_vocab_size, int)
            or spec.physical_relation_vocab_size != 16
        ):
            raise ExactDepthFloorConfigError("V1 physical relation vocabulary is fixed at 16")
        if (
            isinstance(spec.onto_support_id, bool)
            or not isinstance(spec.onto_support_id, int)
            or spec.onto_support_id != 1
        ):
            raise ExactDepthFloorConfigError("V1 ONTO_SUPPORT id is fixed at 1")
        if (
            isinstance(spec.initialization_seed, bool)
            or not isinstance(spec.initialization_seed, int)
            or not 0 <= spec.initialization_seed < 2**64
        ):
            raise ExactDepthFloorConfigError("initialization_seed must be uint64")
        if spec.floor_normal_merge_policy != "floor_priority_v1":
            raise ExactDepthFloorConfigError("unsupported floor-normal merge policy")
        object.__setattr__(
            spec,
            "contact_tolerance_cells",
            _non_negative(spec.contact_tolerance_cells, "contact_tolerance_cells"),
        )
        object.__setattr__(
            spec,
            "penetration_tolerance_cells",
            _non_negative(
                spec.penetration_tolerance_cells,
                "penetration_tolerance_cells",
            ),
        )
        object.__setattr__(
            spec,
            "relation_cfg_dropout_probability",
            _probability(
                spec.relation_cfg_dropout_probability,
                "relation_cfg_dropout_probability",
            ),
        )
        if (
            spec.use_physical_relation
            and not spec.use_floor
            and not allow_relation_without_floor
        ):
            raise ExactDepthFloorConfigError(
                "physical relation requires the analytic floor condition"
            )
        return spec

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "ExactDepthFloorConfigError",
    "ExactDepthFloorSpec",
    "ExactDepthPositionPerturbationSpec",
]
