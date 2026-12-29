"""Typed contract for the R16 nearest-context-surface SS successor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


WEIGHTED_PROXIMITY_POLICY = (
    "truncated_unsigned_proximity_one_minus_distance_over_tau_v1"
)
UNIT_VECTOR_PROXIMITY_POLICY = "truncated_unsigned_proximity_with_unit_vectors_v1"


class SSNearestSurfaceFieldConfigError(ValueError):
    """Raised before construction when the field semantics are ambiguous."""


@dataclass(frozen=True)
class SSNearestSurfaceFieldSpec:
    """Shared dataset, denoiser, CFG, and visualization semantics."""

    schema_version: str = "pixal3d-ss-nearest-surface-field-spec-v1"
    use_nearest_surface_field: bool = True
    use_legacy_preoccupied_geometry: bool = True
    use_legacy_inner_shell: bool = True
    use_nearest_surface_relation: bool = False
    relation_source_policy: str = "nearest_surface_winner_within_tau_v1"
    simulation_relation_mapping_policy: str = (
        "stacking_piled_support_onto_containing_contain_"
        "leaning_lean_touching_contact_v1"
    )
    include_analytic_floor: bool = True
    tau_cells: float = 2.0
    r16_coordinate_policy: str = "endpoint_nodes_coord_over_15_v1"
    distance_policy: str = (
        "truncated_unsigned_proximity_one_minus_distance_over_tau_v1"
    )
    direction_policy: str = "query_to_nearest_surface_v1"
    object_normal_policy: str = "raw_winding_triangle_normal_v1"
    floor_normal_policy: str = "analytic_oriented_world_positive_z_v1"
    cutoff_policy: str = "distance_equal_tau_active_greater_tau_zero_v1"
    tie_policy: str = "distance2_inventory_order_original_face_index_v1"
    cfg_policy: str = "occupancy_bundle_projection_then_keep_v1"
    cfg_dropout_probability: float = 0.05
    unavailable_source_policy: str = "drop_bad_source_keep_sample_counted_v1"
    field_hidden_channels: int = 256
    initialization_seed: int = 20260901
    mesh_cache_size: int = 128
    field_cache_size: int = 128

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None
    ) -> "SSNearestSurfaceFieldSpec":
        row = {} if value is None else dict(value)
        unknown = set(row) - set(cls.__dataclass_fields__)
        if unknown:
            raise SSNearestSurfaceFieldConfigError(
                "unknown SS nearest-surface fields: "
                + ", ".join(sorted(unknown))
            )
        spec = cls(**row)
        if spec.schema_version != cls.schema_version:
            raise SSNearestSurfaceFieldConfigError(
                "SS nearest-surface schema version differs"
            )
        for name in (
            "use_nearest_surface_field",
            "use_legacy_preoccupied_geometry",
            "use_legacy_inner_shell",
            "use_nearest_surface_relation",
            "include_analytic_floor",
        ):
            if not isinstance(getattr(spec, name), bool):
                raise SSNearestSurfaceFieldConfigError(f"{name} must be bool")
        if (
            spec.use_nearest_surface_relation
            and spec.use_legacy_preoccupied_geometry
        ):
            raise SSNearestSurfaceFieldConfigError(
                "nearest-surface relation cannot share the legacy "
                "preoccupied relation producer"
            )
        if (
            spec.use_nearest_surface_relation
            and not spec.use_nearest_surface_field
        ):
            raise SSNearestSurfaceFieldConfigError(
                "nearest-surface relation requires the nearest-surface field"
            )
        if (
            isinstance(spec.tau_cells, bool)
            or not isinstance(spec.tau_cells, (int, float))
            or not 0.0 < float(spec.tau_cells) <= 2.0
        ):
            raise SSNearestSurfaceFieldConfigError(
                "tau_cells must be in (0, 2] for the exact bounded backend"
            )
        expected_strings = {
            "r16_coordinate_policy": "endpoint_nodes_coord_over_15_v1",
            "direction_policy": "query_to_nearest_surface_v1",
            "object_normal_policy": "raw_winding_triangle_normal_v1",
            "floor_normal_policy": "analytic_oriented_world_positive_z_v1",
            "cutoff_policy": (
                "distance_equal_tau_active_greater_tau_zero_v1"
            ),
            "tie_policy": (
                "distance2_inventory_order_original_face_index_v1"
            ),
            "unavailable_source_policy": (
                "drop_bad_source_keep_sample_counted_v1"
            ),
            "relation_source_policy": (
                "nearest_surface_winner_within_tau_v1"
            ),
            "simulation_relation_mapping_policy": (
                "stacking_piled_support_onto_containing_contain_"
                "leaning_lean_touching_contact_v1"
            ),
        }
        for name, expected in expected_strings.items():
            if getattr(spec, name) != expected:
                raise SSNearestSurfaceFieldConfigError(f"unsupported {name}")
        if spec.distance_policy not in {
            "truncated_unsigned_distance_over_tau_v1",
            WEIGHTED_PROXIMITY_POLICY,
            UNIT_VECTOR_PROXIMITY_POLICY,
        }:
            raise SSNearestSurfaceFieldConfigError(
                "unsupported distance_policy"
            )
        if spec.cfg_policy not in {
            "occupancy_bundle_projection_then_keep_v1",
            "independent_nearest_surface_projection_then_keep_v1",
        }:
            raise SSNearestSurfaceFieldConfigError("unsupported cfg_policy")
        if (
            isinstance(spec.cfg_dropout_probability, bool)
            or not isinstance(spec.cfg_dropout_probability, (int, float))
            or not 0.0 <= float(spec.cfg_dropout_probability) <= 1.0
        ):
            raise SSNearestSurfaceFieldConfigError(
                "cfg_dropout_probability must lie in [0,1]"
            )
        if (
            isinstance(spec.field_hidden_channels, bool)
            or not isinstance(spec.field_hidden_channels, int)
            or spec.field_hidden_channels <= 0
            or spec.field_hidden_channels % 4 != 0
        ):
            raise SSNearestSurfaceFieldConfigError(
                "field_hidden_channels must be positive and divisible by 4"
            )
        if (
            isinstance(spec.initialization_seed, bool)
            or not isinstance(spec.initialization_seed, int)
            or not 0 <= spec.initialization_seed < 2**64
        ):
            raise SSNearestSurfaceFieldConfigError(
                "initialization_seed must be uint64"
            )
        for name in ("mesh_cache_size", "field_cache_size"):
            value = getattr(spec, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise SSNearestSurfaceFieldConfigError(f"{name} must be positive")
        return spec

    @property
    def active(self) -> bool:
        return self.use_nearest_surface_field

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "SSNearestSurfaceFieldConfigError",
    "SSNearestSurfaceFieldSpec",
]
