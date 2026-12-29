"""Typed contract for the isolated SS clearance/material V2 successor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


class SSClearanceMaterialConfigError(ValueError):
    """Raised before construction when a V2 scientific option is ambiguous."""


@dataclass(frozen=True)
class SSClearanceMaterialSpec:
    """Shared training, inference, loss, and visualization semantics."""

    schema_version: str = "pixal3d-ss-clearance-material-spec-v2"
    use_clearance_condition: bool = False
    clearance_band_layers: int = 2
    signed_clearance_clamp_cells: float = 2.0
    r16_coordinate_policy: str = "endpoint_nodes_coord_over_15_v1"
    r64_coordinate_policy: str = "cell_centers_coord_plus_half_over_64_v1"
    full_material_policy: str = (
        "watertight_unanimous_3ray_and_no_closed_cell_triangle_overlap_v1"
    )
    unavailable_source_policy: str = "nearest_unavailable_invalid_v1"
    clearance_cfg_policy: str = "occupancy_bundle_no_independent_draw_v1"
    initialization_seed: int = 20260901
    mesh_cache_size: int = 128

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None
    ) -> "SSClearanceMaterialSpec":
        row = {} if value is None else dict(value)
        unknown = set(row) - set(cls.__dataclass_fields__)
        if unknown:
            raise SSClearanceMaterialConfigError(
                "unknown SS clearance/material fields: "
                + ", ".join(sorted(unknown))
            )
        spec = cls(**row)
        if spec.schema_version != cls.schema_version:
            raise SSClearanceMaterialConfigError(
                "SS clearance/material schema version differs"
            )
        for name in ("use_clearance_condition",):
            if not isinstance(getattr(spec, name), bool):
                raise SSClearanceMaterialConfigError(f"{name} must be bool")
        if (
            isinstance(spec.clearance_band_layers, bool)
            or not isinstance(spec.clearance_band_layers, int)
            or not 1 <= spec.clearance_band_layers <= 2
        ):
            raise SSClearanceMaterialConfigError(
                "clearance_band_layers must be 1 or 2"
            )
        if (
            not isinstance(spec.signed_clearance_clamp_cells, (int, float))
            or isinstance(spec.signed_clearance_clamp_cells, bool)
            or not 0.0 < float(spec.signed_clearance_clamp_cells) <= 8.0
        ):
            raise SSClearanceMaterialConfigError(
                "signed_clearance_clamp_cells must be in (0, 8]"
            )
        expected_strings = {
            "r16_coordinate_policy": "endpoint_nodes_coord_over_15_v1",
            "r64_coordinate_policy": (
                "cell_centers_coord_plus_half_over_64_v1"
            ),
            "full_material_policy": (
                "watertight_unanimous_3ray_and_no_closed_cell_triangle_overlap_v1"
            ),
            "unavailable_source_policy": "nearest_unavailable_invalid_v1",
            "clearance_cfg_policy": (
                "occupancy_bundle_no_independent_draw_v1"
            ),
        }
        for name, expected in expected_strings.items():
            if getattr(spec, name) != expected:
                raise SSClearanceMaterialConfigError(f"unsupported {name}")
        if (
            isinstance(spec.initialization_seed, bool)
            or not isinstance(spec.initialization_seed, int)
            or not 0 <= spec.initialization_seed < 2**64
        ):
            raise SSClearanceMaterialConfigError(
                "initialization_seed must be uint64"
            )
        if (
            isinstance(spec.mesh_cache_size, bool)
            or not isinstance(spec.mesh_cache_size, int)
            or spec.mesh_cache_size <= 0
        ):
            raise SSClearanceMaterialConfigError(
                "mesh_cache_size must be positive"
            )
        return spec

    @property
    def needs_runtime_geometry(self) -> bool:
        """Whether a non-debug training sample needs a V2 geometry query."""
        return self.use_clearance_condition

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "SSClearanceMaterialConfigError",
    "SSClearanceMaterialSpec",
]
