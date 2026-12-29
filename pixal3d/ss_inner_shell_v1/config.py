"""Typed scientific contract for the SS inner-shell successor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


class SSInnerShellConfigError(ValueError):
    """Raised before data/model construction for an ambiguous shell recipe."""


@dataclass(frozen=True)
class SSInnerShellSpec:
    """Fixed V1 semantics shared by the dataset, trainer, and denoiser."""

    schema_version: str = "pixal3d-ss-inner-shell-spec-v1"
    use_object_inner_shell: bool = True
    use_floor_inner_shell: bool = True
    neighbor_policy: str = "dominant_normal_6_neighbor_xyz_first_tie_v1"
    inside_policy: str = (
        "watertight_source_mesh_strict_center_fixed_ray_unanimity_v1"
    )
    surface_collision_policy: str = "exclude_v1"
    missing_or_open_mesh_policy: str = "surface_only_counted_v1"
    geometry_cfg_coupling_policy: str = (
        "occupancy_drives_flag_normal_inner_relation_cascade_v1"
    )
    initialization_seed: int = 20260831
    mesh_cache_size: int = 128

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None
    ) -> "SSInnerShellSpec":
        row = {} if value is None else dict(value)
        unknown = set(row) - set(cls.__dataclass_fields__)
        if unknown:
            raise SSInnerShellConfigError(
                "unknown SS inner-shell fields: " + ", ".join(sorted(unknown))
            )
        spec = cls(**row)
        if spec.schema_version != cls.schema_version:
            raise SSInnerShellConfigError("SS inner-shell schema version differs")
        for name in ("use_object_inner_shell", "use_floor_inner_shell"):
            if not isinstance(getattr(spec, name), bool):
                raise SSInnerShellConfigError(f"{name} must be bool")
        expected_strings = {
            "neighbor_policy": "dominant_normal_6_neighbor_xyz_first_tie_v1",
            "inside_policy": (
                "watertight_source_mesh_strict_center_fixed_ray_unanimity_v1"
            ),
            "surface_collision_policy": "exclude_v1",
            "missing_or_open_mesh_policy": "surface_only_counted_v1",
            "geometry_cfg_coupling_policy": (
                "occupancy_drives_flag_normal_inner_relation_cascade_v1"
            ),
        }
        for name, expected in expected_strings.items():
            if getattr(spec, name) != expected:
                raise SSInnerShellConfigError(f"unsupported {name}")
        if (
            isinstance(spec.initialization_seed, bool)
            or not isinstance(spec.initialization_seed, int)
            or not 0 <= spec.initialization_seed < 2**64
        ):
            raise SSInnerShellConfigError("initialization_seed must be uint64")
        if (
            isinstance(spec.mesh_cache_size, bool)
            or not isinstance(spec.mesh_cache_size, int)
            or spec.mesh_cache_size <= 0
        ):
            raise SSInnerShellConfigError("mesh_cache_size must be positive")
        return spec

    @property
    def active(self) -> bool:
        return self.use_object_inner_shell or self.use_floor_inner_shell

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = ["SSInnerShellConfigError", "SSInnerShellSpec"]
