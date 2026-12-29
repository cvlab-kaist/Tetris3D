"""CPU-only route gate for complete/partial fixed-R16 inference.

The four routes intentionally separate raw scaffold construction from a
precomputed scaffold.  This module validates presence/absence and audit-bundle
shape before a route-specific image/geometry builder may touch CUDA.  Numeric
array validation remains owned by the existing content-bound inference APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np


ROUTE_SCHEMA = "fixed-grid-complete-partial-inference-route-v2"
ROUTES = (
    "raw_complete",
    "raw_partial",
    "precomputed_complete",
    "precomputed_partial",
)
CAMERA_AUDIT_KEYS = {
    "metric_planar_z_depth",
    "intrinsics_K",
    "cam2world",
}
MESH_AUDIT_KEYS = {
    "per_object_world_meshes",
    "instance_mesh_ids",
}
_COMMON_REQUIRED = {
    "scene_rgb",
    "owner_raster",
    "target_instance_id",
    "instance_inventory",
}
_RAW_GEOMETRY_REQUIRED = {
    "metric_planar_z_depth",
    "intrinsics_K",
    "cam2world",
    "per_object_world_meshes",
    "instance_mesh_ids",
}
_ALLOWED_INPUT_KEYS = (
    _COMMON_REQUIRED
    | _RAW_GEOMETRY_REQUIRED
    | {
        "amodal_alpha",
        "amodal_rgba",
        "sealed_r16_scaffold",
        "camera_audit_bundle",
        "mesh_audit_bundle",
    }
)


class CompletePartialInferenceRouteError(ValueError):
    """Raised when an inference request mixes incompatible route inputs."""


@dataclass(frozen=True, slots=True)
class PreparedCompletePartialInferenceRoute:
    """Typed, immutable hand-off to a route-specific inference builder.

    ``builder_inputs`` is deliberately capability-reducing: a partial request
    can contain ``amodal_alpha`` but can never contain ``amodal_rgba``.  A
    caller-owned source image may still exist outside this object, but model
    code receives only this sanitized boundary rather than the raw request.
    """

    schema_version: str
    route: str
    appearance_variant: str
    amodal_rgb_policy: str
    scaffold_source: str
    camera_audit_enabled: bool
    mesh_audit_enabled: bool
    amodal_alpha_audit_enabled: bool
    builder_inputs: Mapping[str, object]


def _owned_read_only_alpha(amodal_alpha: object) -> np.ndarray:
    """Normalize a partial-route alpha plane at the model capability boundary."""
    value = np.asarray(amodal_alpha)
    if value.dtype != np.uint8 or value.ndim != 2:
        raise CompletePartialInferenceRouteError(
            "amodal alpha must be an HxW uint8 array"
        )
    alpha = np.array(value, dtype=np.uint8, copy=True, order="C")
    alpha.setflags(write=False)
    return alpha


def amodal_alpha_from_rgba(amodal_rgba: object) -> np.ndarray:
    """Copy only alpha from an RGBA image for a partial-route request.

    The returned array owns its storage and is read-only.  Therefore differing
    amodal RGB values with the same alpha produce byte-identical partial input,
    and no view into the discarded RGB channels survives this conversion.
    """
    value = np.asarray(amodal_rgba)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 4:
        raise CompletePartialInferenceRouteError(
            "amodal RGBA must be an HxWx4 uint8 array"
        )
    return _owned_read_only_alpha(value[..., 3])


def _present(inputs: Mapping[str, object], name: str) -> bool:
    return name in inputs and inputs[name] is not None


def _require(inputs: Mapping[str, object], names: set[str], route: str) -> None:
    missing = sorted(name for name in names if not _present(inputs, name))
    if missing:
        raise CompletePartialInferenceRouteError(
            f"{route} is missing required inputs: {missing}"
        )


def _forbid(inputs: Mapping[str, object], names: set[str], route: str) -> None:
    supplied = sorted(name for name in names if _present(inputs, name))
    if supplied:
        raise CompletePartialInferenceRouteError(
            f"{route} forbids inputs: {supplied}"
        )


def _validate_optional_bundle(
    inputs: Mapping[str, object],
    *,
    name: str,
    exact_keys: set[str],
) -> bool:
    if not _present(inputs, name):
        return False
    bundle = inputs[name]
    if (
        not isinstance(bundle, Mapping)
        or set(bundle) != exact_keys
        or any(value is None for value in bundle.values())
    ):
        raise CompletePartialInferenceRouteError(
            f"{name} must contain exactly {sorted(exact_keys)} with no nulls"
        )
    return True


def validate_complete_partial_inference_route(
    route: str,
    inputs: Mapping[str, object],
) -> PreparedCompletePartialInferenceRoute:
    if route not in ROUTES:
        raise CompletePartialInferenceRouteError(
            f"route must be one of {list(ROUTES)}"
        )
    if not isinstance(inputs, Mapping):
        raise CompletePartialInferenceRouteError("inputs must be a mapping")
    unknown = sorted(set(inputs) - _ALLOWED_INPUT_KEYS)
    if unknown:
        raise CompletePartialInferenceRouteError(
            f"unknown inference inputs: {unknown}"
        )
    _require(inputs, _COMMON_REQUIRED, route)

    is_raw = route.startswith("raw_")
    is_complete = route.endswith("_complete")
    expected_policy = "model_composite" if is_complete else "alpha_only"

    if is_complete:
        _require(inputs, {"amodal_rgba"}, route)
        _forbid(inputs, {"amodal_alpha"}, route)
    else:
        if is_raw:
            _require(inputs, {"amodal_alpha"}, route)
        _forbid(inputs, {"amodal_rgba"}, route)

    if is_raw:
        _require(inputs, _RAW_GEOMETRY_REQUIRED, route)
        _forbid(
            inputs,
            {
                "sealed_r16_scaffold",
                "camera_audit_bundle",
                "mesh_audit_bundle",
            },
            route,
        )
        camera_audit = False
        mesh_audit = False
        scaffold_source = "raw_recompute"
    else:
        _require(inputs, {"sealed_r16_scaffold"}, route)
        _forbid(inputs, _RAW_GEOMETRY_REQUIRED, route)
        camera_audit = _validate_optional_bundle(
            inputs,
            name="camera_audit_bundle",
            exact_keys=CAMERA_AUDIT_KEYS,
        )
        mesh_audit = _validate_optional_bundle(
            inputs,
            name="mesh_audit_bundle",
            exact_keys=MESH_AUDIT_KEYS,
        )
        scaffold_source = "sealed_precomputed"

    alpha_audit = (
        not is_complete
        and not is_raw
        and _present(inputs, "amodal_alpha")
    )
    normalized_alpha = None
    if not is_complete and _present(inputs, "amodal_alpha"):
        normalized_alpha = _owned_read_only_alpha(inputs["amodal_alpha"])

    audit_only = {"camera_audit_bundle", "mesh_audit_bundle"}
    if alpha_audit:
        audit_only.add("amodal_alpha")
    sanitized = {
        key: value
        for key, value in inputs.items()
        if key not in audit_only
    }
    if normalized_alpha is not None and not alpha_audit:
        sanitized["amodal_alpha"] = normalized_alpha
    if not is_complete and "amodal_rgba" in sanitized:
        raise CompletePartialInferenceRouteError(
            "partial builder inputs cannot carry amodal RGB"
        )
    return PreparedCompletePartialInferenceRoute(
        schema_version=ROUTE_SCHEMA,
        route=route,
        appearance_variant="complete" if is_complete else "partial",
        amodal_rgb_policy=expected_policy,
        scaffold_source=scaffold_source,
        camera_audit_enabled=camera_audit,
        mesh_audit_enabled=mesh_audit,
        amodal_alpha_audit_enabled=alpha_audit,
        builder_inputs=MappingProxyType(sanitized),
    )


__all__ = [
    "CAMERA_AUDIT_KEYS",
    "CompletePartialInferenceRouteError",
    "MESH_AUDIT_KEYS",
    "PreparedCompletePartialInferenceRoute",
    "ROUTES",
    "ROUTE_SCHEMA",
    "amodal_alpha_from_rgba",
    "validate_complete_partial_inference_route",
]
