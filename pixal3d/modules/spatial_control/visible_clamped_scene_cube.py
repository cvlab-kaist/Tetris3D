"""Pure visible-support clamping policy for an adaptive scene R16 cube."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION = (
    "crop-frustum-visible-clamped-r16-v3"
)
VISIBLE_CLAMPED_SUPPORT_SET_IDENTITY = "roi-post-filter-support-all-v1"


class VisibleClampedSceneCubeError(ValueError):
    """Fail-closed solver rejection carrying a stable machine-readable code."""

    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = dict(details)


@dataclass(frozen=True)
class VisibleClampedSideRequirements:
    """Side/padding values computed before the desired center is available."""

    roi_side_world: float
    crop_required_side_world: float
    visible_required_side_world: float
    required_side_world: float
    padding_cells: float
    padding_fraction: float
    usable_fraction: float
    padding_world: float
    support_min_scene_axes: np.ndarray
    support_max_scene_axes: np.ndarray


@dataclass(frozen=True)
class VisibleClampedSceneCubeSolution:
    """One deterministic scene-axis cube solution and its audit quantities."""

    roi_side_world: float
    crop_required_side_world: float
    visible_required_side_world: float
    required_side_world: float
    padding_cells: float
    padding_fraction: float
    usable_fraction: float
    padding_world: float
    support_min_scene_axes: np.ndarray
    support_max_scene_axes: np.ndarray
    desired_center_world: np.ndarray
    desired_center_scene_axes: np.ndarray
    center_lower_scene_axes: np.ndarray
    center_upper_scene_axes: np.ndarray
    center_world: np.ndarray
    center_scene_axes: np.ndarray
    center_clamp_delta_world: np.ndarray
    maximum_abs_support_local: float

    def receipt(self) -> Mapping[str, Any]:
        """Return JSON-safe policy values sealed into the parent receipt."""
        return {
            "algorithm": VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION,
            "hard_geometry_support": VISIBLE_CLAMPED_SUPPORT_SET_IDENTITY,
            "roi_side_world": self.roi_side_world,
            "crop_required_side_world": self.crop_required_side_world,
            "visible_required_side_world": self.visible_required_side_world,
            "required_side_world": self.required_side_world,
            "padding_cells": self.padding_cells,
            "padding_fraction": self.padding_fraction,
            "usable_fraction": self.usable_fraction,
            "padding_world": self.padding_world,
            "support_min_scene_axes": self.support_min_scene_axes.tolist(),
            "support_max_scene_axes": self.support_max_scene_axes.tolist(),
            "desired_center_world": self.desired_center_world.tolist(),
            "desired_center_scene_axes": (
                self.desired_center_scene_axes.tolist()
            ),
            "center_lower_scene_axes": self.center_lower_scene_axes.tolist(),
            "center_upper_scene_axes": self.center_upper_scene_axes.tolist(),
            "center_world": self.center_world.tolist(),
            "center_scene_axes": self.center_scene_axes.tolist(),
            "center_clamp_delta_world": self.center_clamp_delta_world.tolist(),
            "maximum_abs_support_local": self.maximum_abs_support_local,
        }


def _positive_finite(value: object, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"{label} must be finite and positive")
    return float(value)


def _nonnegative_finite(value: object, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(f"{label} must be finite and non-negative")
    return float(value)


def _scene_basis(value: object) -> np.ndarray:
    basis = np.asarray(value, dtype=np.float64)
    if basis.shape != (3, 3) or not np.isfinite(basis).all():
        raise ValueError("scene_basis must be finite [3,3]")
    if not np.allclose(basis.T @ basis, np.eye(3), rtol=0.0, atol=1e-7):
        raise ValueError("scene_basis must be orthonormal")
    if not np.isclose(np.linalg.det(basis), 1.0, rtol=0.0, atol=1e-7):
        raise ValueError("scene_basis must be right-handed")
    return basis


def compute_visible_clamped_side_requirements(
    *,
    visible_support_world: object,
    scene_basis: object,
    crop_cross_section_side_world: object,
    roi_side_multiplier: object,
    min_roi_side_world: object,
    max_roi_side_world: object,
    local_grid_resolution: int,
    visible_support_padding_cells: object,
    side_tolerance_world: object,
) -> VisibleClampedSideRequirements:
    support = np.asarray(visible_support_world, dtype=np.float64)
    if (
        support.ndim != 2
        or support.shape[1] != 3
        or len(support) == 0
        or not np.isfinite(support).all()
    ):
        raise VisibleClampedSceneCubeError(
            "empty_or_invalid_visible_support",
            "visible support must be non-empty finite [N,3]",
        )
    basis = _scene_basis(scene_basis)
    if (
        isinstance(local_grid_resolution, bool)
        or not isinstance(local_grid_resolution, int)
        or local_grid_resolution < 2
    ):
        raise ValueError("local_grid_resolution must be an integer >= 2")
    cross_section = _positive_finite(
        crop_cross_section_side_world,
        label="crop_cross_section_side_world",
    )
    multiplier = _positive_finite(
        roi_side_multiplier,
        label="roi_side_multiplier",
    )
    minimum_side = _positive_finite(
        min_roi_side_world,
        label="min_roi_side_world",
    )
    maximum_side = _positive_finite(
        max_roi_side_world,
        label="max_roi_side_world",
    )
    if maximum_side < minimum_side:
        raise ValueError("ROI side limits are reversed")
    padding_cells = _nonnegative_finite(
        visible_support_padding_cells,
        label="visible_support_padding_cells",
    )
    if padding_cells >= (local_grid_resolution - 1) / 2.0:
        raise ValueError(
            "visible_support_padding_cells must be below (R-1)/2"
        )
    side_tolerance = _nonnegative_finite(
        side_tolerance_world,
        label="side_tolerance_world",
    )
    padding_fraction = padding_cells / float(local_grid_resolution - 1)
    usable_fraction = 1.0 - 2.0 * padding_fraction
    support_axes = support @ basis
    support_min = support_axes.min(axis=0)
    support_max = support_axes.max(axis=0)
    visible_extent = support_max - support_min
    visible_required = float(visible_extent.max() / usable_fraction)
    crop_required = cross_section * multiplier
    required_side = max(crop_required, visible_required, minimum_side)
    if required_side > maximum_side + side_tolerance:
        raise VisibleClampedSceneCubeError(
            "required_roi_side_exceeds_maximum",
            "visible/crop support requires a cube larger than the sealed maximum",
            required_side_world=required_side,
            max_roi_side_world=maximum_side,
            side_tolerance_world=side_tolerance,
        )
    return VisibleClampedSideRequirements(
        roi_side_world=required_side,
        crop_required_side_world=crop_required,
        visible_required_side_world=visible_required,
        required_side_world=required_side,
        padding_cells=padding_cells,
        padding_fraction=padding_fraction,
        usable_fraction=usable_fraction,
        padding_world=required_side * padding_fraction,
        support_min_scene_axes=np.ascontiguousarray(support_min),
        support_max_scene_axes=np.ascontiguousarray(support_max),
    )


def solve_visible_clamped_scene_cube(
    *,
    visible_support_world: object,
    scene_basis: object,
    crop_cross_section_side_world: object,
    desired_center_world: object,
    roi_side_multiplier: object,
    min_roi_side_world: object,
    max_roi_side_world: object,
    local_grid_resolution: int,
    visible_support_padding_cells: object,
    side_tolerance_world: object,
    containment_tolerance_world: object,
) -> VisibleClampedSceneCubeSolution:
    """Clamp the desired center into the padded visible-support interval.

    Scene-axis coordinates use ``point_world @ scene_basis``.  The output cube
    retains that basis and therefore converts its center back with
    ``center_scene_axes @ scene_basis.T``.
    """
    support = np.asarray(visible_support_world, dtype=np.float64)
    if (
        support.ndim != 2
        or support.shape[1] != 3
        or len(support) == 0
        or not np.isfinite(support).all()
    ):
        raise VisibleClampedSceneCubeError(
            "empty_or_invalid_visible_support",
            "visible support must be non-empty finite [N,3]",
        )
    basis = _scene_basis(scene_basis)
    desired = np.asarray(desired_center_world, dtype=np.float64)
    if desired.shape != (3,) or not np.isfinite(desired).all():
        raise ValueError("desired_center_world must be finite [3]")
    containment_tolerance = _nonnegative_finite(
        containment_tolerance_world,
        label="containment_tolerance_world",
    )
    requirements = compute_visible_clamped_side_requirements(
        visible_support_world=support,
        scene_basis=basis,
        crop_cross_section_side_world=crop_cross_section_side_world,
        roi_side_multiplier=roi_side_multiplier,
        min_roi_side_world=min_roi_side_world,
        max_roi_side_world=max_roi_side_world,
        local_grid_resolution=local_grid_resolution,
        visible_support_padding_cells=visible_support_padding_cells,
        side_tolerance_world=side_tolerance_world,
    )
    support_axes = support @ basis
    support_min = requirements.support_min_scene_axes
    support_max = requirements.support_max_scene_axes
    side = requirements.roi_side_world
    padding_fraction = requirements.padding_fraction
    padding_world = requirements.padding_world
    center_lower = support_max - side / 2.0 + padding_world
    center_upper = support_min + side / 2.0 - padding_world
    interval_gap = center_lower - center_upper
    if (interval_gap > containment_tolerance).any():
        raise VisibleClampedSceneCubeError(
            "visible_support_center_interval_empty",
            "padded support produced an empty center interval",
            interval_gap_scene_axes=interval_gap.tolist(),
        )
    inverted = center_lower > center_upper
    if inverted.any():
        midpoint = (center_lower + center_upper) / 2.0
        center_lower = np.where(inverted, midpoint, center_lower)
        center_upper = np.where(inverted, midpoint, center_upper)

    desired_axes = desired @ basis
    center_axes = np.clip(desired_axes, center_lower, center_upper)
    center_world = center_axes @ basis.T
    support_local = (support_axes - center_axes[None, :]) / side
    maximum_abs_local = float(np.abs(support_local).max())
    local_tolerance = containment_tolerance / side
    local_limit = 0.5 - padding_fraction + local_tolerance
    hard_outside = (np.abs(support_local) > local_limit).any(axis=1)
    if hard_outside.any():
        raise VisibleClampedSceneCubeError(
            "visible_support_outside_clamped_cube",
            "solver postcondition failed for padded visible support",
            hard_outside_count=int(hard_outside.sum()),
            maximum_abs_support_local=maximum_abs_local,
            local_limit=local_limit,
        )

    return VisibleClampedSceneCubeSolution(
        roi_side_world=side,
        crop_required_side_world=requirements.crop_required_side_world,
        visible_required_side_world=requirements.visible_required_side_world,
        required_side_world=requirements.required_side_world,
        padding_cells=requirements.padding_cells,
        padding_fraction=padding_fraction,
        usable_fraction=requirements.usable_fraction,
        padding_world=padding_world,
        support_min_scene_axes=np.ascontiguousarray(support_min),
        support_max_scene_axes=np.ascontiguousarray(support_max),
        desired_center_world=np.ascontiguousarray(desired),
        desired_center_scene_axes=np.ascontiguousarray(desired_axes),
        center_lower_scene_axes=np.ascontiguousarray(center_lower),
        center_upper_scene_axes=np.ascontiguousarray(center_upper),
        center_world=np.ascontiguousarray(center_world),
        center_scene_axes=np.ascontiguousarray(center_axes),
        center_clamp_delta_world=np.ascontiguousarray(center_world - desired),
        maximum_abs_support_local=maximum_abs_local,
    )


__all__ = [
    "VISIBLE_CLAMPED_SCENE_CUBE_ALGORITHM_VERSION",
    "VISIBLE_CLAMPED_SUPPORT_SET_IDENTITY",
    "VisibleClampedSceneCubeError",
    "VisibleClampedSceneCubeSolution",
    "VisibleClampedSideRequirements",
    "compute_visible_clamped_side_requirements",
    "solve_visible_clamped_scene_cube",
]
