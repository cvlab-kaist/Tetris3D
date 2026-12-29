"""Causal image/mask contracts for occluded-image amodal SS conditioning.

This module is intentionally CPU-only.  It owns the byte-level boundary between
raw scene pixels and the uint8 DINO inputs used by both training and live
inference; model code receives only its outputs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .adaptive_scene_conditioning_contract import canonical_json_sha256
from .scene_roi_image_preprocessing import (
    _cached_sampling_grid,
    warp_scene_roi_rgb8,
)


OCCLUDED_AMODAL_CONTRACT_VERSION = "occluded-amodal-visible-only-dual-null-v3"
MASK_WARP_VERSION = "occluded-amodal-cpu-visible-only-warp-v2"
R16_BOUNDARY_ALGORITHM = "r16-open-interior-v1"
PAIR_KEY_SCHEMA = "scene-us-object-us-view4-v1"
PAIR_KEY_SEPARATOR = "\x1f"
PREFLIGHT_SCORE_DOMAIN = b"occluded-amodal-preflight-v1\0"
NEUTRAL_RGB8 = (124, 116, 104)
BACKGROUND_RGB8 = (0, 0, 0)
DINO_PATCH_SIZE = 16
MIN_TARGET_VISIBLE_SUPPORT = 64
R16_INTERIOR_MARGIN = 1e-4
CROP_MARGIN_FRACTION_PER_SIDE = 0.10
CROP_OUTPUT_SIZE = 512


class OccludedAmodalConditioningError(ValueError):
    """Stable failure for one malformed role, warp, or R16 boundary input."""


@dataclass(frozen=True)
class PixelRoles:
    """Exhaustive source-pixel roles; only ``ignore`` reaches the model path."""

    target_visible: np.ndarray
    background: np.ndarray
    ignore: np.ndarray
    unknown_labels: tuple[int, ...]
    unknown_pixel_count: int


@dataclass(frozen=True)
class WarpedOcclusionImage:
    """One canonical uint8 image and its distinct categorical/support audits."""

    rgb8: np.ndarray
    warped_segmentation: np.ndarray
    ignore_resample_support: np.ndarray
    target_visible: np.ndarray
    background: np.ndarray
    ignore: np.ndarray


@dataclass(frozen=True)
class OccludedDinoInputs:
    """The differently sized crop/global and scene/rayfill DINO inputs."""

    crop: WarpedOcclusionImage
    scene: WarpedOcclusionImage
    crop_affine: np.ndarray
    scene_affine: np.ndarray


@dataclass(frozen=True)
class R16BoundaryAudit:
    """Strict-open R16 containment result shared by pair and voxel audits."""

    accepted: bool
    max_abs_local: float
    vertex_count: int
    accepted_count: int
    boundary_contact_count: int
    outside_count: int
    algorithm: str = R16_BOUNDARY_ALGORITHM

    @property
    def stable_reason(self) -> str | None:
        if self.outside_count:
            return "visible_cube_target_outside"
        if self.boundary_contact_count:
            return "visible_cube_target_boundary_contact"
        return None


def _integer_ids(values: Iterable[int], *, name: str) -> tuple[int, ...]:
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise OccludedAmodalConditioningError(f"{name} must contain integers")
        integer = int(value)
        if integer <= 0:
            raise OccludedAmodalConditioningError(
                f"{name} must contain only nonzero positive IDs"
            )
        result.append(integer)
    if len(result) != len(set(result)):
        raise OccludedAmodalConditioningError(f"{name} contains duplicate IDs")
    return tuple(sorted(result))


def derive_pixel_roles(
    segmentation: np.ndarray,
    *,
    target_instance_id: int,
    instance_inventory: Iterable[int],
    void_ids: Iterable[int] = (),
    live_unknown_as_ignore: bool = False,
    minimum_visible_support: int = MIN_TARGET_VISIBLE_SUPPORT,
) -> PixelRoles:
    """Validate an integer owner raster and derive its three exhaustive roles.

    Declared training void IDs are separate from the known object inventory.
    Unknown nonzero labels fail closed unless the live-inference policy is
    explicitly selected; they are never interpreted as background.
    """
    labels = np.asarray(segmentation)
    if labels.ndim != 2 or labels.dtype.kind not in "iu" or labels.dtype.kind == "b":
        raise OccludedAmodalConditioningError(
            "segmentation must be a two-dimensional integer raster"
        )
    if isinstance(target_instance_id, (bool, np.bool_)) or not isinstance(
        target_instance_id, (int, np.integer)
    ):
        raise OccludedAmodalConditioningError("target_instance_id must be an integer")
    target = int(target_instance_id)
    if target <= 0:
        raise OccludedAmodalConditioningError("target_instance_id must be nonzero")
    if (
        isinstance(minimum_visible_support, bool)
        or not isinstance(minimum_visible_support, int)
        or minimum_visible_support <= 0
    ):
        raise OccludedAmodalConditioningError(
            "minimum_visible_support must be a positive integer"
        )
    if not isinstance(live_unknown_as_ignore, bool):
        raise OccludedAmodalConditioningError(
            "live_unknown_as_ignore must be a bool"
        )

    inventory = _integer_ids(instance_inventory, name="instance_inventory")
    void = _integer_ids(void_ids, name="void_ids")
    if target not in inventory:
        raise OccludedAmodalConditioningError(
            "target_instance_id is absent from instance_inventory"
        )
    overlap = set(inventory).intersection(void)
    if overlap:
        raise OccludedAmodalConditioningError(
            "void_ids must be disjoint from the known instance inventory"
        )

    unique = np.unique(labels)
    if unique.size and int(unique[-1]) > 2 ** 53:
        raise OccludedAmodalConditioningError(
            "segmentation IDs exceed exact float64 nearest-warp range"
        )
    declared = {0, *inventory, *void}
    unknown = tuple(int(value) for value in unique if int(value) not in declared)
    if unknown and not live_unknown_as_ignore:
        raise OccludedAmodalConditioningError(
            "sealed segmentation contains undeclared nonzero labels: "
            + ", ".join(str(value) for value in unknown)
        )

    target_visible = np.ascontiguousarray(labels == target)
    visible_count = int(target_visible.sum())
    if visible_count < minimum_visible_support:
        raise OccludedAmodalConditioningError(
            "insufficient_target_visible_support: "
            f"{visible_count} < {minimum_visible_support}"
        )
    background = np.ascontiguousarray(labels == 0)
    ignore = np.ascontiguousarray(~(target_visible | background))
    if bool((target_visible & background).any()) or bool(
        (target_visible & ignore).any()
    ) or bool((background & ignore).any()):
        raise RuntimeError("pixel role partition is not disjoint")
    if not bool((target_visible | background | ignore).all()):
        raise RuntimeError("pixel role partition is not exhaustive")
    unknown_pixel_count = int(np.isin(labels, np.asarray(unknown)).sum()) if unknown else 0
    return PixelRoles(
        target_visible=target_visible,
        background=background,
        ignore=ignore,
        unknown_labels=unknown,
        unknown_pixel_count=unknown_pixel_count,
    )


def owner_raster_from_per_object_masks(
    per_object_masks: Mapping[int, np.ndarray],
    *,
    complete_instance_inventory: Iterable[int],
    background_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert complete, disjoint per-object bool masks to one owner raster."""
    if not isinstance(per_object_masks, Mapping) or not per_object_masks:
        raise OccludedAmodalConditioningError(
            "per_object_masks must be a non-empty mapping"
        )
    inventory = _integer_ids(
        complete_instance_inventory,
        name="complete_instance_inventory",
    )
    if set(per_object_masks) != set(inventory):
        raise OccludedAmodalConditioningError(
            "per-object masks must exactly match the complete inventory"
        )
    shape = None
    owner = None
    for instance_id in inventory:
        mask = np.asarray(per_object_masks[instance_id])
        if mask.ndim != 2 or mask.dtype != np.bool_:
            raise OccludedAmodalConditioningError(
                "per-object masks must be bool [H,W]"
            )
        if shape is None:
            shape = mask.shape
            owner = np.zeros(shape, dtype=np.int64)
        elif mask.shape != shape:
            raise OccludedAmodalConditioningError(
                "per-object masks must share one pixel lattice"
            )
        assert owner is not None
        if bool((mask & (owner != 0)).any()):
            raise OccludedAmodalConditioningError(
                "per-object masks overlap"
            )
        owner[mask] = instance_id
    assert owner is not None
    if background_mask is not None:
        background = np.asarray(background_mask)
        if (
            background.shape != owner.shape
            or background.dtype != np.bool_
            or not np.array_equal(background, owner == 0)
        ):
            raise OccludedAmodalConditioningError(
                "background mask must equal the exact object-mask complement"
            )
    return np.ascontiguousarray(owner)


def full_frame_affine(
    source_shape: Sequence[int], output_size: int | Sequence[int]
) -> np.ndarray:
    """Return the pixel-edge affine that resizes a full frame without cropping."""
    if len(source_shape) != 2:
        raise OccludedAmodalConditioningError("source_shape must be (H, W)")
    source_height, source_width = (int(source_shape[0]), int(source_shape[1]))
    if isinstance(output_size, int) and not isinstance(output_size, bool):
        output_height = output_width = output_size
    elif isinstance(output_size, Sequence) and len(output_size) == 2:
        output_height, output_width = int(output_size[0]), int(output_size[1])
    else:
        raise OccludedAmodalConditioningError(
            "output_size must be an int or (H, W)"
        )
    if min(source_height, source_width, output_height, output_width) <= 0:
        raise OccludedAmodalConditioningError("image sizes must be positive")
    return np.asarray(
        [
            [output_width / source_width, 0.0, 0.0],
            [0.0, output_height / source_height, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def visible_square_crop_affine(
    target_visible: np.ndarray,
    *,
    margin_fraction_per_side: float = CROP_MARGIN_FRACTION_PER_SIDE,
    output_size: int = CROP_OUTPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive the unclamped pixel-edge square crop from visible target only."""
    mask = np.asarray(target_visible)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise OccludedAmodalConditioningError(
            "target_visible must be bool [H,W]"
        )
    rows, columns = np.nonzero(mask)
    if len(rows) < MIN_TARGET_VISIBLE_SUPPORT:
        raise OccludedAmodalConditioningError(
            "insufficient_target_visible_support: "
            f"{len(rows)} < {MIN_TARGET_VISIBLE_SUPPORT}"
        )
    if (
        isinstance(margin_fraction_per_side, bool)
        or not isinstance(margin_fraction_per_side, (int, float))
        or not np.isfinite(margin_fraction_per_side)
        or margin_fraction_per_side < 0
    ):
        raise OccludedAmodalConditioningError(
            "margin_fraction_per_side must be finite and non-negative"
        )
    if (
        isinstance(output_size, bool)
        or not isinstance(output_size, int)
        or output_size <= 0
    ):
        raise OccludedAmodalConditioningError("output_size must be positive")
    left = float(columns.min())
    right = float(columns.max() + 1)
    top = float(rows.min())
    bottom = float(rows.max() + 1)
    base_side = max(right - left, bottom - top)
    side = base_side * (1.0 + 2.0 * float(margin_fraction_per_side))
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    crop_box = np.asarray(
        [
            center_x - side / 2.0,
            center_y - side / 2.0,
            center_x + side / 2.0,
            center_y + side / 2.0,
        ],
        dtype=np.float64,
    )
    scale = output_size / side
    affine = np.asarray(
        [
            [scale, 0.0, -scale * crop_box[0]],
            [0.0, scale, -scale * crop_box[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return crop_box, affine


def _warp_bool_support(
    source_mask: np.ndarray,
    grid: torch.Tensor,
    *,
    mode: str,
) -> np.ndarray:
    tensor = torch.from_numpy(
        np.array(source_mask, dtype=np.float32, order="C", copy=True)
    )[None, None]
    sampled = F.grid_sample(
        tensor,
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    return np.ascontiguousarray((sampled > 0).numpy())


def _warp_effective_role_partition(
    roles: PixelRoles,
    grid: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp effective roles without rewriting the physical owner raster."""
    warped = []
    for source in (roles.target_visible, roles.background, roles.ignore):
        tensor = torch.from_numpy(
            np.array(source, dtype=np.float32, order="C", copy=True)
        )[None, None]
        value = F.grid_sample(
            tensor,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )[0, 0]
        warped.append(np.ascontiguousarray(value.numpy() > 0))
    target, background, ignore = warped
    overlap = (target.astype(np.uint8) + background + ignore) > 1
    if bool(overlap.any()):
        raise RuntimeError("warped effective roles overlap")
    background = np.ascontiguousarray(background | ~(target | background | ignore))
    if not bool((target | background | ignore).all()):
        raise RuntimeError("warped effective roles are not exhaustive")
    return target, background, ignore


def warp_occlusion_image_cpu(
    source_rgb8: np.ndarray,
    segmentation: np.ndarray,
    roles: PixelRoles,
    *,
    target_instance_id: int,
    source_to_output_affine: np.ndarray,
    output_size: int | Sequence[int],
    masked: bool,
    effective_role_audit: bool = False,
) -> WarpedOcclusionImage:
    """Create one exact DINO RGB8 input plus separate role/support rasters."""
    rgb = np.asarray(source_rgb8)
    labels = np.asarray(segmentation)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise OccludedAmodalConditioningError(
            "source_rgb8 must be uint8 [H,W,3]"
        )
    if labels.shape != rgb.shape[:2] or roles.ignore.shape != labels.shape:
        raise OccludedAmodalConditioningError(
            "RGB, segmentation, and role shapes must match"
        )
    if not isinstance(masked, bool):
        raise OccludedAmodalConditioningError("masked must be a bool")
    if not isinstance(effective_role_audit, bool):
        raise OccludedAmodalConditioningError(
            "effective_role_audit must be a bool"
        )
    affine = np.asarray(source_to_output_affine, dtype=np.float64)
    if affine.shape != (3, 3) or not np.isfinite(affine).all():
        raise OccludedAmodalConditioningError("affine must be finite [3,3]")
    if isinstance(output_size, int) and not isinstance(output_size, bool):
        output_height = output_width = output_size
    elif isinstance(output_size, Sequence) and len(output_size) == 2:
        output_height, output_width = int(output_size[0]), int(output_size[1])
    else:
        raise OccludedAmodalConditioningError("invalid output_size")

    source_ignore = roles.ignore if masked else np.zeros_like(roles.ignore)
    if masked:
        visible_only = np.zeros_like(rgb, dtype=np.uint8)
        visible_only[roles.target_visible] = rgb[roles.target_visible]
        warp_source = np.ascontiguousarray(visible_only)
    else:
        warp_source = np.array(rgb, dtype=np.uint8, order="C", copy=True)
    warped_rgb = warp_scene_roi_rgb8(
        warp_source, affine, (output_height, output_width)
    )
    grid = _cached_sampling_grid(
        rgb.shape[0],
        rgb.shape[1],
        output_height,
        output_width,
        tuple(float(value) for value in affine.reshape(-1)),
    )
    ignore_support = _warp_bool_support(source_ignore, grid, mode="bilinear")

    label_tensor = torch.from_numpy(
        np.array(labels, dtype=np.float64, order="C", copy=True)
    )[None, None]
    warped_labels = F.grid_sample(
        label_tensor,
        grid.to(torch.float64),
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0].to(torch.int64).numpy()
    warped_labels = np.ascontiguousarray(warped_labels)
    if effective_role_audit:
        (
            categorical_target,
            categorical_background,
            categorical_ignore,
        ) = _warp_effective_role_partition(roles, grid)
    else:
        categorical_target = np.ascontiguousarray(
            warped_labels == int(target_instance_id)
        )
        categorical_background = np.ascontiguousarray(warped_labels == 0)
        categorical_ignore = np.ascontiguousarray(
            ~(categorical_target | categorical_background)
        )
    if masked and bool((categorical_ignore & ~ignore_support).any()):
        raise RuntimeError(
            "nearest categorical ignore escaped conservative resample support"
        )
    return WarpedOcclusionImage(
        rgb8=np.ascontiguousarray(warped_rgb),
        warped_segmentation=warped_labels,
        ignore_resample_support=ignore_support,
        target_visible=categorical_target,
        background=categorical_background,
        ignore=categorical_ignore,
    )


def build_occluded_dino_inputs(
    source_rgb8: np.ndarray,
    segmentation: np.ndarray,
    roles: PixelRoles,
    *,
    target_instance_id: int,
    full_to_crop: np.ndarray,
    masked: bool,
    effective_role_audit: bool = False,
) -> OccludedDinoInputs:
    """Build synchronized uint8 512 crop and 1024 full-scene DINO inputs."""
    scene_affine = full_frame_affine(source_rgb8.shape[:2], 1024)
    crop = warp_occlusion_image_cpu(
        source_rgb8,
        segmentation,
        roles,
        target_instance_id=target_instance_id,
        source_to_output_affine=full_to_crop,
        output_size=512,
        masked=masked,
        effective_role_audit=effective_role_audit,
    )
    scene = warp_occlusion_image_cpu(
        source_rgb8,
        segmentation,
        roles,
        target_instance_id=target_instance_id,
        source_to_output_affine=scene_affine,
        output_size=1024,
        masked=masked,
        effective_role_audit=effective_role_audit,
    )
    return OccludedDinoInputs(
        crop=crop,
        scene=scene,
        crop_affine=np.ascontiguousarray(full_to_crop, dtype=np.float64),
        scene_affine=scene_affine,
    )


def patch_any_mask(
    mask: np.ndarray, *, patch_size: int = DINO_PATCH_SIZE
) -> np.ndarray:
    value = np.asarray(mask)
    if value.ndim != 2 or value.dtype != np.bool_:
        raise OccludedAmodalConditioningError("mask must be bool [H,W]")
    if (
        isinstance(patch_size, bool)
        or not isinstance(patch_size, int)
        or patch_size <= 0
        or value.shape[0] % patch_size
        or value.shape[1] % patch_size
    ):
        raise OccludedAmodalConditioningError(
            "patch_size must exactly divide the mask"
        )
    reduced = value.reshape(
        value.shape[0] // patch_size,
        patch_size,
        value.shape[1] // patch_size,
        patch_size,
    ).any(axis=(1, 3))
    return np.ascontiguousarray(reduced)


def patch_valid_fraction(
    ignore_support: np.ndarray, *, patch_size: int = DINO_PATCH_SIZE
) -> np.ndarray:
    value = np.asarray(ignore_support)
    if value.ndim != 2 or value.dtype != np.bool_:
        raise OccludedAmodalConditioningError(
            "ignore_support must be bool [H,W]"
        )
    if (
        isinstance(patch_size, bool)
        or not isinstance(patch_size, int)
        or patch_size <= 0
        or value.shape[0] % patch_size
        or value.shape[1] % patch_size
    ):
        raise OccludedAmodalConditioningError(
            "patch_size must exactly divide the ignore support"
        )
    ignore_fraction = value.reshape(
        value.shape[0] // patch_size,
        patch_size,
        value.shape[1] // patch_size,
        patch_size,
    ).mean(axis=(1, 3), dtype=np.float64)
    valid_fraction = np.asarray(1.0 - ignore_fraction, dtype=np.float32)
    if not np.isfinite(valid_fraction).all() or bool(
        ((valid_fraction < 0) | (valid_fraction > 1)).any()
    ):
        raise RuntimeError("patch valid fractions escaped [0,1]")
    return np.ascontiguousarray(valid_fraction)


def sample_query_any_mask(
    patch_mask: np.ndarray,
    feature_queries_ndc: np.ndarray,
    in_camera_mask: np.ndarray,
) -> np.ndarray:
    patches = np.asarray(patch_mask)
    queries = np.asarray(feature_queries_ndc)
    in_camera = np.asarray(in_camera_mask)
    if patches.ndim != 2 or patches.dtype != np.bool_:
        raise OccludedAmodalConditioningError("patch_mask must be bool [H,W]")
    if queries.ndim != 2 or queries.shape[1] != 2 or queries.dtype.kind != "f":
        raise OccludedAmodalConditioningError(
            "feature_queries_ndc must be floating [N,2]"
        )
    if in_camera.shape != (len(queries),) or in_camera.dtype != np.bool_:
        raise OccludedAmodalConditioningError(
            "in_camera_mask must be bool [N]"
        )
    if not np.isfinite(queries).all():
        raise OccludedAmodalConditioningError("feature queries must be finite")
    sampled = F.grid_sample(
        torch.from_numpy(patches.astype(np.float32))[None, None],
        torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).reshape(
            1, -1, 1, 2
        ),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).reshape(-1)
    result = (sampled > 0).numpy() & in_camera
    return np.ascontiguousarray(result)


def sample_query_valid_weight(
    patch_valid_ratio: np.ndarray,
    feature_queries_ndc: np.ndarray,
    in_camera_mask: np.ndarray,
) -> np.ndarray:
    """Return the complement of sampled ignore weight at every R16 query."""
    patches = np.asarray(patch_valid_ratio)
    queries = np.asarray(feature_queries_ndc)
    in_camera = np.asarray(in_camera_mask)
    if patches.ndim != 2 or patches.dtype.kind != "f":
        raise OccludedAmodalConditioningError(
            "patch_valid_ratio must be floating [H,W]"
        )
    if not np.isfinite(patches).all() or bool(
        ((patches < 0) | (patches > 1)).any()
    ):
        raise OccludedAmodalConditioningError(
            "patch_valid_ratio must be finite in [0,1]"
        )
    if queries.ndim != 2 or queries.shape[1] != 2 or queries.dtype.kind != "f":
        raise OccludedAmodalConditioningError(
            "feature_queries_ndc must be floating [N,2]"
        )
    if in_camera.shape != (len(queries),) or in_camera.dtype != np.bool_:
        raise OccludedAmodalConditioningError(
            "in_camera_mask must be bool [N]"
        )
    if not np.isfinite(queries).all():
        raise OccludedAmodalConditioningError("feature queries must be finite")
    ignore_fraction = np.ascontiguousarray(1.0 - patches, dtype=np.float32)
    sampled_ignore = F.grid_sample(
        torch.from_numpy(ignore_fraction)[None, None],
        torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).reshape(
            1, -1, 1, 2
        ),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).reshape(-1).clamp_(0.0, 1.0)
    result = (
        (1.0 - sampled_ignore.numpy()) * in_camera.astype(np.float32)
    )
    return np.ascontiguousarray(result, dtype=np.float32)


def audit_r16_open_interior(vertices_local: np.ndarray) -> R16BoundaryAudit:
    """Classify every vertex with the strict open-interior R16 predicate."""
    vertices = np.asarray(vertices_local, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise OccludedAmodalConditioningError(
            "vertices_local must be nonempty [V,3]"
        )
    if not np.isfinite(vertices).all():
        raise OccludedAmodalConditioningError("vertices_local must be finite")
    max_abs = np.abs(vertices).max(axis=1)
    lower = 0.5 - R16_INTERIOR_MARGIN
    upper = 0.5 + R16_INTERIOR_MARGIN
    accepted = max_abs < lower
    outside = max_abs > upper
    contact = ~(accepted | outside)
    return R16BoundaryAudit(
        accepted=bool(accepted.all()),
        max_abs_local=float(max_abs.max()),
        vertex_count=int(len(vertices)),
        accepted_count=int(accepted.sum()),
        boundary_contact_count=int(contact.sum()),
        outside_count=int(outside.sum()),
    )


def validate_r64_surface_coords(coords: np.ndarray) -> np.ndarray:
    """Validate strict R64 integer coords and reject every boundary contact."""
    value = np.asarray(coords)
    if value.ndim != 2 or value.shape[1] != 3 or value.dtype.kind not in "iu":
        raise OccludedAmodalConditioningError(
            "R64 coordinates must be integer [N,3]"
        )
    if len(value) == 0:
        raise OccludedAmodalConditioningError("R64 coordinates are empty")
    if int(value.min()) < 0 or int(value.max()) >= 64:
        raise OccludedAmodalConditioningError("R64 coordinates are out of range")
    if bool(((value == 0) | (value == 63)).any()):
        raise OccludedAmodalConditioningError("r64_boundary_contact")
    return np.ascontiguousarray(value)


def make_pair_key(scene_id: str, object_id: str, view_index: int) -> str:
    """Build the existing Unit-Separator `(scene, object, view4)` join key."""
    for name, value in (("scene_id", scene_id), ("object_id", object_id)):
        if (
            not isinstance(value, str)
            or not value
            or PAIR_KEY_SEPARATOR in value
            or "\n" in value
            or "\0" in value
        ):
            raise OccludedAmodalConditioningError(f"{name} is unsafe")
    if (
        isinstance(view_index, bool)
        or not isinstance(view_index, int)
        or not 0 <= view_index <= 9999
    ):
        raise OccludedAmodalConditioningError(
            "view_index must be an integer in [0,9999]"
        )
    return PAIR_KEY_SEPARATOR.join((scene_id, object_id, f"{view_index:04d}"))


def preflight_score(pair_key: str) -> bytes:
    """Return the domain-separated deterministic preflight selection score."""
    if (
        not isinstance(pair_key, str)
        or pair_key.count(PAIR_KEY_SEPARATOR) != 2
        or "\n" in pair_key
    ):
        raise OccludedAmodalConditioningError("pair_key schema is invalid")
    return hashlib.sha256(PREFLIGHT_SCORE_DOMAIN + pair_key.encode("utf-8")).digest()


def occluded_amodal_contract_identity() -> dict[str, object]:
    """Return the model-consumed primary contract identity (no alpha fields)."""
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    value = {
        "schema_version": OCCLUDED_AMODAL_CONTRACT_VERSION,
        "implementation_sha256": source_sha,
        "mask_warp_version": MASK_WARP_VERSION,
        "visible_rgb_policy": "target-visible-only-on-exact-black-v1",
        "background_rgb8": list(BACKGROUND_RGB8),
        "deprecated_neutral_rgb8": list(NEUTRAL_RGB8),
        "dino_patch_size": DINO_PATCH_SIZE,
        "patch_validity_algorithm": "one-minus-mean-ignore-support-v1",
        "query_validity_sampler": "bilinear-zero-pad-align-corners-false-v1",
        "feature_mix": "valid-times-dino-plus-one-minus-valid-times-null-v1",
        "minimum_target_visible_support": MIN_TARGET_VISIBLE_SUPPORT,
        "r16_boundary_algorithm": R16_BOUNDARY_ALGORITHM,
        "r16_interior_margin": R16_INTERIOR_MARGIN,
        "pair_key_schema": PAIR_KEY_SCHEMA,
        "preflight_score_domain_hex": PREFLIGHT_SCORE_DOMAIN.hex(),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
    }
    value["contract_sha256"] = canonical_json_sha256(value)
    return value


__all__ = [
    "BACKGROUND_RGB8",
    "DINO_PATCH_SIZE",
    "CROP_MARGIN_FRACTION_PER_SIDE",
    "CROP_OUTPUT_SIZE",
    "MASK_WARP_VERSION",
    "MIN_TARGET_VISIBLE_SUPPORT",
    "NEUTRAL_RGB8",
    "OCCLUDED_AMODAL_CONTRACT_VERSION",
    "OccludedAmodalConditioningError",
    "OccludedDinoInputs",
    "PAIR_KEY_SCHEMA",
    "PAIR_KEY_SEPARATOR",
    "PixelRoles",
    "R16_BOUNDARY_ALGORITHM",
    "R16BoundaryAudit",
    "WarpedOcclusionImage",
    "audit_r16_open_interior",
    "build_occluded_dino_inputs",
    "derive_pixel_roles",
    "full_frame_affine",
    "make_pair_key",
    "occluded_amodal_contract_identity",
    "owner_raster_from_per_object_masks",
    "patch_any_mask",
    "patch_valid_fraction",
    "preflight_score",
    "sample_query_any_mask",
    "sample_query_valid_weight",
    "validate_r64_surface_coords",
    "visible_square_crop_affine",
    "warp_occlusion_image_cpu",
]
