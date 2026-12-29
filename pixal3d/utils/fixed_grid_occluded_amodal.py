"""Exact CPU contracts for fixed-grid occluded-amodal SS conditioning.

The helpers in this module deliberately do not load DINO, meshes, or latents.
They own the deterministic boundary between a physical scene raster and the
runtime evidence applied to an already-sealed R16 scaffold.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .occluded_amodal_conditioning import PixelRoles


FIXED_GRID_AUGMENTATION_SCHEMA = (
    "fixed-grid-occlusion-augmentation-contract-v1"
)
FIXED_GRID_CONDITIONING_SCHEMA = "fixed-grid-occluded-amodal-conditioning-v1"
FIXED_GRID_PRF_DOMAIN = "PIXAL3D-FIXED-GRID-OCCLUSION-MASK\\0v1\\0"
FIXED_GRID_RESOLUTION = 16
FIXED_GRID_TOKEN_COUNT = FIXED_GRID_RESOLUTION ** 3
SOURCE_HEIGHT = 768
SOURCE_WIDTH = 768


class FixedGridOccludedAmodalError(ValueError):
    """Stable contract failure for one fixed-grid conditioning sample."""


@dataclass(frozen=True)
class StaticMaskAugmentation:
    """One deterministic synthetic occluder and its effective pixel roles."""

    mask_a: np.ndarray
    roles: PixelRoles
    applied: bool
    candidate_index: int | None
    mask_sha256: str


@dataclass(frozen=True)
class ReconstructedR16Projection:
    """Original-camera query lattices reconstructed from a sealed R16 cube."""

    feature_queries_ndc: np.ndarray
    depth_queries_ndc: np.ndarray
    in_camera_mask: np.ndarray
    node_pixels: np.ndarray
    node_camera_depth: np.ndarray


def canonical_json_line(value: Mapping[str, Any]) -> bytes:
    """Return the unique newline-terminated JSON encoding used by this ABI."""
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) for key in value
    ):
        raise FixedGridOccludedAmodalError(
            "canonical JSON requires a string-keyed mapping"
        )
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def sha256_canonical_json(value: Mapping[str, Any]) -> str:
    """Hash one canonical JSON-line object."""
    return hashlib.sha256(canonical_json_line(value)).hexdigest()


def _strict_integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise FixedGridOccludedAmodalError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise FixedGridOccludedAmodalError(
            f"{name} must be at least {minimum}"
        )
    return result


def augmentation_contract(
    *,
    enabled: bool,
    probability_numerator: int,
    probability_denominator: int,
    launch_seed: int,
) -> dict[str, object]:
    """Build and validate the exact static-mask contract preimage."""
    if not isinstance(enabled, bool):
        raise FixedGridOccludedAmodalError("augmentation enabled must be bool")
    numerator = _strict_integer(
        probability_numerator, "probability_numerator"
    )
    denominator = _strict_integer(
        probability_denominator, "probability_denominator", minimum=1
    )
    seed = _strict_integer(launch_seed, "launch_seed")
    if numerator > denominator:
        raise FixedGridOccludedAmodalError(
            "augmentation probability must lie in [0,1]"
        )
    if seed >= 2 ** 64:
        raise FixedGridOccludedAmodalError("launch_seed must fit uint64")
    if enabled:
        if numerator == 0:
            raise FixedGridOccludedAmodalError(
                "enabled augmentation requires positive probability"
            )
    elif (numerator, denominator) != (0, 1):
        raise FixedGridOccludedAmodalError(
            "disabled augmentation must use probability 0/1"
        )
    return {
        "schema_version": FIXED_GRID_AUGMENTATION_SCHEMA,
        "source_height": SOURCE_HEIGHT,
        "source_width": SOURCE_WIDTH,
        "amodal_alpha_comparison": "uint8_gt",
        "amodal_alpha_threshold": 127,
        "minimum_visible_pixels": 64,
        "minimum_visible_fraction_numerator": 1,
        "minimum_visible_fraction_denominator": 10,
        "require_visible_subset_of_amodal": True,
        "candidate_count": 8,
        "span_min_numerator": 1,
        "span_min_denominator": 5,
        "span_max_numerator": 3,
        "span_max_denominator": 5,
        "rectangle_edge_convention": (
            "inclusive-bbox-half-open-rectangle-v1"
        ),
        "rectangle_mask_rule": (
            "rectangle-intersection-base-visible-v1"
        ),
        "candidate_selection": "first-valid-else-empty-v1",
        "role_algebra": (
            "visible-minus-a-ignore-union-a-background-fixed-v1"
        ),
        "prf_hash": "sha256",
        "prf_domain_utf8": FIXED_GRID_PRF_DOMAIN,
        "prf_integer_encoding": "unsigned-big-endian-v1",
        "prf_bounded_integer": "u64-rejection-no-modulo-bias-v1",
        "prf_tags": "apply,width,height,left,top",
        "crop_algorithm": "visible-square-pixel-edge-v1",
        "crop_margin_numerator": 1,
        "crop_margin_denominator": 10,
        "crop_output_size": 512,
        "scene_output_size": 1024,
        "warp_align_corners": False,
        "warp_padding_mode": "zeros",
        "ignore_neutral_rgb": "124,116,104",
        "depth_query_algorithm": (
            "project-local-r16-half-pixel-separated-v1"
        ),
        "depth_gate_sampler": (
            "nearest-border-align-corners-false-v1"
        ),
        "augmentation_enabled": enabled,
        "probability_numerator": numerator,
        "probability_denominator": denominator,
        "launch_seed": seed,
    }


def conditioning_contract() -> dict[str, object]:
    """Return the exact fixed-grid image/depth/control ABI object."""
    return {
        "schema_version": FIXED_GRID_CONDITIONING_SCHEMA,
        "source_lattice": "uint8-rgb-int-instance-768x768-v1",
        "physical_owner_roles": "target-background-ignore-v1",
        "effective_role_warp": "nearest-zero-oob-background-v1",
        "ignore_resample_support": "bilinear-positive-zero-pad-v1",
        "neutral_rgb": "124,116,104",
        "dino_crop": "visible-square-512-margin-1over10-v1",
        "dino_scene": "full-frame-1024-v1",
        "dino_query_valid_weight": (
            "patch-fraction-bilinear-zero-align-corners-false-v1"
        ),
        "r16_resolution": FIXED_GRID_RESOLUTION,
        "r16_flatten_order": "x-major-y-z-v1",
        "feature_query_equation": "2*(node_pixel+0.5)/(width,height)-1",
        "depth_query_equation": "2*node_pixel/(width,height)-1",
        "depth_gate_sampler": (
            "nearest-border-align-corners-false-v1"
        ),
        "runtime_depth_gate": "cached-support-and-not-removed-winner-v1",
        "fixed_evidence_schema": (
            "x0,local_to_world,feature_query,in_camera,cached_depth,"
            "preoccupied_mask,preoccupied_normal-v1"
        ),
        "cfg_negative": "zero-image-no-null-geometry-shared-v1",
    }


def _contract_digest_bytes(contract: Mapping[str, object]) -> bytes:
    digest = sha256_canonical_json(contract)
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise RuntimeError("contract SHA-256 is not canonical lowercase hex")
    return bytes.fromhex(digest)


def _pair_prf_base(
    contract: Mapping[str, object], pair_key: str
) -> bytes:
    if not isinstance(pair_key, str) or not pair_key:
        raise FixedGridOccludedAmodalError("pair_key must be non-empty UTF-8")
    try:
        pair_bytes = pair_key.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise FixedGridOccludedAmodalError("pair_key is not valid UTF-8") from exc
    if len(pair_bytes) >= 2 ** 32:
        raise FixedGridOccludedAmodalError("pair_key is too long")
    seed = _strict_integer(contract.get("launch_seed"), "launch_seed")
    if seed >= 2 ** 64:
        raise FixedGridOccludedAmodalError("launch_seed must fit uint64")
    domain = b"PIXAL3D-FIXED-GRID-OCCLUSION-MASK\0v1\0"
    return (
        domain
        + _contract_digest_bytes(contract)
        + struct.pack(">Q", seed)
        + struct.pack(">I", len(pair_bytes))
        + pair_bytes
    )


def _prf_digest(
    base: bytes, *, tag: str, candidate: int, retry: int
) -> bytes:
    allowed_tags = {"apply", "width", "height", "left", "top"}
    if tag not in allowed_tags:
        raise FixedGridOccludedAmodalError(f"unsupported PRF tag: {tag}")
    tag_bytes = tag.encode("ascii")
    candidate_int = _strict_integer(candidate, "candidate")
    retry_int = _strict_integer(retry, "retry")
    if candidate_int >= 2 ** 32 or retry_int >= 2 ** 32:
        raise FixedGridOccludedAmodalError("PRF counter must fit uint32")
    return hashlib.sha256(
        base
        + struct.pack("B", len(tag_bytes))
        + tag_bytes
        + struct.pack(">I", candidate_int)
        + struct.pack(">I", retry_int)
    ).digest()


def _bounded_prf(base: bytes, *, bound: int, tag: str, candidate: int) -> int:
    limit_bound = _strict_integer(bound, "bound", minimum=1)
    if limit_bound > 2 ** 64:
        raise FixedGridOccludedAmodalError("PRF bound exceeds uint64 range")
    limit = 2 ** 64 - (2 ** 64 % limit_bound)
    for retry in range(2 ** 32):
        value = int.from_bytes(
            _prf_digest(
                base,
                tag=tag,
                candidate=candidate,
                retry=retry,
            )[:8],
            byteorder="big",
            signed=False,
        )
        if value < limit:
            return value % limit_bound
    raise FixedGridOccludedAmodalError("PRF rejection counter overflow")


def _validate_bool_mask(value: object, *, name: str) -> np.ndarray:
    mask = np.asarray(value)
    if mask.shape != (SOURCE_HEIGHT, SOURCE_WIDTH) or mask.dtype != np.bool_:
        raise FixedGridOccludedAmodalError(
            f"{name} must be bool [{SOURCE_HEIGHT},{SOURCE_WIDTH}]"
        )
    return np.ascontiguousarray(mask)


def static_mask_augmentation(
    base_roles: PixelRoles,
    amodal_mask: np.ndarray,
    *,
    pair_key: str,
    contract: Mapping[str, object],
) -> StaticMaskAugmentation:
    """Apply the canonical static per-pair rectangle augmentation."""
    expected_contract = augmentation_contract(
        enabled=bool(contract.get("augmentation_enabled")),
        probability_numerator=contract.get("probability_numerator"),
        probability_denominator=contract.get("probability_denominator"),
        launch_seed=contract.get("launch_seed"),
    )
    if dict(contract) != expected_contract:
        raise FixedGridOccludedAmodalError(
            "augmentation contract has unknown or drifted fields"
        )
    visible = _validate_bool_mask(
        base_roles.target_visible, name="base target-visible mask"
    )
    background = _validate_bool_mask(
        base_roles.background, name="base background mask"
    )
    ignore = _validate_bool_mask(base_roles.ignore, name="base ignore mask")
    amodal = _validate_bool_mask(amodal_mask, name="amodal mask")
    if not np.array_equal(visible | background | ignore, np.ones_like(visible)):
        raise FixedGridOccludedAmodalError("base roles are not exhaustive")
    if bool((visible & ~amodal).any()):
        raise FixedGridOccludedAmodalError(
            "target-visible support escapes the amodal mask"
        )
    visible_count = int(visible.sum())
    amodal_count = int(amodal.sum())
    if visible_count < 64 or amodal_count <= 0 or 10 * visible_count < amodal_count:
        raise FixedGridOccludedAmodalError(
            "sample does not satisfy fixed-grid visibility eligibility"
        )

    selected = np.zeros_like(visible)
    selected_candidate = None
    enabled = bool(contract["augmentation_enabled"])
    base = _pair_prf_base(contract, pair_key)
    apply = enabled and (
        _bounded_prf(
            base,
            bound=int(contract["probability_denominator"]),
            tag="apply",
            candidate=0,
        )
        < int(contract["probability_numerator"])
    )
    if apply:
        rows, columns = np.nonzero(visible)
        top_bound, bottom_bound = int(rows.min()), int(rows.max())
        left_bound, right_bound = int(columns.min()), int(columns.max())
        bbox_height = bottom_bound - top_bound + 1
        bbox_width = right_bound - left_bound + 1
        for candidate in range(int(contract["candidate_count"])):
            minimum_width = max(1, math.ceil(bbox_width / 5))
            maximum_width = max(minimum_width, math.ceil(3 * bbox_width / 5))
            minimum_height = max(1, math.ceil(bbox_height / 5))
            maximum_height = max(
                minimum_height, math.ceil(3 * bbox_height / 5)
            )
            width = minimum_width + _bounded_prf(
                base,
                bound=maximum_width - minimum_width + 1,
                tag="width",
                candidate=candidate,
            )
            height = minimum_height + _bounded_prf(
                base,
                bound=maximum_height - minimum_height + 1,
                tag="height",
                candidate=candidate,
            )
            left = left_bound + _bounded_prf(
                base,
                bound=bbox_width - width + 1,
                tag="left",
                candidate=candidate,
            )
            top = top_bound + _bounded_prf(
                base,
                bound=bbox_height - height + 1,
                tag="top",
                candidate=candidate,
            )
            rectangle = np.zeros_like(visible)
            rectangle[top : top + height, left : left + width] = True
            candidate_mask = np.ascontiguousarray(rectangle & visible)
            remaining = visible_count - int(candidate_mask.sum())
            if (
                int(candidate_mask.sum()) >= 1
                and remaining >= 64
                and 10 * remaining >= amodal_count
            ):
                selected = candidate_mask
                selected_candidate = candidate
                break

    effective_visible = np.ascontiguousarray(visible & ~selected)
    effective_ignore = np.ascontiguousarray(ignore | selected)
    effective_background = background.copy(order="C")
    if (
        bool((effective_visible & effective_ignore).any())
        or bool((effective_visible & effective_background).any())
        or bool((effective_ignore & effective_background).any())
        or not bool(
            (effective_visible | effective_ignore | effective_background).all()
        )
    ):
        raise RuntimeError("effective roles are not a disjoint exhaustive partition")
    roles = PixelRoles(
        target_visible=effective_visible,
        background=effective_background,
        ignore=effective_ignore,
        unknown_labels=base_roles.unknown_labels,
        unknown_pixel_count=base_roles.unknown_pixel_count,
    )
    return StaticMaskAugmentation(
        mask_a=selected,
        roles=roles,
        applied=bool(selected.any()),
        candidate_index=selected_candidate,
        mask_sha256=hashlib.sha256(selected.tobytes(order="C")).hexdigest(),
    )


def reconstruct_r16_projection(
    local_to_world: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    *,
    image_height: int = SOURCE_HEIGHT,
    image_width: int = SOURCE_WIDTH,
) -> ReconstructedR16Projection:
    """Replay the original float64 projection and its two NDC conventions."""
    transform = np.asarray(local_to_world)
    k = np.asarray(intrinsics)
    camera = np.asarray(cam2world)
    if (
        transform.shape != (4, 4)
        or transform.dtype != np.float64
        or not np.isfinite(transform).all()
    ):
        raise FixedGridOccludedAmodalError(
            "local_to_world must be finite float64 [4,4]"
        )
    if k.shape != (3, 3) or camera.shape != (4, 4):
        raise FixedGridOccludedAmodalError("camera matrices have invalid shapes")
    if not np.isfinite(k).all() or not np.isfinite(camera).all():
        raise FixedGridOccludedAmodalError("camera matrices must be finite")
    height = _strict_integer(image_height, "image_height", minimum=1)
    width = _strict_integer(image_width, "image_width", minimum=1)

    indices = np.stack(
        np.meshgrid(
            np.arange(FIXED_GRID_RESOLUTION, dtype=np.int16),
            np.arange(FIXED_GRID_RESOLUTION, dtype=np.int16),
            np.arange(FIXED_GRID_RESOLUTION, dtype=np.int16),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    expected_flat = (
        indices[:, 0].astype(np.int64) * FIXED_GRID_RESOLUTION
        + indices[:, 1]
    ) * FIXED_GRID_RESOLUTION + indices[:, 2]
    if not np.array_equal(expected_flat, np.arange(FIXED_GRID_TOKEN_COUNT)):
        raise RuntimeError("R16 x/y/z flatten order drifted")
    local = -0.5 + indices.astype(np.float64) / float(
        FIXED_GRID_RESOLUTION - 1
    )
    local_h = np.concatenate(
        [local, np.ones((FIXED_GRID_TOKEN_COUNT, 1), dtype=np.float64)],
        axis=1,
    )
    world = (local_h @ transform.T)[:, :3]
    world_h = np.concatenate(
        [world, np.ones((FIXED_GRID_TOKEN_COUNT, 1), dtype=np.float64)],
        axis=1,
    )
    camera_points = (world_h @ np.linalg.inv(camera).T)[:, :3]
    depth = -camera_points[:, 2]
    safe_depth = np.where(depth > 0, depth, 1.0)
    pixels = np.empty((FIXED_GRID_TOKEN_COUNT, 2), dtype=np.float64)
    pixels[:, 0] = k[0, 0] * camera_points[:, 0] / safe_depth + k[0, 2]
    pixels[:, 1] = -k[1, 1] * camera_points[:, 1] / safe_depth + k[1, 2]
    in_camera = (
        np.isfinite(pixels).all(axis=1)
        & (depth > 0)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    size = np.asarray([width, height], dtype=np.float64)
    feature = (2.0 * (pixels + 0.5) / size - 1.0).astype(np.float32)
    depth_queries = (2.0 * pixels / size - 1.0).astype(np.float32)
    return ReconstructedR16Projection(
        feature_queries_ndc=np.ascontiguousarray(feature),
        depth_queries_ndc=np.ascontiguousarray(depth_queries),
        in_camera_mask=np.ascontiguousarray(in_camera),
        node_pixels=np.ascontiguousarray(pixels),
        node_camera_depth=np.ascontiguousarray(depth),
    )


def runtime_visible_depth_support(
    augmentation_mask: np.ndarray,
    depth_queries_ndc: np.ndarray,
    cached_depth_support_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove only cached depth whose exact nearest source winner lies in A."""
    mask_a = _validate_bool_mask(augmentation_mask, name="augmentation mask")
    queries = np.asarray(depth_queries_ndc)
    cached = np.asarray(cached_depth_support_mask)
    if (
        queries.shape != (FIXED_GRID_TOKEN_COUNT, 2)
        or queries.dtype != np.float32
        or not np.isfinite(queries).all()
    ):
        raise FixedGridOccludedAmodalError(
            "depth_queries_ndc must be finite float32 [4096,2]"
        )
    if cached.shape != (FIXED_GRID_TOKEN_COUNT,) or cached.dtype != np.bool_:
        raise FixedGridOccludedAmodalError(
            "cached depth support must be bool [4096]"
        )
    if not bool(mask_a.any()):
        removed = np.zeros_like(cached)
        return cached.copy(order="C"), removed
    sampled = F.grid_sample(
        torch.from_numpy(mask_a.astype(np.float32))[None, None],
        torch.from_numpy(queries)[None, :, None, :],
        mode="nearest",
        padding_mode="border",
        align_corners=False,
    )[0, 0, :, 0]
    removed = np.ascontiguousarray(sampled.numpy() > 0)
    runtime = np.ascontiguousarray(cached & ~removed)
    if bool((runtime & ~cached).any()):
        raise RuntimeError("runtime depth support escaped cached support")
    return runtime, removed


__all__ = [
    "FIXED_GRID_AUGMENTATION_SCHEMA",
    "FIXED_GRID_CONDITIONING_SCHEMA",
    "FIXED_GRID_RESOLUTION",
    "FIXED_GRID_TOKEN_COUNT",
    "FixedGridOccludedAmodalError",
    "ReconstructedR16Projection",
    "StaticMaskAugmentation",
    "augmentation_contract",
    "canonical_json_line",
    "conditioning_contract",
    "reconstruct_r16_projection",
    "runtime_visible_depth_support",
    "sha256_canonical_json",
    "static_mask_augmentation",
]
