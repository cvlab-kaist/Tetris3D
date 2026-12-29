"""Opt-in, condition-only depth augmentation after the generation cube is fixed.

No image, cube, GT, surface/relation, or process-global RNG is an input/output
of this transform. Independent random addresses compose interior selection
and near-anchored range scaling before the existing trainer perturbations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import numpy as np

from ..amodal_robustness_v1.rng import uniform01


SCHEMA = "tetris-depth-evidence-augmentation-v1"


@dataclass(frozen=True)
class DepthEvidenceSpec:
    schema: str = SCHEMA
    enabled: bool = False
    range_apply_probability: float = 0.3
    range_scale_min: float = 0.7
    range_scale_max: float = 1.5
    interior_apply_probability: float = 0.5
    interior_keep_min: float = 0.1
    interior_keep_max: float = 0.7
    uniform_keep: float = 1.0
    seed: int = 20261011
    boundary_erosion_pixels: int = 3
    depth_jump_radius_pixels: int = 3
    depth_jump_relative_threshold: float = 0.02
    depth_jump_absolute_threshold: float = 0.01

    @classmethod
    def from_mapping(cls, value: Mapping | None = None):
        result = cls(**dict(value or {}))
        if result.schema != SCHEMA or type(result.enabled) is not bool:
            raise ValueError("invalid depth evidence schema/enabled")
        for key in ("range_apply_probability", "interior_apply_probability"):
            number = getattr(result, key)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not 0 <= number <= 1:
                raise ValueError(f"{key} must be a probability")
        for prefix, upper in (("range_scale", math.inf), ("interior_keep", 1.0)):
            low, high = getattr(result, prefix + "_min"), getattr(result, prefix + "_max")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                   for x in (low, high)) or not 0 < low <= high <= upper:
                raise ValueError(f"invalid {prefix} bounds")
        if type(result.seed) is not int or not 0 <= result.seed < 2**64:
            raise ValueError("depth evidence seed must be uint64")
        for key in ("boundary_erosion_pixels", "depth_jump_radius_pixels"):
            if type(getattr(result, key)) is not int or getattr(result, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("depth_jump_relative_threshold", "depth_jump_absolute_threshold"):
            number = getattr(result, key)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
                raise ValueError(f"invalid {key}")
        if not 0 < result.uniform_keep <= 1 or (result.uniform_keep < 1 and result.interior_apply_probability):
            raise ValueError("uniform subsampling requires a ratio in (0,1] and disabled interior filtering")
        return result

    def to_dict(self):
        values = asdict(self)
        if self.uniform_keep == 1.0:
            del values["uniform_keep"]
        return values

    def draw(self, pair_key: str, occurrence: int, epoch: int) -> dict:
        if not pair_key or any(type(n) is not int or n < 0 for n in (occurrence, epoch)):
            raise ValueError("depth evidence requires a stable pair/occurrence/epoch")

        def u(stream):
            return uniform01(self.seed, SCHEMA + "/" + stream, pair_key, occurrence, epoch)

        return {
            "range_applied": self.enabled and u("range/apply") < self.range_apply_probability,
            "range_scale": self.range_scale_min + (self.range_scale_max - self.range_scale_min) * u("range/scale"),
            "interior_applied": self.enabled and u("interior/apply") < self.interior_apply_probability,
            "interior_keep": self.interior_keep_min + (self.interior_keep_max - self.interior_keep_min) * u("interior/keep"),
            "pair_key": pair_key, "occurrence": occurrence, "epoch": epoch, "seed": self.seed,
        }


def interior_mask(depth: np.ndarray, visible: np.ndarray, fraction: float,
                  spec: DepthEvidenceSpec) -> tuple[np.ndarray, dict]:
    """Rank clean target pixels by inward EDT; never shrink/rebuild the cube.

The ROI is a compute optimization only: global pixel IDs and full-frame
projection are retained. Cleaning is confined to this interior-ON branch.
"""
    import cv2
    from scipy.ndimage import distance_transform_edt

    mask = np.zeros_like(visible, dtype=bool)
    ys, xs = np.nonzero(visible)
    if not len(ys):
        return mask, {"clean_pixels": 0, "selected_pixels": 0, "empty_reason": "no_input_depth"}
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    valid, z = visible[y0:y1, x0:x1], depth[y0:y1, x0:x1]
    radius = spec.boundary_erosion_pixels
    eroded = cv2.erode(valid.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    edge = np.zeros_like(eroded)
    height, width = valid.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a_slice = (slice(0, height - dy), slice(max(0, -dx), min(width, width - dx)))
        b_slice = (slice(dy, height), slice(max(0, dx), min(width, width + dx)))
        a, b = z[a_slice], z[b_slice]
        with np.errstate(invalid="ignore"):
            jump = eroded[a_slice] & eroded[b_slice] & (np.abs(a - b) > np.maximum(
                spec.depth_jump_absolute_threshold, spec.depth_jump_relative_threshold * np.minimum(a, b)))
        edge[a_slice] |= jump
        edge[b_slice] |= jump
    radius = spec.depth_jump_radius_pixels
    band = cv2.dilate(edge.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    clean = eroded & ~band
    distance = distance_transform_edt(np.pad(valid, 1, constant_values=False))[1:-1, 1:-1]
    ids = np.flatnonzero(clean)
    order = ids[np.lexsort((ids, -distance.ravel()[ids]))]
    count = math.ceil(fraction * len(order))
    chosen = order[:count]
    mask[y0 + chosen // width, x0 + chosen % width] = True
    return mask, {"input_pixels": int(visible.sum()), "eroded_pixels": int(eroded.sum()),
                  "clean_pixels": len(ids), "selected_pixels": count,
                  "empty_reason": "cleaning_removed_all" if not len(ids) else None}


def augment_depth(depth: np.ndarray, visible: np.ndarray, spec: DepthEvidenceSpec,
                  *, pair_key: str, occurrence: int, epoch: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return depth evidence, without mutating cached/source arrays or RNGs."""
    if depth.ndim != 2 or visible.shape != depth.shape or visible.dtype != np.bool_:
        raise ValueError("depth evidence requires depth HxW and bool visibility HxW")
    draw = spec.draw(pair_key, occurrence, epoch)
    audit = {"schema": SCHEMA, "draw": draw, "input_pixels": int(visible.sum())}
    selected = visible
    if draw["interior_applied"]:
        selected, cleaning = interior_mask(depth, visible, draw["interior_keep"], spec)
        audit["interior"] = cleaning
    elif spec.enabled and spec.uniform_keep < 1:
        ids = np.flatnonzero(visible)
        count = math.ceil(spec.uniform_keep * len(ids))
        u = uniform01(spec.seed, SCHEMA + "/uniform", pair_key, occurrence, epoch)
        rng = np.random.default_rng(int(u * 2**53))
        selected = np.zeros_like(visible, order="C")
        selected.ravel()[rng.choice(ids, count, replace=False)] = True
        draw["uniform_applied"] = True
    result = depth
    values = depth[selected]
    anchor, high = (float(values.min()), float(values.max())) if values.size else (None, None)
    if draw["range_applied"] and values.size and draw["range_scale"] != 1.0:
        result = depth.copy()
        result[selected] = (anchor + draw["range_scale"] * (values.astype(np.float64) - anchor)).astype(depth.dtype)
    audit.update(selected_pixels=int(selected.sum()), near_anchor=anchor,
                 range_before=[anchor, high],
                 range_after=[float(result[selected].min()), float(result[selected].max())] if values.size else [None, None])
    return result, selected, audit
