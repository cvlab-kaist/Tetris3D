"""Visibility eligibility and deterministic diverse-view selection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class ViewSelectionError(ValueError):
    """Raised when candidate masks or selection policy are invalid."""


def visibility_percent_classification(
    *,
    visible_pixels: int,
    amodal_pixels: int,
    visible_range: list[float] | tuple[float, float] | np.ndarray,
    percent_bins: int = 100,
) -> dict[str, Any]:
    """Classify visibility with integer floor/ceil percentage boundaries.

    Pixel counts, rather than binary floating-point rounding, are authoritative.
    The lower boundary uses ceil and the upper boundary uses floor.  With the
    default 100 bins this keeps a final 90.2211% view in the primary 10--90%
    tier while retaining an explicit high-visible fallback tier.
    """

    bounds = np.asarray(visible_range, dtype=np.float64)
    if (
        visible_pixels < 0
        or amodal_pixels < 0
        or bounds.shape != (2,)
        or not 0.0 <= bounds[0] < bounds[1] <= 1.0
        or percent_bins < 1
    ):
        raise ViewSelectionError("invalid visibility percentage inputs")
    lower_gate = int(math.ceil(float(bounds[0]) * percent_bins - 1.0e-12))
    upper_gate = int(math.floor(float(bounds[1]) * percent_bins + 1.0e-12))
    if amodal_pixels:
        floor_bin = (percent_bins * visible_pixels) // amodal_pixels
        ceil_bin = (
            percent_bins * visible_pixels + amodal_pixels - 1
        ) // amodal_pixels
        fraction = float(visible_pixels / amodal_pixels)
    else:
        floor_bin = 0
        ceil_bin = 0
        fraction = 0.0
    unit_interval_pass = bool(amodal_pixels and visible_pixels <= amodal_pixels)
    lower_pass = bool(unit_interval_pass and ceil_bin >= lower_gate)
    primary = bool(lower_pass and floor_bin <= upper_gate)
    tier = (
        "primary"
        if primary
        else "high_visible_fallback"
        if lower_pass
        else "below_minimum"
        if unit_interval_pass
        else "invalid_above_one"
    )
    return {
        "policy_version": "integer-percent-floor-ceil-v1",
        "percent_bins": int(percent_bins),
        "fraction": fraction,
        "floor_bin": int(floor_bin),
        "ceil_bin": int(ceil_bin),
        "lower_gate_bin": lower_gate,
        "upper_gate_bin": upper_gate,
        "unit_interval_pass": unit_interval_pass,
        "lower_pass": lower_pass,
        "primary_pass": primary,
        "tier": tier,
    }


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


def _candidate_metrics(
    candidate: dict[str, Any],
    *,
    instance_mask: np.ndarray,
    amodal_mask: np.ndarray,
    target_instance_label: int,
    visible_range: list[float] | tuple[float, float] | np.ndarray,
    percent_bins: int,
) -> dict[str, Any]:
    instance = np.asarray(instance_mask)
    amodal = np.asarray(amodal_mask, dtype=np.bool_)
    if instance.ndim != 2 or amodal.shape != instance.shape:
        raise ViewSelectionError("instance/amodal preview shapes differ")
    visible = instance == int(target_instance_label)
    amodal_count = int(np.count_nonzero(amodal))
    visible_count = int(np.count_nonzero(visible))
    outside_count = int(np.count_nonzero(visible & ~amodal))
    visibility = visibility_percent_classification(
        visible_pixels=visible_count,
        amodal_pixels=amodal_count,
        visible_range=visible_range,
        percent_bins=percent_bins,
    )
    border_touch = bool(
        amodal_count
        and (
            amodal[0].any()
            or amodal[-1].any()
            or amodal[:, 0].any()
            or amodal[:, -1].any()
        )
    )
    return {
        "candidate": candidate,
        "amodal_mask": amodal,
        "amodal_pixels": amodal_count,
        "visible_pixels": visible_count,
        "visible_outside_amodal_pixels": outside_count,
        "visible_fraction": visibility["fraction"],
        "visibility_percent": visibility,
        "border_touch": border_touch,
    }


def _pair_novelty(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    policy: dict[str, Any],
    candidate_policy: dict[str, Any],
) -> float:
    left_candidate = left["candidate"]
    right_candidate = right["candidate"]
    left_camera = np.asarray(left_candidate["cam2world"], dtype=np.float64)
    right_camera = np.asarray(right_candidate["cam2world"], dtype=np.float64)
    dot = float(np.clip(left_camera[:3, 2] @ right_camera[:3, 2], -1.0, 1.0))
    direction = math.acos(dot) / math.pi
    mask_distance = 1.0 - _mask_iou(left["amodal_mask"], right["amodal_mask"])
    radius_values = np.asarray(
        candidate_policy["radius_hyperparameters"], dtype=np.float64
    )
    radius_span = max(float(radius_values.max() - radius_values.min()), 1.0e-8)
    radius = min(
        abs(float(left_candidate["radius"]) - float(right_candidate["radius"]))
        / radius_span,
        1.0,
    )
    look_left = np.asarray(left_candidate["look_at_render"], dtype=np.float64)
    look_right = np.asarray(right_candidate["look_at_render"], dtype=np.float64)
    look_at = min(float(np.linalg.norm(look_left - look_right)), 1.0)
    fov_range = np.asarray(candidate_policy["fov_range_degrees"], dtype=np.float64)
    fov_span = float(fov_range[1] - fov_range[0])
    fov = min(
        abs(
            float(left_candidate["fov_degrees"])
            - float(right_candidate["fov_degrees"])
        )
        / fov_span,
        1.0,
    )
    weights = policy["weights"]
    return float(
        float(weights["camera_direction"]) * direction
        + float(weights["mask_iou_distance"]) * mask_distance
        + float(weights["radius"]) * radius
        + float(weights["look_at"]) * look_at
        + float(weights["fov"]) * fov
    )


def select_diverse_views(
    *,
    candidates: list[dict[str, Any]],
    instance_masks: list[np.ndarray],
    amodal_masks: list[np.ndarray],
    target_instance_label: int,
    policy: dict[str, Any],
    candidate_policy: dict[str, Any],
) -> dict[str, Any]:
    """Select 1..8 eligible target views, stopping when novelty is exhausted."""

    if not (len(candidates) == len(instance_masks) == len(amodal_masks)):
        raise ViewSelectionError("candidate/mask counts differ")
    minimum = int(policy["minimum_views"])
    maximum = int(policy["maximum_views"])
    visible_range = np.asarray(policy["visible_fraction_range"], dtype=np.float64)
    minimum_pixels = int(policy["minimum_amodal_pixels_preview"])
    stop = float(policy["novelty_stop_threshold"])
    reject_border = bool(policy["reject_border_touch"])
    maximum_outside = int(
        policy.get("maximum_visible_outside_amodal_pixels_preview", 0)
    )
    percent_bins = int(policy.get("visibility_percent_bins", 100))
    if (
        minimum < 1
        or maximum < minimum
        or maximum > 8
        or visible_range.shape != (2,)
        or not 0.0 <= visible_range[0] < visible_range[1] <= 1.0
        or minimum_pixels < 1
        or maximum_outside < 0
        or percent_bins < 1
        or stop < 0.0
    ):
        raise ViewSelectionError("invalid view-selection policy")

    rows = [
        _candidate_metrics(
            candidate,
            instance_mask=instance,
            amodal_mask=amodal,
            target_instance_label=target_instance_label,
            visible_range=visible_range,
            percent_bins=percent_bins,
        )
        for candidate, instance, amodal in zip(
            candidates, instance_masks, amodal_masks, strict=True
        )
    ]
    rejection_counts = {
        "empty_or_too_small_amodal": 0,
        "border_touch": 0,
        "visible_fraction_below_minimum": 0,
        "visible_not_subset": 0,
    }
    primary: list[dict[str, Any]] = []
    high_visible_fallback: list[dict[str, Any]] = []
    for row in rows:
        if row["amodal_pixels"] < minimum_pixels:
            rejection_counts["empty_or_too_small_amodal"] += 1
            continue
        if reject_border and row["border_touch"]:
            rejection_counts["border_touch"] += 1
            continue
        if row["visible_outside_amodal_pixels"] > maximum_outside:
            rejection_counts["visible_not_subset"] += 1
            continue
        if not row["visibility_percent"]["lower_pass"]:
            rejection_counts["visible_fraction_below_minimum"] += 1
            continue
        if row["visibility_percent"]["primary_pass"]:
            primary.append(row)
        else:
            high_visible_fallback.append(row)
    eligible = primary if primary else high_visible_fallback
    selection_mode = (
        "primary_visible_10_90" if primary else "fallback_visible_gt_90"
    )
    if not eligible:
        return {
            "complete": False,
            "reason": "no_eligible_candidate",
            "candidate_count": len(rows),
            "eligible_count": 0,
            "primary_eligible_count": 0,
            "fallback_eligible_count": 0,
            "selection_mode": None,
            "visibility_quantization": {
                "policy_version": "integer-percent-floor-ceil-v1",
                "percent_bins": percent_bins,
                "lower_boundary_operator": "ceil",
                "upper_boundary_operator": "floor",
            },
            "rejection_counts": rejection_counts,
            "selected": [],
        }

    def initial_score(row: dict[str, Any]) -> tuple[float, int]:
        coverage = row["amodal_pixels"] / float(row["amodal_mask"].size)
        balance = 1.0 - abs(row["visible_fraction"] - 0.5) / 0.5
        index = int(row["candidate"]["candidate_index"])
        preference = float(row['candidate'].get('context_preference_score', 0.0))
        weight = float(policy.get('context_preference_weight', 0.0))
        if policy.get('representative_view_scoring') == 'visible-area-soft-v1':
            # Visibility eligibility is already enforced above. Prefer readable
            # projected detail without rejecting small objects or low angles.
            # Keep a nonzero score for fully visible fallback candidates.
            coverage = row['visible_pixels'] / float(row['amodal_mask'].size)
            center = float(np.mean(visible_range))
            balance = max(0.0, 1.0 - abs(row['visible_fraction'] - center) / 0.5)
            return coverage * (0.75 + 0.25 * balance) * (1.0 + weight * preference), -index
        return coverage * max(balance, 0.0) * (1.0 + weight * preference), -index

    remaining = list(eligible)
    selected = [max(remaining, key=initial_score)]
    remaining.remove(selected[0])
    selection_novelty = [1.0]
    reference_pixels = max(item['visible_pixels'] for item in eligible)
    while remaining and len(selected) < maximum:
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for row in remaining:
            novelty = min(
                _pair_novelty(
                    row,
                    chosen,
                    policy=policy,
                    candidate_policy=candidate_policy,
                )
                for chosen in selected
            )
            # Scale diversity by readable projected detail. This is a soft
            # preference: every eligible view remains selectable, including
            # small targets and edge-on views when they offer useful variety.
            coverage_preference = 1.0
            if policy.get('diverse_view_scoring') == 'novelty-visible-area-soft-v1':
                coverage_preference = float(np.sqrt(
                    row['visible_pixels'] / max(reference_pixels, 1)))
            scored.append(
                (novelty * coverage_preference * (1.0 + float(policy.get('context_preference_weight', 0.0))
                           * float(row['candidate'].get('context_preference_score', 0.0))),
                 -int(row["candidate"]["candidate_index"]), row)
            )
        novelty, _, best = max(scored, key=lambda value: (value[0], value[1]))
        if len(selected) >= minimum and novelty < stop:
            break
        selected.append(best)
        selection_novelty.append(float(novelty))
        remaining.remove(best)

    # One clear look at the target, on top of the diverse set. The 10-90% band
    # exists to guarantee occlusion is present, but it also means a consumer may
    # never see the object unoccluded: views above 90% surface only through the
    # fallback tier, which is consulted solely when the primary tier is empty.
    # This adds the least-occluded eligible view regardless of the band, and it
    # sits outside `maximum_views` on purpose so raising it never trades a
    # diverse view away for the clear one.
    unoccluded_index: int | None = None
    if bool(policy.get("require_unoccluded_view", True)):
        chosen = {id(row) for row in selected}
        outside = [row for row in primary + high_visible_fallback if id(row) not in chosen]
        best_already = max((row["visible_fraction"] for row in selected), default=0.0)
        if outside:
            clearest = max(
                outside,
                key=lambda row: (
                    row["visible_fraction"],
                    (row['visible_pixels'] * (1.0 + float(policy.get('context_preference_weight', 0.0))
                        * float(row['candidate'].get('context_preference_score', 0.0)))
                     if policy.get('representative_view_scoring') == 'visible-area-soft-v1' else 0.0),
                    float(row['candidate'].get('context_preference_score', 0.0)),
                    -int(row["candidate"]["candidate_index"]),
                ),
            )
            # Only spend a view on it when it actually beats what is already in.
            if clearest["visible_fraction"] > best_already:
                novelty = min(
                    (
                        _pair_novelty(
                            clearest,
                            row,
                            policy=policy,
                            candidate_policy=candidate_policy,
                        )
                        for row in selected
                    ),
                    default=1.0,
                )
                unoccluded_index = len(selected)
                selected.append(clearest)
                selection_novelty.append(float(novelty))

    if len(selected) < minimum:
        return {
            "complete": False,
            "reason": "minimum_views_not_met",
            "candidate_count": len(rows),
            "eligible_count": len(eligible),
            "primary_eligible_count": len(primary),
            "fallback_eligible_count": len(high_visible_fallback),
            "selection_mode": selection_mode,
            "visibility_quantization": {
                "policy_version": "integer-percent-floor-ceil-v1",
                "percent_bins": percent_bins,
                "lower_boundary_operator": "ceil",
                "upper_boundary_operator": "floor",
            },
            "rejection_counts": rejection_counts,
            "selected": [],
        }
    selected_records = []
    for view_index, (row, novelty) in enumerate(zip(selected, selection_novelty, strict=True)):
        candidate = dict(row["candidate"])
        candidate.update(
            {
                "view_index": view_index,
                "amodal_pixels_preview": row["amodal_pixels"],
                "visible_pixels_preview": row["visible_pixels"],
                "visible_outside_amodal_pixels_preview": row[
                    "visible_outside_amodal_pixels"
                ],
                "visible_fraction_preview": row["visible_fraction"],
                "visibility_percent_preview": row["visibility_percent"],
                "selection_novelty": novelty,
                # Marks the extra clear view so a consumer can find the
                # unoccluded look without re-deriving it from the fractions.
                "unoccluded_view": view_index == unoccluded_index,
            }
        )
        selected_records.append(candidate)
    return {
        "complete": True,
        "reason": None,
        "candidate_count": len(rows),
        "eligible_count": len(eligible),
        "primary_eligible_count": len(primary),
        "fallback_eligible_count": len(high_visible_fallback),
        "selection_mode": selection_mode,
        "visibility_quantization": {
            "policy_version": "integer-percent-floor-ceil-v1",
            "percent_bins": percent_bins,
            "lower_boundary_operator": "ceil",
            "upper_boundary_operator": "floor",
        },
        "rejection_counts": rejection_counts,
        "selected_count": len(selected_records),
        "unoccluded_view_index": unoccluded_index,
        "selected": selected_records,
    }
