"""Shared, topology-aware classifier-free condition dropout."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from typing import Any, Callable, Mapping, Sequence

import torch


CFG_IMAGE_ONLY = "image_only"
CFG_ALL_CONDITIONS = "all_conditions"
CFG_MODES = (CFG_IMAGE_ONLY, CFG_ALL_CONDITIONS)
SPARSE_STRUCTURE_FAMILY = "sparse_structure"
SHAPE_SLAT_FAMILY = "shape_slat"
SPARSE_STRUCTURE_GROUPS = (
    "global_image",
    "rayfill",
    "depth",
    "occupancy",
    "occupancy_normal",
)
SHAPE_SLAT_GROUPS = (
    "image",
    "surface_usdf",
    "surface_direction",
    "surface_normal",
    "interaction_type",
)
SHAPE_SLAT_COMPONENT_GROUPS = SHAPE_SLAT_GROUPS[1:]

CONDITIONWISE_CFG_BEHAVIOR_SHA256 = (
    "3252a9e45784f23c2e2d8a3873cec18b4d75533e88c32b102f81935b2f9b4e3f"
)


class ConditionwiseCfgError(ValueError):
    """Raised before RNG/model mutation when the CFG contract is invalid."""


def normalize_cfg_mode(value: str | None) -> str:
    """Normalize the omitted legacy default without widening accepted values."""
    mode = CFG_IMAGE_ONLY if value is None else value
    if not isinstance(mode, str) or mode not in CFG_MODES:
        raise ConditionwiseCfgError(
            f"cfg_conditioning_mode must be one of {CFG_MODES}"
        )
    return mode


def _probability(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConditionwiseCfgError(f"{label} must be a finite number in [0,1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ConditionwiseCfgError(f"{label} must be a finite number in [0,1]")
    return result


def registry_for_family(model_family: str) -> tuple[str, ...]:
    if model_family == SPARSE_STRUCTURE_FAMILY:
        return SPARSE_STRUCTURE_GROUPS
    if model_family == SHAPE_SLAT_FAMILY:
        return SHAPE_SLAT_GROUPS
    raise ConditionwiseCfgError(f"unknown conditionwise CFG model family: {model_family!r}")


def sparse_structure_active_groups(spatial_spec: Any) -> tuple[str, ...]:
    """Return SS groups from real attention topology switches."""
    active = ["global_image"]
    if bool(spatial_spec.use_rayfill):
        active.append("rayfill")
    if bool(spatial_spec.use_depth):
        active.append("depth")
    if bool(spatial_spec.use_occupancy):
        active.extend(("occupancy", "occupancy_normal"))
    return tuple(group for group in SPARSE_STRUCTURE_GROUPS if group in active)


def shape_slat_active_groups(interaction_spec: Any) -> tuple[str, ...]:
    """Return Shape-SLat groups from the typed interaction switches."""
    enabled = {
        "image": True,
        "surface_usdf": bool(interaction_spec.use_usdf_embedding),
        "surface_direction": bool(
            interaction_spec.use_source_to_target_direction
        ),
        "surface_normal": bool(interaction_spec.use_nearby_surface_normal),
        "interaction_type": bool(
            interaction_spec.use_interaction_type_embedding
        ),
    }
    return tuple(group for group in SHAPE_SLAT_GROUPS if enabled[group])


@dataclass(frozen=True)
class ConditionwiseCfgSpec:
    """Validated owner-specific dropout semantics."""

    mode: str
    model_family: str | None
    p_uncond: float
    registry: tuple[str, ...]
    active_groups: tuple[str, ...]
    independent_probabilities: tuple[tuple[str, float], ...]

    @property
    def probability_map(self) -> dict[str, float]:
        return dict(self.independent_probabilities)

    def semantic_payload(self) -> dict[str, Any]:
        payload = {
            "behavior_sha256": CONDITIONWISE_CFG_BEHAVIOR_SHA256,
            "mode": self.mode,
            "p_uncond": self.p_uncond,
        }
        if self.mode == CFG_ALL_CONDITIONS:
            payload.update(
                {
                    "model_family": self.model_family,
                    "ordered_registry": list(self.registry),
                    "topology_active_groups": list(self.active_groups),
                    "independent_probabilities": {
                        group: probability
                        for group, probability in self.independent_probabilities
                    },
                    "joint_rng_purpose": "cfg_joint_dropout",
                    "independent_rng_prefix": "cfg_independent_dropout/",
                }
            )
        return payload

    @property
    def identity_sha256(self) -> str:
        payload = json.dumps(
            self.semantic_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def normalize_conditionwise_cfg(
    *,
    mode: str | None,
    model_family: str | None,
    p_uncond: Any,
    independent_probabilities: Mapping[str, Any] | None,
    active_groups: Sequence[str] = (),
) -> ConditionwiseCfgSpec:
    """Validate probabilities against only the owning model-family registry."""
    normalized_mode = normalize_cfg_mode(mode)
    joint = _probability(p_uncond, label="p_uncond")
    raw = {} if independent_probabilities is None else independent_probabilities
    if not isinstance(raw, Mapping):
        raise ConditionwiseCfgError(
            "cfg_independent_dropout_probabilities must be a mapping"
        )
    if normalized_mode == CFG_IMAGE_ONLY:
        if raw:
            raise ConditionwiseCfgError(
                "image_only rejects cfg_independent_dropout_probabilities"
            )
        return ConditionwiseCfgSpec(
            mode=CFG_IMAGE_ONLY,
            model_family=None,
            p_uncond=joint,
            registry=(),
            active_groups=(),
            independent_probabilities=(),
        )

    if model_family is None:
        raise ConditionwiseCfgError("all_conditions requires a model family")
    registry = registry_for_family(model_family)
    active = tuple(active_groups)
    if len(set(active)) != len(active) or any(group not in registry for group in active):
        raise ConditionwiseCfgError("topology-active groups are not a registry subset")
    if active != tuple(group for group in registry if group in active):
        raise ConditionwiseCfgError("topology-active groups are not in registry order")
    unknown = sorted(set(raw) - set(registry))
    if unknown:
        raise ConditionwiseCfgError(f"unknown conditionwise CFG groups: {unknown}")
    normalized: list[tuple[str, float]] = []
    for group in registry:
        probability = _probability(
            raw.get(group, 0.0),
            label=f"cfg_independent_dropout_probabilities[{group!r}]",
        )
        if group not in active and probability > 0:
            raise ConditionwiseCfgError(
                f"topology-inactive group {group!r} cannot have positive dropout"
            )
        normalized.append((group, probability))
    return ConditionwiseCfgSpec(
        mode=CFG_ALL_CONDITIONS,
        model_family=model_family,
        p_uncond=joint,
        registry=registry,
        active_groups=active,
        independent_probabilities=tuple(normalized),
    )


@dataclass(frozen=True)
class ConditionwiseDropSchedule:
    """Sample-level joint, independent, and effective drop selectors."""

    spec: ConditionwiseCfgSpec
    joint: torch.Tensor
    independent: Mapping[str, torch.Tensor]
    effective: Mapping[str, torch.Tensor]
    fully_conditioned: torch.Tensor
    all_active_absent: torch.Tensor
    rng_purposes: tuple[str, ...]

    @property
    def batch_size(self) -> int:
        return int(self.joint.numel())

    @property
    def any_drop(self) -> torch.Tensor:
        if not self.spec.active_groups:
            return self.joint
        return torch.stack(
            [self.effective[group] for group in self.spec.active_groups], dim=0
        ).any(dim=0)

    def count_vector(self) -> torch.Tensor:
        """Return additive int64 counts; division happens only after world SUM."""
        values = [
            torch.tensor(self.batch_size, device=self.joint.device, dtype=torch.int64),
            self.joint.sum(dtype=torch.int64),
            self.fully_conditioned.sum(dtype=torch.int64),
            self.all_active_absent.sum(dtype=torch.int64),
        ]
        for group in self.spec.registry:
            values.extend(
                (
                    self.independent[group].sum(dtype=torch.int64),
                    self.effective[group].sum(dtype=torch.int64),
                )
            )
        return torch.stack(values).detach()


def _draw_mask(
    *,
    batch_size: int,
    probability: float,
    purpose: str,
    random_values: Callable[..., Any],
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    if probability == 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=device), False
    values = torch.as_tensor(
        random_values(batch_size, purpose=purpose),
        dtype=torch.float64,
        device=device,
    )
    if values.shape != (batch_size,) or not bool(torch.isfinite(values).all()):
        raise ConditionwiseCfgError("CFG RNG returned malformed values")
    if bool(((values < 0) | (values >= 1)).any()):
        raise ConditionwiseCfgError("CFG RNG values must lie in [0,1)")
    return values < probability, True


def sample_conditionwise_drop_schedule(
    spec: ConditionwiseCfgSpec,
    *,
    batch_size: int,
    random_values: Callable[..., Any],
    device: torch.device | str,
) -> ConditionwiseDropSchedule:
    if spec.mode != CFG_ALL_CONDITIONS:
        raise ConditionwiseCfgError("condition-wise schedule requires all_conditions")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ConditionwiseCfgError("CFG batch_size must be a positive integer")
    target = torch.device(device)
    joint, joint_called = _draw_mask(
        batch_size=batch_size,
        probability=spec.p_uncond,
        purpose="cfg_joint_dropout",
        random_values=random_values,
        device=target,
    )
    purposes: list[str] = ["cfg_joint_dropout"] if joint_called else []
    independent: dict[str, torch.Tensor] = {}
    effective: dict[str, torch.Tensor] = {}
    probabilities = spec.probability_map
    for group in spec.registry:
        purpose = f"cfg_independent_dropout/{group}"
        draw, called = _draw_mask(
            batch_size=batch_size,
            probability=probabilities[group],
            purpose=purpose,
            random_values=random_values,
            device=target,
        )
        if called:
            purposes.append(purpose)
        independent[group] = draw
        effective[group] = (
            joint | ((~joint) & draw)
            if group in spec.active_groups
            else torch.zeros_like(joint)
        )
    if spec.active_groups:
        stacked = torch.stack(
            [effective[group] for group in spec.active_groups], dim=0
        )
        fully_conditioned = ~stacked.any(dim=0)
        all_active_absent = stacked.all(dim=0)
    else:
        fully_conditioned = ~joint
        all_active_absent = joint.clone()
    return ConditionwiseDropSchedule(
        spec=spec,
        joint=joint,
        independent=independent,
        effective=effective,
        fully_conditioned=fully_conditioned,
        all_active_absent=all_active_absent,
        rng_purposes=tuple(purposes),
    )


def forced_conditionwise_drop_schedule(
    spec: ConditionwiseCfgSpec,
    *,
    batch_size: int,
    drop_groups: frozenset[str],
    device: torch.device | str,
) -> ConditionwiseDropSchedule:
    """Build an inference/debug subset selector without consuming RNG."""
    if spec.mode != CFG_ALL_CONDITIONS:
        raise ConditionwiseCfgError("forced group drops require all_conditions")
    if not isinstance(drop_groups, frozenset):
        raise ConditionwiseCfgError("drop_groups must be an immutable frozenset")
    unknown = sorted(drop_groups - set(spec.registry))
    inactive = sorted(drop_groups - set(spec.active_groups))
    if unknown:
        raise ConditionwiseCfgError(f"unknown forced-drop groups: {unknown}")
    if inactive:
        raise ConditionwiseCfgError(f"inactive forced-drop groups: {inactive}")
    target = torch.device(device)
    joint = torch.zeros(batch_size, dtype=torch.bool, device=target)
    independent = {
        group: torch.full(
            (batch_size,), group in drop_groups, dtype=torch.bool, device=target
        )
        for group in spec.registry
    }
    effective = {group: value.clone() for group, value in independent.items()}
    if spec.active_groups:
        stacked = torch.stack(
            [effective[group] for group in spec.active_groups], dim=0
        )
        fully = ~stacked.any(dim=0)
        all_absent = stacked.all(dim=0)
    else:
        fully = torch.ones_like(joint)
        all_absent = torch.zeros_like(joint)
    return ConditionwiseDropSchedule(
        spec=spec,
        joint=joint,
        independent=independent,
        effective=effective,
        fully_conditioned=fully,
        all_active_absent=all_absent,
        rng_purposes=(),
    )


def reduced_conditionwise_cfg_log(
    *,
    spec: ConditionwiseCfgSpec,
    count_parts: Sequence[torch.Tensor],
    world_reduce: Callable[[torch.Tensor], None] | None = None,
) -> dict[str, Any]:
    """SUM integer numerators first, then derive the sole status/W&B record."""
    if spec.mode != CFG_ALL_CONDITIONS or not count_parts:
        raise ConditionwiseCfgError("condition-wise count parts are missing")
    expected = 4 + 2 * len(spec.registry)
    if any(part.dtype != torch.int64 or part.shape != (expected,) for part in count_parts):
        raise ConditionwiseCfgError("condition-wise count vector schema differs")
    counts = torch.stack(list(count_parts), dim=0).sum(dim=0)
    if world_reduce is not None:
        world_reduce(counts)
    values = [int(value) for value in counts.detach().cpu().tolist()]
    total, joint, fully, all_absent = values[:4]
    if total <= 0:
        raise ConditionwiseCfgError("condition-wise total count must be positive")
    probabilities = spec.probability_map
    groups: dict[str, Any] = {}
    offset = 4
    for group in spec.registry:
        independent_count, effective_count = values[offset : offset + 2]
        offset += 2
        active = int(group in spec.active_groups)
        if not active and (independent_count != 0 or effective_count != 0):
            raise ConditionwiseCfgError("inactive group accumulated drop counts")
        groups[group] = {
            "active": active,
            "configured_probability": probabilities[group],
            "independent_draw_count": independent_count,
            "independent_draw_fraction": independent_count / total,
            "effective_drop_count": effective_count,
            "effective_drop_fraction": effective_count / total,
        }
    return {
        "mode": spec.mode,
        "model_family": spec.model_family,
        "identity_sha256": spec.identity_sha256,
        "total_sample_count": total,
        "joint_draw_count": joint,
        "joint_draw_fraction": joint / total,
        "fully_conditioned_count": fully,
        "fully_conditioned_fraction": fully / total,
        "all_active_absent_count": all_absent,
        "all_active_absent_fraction": all_absent / total,
        "groups": groups,
    }


def _dense_select(
    positive: torch.Tensor,
    negative: torch.Tensor,
    selector: torch.Tensor,
) -> torch.Tensor:
    if positive.shape != negative.shape or positive.device != negative.device:
        raise ConditionwiseCfgError("positive/negative dense condition differs")
    if selector.shape != (positive.shape[0],):
        raise ConditionwiseCfgError("dense selector batch shape differs")
    mask = selector.to(device=positive.device).reshape(
        -1, *([1] * (positive.ndim - 1))
    )
    return torch.where(mask, negative, positive)


def _sparse_select(positive: Any, negative: Any, selector: torch.Tensor) -> Any:
    if positive.coords is not negative.coords and not torch.equal(
        positive.coords, negative.coords
    ):
        raise ConditionwiseCfgError("positive/negative sparse rows differ")
    rows = selector.to(device=positive.feats.device)[
        positive.coords[:, 0].long()
    ].reshape(-1, 1)
    return positive.replace(
        torch.where(rows, negative.feats, positive.feats).contiguous()
    )


def apply_sparse_structure_dropout(
    positive: Mapping[str, torch.Tensor],
    negative: Mapping[str, torch.Tensor],
    schedule: ConditionwiseDropSchedule,
) -> dict[str, torch.Tensor]:
    """Apply SS joint and branch-local selectors without mutating inputs."""
    if schedule.spec.model_family != SPARSE_STRUCTURE_FAMILY:
        raise ConditionwiseCfgError("SS dropout received another model family")
    if tuple(positive) != tuple(negative):
        raise ConditionwiseCfgError("SS positive/negative ABI order differs")
    if not bool(schedule.any_drop.any()):
        return dict(positive)
    result = dict(positive)
    if bool(schedule.joint.any()):
        for key in result:
            result[key] = _dense_select(result[key], negative[key], schedule.joint)

    actions = {
        "global_image": (
            "global",
            *(('global_image_valid_weight',) if 'global_image_valid_weight' in result else ()),
        ),
        "rayfill": ("ray_valid_mask",),
        "depth": ("depth_valid_mask",),
        "occupancy": ("occupied_embedding_valid_mask",),
        "occupancy_normal": (
            "preoccupied_surface_normal",
            "occupied_normal_valid_mask",
        ),
    }
    for group in schedule.spec.active_groups:
        selector = schedule.effective[group] & ~schedule.joint
        if not bool(selector.any()):
            continue
        for key in actions[group]:
            if key not in result:
                raise ConditionwiseCfgError(f"SS all-condition ABI lacks {key!r}")
            result[key] = _dense_select(result[key], negative[key], selector)
    return result


def make_slat_component_mask(surface_field: Any, interaction_spec: Any) -> torch.Tensor:
    """Create contiguous ``surface_valid AND enabled`` mask in canonical order."""
    features = surface_field.feats
    if features.ndim != 2 or features.shape[1] != 10:
        raise ConditionwiseCfgError("Shape-SLat surface field must be [T,10]")
    valid = features[:, 9]
    if not bool(((valid == 0) | (valid == 1)).all()):
        raise ConditionwiseCfgError("surface_valid must be binary")
    enabled = torch.tensor(
        [
            bool(interaction_spec.use_usdf_embedding),
            bool(interaction_spec.use_source_to_target_direction),
            bool(interaction_spec.use_nearby_surface_normal),
            bool(interaction_spec.use_interaction_type_embedding),
        ],
        device=features.device,
        dtype=torch.bool,
    )
    return (valid.bool().reshape(-1, 1) & enabled.reshape(1, 4)).contiguous()


def make_slat_all_condition_negative(
    positive: Mapping[str, Any],
    interaction_spec: Any,
) -> dict[str, Any]:
    """Construct the exact joint Shape-SLat negative on the same sparse rows."""
    required = {
        "global",
        "proj",
        "surface_field",
        "surface_component_valid_mask",
        "interaction_type_ids",
    }
    if not required.issubset(positive):
        raise ConditionwiseCfgError("Shape-SLat positive context is incomplete")
    result: dict[str, Any] = {}
    for key, value in positive.items():
        if key == "global":
            result[key] = torch.zeros_like(value)
        elif key.endswith("valid_weight"):
            if hasattr(value, "feats"):
                result[key] = value.replace(torch.ones_like(value.feats).contiguous())
            else:
                result[key] = torch.ones_like(value)
        elif key == "proj":
            result[key] = value.replace(torch.zeros_like(value.feats).contiguous())
        elif key == "surface_field":
            result[key] = value.replace(torch.zeros_like(value.feats).contiguous())
        elif key == "surface_component_valid_mask":
            result[key] = torch.zeros_like(value, dtype=torch.bool).contiguous()
        elif key == "interaction_type_ids":
            result[key] = torch.full_like(
                value,
                int(interaction_spec.generic_interaction_type_id),
                dtype=torch.int64,
            ).contiguous()
        else:
            raise ConditionwiseCfgError(f"unknown Shape-SLat context key: {key!r}")
    negative_surface = result["surface_field"]
    positive_surface = positive["surface_field"]
    if (
        negative_surface.coords is not positive_surface.coords
        or negative_surface.coords.data_ptr() != positive_surface.coords.data_ptr()
    ):
        raise AssertionError("joint negative did not preserve the exact coords object")
    return result


def apply_shape_slat_dropout(
    positive: Mapping[str, Any],
    negative: Mapping[str, Any],
    schedule: ConditionwiseDropSchedule,
    interaction_spec: Any,
) -> dict[str, Any]:
    """Apply joint/image/component selectors on sparse Shape-SLat rows."""
    if schedule.spec.model_family != SHAPE_SLAT_FAMILY:
        raise ConditionwiseCfgError("Shape-SLat dropout received another family")
    if tuple(positive) != tuple(negative):
        raise ConditionwiseCfgError("Shape-SLat positive/negative ABI order differs")
    if not bool(schedule.any_drop.any()):
        return dict(positive)
    result = dict(positive)
    coords = positive["surface_field"].coords

    if bool(schedule.joint.any()):
        for key, value in list(result.items()):
            if key in {"global", "global_image_valid_weight"}:
                result[key] = _dense_select(value, negative[key], schedule.joint)
            elif hasattr(value, "feats"):
                result[key] = _sparse_select(value, negative[key], schedule.joint)
            else:
                row_selector = schedule.joint.to(value.device)[
                    coords[:, 0].long()
                ]
                mask = row_selector.reshape(-1, *([1] * (value.ndim - 1)))
                result[key] = torch.where(mask, negative[key], value).contiguous()

    image_selector = schedule.effective["image"] & ~schedule.joint
    if bool(image_selector.any()):
        for key in (
            "global",
            "global_image_valid_weight",
            "proj",
            "proj_dino_valid_weight",
            "proj_naf_valid_weight",
        ):
            if key not in result:
                continue
            value = result[key]
            result[key] = (
                _sparse_select(value, negative[key], image_selector)
                if hasattr(value, "feats")
                else _dense_select(value, negative[key], image_selector)
            )

    component_mask = result["surface_component_valid_mask"]
    if component_mask.dtype != torch.bool or component_mask.shape != (
        coords.shape[0],
        4,
    ):
        raise ConditionwiseCfgError("surface component mask must be bool [T,4]")
    row_batches = coords[:, 0].long()
    component_mask = component_mask.clone()
    for column, group in enumerate(SHAPE_SLAT_COMPONENT_GROUPS):
        selector = schedule.effective[group] & ~schedule.joint
        if bool(selector.any()):
            component_mask[:, column] &= ~selector.to(component_mask.device)[
                row_batches
            ]
    result["surface_component_valid_mask"] = component_mask.contiguous()

    type_selector = schedule.effective["interaction_type"] & ~schedule.joint
    if bool(type_selector.any()):
        ids = result["interaction_type_ids"]
        rows = type_selector.to(ids.device)[row_batches]
        generic = torch.full_like(
            ids,
            int(interaction_spec.generic_interaction_type_id),
            dtype=torch.int64,
        )
        result["interaction_type_ids"] = torch.where(rows, generic, ids).contiguous()
    return result


__all__ = [
    "CFG_ALL_CONDITIONS",
    "CFG_IMAGE_ONLY",
    "CONDITIONWISE_CFG_BEHAVIOR_SHA256",
    "ConditionwiseCfgError",
    "ConditionwiseCfgSpec",
    "ConditionwiseDropSchedule",
    "SHAPE_SLAT_COMPONENT_GROUPS",
    "SHAPE_SLAT_FAMILY",
    "SHAPE_SLAT_GROUPS",
    "SPARSE_STRUCTURE_FAMILY",
    "SPARSE_STRUCTURE_GROUPS",
    "apply_shape_slat_dropout",
    "apply_sparse_structure_dropout",
    "forced_conditionwise_drop_schedule",
    "make_slat_all_condition_negative",
    "make_slat_component_mask",
    "normalize_cfg_mode",
    "normalize_conditionwise_cfg",
    "reduced_conditionwise_cfg_log",
    "registry_for_family",
    "sample_conditionwise_drop_schedule",
    "shape_slat_active_groups",
    "sparse_structure_active_groups",
]
