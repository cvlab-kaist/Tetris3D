"""Successor-only CFG coupling and occlusion semantics."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Any, Callable, Mapping

import torch

from ..modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    SHAPE_SLAT_FAMILY,
    SPARSE_STRUCTURE_FAMILY,
    ConditionwiseCfgSpec,
    ConditionwiseDropSchedule,
    sample_conditionwise_drop_schedule,
)


CFG_SEMANTICS_SCHEMA = "pixal3d_amodal_cfg_semantics_v1"
LEGACY_IMAGE_DROP = "legacy"
UNCONDITIONAL_NO_OCCLUSION = "unconditional_no_occlusion"
IMAGE_DROP_BEHAVIORS = (LEGACY_IMAGE_DROP, UNCONDITIONAL_NO_OCCLUSION)


class AmodalCfgSemanticsError(ValueError):
    """Raised before training RNG/model execution when semantics are invalid."""


@dataclass(frozen=True)
class AmodalCfgSemanticsSpec:
    """Validated successor-only additions to the frozen CFG registry.

    ``coupled_dropout_groups`` names logical draws while retaining the original
    per-component registry and component masks.  This is important for Shape-
    SLat: uSDF, direction, and normal stay separately addressable in the model,
    but one Bernoulli draw removes all three together during training.
    """

    image_drop_behavior: str = LEGACY_IMAGE_DROP
    coupled_dropout_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    relation_requires_surface_geometry: bool = False

    @property
    def active(self) -> bool:
        return bool(
            self.image_drop_behavior != LEGACY_IMAGE_DROP
            or self.coupled_dropout_groups
            or self.relation_requires_surface_geometry
        )

    @property
    def coupling_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.coupled_dropout_groups)

    @property
    def member_to_coupling(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for name, members in self.coupled_dropout_groups:
            result.update({member: name for member in members})
        return result

    def semantic_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": CFG_SEMANTICS_SCHEMA,
            "image_drop_behavior": self.image_drop_behavior,
            "coupled_dropout_groups": {
                name: list(members)
                for name, members in self.coupled_dropout_groups
            },
        }
        if self.relation_requires_surface_geometry:
            payload["relation_requires_surface_geometry"] = True
        return payload

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | None,
        *,
        conditionwise_spec: ConditionwiseCfgSpec,
    ) -> "AmodalCfgSemanticsSpec":
        raw = {} if value is None else value
        if not isinstance(raw, Mapping):
            raise AmodalCfgSemanticsError(
                "cfg_conditioning_semantics must be a mapping"
            )
        allowed = {
            "image_drop_behavior",
            "coupled_dropout_groups",
            "relation_requires_surface_geometry",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise AmodalCfgSemanticsError(
                f"unknown cfg_conditioning_semantics fields: {unknown}"
            )
        behavior = raw.get("image_drop_behavior", LEGACY_IMAGE_DROP)
        if behavior not in IMAGE_DROP_BEHAVIORS:
            raise AmodalCfgSemanticsError(
                f"image_drop_behavior must be one of {IMAGE_DROP_BEHAVIORS}"
            )
        relation_dependency = raw.get(
            "relation_requires_surface_geometry", False
        )
        if not isinstance(relation_dependency, bool):
            raise AmodalCfgSemanticsError(
                "relation_requires_surface_geometry must be bool"
            )
        coupled_raw = raw.get("coupled_dropout_groups", {})
        if not isinstance(coupled_raw, Mapping):
            raise AmodalCfgSemanticsError(
                "coupled_dropout_groups must be a mapping"
            )
        if (
            behavior != LEGACY_IMAGE_DROP
            or coupled_raw
            or relation_dependency
        ) and (
            conditionwise_spec.mode != CFG_ALL_CONDITIONS
        ):
            raise AmodalCfgSemanticsError(
                "successor CFG semantics require all_conditions mode"
            )

        registry = conditionwise_spec.registry
        registry_index = {name: index for index, name in enumerate(registry)}
        probability_map = conditionwise_spec.probability_map
        active = set(conditionwise_spec.active_groups)
        seen_members: set[str] = set()
        normalized: list[tuple[str, tuple[str, ...]]] = []
        for name, members_raw in coupled_raw.items():
            if not isinstance(name, str) or not name:
                raise AmodalCfgSemanticsError(
                    "coupled dropout names must be non-empty strings"
                )
            if (
                not isinstance(members_raw, (list, tuple))
                or isinstance(members_raw, (str, bytes))
            ):
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} must list registry members"
                )
            members = tuple(members_raw)
            if len(members) < 2 or len(set(members)) != len(members):
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} needs at least two unique members"
                )
            if any(not isinstance(member, str) for member in members):
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} members must be strings"
                )
            unknown_members = sorted(set(members) - set(registry))
            inactive_members = sorted(set(members) - active)
            overlaps = sorted(set(members) & seen_members)
            if unknown_members:
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} has unknown members: {unknown_members}"
                )
            if inactive_members:
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} has inactive members: {inactive_members}"
                )
            if overlaps:
                raise AmodalCfgSemanticsError(
                    f"coupled dropout members overlap: {overlaps}"
                )
            canonical = tuple(sorted(members, key=registry_index.__getitem__))
            if members != canonical:
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} must follow registry order"
                )
            probabilities = {probability_map[member] for member in members}
            if len(probabilities) != 1:
                raise AmodalCfgSemanticsError(
                    f"coupled dropout {name!r} members need equal probabilities"
                )
            seen_members.update(members)
            normalized.append((name, members))
        normalized.sort(key=lambda item: registry_index[item[1][0]])
        return cls(
            image_drop_behavior=behavior,
            coupled_dropout_groups=tuple(normalized),
            relation_requires_surface_geometry=relation_dependency,
        )


def bind_slat_relation_to_surface_geometry(
    context: Mapping[str, Any],
    *,
    generic_interaction_type_id: int,
) -> dict[str, Any]:
    """Remove a Shape-SLat relation wherever no geometry component remains.

    The operation runs on the real post-CFG component mask.  Therefore a
    relation-only dropout remains possible, while a shared surface-geometry
    dropout necessarily removes the relation as well.
    """
    mask = context.get("surface_component_valid_mask")
    relation_ids = context.get("interaction_type_ids")
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.ndim != 2
        or mask.shape[1] != 4
        or not mask.is_contiguous()
    ):
        raise AmodalCfgSemanticsError(
            "Shape-SLat relation dependency requires contiguous bool [T,4] mask"
        )
    if (
        not isinstance(relation_ids, torch.Tensor)
        or relation_ids.dtype != torch.int64
        or relation_ids.shape != (mask.shape[0],)
        or relation_ids.device != mask.device
        or not relation_ids.is_contiguous()
    ):
        raise AmodalCfgSemanticsError(
            "Shape-SLat relation dependency requires row-aligned int64 IDs"
        )
    if (
        isinstance(generic_interaction_type_id, bool)
        or not isinstance(generic_interaction_type_id, int)
        or generic_interaction_type_id < 0
    ):
        raise AmodalCfgSemanticsError(
            "generic_interaction_type_id must be a non-negative int"
        )

    result = dict(context)
    bound_mask = mask.clone()
    geometry_active = bound_mask[:, :3].any(dim=1)
    bound_mask[:, 3] &= geometry_active
    generic = torch.full_like(
        relation_ids,
        int(generic_interaction_type_id),
        dtype=torch.int64,
    )
    result["surface_component_valid_mask"] = bound_mask.contiguous()
    result["interaction_type_ids"] = torch.where(
        bound_mask[:, 3], relation_ids, generic
    ).contiguous()
    return result


def extend_conditionwise_identity(
    base_identity: Mapping[str, Any],
    semantics: AmodalCfgSemanticsSpec,
) -> dict[str, Any]:
    """Bind opt-in semantics into native-resume identity."""
    if not semantics.active:
        return dict(base_identity)
    payload = dict(base_identity)
    payload.pop("identity_sha256", None)
    payload["amodal_cfg_semantics"] = semantics.semantic_payload()
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return {**payload, "identity_sha256": hashlib.sha256(encoded).hexdigest()}


def sample_coupled_drop_schedule(
    conditionwise_spec: ConditionwiseCfgSpec,
    semantics: AmodalCfgSemanticsSpec,
    *,
    batch_size: int,
    random_values: Callable[..., Any],
    device: torch.device | str,
) -> ConditionwiseDropSchedule:
    """Run the canonical sampler while sharing one RNG draw per logical set."""
    if not semantics.coupled_dropout_groups:
        return sample_conditionwise_drop_schedule(
            conditionwise_spec,
            batch_size=batch_size,
            random_values=random_values,
            device=device,
        )
    member_to_name = semantics.member_to_coupling
    cache: dict[str, Any] = {}
    actual_purposes: list[str] = []

    def coupled_random_values(size: int, *, purpose: str):
        prefix = "cfg_independent_dropout/"
        member = purpose[len(prefix) :] if purpose.startswith(prefix) else None
        coupling = member_to_name.get(member) if member is not None else None
        actual = f"{prefix}{coupling}" if coupling is not None else purpose
        if actual not in cache:
            cache[actual] = random_values(size, purpose=actual)
            actual_purposes.append(actual)
        return cache[actual]

    schedule = sample_conditionwise_drop_schedule(
        conditionwise_spec,
        batch_size=batch_size,
        random_values=coupled_random_values,
        device=device,
    )
    return replace(schedule, rng_purposes=tuple(actual_purposes))


def image_absent_mask(
    schedule: ConditionwiseDropSchedule | None,
    *,
    batch_size: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Return samples for which no image-derived condition remains.

    Shape-SLat owns one image group.  SS splits global image and spatial
    rayfill in the frozen registry, so an image is absent only when every
    active image-derived group is absent.  A joint unconditional draw always
    satisfies this rule.
    """
    target = torch.device(device)
    if schedule is None:
        return torch.zeros(batch_size, dtype=torch.bool, device=target)
    if schedule.batch_size != batch_size:
        raise AmodalCfgSemanticsError("CFG image-absence batch size differs")
    family = schedule.spec.model_family
    if family == SHAPE_SLAT_FAMILY:
        members = ("image",)
    elif family == SPARSE_STRUCTURE_FAMILY:
        members = tuple(
            group
            for group in ("global_image", "rayfill")
            if group in schedule.spec.active_groups
        )
    else:
        raise AmodalCfgSemanticsError("CFG image-absence family differs")
    if not members:
        raise AmodalCfgSemanticsError("active CFG topology has no image group")
    return torch.stack(
        [schedule.effective[group].to(device=target) for group in members],
        dim=0,
    ).all(dim=0)


def suppress_ss_occlusion_for_absent_image(
    condition: Mapping[str, torch.Tensor],
    absent: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Remove image payload and occlusion-null mixing on selected SS rows.

    The model ABI is fixed, so an absent mask is represented by validity one,
    not by deleting a dictionary key.  Consequently ``1-validity`` is exactly
    zero and the learned occlusion-null embedding cannot enter either global
    or projected image context.
    """
    result = dict(condition)
    if not bool(absent.any()):
        return result
    global_payload = result.get("global")
    if not isinstance(global_payload, torch.Tensor):
        raise AmodalCfgSemanticsError("SS image suppression lacks global payload")
    if absent.shape != (global_payload.shape[0],):
        raise AmodalCfgSemanticsError("SS image suppression selector differs")

    def select_dense(value: torch.Tensor, replacement: torch.Tensor) -> torch.Tensor:
        mask = absent.to(device=value.device).reshape(
            -1, *([1] * (value.ndim - 1))
        )
        return torch.where(mask, replacement, value).contiguous()

    for key in ("global", "proj"):
        value = result.get(key)
        if not isinstance(value, torch.Tensor):
            raise AmodalCfgSemanticsError(f"SS image suppression lacks {key!r}")
        result[key] = select_dense(value, torch.zeros_like(value))
    for key in ("global_image_valid_weight", "image_valid_weight"):
        value = result.get(key)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise AmodalCfgSemanticsError(
                f"SS image suppression has non-tensor {key!r}"
            )
        result[key] = select_dense(value, torch.ones_like(value))
    return result


def no_op_amodal_roles(
    visible: torch.Tensor,
    invisible: torch.Tensor,
    absent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make visible-to-invisible attention an exact no-op without fake roles."""
    if visible.shape != invisible.shape or visible.dtype != torch.bool:
        raise AmodalCfgSemanticsError("amodal role tensors differ")
    if invisible.dtype != torch.bool or absent.shape != (visible.shape[0],):
        raise AmodalCfgSemanticsError("amodal role selector differs")
    keep = ~absent.to(device=visible.device)
    keep = keep.reshape(-1, *([1] * (visible.ndim - 1)))
    return (visible & keep).contiguous(), (invisible & keep).contiguous()


__all__ = [
    "AmodalCfgSemanticsError",
    "AmodalCfgSemanticsSpec",
    "CFG_SEMANTICS_SCHEMA",
    "LEGACY_IMAGE_DROP",
    "UNCONDITIONAL_NO_OCCLUSION",
    "bind_slat_relation_to_surface_geometry",
    "extend_conditionwise_identity",
    "image_absent_mask",
    "no_op_amodal_roles",
    "sample_coupled_drop_schedule",
    "suppress_ss_occlusion_for_absent_image",
]
