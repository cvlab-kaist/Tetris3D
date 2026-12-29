"""Narrow resume compatibility for unweighting SS direction/normal inputs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .config import (
    SSNearestSurfaceFieldSpec,
    UNIT_VECTOR_PROXIMITY_POLICY,
    WEIGHTED_PROXIMITY_POLICY,
)


def upgrade_weighted_surface_specs(value: Any) -> tuple[Any, int]:
    """Copy a config/identity, changing only explicitly weighted field specs."""
    result = deepcopy(value)
    count = 0

    def visit(node: Any) -> None:
        nonlocal count
        if isinstance(node, dict):
            if (
                node.get("schema_version") == SSNearestSurfaceFieldSpec.schema_version
                and node.get("distance_policy") == WEIGHTED_PROXIMITY_POLICY
            ):
                node["distance_policy"] = UNIT_VECTOR_PROXIMITY_POLICY
                count += 1
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(result)
    return result, count


class UnitVectorSamplerResumeMixin:
    """Keep the native sampler cursor when only vector weighting changes."""

    def _prepare_data_sampler_checkpoint_load(self, misc_ckpt):
        if (
            self.ss_nearest_surface_field_spec.distance_policy
            == UNIT_VECTOR_PROXIMITY_POLICY
        ):
            sampler_state = misc_ckpt.get("data_sampler", {})
            get_identity = getattr(self.data_sampler, "resume_identity", None)
            if isinstance(sampler_state, dict) and callable(get_identity):
                converted, count = upgrade_weighted_surface_specs(
                    sampler_state.get("resume_identity")
                )
                if count and converted == get_identity():
                    misc_ckpt["data_sampler"] = {
                        **sampler_state, "resume_identity": converted,
                    }
                    if self.is_master:
                        print(
                            "[SS-UNIT-VECTORS] weighted -> unit vectors; "
                            "same data/order, sampler cursor preserved; "
                            "RAW/EMA/optimizer/step use native resume",
                            flush=True,
                        )
        return super()._prepare_data_sampler_checkpoint_load(misc_ckpt)
