from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExactPreparedCondition:
    """Model-ready exact successor condition without legacy type dispatch."""

    prepared: Any
    geometry: Any
    crop_global_native: Any
    scene_patch_native: Any
    projected_features: Any
    cond: dict[str, Any]
    neg_cond: dict[str, Any]
    depth_field: Any
    exact_field: Any
    audit: dict[str, object]
