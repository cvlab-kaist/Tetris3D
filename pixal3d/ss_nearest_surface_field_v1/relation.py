"""Pure nearest-winner to physical-relation mapping for SS R16 control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ..datasets.comob_simulation_relations import (
    PHYSICAL_RELATION_IDS,
    PHYSICAL_RELATION_NAMES,
    PHYSICAL_RELATION_ONTO,
)
from .geometry import NearestSurfaceField


class NearestSurfaceRelationError(ValueError):
    """Raised when relation evidence differs from the geometry winner ABI."""


@dataclass(frozen=True)
class NearestSurfaceRelationField:
    """Relation tensors aligned with one immutable nearest-surface build."""

    ids: np.ndarray
    valid_mask: np.ndarray
    counts: np.ndarray
    object_ids: tuple[str, ...]


def _source_object_ids(source_ids: tuple[str, ...]) -> tuple[str, ...]:
    result: list[str] = []
    for expected_ordinal, source_id in enumerate(source_ids):
        parts = str(source_id).split(":", 2)
        if (
            len(parts) != 3
            or parts[0] != f"{expected_ordinal:06d}"
            or not parts[2]
        ):
            raise NearestSurfaceRelationError(
                "nearest-surface source ID contract differs"
            )
        result.append(parts[2])
    if len(result) != len(set(result)):
        raise NearestSurfaceRelationError(
            "nearest-surface source object IDs are not unique"
        )
    return tuple(result)


def _relation_id(value: int | str) -> int:
    if isinstance(value, bool):
        raise NearestSurfaceRelationError("relation ID cannot be bool")
    if isinstance(value, str):
        if value not in PHYSICAL_RELATION_IDS:
            raise NearestSurfaceRelationError(
                f"unknown physical relation name: {value!r}"
            )
        return int(PHYSICAL_RELATION_IDS[value])
    if not isinstance(value, (int, np.integer)):
        raise NearestSurfaceRelationError(
            "physical relation must be a fixed name or integer ID"
        )
    relation_id = int(value)
    if relation_id not in PHYSICAL_RELATION_NAMES:
        raise NearestSurfaceRelationError(
            f"physical relation ID is outside the active vocabulary: {relation_id}"
        )
    return relation_id


def build_nearest_surface_relation_field(
    *,
    field: NearestSurfaceField,
    relation_by_object_id: Mapping[str, int | str],
) -> NearestSurfaceRelationField:
    """Map the *same* field winner array to relation IDs without geometry I/O.

    The output shares the field's native x-major flatten order.  Explicit
    ``none`` remains a valid label inside the active band; only cells outside
    ``near_mask`` are invalid.  Analytic-floor winner ``-1`` is always ONTO.
    """
    if not isinstance(relation_by_object_id, Mapping):
        raise NearestSurfaceRelationError(
            "relation_by_object_id must be a mapping"
        )
    object_ids = _source_object_ids(field.source_ids)
    normalized_mapping = {
        str(object_id): _relation_id(value)
        for object_id, value in relation_by_object_id.items()
    }
    if (
        any(not object_id for object_id in normalized_mapping)
        or set(normalized_mapping) != set(object_ids)
    ):
        raise NearestSurfaceRelationError(
            "nearest-surface sources differ from relation mapping"
        )
    type_by_source = np.asarray(
        [normalized_mapping[object_id] for object_id in object_ids],
        dtype=np.int64,
    )
    source = np.asarray(field.nearest_source_ordinal, dtype=np.int32)
    valid = np.asarray(field.near_mask, dtype=np.bool_).copy()
    if source.shape != valid.shape or source.ndim != 1:
        raise NearestSurfaceRelationError(
            "nearest winner and active-band arrays are not flat-aligned"
        )
    ids = np.zeros(len(valid), dtype=np.int64)
    floor_rows = valid & (source == -1)
    object_rows = valid & (source >= 0)
    if np.any(valid & ~(floor_rows | object_rows)):
        raise NearestSurfaceRelationError(
            "active nearest-surface cell has no source winner"
        )
    if object_rows.any():
        winners = source[object_rows].astype(np.int64)
        if np.any(winners >= len(type_by_source)):
            raise NearestSurfaceRelationError(
                "nearest-surface source ordinal is out of range"
            )
        ids[object_rows] = type_by_source[winners]
    ids[floor_rows] = PHYSICAL_RELATION_ONTO
    if np.any(ids[~valid] != 0):
        raise NearestSurfaceRelationError(
            "relation ID survives outside the nearest-surface band"
        )
    counts = np.bincount(
        ids[valid], minlength=max(PHYSICAL_RELATION_NAMES) + 1
    ).astype(np.int64, copy=False)
    return NearestSurfaceRelationField(
        ids=np.ascontiguousarray(ids),
        valid_mask=np.ascontiguousarray(valid),
        counts=np.ascontiguousarray(counts),
        object_ids=object_ids,
    )


__all__ = [
    "NearestSurfaceRelationError",
    "NearestSurfaceRelationField",
    "build_nearest_surface_relation_field",
]
