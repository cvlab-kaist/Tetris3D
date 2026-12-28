"""Exact scene-wide relative-scale evidence."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import unicodedata
from typing import Iterable, Mapping, Any

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.rational import Rational

GRID_QUANTUM = Fraction(1, 1_000_000_000)
MIN_RELATIVE_SCALE = Fraction(3, 10)


@dataclass(frozen=True, slots=True)
class ExtentSource:
    object_id: str
    intrinsic_max_span: int
    scale: Rational

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id:
            raise ContractError("object_id must be nonempty text")
        if unicodedata.normalize("NFC", self.object_id) != self.object_id:
            raise ContractError("object_id must be NFC")
        if isinstance(self.intrinsic_max_span, bool) or not isinstance(
            self.intrinsic_max_span, int
        ):
            raise ContractError("intrinsic_max_span must be an integer")
        if self.intrinsic_max_span <= 0 or self.scale.num <= 0:
            raise ContractError("extent span and scale must be positive")

    @property
    def extent(self) -> Fraction:
        return self.intrinsic_max_span * GRID_QUANTUM * self.scale.as_fraction()


@dataclass(frozen=True, slots=True)
class RelativeScaleEvidence:
    object_extents: tuple[tuple[str, Rational], ...]
    min_object_id: str
    max_object_id: str
    ratio: Rational

    def to_json(self) -> dict[str, Any]:
        return {
            "objects": [
                {"object_id": object_id, "intrinsic_scaled_extent": extent.to_json()}
                for object_id, extent in self.object_extents
            ],
            "relative_scale": {
                "min_object_id": self.min_object_id,
                "max_object_id": self.max_object_id,
                **self.ratio.to_json(),
            },
        }


def build_relative_scale_evidence(objects: Iterable[ExtentSource]) -> RelativeScaleEvidence:
    rows = list(objects)
    if not 2 <= len(rows) <= 5:
        raise ContractError("relative scale requires exactly 2--5 objects")
    if len({row.object_id for row in rows}) != len(rows):
        raise ContractError("object IDs must be unique")
    by_id = sorted(rows, key=lambda row: row.object_id.encode("utf-8"))
    values = {row.object_id: row.extent for row in by_id}
    minimum = min(values.values())
    maximum = max(values.values())
    min_id = min(
        (object_id for object_id, value in values.items() if value == minimum),
        key=lambda value: value.encode("utf-8"),
    )
    max_id = min(
        (object_id for object_id, value in values.items() if value == maximum),
        key=lambda value: value.encode("utf-8"),
    )
    ratio = minimum / maximum
    return RelativeScaleEvidence(
        object_extents=tuple(
            (row.object_id, Rational.from_fraction(values[row.object_id])) for row in by_id
        ),
        min_object_id=min_id,
        max_object_id=max_id,
        ratio=Rational.from_fraction(ratio),
    )


def passes_relative_scale(evidence: RelativeScaleEvidence) -> bool:
    return 10 * evidence.ratio.num >= 3 * evidence.ratio.den


def validate_relative_scale_evidence(
    authoritative: Iterable[ExtentSource], stored: Mapping[str, Any]
) -> RelativeScaleEvidence:
    expected = build_relative_scale_evidence(authoritative)
    if not isinstance(stored, Mapping) or set(stored) != {"objects", "relative_scale"}:
        raise ContractError("stored scale evidence has the wrong fields")
    stored_objects = stored["objects"]
    if not isinstance(stored_objects, list):
        raise ContractError("stored object scale evidence must be a list")
    parsed: list[tuple[str, Rational]] = []
    for row in stored_objects:
        if not isinstance(row, Mapping) or set(row) != {
            "object_id",
            "intrinsic_scaled_extent",
        }:
            raise ContractError("invalid stored object extent row")
        parsed.append(
            (
                row["object_id"],
                Rational.from_json(row["intrinsic_scaled_extent"], positive=True),
            )
        )
    relative = stored["relative_scale"]
    if not isinstance(relative, Mapping) or set(relative) != {
        "min_object_id",
        "max_object_id",
        "num",
        "den",
    }:
        raise ContractError("invalid stored relative-scale row")
    stored_ratio = Rational(relative["num"], relative["den"])
    if tuple(parsed) != expected.object_extents:
        raise ContractError("stored object extents do not match authoritative cache evidence")
    if relative["min_object_id"] != expected.min_object_id:
        raise ContractError("stored minimum object ID is not canonical")
    if relative["max_object_id"] != expected.max_object_id:
        raise ContractError("stored maximum object ID is not canonical")
    if stored_ratio != expected.ratio:
        raise ContractError("stored relative-scale ratio is inconsistent")
    if not passes_relative_scale(expected):
        raise ContractError("relative_scale_imbalance")
    return expected

