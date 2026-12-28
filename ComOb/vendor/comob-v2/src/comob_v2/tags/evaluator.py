"""Pure exact-boundary evaluator for the eight approved C3 object tags."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct
from typing import Iterable

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.tags.contract import FALSE_REASONS, TAG_ORDER, witness_set_digest


C25_SQ = Fraction.from_float(struct.unpack(">d", bytes.fromhex("3fea48dba91e0b0e"))[0])
PATCH_AREA_MIN = Fraction(1, 10_000)
SCALE_BINS_M = (
    Fraction(8, 100),
    Fraction(12, 100),
    Fraction(18, 100),
    Fraction(27, 100),
    Fraction(40, 100),
    Fraction(60, 100),
    Fraction(90, 100),
    Fraction(120, 100),
)
TUPLE_FIELDS = {
    "ground_candidate": ("stable_pose_id",),
    "support_provider": ("stable_pose_id", "patch_id"),
    "support_receiver": ("stable_pose_id", "bottom_patch_id"),
    "lateral_contact": ("stable_pose_id", "patch_id"),
    "lean_subject": ("pca_descriptor_id", "stable_pose_id", "patch_id"),
    "cavity_container": ("cavity_id",),
    "bounded_payload": ("shape_descriptor_id",),
    "pile_member": ("mass_descriptor_id",),
}


def _typed_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} must be a nonempty typed ID")
    value.encode("utf-8", "strict")
    return value


def _fraction(value: Fraction | int, label: str) -> Fraction:
    try:
        result = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ContractError(f"{label} must be exact rational") from exc
    return result


@dataclass(frozen=True, slots=True)
class PatchEvidence:
    patch_id: str
    eligible: bool
    area_m2: Fraction
    rotated_normal_sum: tuple[float, float, float]

    def __post_init__(self) -> None:
        _typed_id(self.patch_id, "patch ID")
        object.__setattr__(self, "area_m2", _fraction(self.area_m2, "patch area"))
        if len(self.rotated_normal_sum) != 3 or not all(math.isfinite(value) for value in self.rotated_normal_sum):
            raise ContractError("rotated patch normal must contain three finite binary64 values")

    def upward(self) -> bool:
        x, y, z = (Fraction.from_float(value) for value in self.rotated_normal_sum)
        q = x * x + y * y + z * z
        return z >= 0 and z * z >= C25_SQ * q

    def horizontal(self) -> bool:
        x, y, z = (Fraction.from_float(value) for value in self.rotated_normal_sum)
        q = x * x + y * y + z * z
        return z * z <= (1 - C25_SQ) * q


@dataclass(frozen=True, slots=True)
class StablePoseEvidence:
    stable_pose_id: str
    retained: bool
    bottom_patch_id: str
    com_in_closed_bottom_hull: bool
    patches: tuple[PatchEvidence, ...]

    def __post_init__(self) -> None:
        _typed_id(self.stable_pose_id, "stable-pose ID")
        _typed_id(self.bottom_patch_id, "bottom-patch ID")
        ordered = tuple(sorted(self.patches, key=lambda item: item.patch_id.encode("utf-8")))
        if len({item.patch_id for item in ordered}) != len(ordered):
            raise ContractError("stable pose contains duplicate patch IDs")
        object.__setattr__(self, "patches", ordered)


@dataclass(frozen=True, slots=True)
class PcaEvidence:
    pca_descriptor_id: str
    resolved: bool
    major_axis_in_degenerate_block: bool
    lambda0: float
    lambda1: float

    def __post_init__(self) -> None:
        _typed_id(self.pca_descriptor_id, "PCA descriptor ID")

    @property
    def elongated(self) -> bool:
        if not self.resolved or self.major_axis_in_degenerate_block:
            return False
        if not math.isfinite(self.lambda0) or not math.isfinite(self.lambda1) or self.lambda1 <= 0:
            return False
        left = Fraction.from_float(self.lambda0)
        right = Fraction.from_float(self.lambda1)
        return left >= 4 * right


@dataclass(frozen=True, slots=True)
class CavityEvidence:
    cavity_id: str
    converged_96_192: bool

    def __post_init__(self) -> None:
        _typed_id(self.cavity_id, "cavity ID")


@dataclass(frozen=True, slots=True)
class ShapeEvidence:
    shape_descriptor_id: str
    horizontal_radius: float
    height: float

    def __post_init__(self) -> None:
        _typed_id(self.shape_descriptor_id, "shape descriptor ID")

    @property
    def valid_bounds(self) -> bool:
        return (
            math.isfinite(self.horizontal_radius)
            and math.isfinite(self.height)
            and Fraction.from_float(self.horizontal_radius) > 0
            and Fraction.from_float(self.height) > 0
        )


@dataclass(frozen=True, slots=True)
class MassEvidence:
    mass_descriptor_id: str
    material_volume: Fraction

    def __post_init__(self) -> None:
        _typed_id(self.mass_descriptor_id, "mass descriptor ID")
        object.__setattr__(self, "material_volume", _fraction(self.material_volume, "material volume"))


@dataclass(frozen=True, slots=True)
class ScaleEvidence:
    scale_bin_index: int
    rational: Fraction
    mass_inertia_valid: bool
    global_proxy_valid: bool
    cavity_proxy_valid_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if isinstance(self.scale_bin_index, bool) or not isinstance(self.scale_bin_index, int) or self.scale_bin_index < 0:
            raise ContractError("scale-bin index must be a nonnegative integer")
        scale = _fraction(self.rational, "scale")
        if self.scale_bin_index >= len(SCALE_BINS_M) or scale != SCALE_BINS_M[self.scale_bin_index]:
            raise ContractError("scale row differs from the frozen scale-bin table")
        object.__setattr__(self, "rational", scale)
        for cavity_id in self.cavity_proxy_valid_ids:
            _typed_id(cavity_id, "cavity proxy ID")


@dataclass(frozen=True, slots=True)
class AssetEvidence:
    asset_id: str
    descriptor_resolved: bool
    stable_poses: tuple[StablePoseEvidence, ...]
    pca: PcaEvidence
    cavities: tuple[CavityEvidence, ...]
    shape: ShapeEvidence
    mass: MassEvidence
    scales: tuple[ScaleEvidence, ...]

    def __post_init__(self) -> None:
        _typed_id(self.asset_id, "asset ID")
        poses = tuple(sorted(self.stable_poses, key=lambda item: item.stable_pose_id.encode("utf-8")))
        cavities = tuple(sorted(self.cavities, key=lambda item: item.cavity_id.encode("utf-8")))
        scales = tuple(sorted(self.scales, key=lambda item: item.scale_bin_index))
        if len({item.stable_pose_id for item in poses}) != len(poses):
            raise ContractError("asset contains duplicate stable-pose IDs")
        if len({item.cavity_id for item in cavities}) != len(cavities):
            raise ContractError("asset contains duplicate cavity IDs")
        if len({item.scale_bin_index for item in scales}) != len(scales):
            raise ContractError("asset contains duplicate scale-bin rows")
        object.__setattr__(self, "stable_poses", poses)
        object.__setattr__(self, "cavities", cavities)
        object.__setattr__(self, "scales", scales)


@dataclass(frozen=True, slots=True)
class TagDecision:
    asset_id: str
    tag: str
    layer: str
    scale_bin_index: int | None
    eligible: bool
    reason: str | None
    selected_witness: tuple[str, ...] | None
    passing_witness_set_sha256: str | None
    comparison_witness_set_sha256: str | None

    def __post_init__(self) -> None:
        _typed_id(self.asset_id, "asset ID")
        if self.tag not in TAG_ORDER or self.layer not in {"asset", "asset_scale"}:
            raise ContractError("tag decision identity is invalid")
        if (self.layer == "asset") != (self.scale_bin_index is None):
            raise ContractError("tag decision layer/index mismatch")
        if self.scale_bin_index is not None and (
            isinstance(self.scale_bin_index, bool)
            or not isinstance(self.scale_bin_index, int)
            or not 0 <= self.scale_bin_index < len(SCALE_BINS_M)
        ):
            raise ContractError("tag decision scale-bin index is invalid")
        for value in (self.passing_witness_set_sha256, self.comparison_witness_set_sha256):
            if value is not None and (
                len(value) != 64 or value != value.lower() or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ContractError("tag decision contains an invalid SHA-256")
        if self.eligible:
            if (
                self.reason is not None
                or self.selected_witness is None
                or self.passing_witness_set_sha256 is None
                or self.comparison_witness_set_sha256 is not None
            ):
                raise ContractError("eligible tag decision violates its invariant")
            if len(self.selected_witness) != len(TUPLE_FIELDS[self.tag]):
                raise ContractError("selected tag witness has the wrong arity")
        elif (
            self.reason not in FALSE_REASONS
            or self.selected_witness is not None
            or self.passing_witness_set_sha256 is not None
            or self.comparison_witness_set_sha256 is None
        ):
            raise ContractError("ineligible tag decision violates its invariant")

    def record(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "comparison_witness_set_sha256": self.comparison_witness_set_sha256,
            "eligible": self.eligible,
            "layer": self.layer,
            "passing_witness_set_sha256": self.passing_witness_set_sha256,
            "reason": self.reason,
            "scale_bin_index": self.scale_bin_index,
            "schema": "tag-decision-v1",
            "selected_witness": None if self.selected_witness is None else list(self.selected_witness),
            "tag": self.tag,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_dumps(self.record())

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def _ordered(rows: Iterable[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    return tuple(sorted(rows, key=lambda row: tuple(value.encode("utf-8") for value in row)))


def _asset_witnesses(asset: AssetEvidence, tag: str) -> tuple[tuple[str, ...], ...]:
    poses = tuple(item for item in asset.stable_poses if item.retained)
    if tag == "ground_candidate":
        return tuple((pose.stable_pose_id,) for pose in poses)
    if tag in {"support_provider", "lateral_contact", "lean_subject"}:
        rows = []
        for pose in poses:
            for patch in pose.patches:
                if not patch.eligible:
                    continue
                if tag == "support_provider" and patch.patch_id != pose.bottom_patch_id and patch.upward():
                    rows.append((pose.stable_pose_id, patch.patch_id))
                elif tag == "lateral_contact" and patch.horizontal():
                    rows.append((pose.stable_pose_id, patch.patch_id))
                elif tag == "lean_subject" and asset.pca.elongated and patch.horizontal():
                    rows.append((asset.pca.pca_descriptor_id, pose.stable_pose_id, patch.patch_id))
        return _ordered(rows)
    if tag == "support_receiver":
        return tuple(
            (pose.stable_pose_id, pose.bottom_patch_id)
            for pose in poses
            if pose.com_in_closed_bottom_hull and any(patch.patch_id == pose.bottom_patch_id for patch in pose.patches)
        )
    if tag == "cavity_container":
        return tuple((item.cavity_id,) for item in asset.cavities if item.converged_96_192)
    if tag == "bounded_payload":
        return ((asset.shape.shape_descriptor_id,),) if asset.shape.valid_bounds else ()
    if tag == "pile_member":
        return ((asset.mass.mass_descriptor_id,),) if asset.mass.material_volume > 0 else ()
    raise ContractError("unknown tag")


def _asset_universe(asset: AssetEvidence, tag: str) -> tuple[tuple[str, ...], ...]:
    """Enumerate the contract's pre-predicate comparison tuple universe."""

    poses = tuple(item for item in asset.stable_poses if item.retained)
    if tag == "ground_candidate":
        return tuple((pose.stable_pose_id,) for pose in poses)
    if tag in {"support_provider", "lateral_contact"}:
        return _ordered(
            (pose.stable_pose_id, patch.patch_id)
            for pose in poses
            for patch in pose.patches
            if patch.eligible
        )
    if tag == "lean_subject":
        return _ordered(
            (asset.pca.pca_descriptor_id, pose.stable_pose_id, patch.patch_id)
            for pose in poses
            for patch in pose.patches
            if patch.eligible
        )
    if tag == "support_receiver":
        return tuple(
            (pose.stable_pose_id, pose.bottom_patch_id)
            for pose in poses
            if any(patch.patch_id == pose.bottom_patch_id for patch in pose.patches)
        )
    if tag == "cavity_container":
        return tuple((item.cavity_id,) for item in asset.cavities if item.converged_96_192)
    if tag == "bounded_payload":
        return ((asset.shape.shape_descriptor_id,),)
    if tag == "pile_member":
        return ((asset.mass.mass_descriptor_id,),)
    raise ContractError("unknown tag")


def _asset_reason(asset: AssetEvidence, tag: str) -> str:
    if not asset.descriptor_resolved:
        return "descriptor_unresolved"
    poses = tuple(item for item in asset.stable_poses if item.retained)
    if tag in {"ground_candidate", "support_provider", "support_receiver", "lateral_contact", "lean_subject"} and not poses:
        return "no_stable_pose"
    if tag == "support_provider":
        return "no_upward_patch"
    if tag == "support_receiver":
        return "no_bottom_support_witness"
    if tag in {"lateral_contact", "lean_subject"}:
        has_horizontal = any(patch.eligible and patch.horizontal() for pose in poses for patch in pose.patches)
        if not has_horizontal:
            return "no_horizontal_patch"
        return "pca_not_elongated"
    return {
        "ground_candidate": "no_stable_pose",
        "cavity_container": "no_cavity",
        "bounded_payload": "invalid_bounds",
        "pile_member": "nonpositive_material_volume",
    }[tag]


def _patch_for(asset: AssetEvidence, witness: tuple[str, ...], tag: str) -> PatchEvidence | None:
    if tag not in {"support_provider", "support_receiver", "lateral_contact", "lean_subject"}:
        return None
    pose_id = witness[1] if tag == "lean_subject" else witness[0]
    patch_id = witness[2] if tag == "lean_subject" else witness[1]
    for pose in asset.stable_poses:
        if pose.stable_pose_id == pose_id:
            return next((patch for patch in pose.patches if patch.patch_id == patch_id), None)
    return None


def _scale_witnesses(
    asset: AssetEvidence,
    tag: str,
    passing: tuple[tuple[str, ...], ...],
    scale: ScaleEvidence,
) -> tuple[tuple[str, ...], ...]:
    result = []
    for witness in passing:
        if not scale.mass_inertia_valid or not scale.global_proxy_valid:
            continue
        patch = _patch_for(asset, witness, tag)
        if patch is not None and patch.area_m2 * scale.rational * scale.rational < PATCH_AREA_MIN:
            continue
        if tag == "cavity_container" and witness[0] not in scale.cavity_proxy_valid_ids:
            continue
        result.append(witness)
    return tuple(result)


def _scale_reason(
    asset: AssetEvidence,
    tag: str,
    passing: tuple[tuple[str, ...], ...],
    scale: ScaleEvidence,
) -> str:
    if not asset.descriptor_resolved:
        return "descriptor_unresolved"
    if not passing:
        return _asset_reason(asset, tag)
    if tag in {"support_provider", "support_receiver", "lateral_contact", "lean_subject"} and not any(
        (_patch_for(asset, witness, tag) is not None)
        and _patch_for(asset, witness, tag).area_m2 * scale.rational * scale.rational >= PATCH_AREA_MIN  # type: ignore[union-attr]
        for witness in passing
    ):
        return "physical_area_too_small"
    if not scale.mass_inertia_valid:
        return "mass_inertia_invalid"
    if not scale.global_proxy_valid:
        return "global_proxy_invalid"
    if tag == "cavity_container":
        return "cavity_proxy_invalid"
    raise ContractError("eligible scale witness set is unexpectedly empty")


def _decision(
    asset_id: str,
    tag: str,
    witnesses: tuple[tuple[str, ...], ...],
    *,
    layer: str,
    reason: str | None,
    comparison: tuple[tuple[str, ...], ...],
    scale_bin_index: int | None = None,
) -> TagDecision:
    fields = TUPLE_FIELDS[tag]
    if witnesses:
        passing_hash = witness_set_digest(
            asset_id,
            tag,
            fields,
            witnesses,
            layer=layer,
            purpose="passing",
            scale_bin_index=scale_bin_index,
        )
        return TagDecision(
            asset_id,
            tag,
            layer,
            scale_bin_index,
            True,
            None,
            witnesses[0],
            passing_hash,
            None,
        )
    comparison_hash = witness_set_digest(
        asset_id,
        tag,
        fields,
        comparison,
        layer=layer,
        purpose="comparison",
        scale_bin_index=scale_bin_index,
    )
    return TagDecision(
        asset_id,
        tag,
        layer,
        scale_bin_index,
        False,
        reason,
        None,
        None,
        comparison_hash,
    )


def materialize_tags(asset: AssetEvidence) -> tuple[tuple[TagDecision, ...], tuple[TagDecision, ...]]:
    """Return asset decisions then scale decisions in frozen total order."""

    asset_rows: list[TagDecision] = []
    scale_rows: list[TagDecision] = []
    passing_by_tag: dict[str, tuple[tuple[str, ...], ...]] = {}
    for tag in TAG_ORDER:
        passing = _asset_witnesses(asset, tag) if asset.descriptor_resolved else ()
        passing_by_tag[tag] = passing
        comparison = _asset_universe(asset, tag)
        asset_rows.append(
            _decision(
                asset.asset_id,
                tag,
                passing,
                layer="asset",
                reason=None if passing else _asset_reason(asset, tag),
                comparison=comparison,
            )
        )
    for scale in asset.scales:
        for tag in TAG_ORDER:
            asset_passing = passing_by_tag[tag]
            passing = _scale_witnesses(asset, tag, asset_passing, scale)
            scale_rows.append(
                _decision(
                    asset.asset_id,
                    tag,
                    passing,
                    layer="asset_scale",
                    reason=None if passing else _scale_reason(asset, tag, asset_passing, scale),
                    comparison=asset_passing,
                    scale_bin_index=scale.scale_bin_index,
                )
            )
    return tuple(asset_rows), tuple(scale_rows)


def materialize_unresolved_tags(
    asset_id: str,
) -> tuple[tuple[TagDecision, ...], tuple[TagDecision, ...]]:
    """Emit the complete strict-tag vocabulary when no closed-solid evidence exists."""

    asset_rows = tuple(
        _decision(
            asset_id,
            tag,
            (),
            layer="asset",
            reason="descriptor_unresolved",
            comparison=(),
        )
        for tag in TAG_ORDER
    )
    scale_rows = tuple(
        _decision(
            asset_id,
            tag,
            (),
            layer="asset_scale",
            reason="descriptor_unresolved",
            comparison=(),
            scale_bin_index=scale_bin_index,
        )
        for scale_bin_index in range(len(SCALE_BINS_M))
        for tag in TAG_ORDER
    )
    return asset_rows, scale_rows
