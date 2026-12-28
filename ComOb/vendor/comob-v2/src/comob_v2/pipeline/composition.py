"""Small parameterized MuJoCo composition path for redesign-v1.

Proposals know the requested category.  Contact collection and relation
reduction do not; classification is compared with the request only after the
physical evidence has been reduced.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import struct
import time
from typing import Any, Iterable

import numpy as np

try:
    from comob_v2 import _selection_hash
except ImportError:  # Source trees remain correct before the optional extension build.
    _selection_hash = None

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.interactions.classifier import classify_relations
from comob_v2.interactions.reducer import (
    CONTACT_FRACTION_MIN,
    GROUND_FRACTION_MIN,
    INCLINED_DEGREES_MIN,
    LATERAL_FRACTION_MIN,
    QUIET_ANGULAR_SPEED_MAX,
    QUIET_LINEAR_SPEED_MAX,
    STABLE_POSE_DRIFT_DEGREES_MAX,
    CounterfactualObservation,
    ObjectObservation,
    PairObservation,
    reduce_relations,
)
from comob_v2.interactions.relations import SceneRelations
from comob_v2.pipeline import tagging as tagging_pipeline
from comob_v2.pipeline import composition_cache
from comob_v2.tags.essential import (
    STACK_PROVIDER_PLANE_BAND_FRACTION,
    ProxyMesh,
    build_lightweight_proxy,
    load_redesign_config,
)
from comob_v2.tags.general import GRID_DENOMINATOR, SCALE_BINS, build_general_rigid_bundle


CATEGORY_ORDER = ("leaning", "stacking", "containing", "touching", "piled")
# Exact 2x is forbidden, so this lower ratio is strict rather than inclusive.
RELATIVE_SCALE_MIN = Fraction(1, 2)
PROXIMITY_CONTACT_TOLERANCE_M = 0.0001
SOURCE_CONTACT_TOLERANCE_M = 0.001
SOURCE_PENETRATION_TOLERANCE_M = 0.001
SOURCE_GROUND_FLOAT_TOLERANCE_M = 0.002
STACKABLE_OVERLAP_FRACTION_MIN = 0.5


@dataclass(frozen=True, slots=True)
class InventoryRow:
    item_id: str
    asset_id: str
    surface_id: str
    record: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MaterializedAsset:
    proxy: ProxyMesh
    surface_vertices: np.ndarray
    surface_faces: np.ndarray
    bounds_vertices: np.ndarray | None = None
    collision_parts: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    collision_metadata: dict[str, Any] | None = None
    surface_samples: np.ndarray | None = None


@dataclass(slots=True)
class SceneObject:
    object_id: str
    role: str
    inventory: InventoryRow
    materialized: MaterializedAsset
    scale_index: int
    position: np.ndarray
    quaternion: tuple[float, float, float, float]
    stable_quaternion: tuple[float, float, float, float]
    stable_witness: dict[str, Any] | None = None
    provider_witness: dict[str, Any] | None = None
    cavity_witness: dict[str, Any] | None = None
    scale_m_override: float | None = None
    independent_pose_prior: dict[str, Any] | None = None

    @property
    def scale(self) -> float:
        return self.scale_m_override if self.scale_m_override is not None else float(SCALE_BINS[self.scale_index])

    @property
    def collision_authority(self) -> str:
        if self.materialized.collision_parts is not None:
            return "source_convex_decomposition_v2"
        return (
            "canonical_cavity_boxes_v1"
            if self.cavity_witness is not None
            else "bounded_convex_proxy_mesh_v1"
        )


def _float_from_bits(value: str) -> float:
    try:
        result = struct.unpack(">d", bytes.fromhex(value))[0]
    except (TypeError, ValueError, struct.error) as exc:
        raise ContractError("invalid cavity binary64 evidence") from exc
    if not math.isfinite(result):
        raise ContractError("non-finite cavity binary64 evidence")
    return result


def _json_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ContractError("composition produced a non-finite value")
    return 0.0 if result == 0.0 else result


def _json_vector(values: Iterable[float]) -> list[float]:
    return [_json_float(value) for value in values]


def _hash_u64(*values: object) -> int:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big")


def _hash_prefix_bytes(*values: object) -> bytes:
    payload = bytearray()
    for value in values:
        encoded = str(value).encode("utf-8")
        payload.extend(len(encoded).to_bytes(8, "big"))
        payload.extend(encoded)
    return bytes(payload)


def _qmul(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    result = (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )
    norm = math.sqrt(sum(value * value for value in result))
    return tuple(_json_float(value / norm) for value in result)  # type: ignore[return-value]


def _axis_quaternion(axis: int, angle: float) -> tuple[float, float, float, float]:
    result = [math.cos(angle / 2.0), 0.0, 0.0, 0.0]
    result[axis + 1] = math.sin(angle / 2.0)
    return tuple(result)  # type: ignore[return-value]


def _uniform_quaternion(*values: object) -> tuple[float, float, float, float]:
    """Deterministically sample one uniform SO(3) orientation."""

    unit = [
        _hash_u64(*values, component) / 2**64
        for component in ("u1", "u2", "u3")
    ]
    u1, u2, u3 = unit
    x = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    y = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    z = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    w = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    return tuple(_json_float(value) for value in (w, x, y, z))  # type: ignore[return-value]


def _rotation_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _quaternion_angle_degrees(
    left: Iterable[float], right: Iterable[float]
) -> float:
    dot = abs(float(np.asarray(tuple(left)) @ np.asarray(tuple(right))))
    return math.degrees(2.0 * math.acos(float(np.clip(dot, -1.0, 1.0))))


def _fraction_value(value: dict[str, int]) -> float:
    return value["num"] / value["den"]


def load_inventory(path: Path) -> tuple[InventoryRow, ...]:
    """Keep one deterministic source representative per unique geometry."""

    rows: dict[str, InventoryRow] = {}
    for raw in path.read_bytes().splitlines():
        record = json.loads(raw)
        if record.get("status") != "tagged":
            continue
        general = record["general_object"]
        if not general["eligible"]:
            continue
        surface_id = general["surface_equivalence_id"]
        row = InventoryRow(record["item_id"], record["asset_id"], surface_id, record)
        previous = rows.get(surface_id)
        if previous is None or row.item_id.encode("utf-8") < previous.item_id.encode("utf-8"):
            rows[surface_id] = row
    return tuple(sorted(rows.values(), key=lambda row: row.surface_id.encode("ascii")))


def _exact_bounds_vertices(surface_vertices: np.ndarray) -> np.ndarray:
    """Keep only exact convex-hull extrema used by rotated AABB queries."""

    if len(surface_vertices) <= 1024:
        return surface_vertices
    try:
        from scipy.spatial import ConvexHull, QhullError

        hull = ConvexHull(surface_vertices)
    except (QhullError, ValueError):
        # Coplanar and numerically singular surfaces retain the full authority.
        return surface_vertices
    indices = np.asarray(hull.vertices, dtype=np.int64)
    if not len(indices) or len(indices) == len(surface_vertices):
        return surface_vertices
    return np.ascontiguousarray(surface_vertices[indices], dtype=np.float64)


class AssetMaterializer:
    def __init__(
        self,
        tasks: tuple[tagging_pipeline.TagTask, ...],
        *,
        trellis_roots: tuple[str, ...],
        front_root: str,
        proxy_vertex_limit: int,
        asset_cache_root: Path | None = None,
    ) -> None:
        self.tasks = {row.item_id: row for row in tasks}
        self.trellis_roots = tuple(Path(value) for value in trellis_roots)
        self.front_root = Path(front_root)
        self.proxy_vertex_limit = proxy_vertex_limit
        self.asset_cache_root = asset_cache_root
        self.cache: dict[str, MaterializedAsset] = {}
        self.cache_metrics: Counter[str] = Counter()
        tagging_pipeline._worker_initialize(
            trellis_roots,
            front_root,
            "configs/tags/tag-contract-v1.json",
            False,
            load_legacy_contracts=False,
        )

    def source_locator(self, row: InventoryRow) -> dict[str, Any]:
        task = self.tasks[row.item_id]
        if task.trellis is not None:
            candidates = [root / task.trellis.shared_suffix for root in self.trellis_roots]
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
            if path is None:
                raise ContractError("composition source payload is unavailable")
            return {
                "archive_member": task.trellis.member_path,
                "kind": "trellis",
                "path": str(path.resolve()),
            }
        if task.front is not None:
            path = self.front_root / task.front.room_relative_path
            if not path.is_file():
                raise ContractError("composition 3D-FRONT room is unavailable")
            return {"archive_member": None, "kind": "front", "path": str(path.resolve())}
        raise ContractError("composition task has no source locator")

    def get(self, row: InventoryRow) -> MaterializedAsset:
        cached = self.cache.get(row.item_id)
        if cached is not None:
            self.cache_metrics["memory_hit"] += 1
            return cached
        if self.asset_cache_root is not None:
            if self.proxy_vertex_limit == composition_cache.CACHE_PROXY_VERTEX_LIMIT:
                version_mismatch = False
                try:
                    arrays = composition_cache.load_cached_materialized_arrays(
                        self.asset_cache_root,
                        item_id=row.item_id,
                        asset_id=row.asset_id,
                        surface_id=row.surface_id,
                    )
                except composition_cache.CacheVersionMismatch:
                    arrays = None
                    version_mismatch = True
                    self.cache_metrics["decode_fallback_version_mismatch"] += 1
                if arrays is not None:
                    cached = MaterializedAsset(
                        ProxyMesh(arrays.proxy_vertices, arrays.proxy_faces),
                        arrays.surface_vertices,
                        arrays.surface_faces,
                        _exact_bounds_vertices(arrays.surface_vertices),
                    )
                    self.cache[row.item_id] = cached
                    self.cache_metrics["disk_hit"] += 1
                    return cached
                if not version_mismatch:
                    self.cache_metrics["decode_fallback_missing"] += 1
            else:
                self.cache_metrics["decode_fallback_version_mismatch"] += 1
        else:
            self.cache_metrics["decode_without_disk_cache"] += 1
        try:
            task = self.tasks[row.item_id]
        except KeyError as exc:
            raise ContractError("composition inventory item is absent from the catalog") from exc
        imported, _ = tagging_pipeline._decode_task(task)
        _, surface = build_general_rigid_bundle(row.asset_id, imported.vertices, imported.faces)
        if surface.surface_equivalence_id != row.surface_id:
            raise ContractError("composition re-decode geometry identity mismatch")
        surface_vertices = surface.vertices_int.astype(np.float64) / GRID_DENOMINATOR
        cached = MaterializedAsset(
            build_lightweight_proxy(surface, vertex_limit=self.proxy_vertex_limit),
            surface_vertices,
            np.ascontiguousarray(surface.faces, dtype=np.int64),
            _exact_bounds_vertices(surface_vertices),
        )
        self.cache[row.item_id] = cached
        return cached


def _roles(category: str, ordinal: int) -> tuple[str, ...]:
    if category == "leaning":
        return ("reference", "subject")
    if category == "touching":
        return ("member", "member")
    if category == "stacking":
        arity = 2 + ordinal % 4
        return ("provider",) * (arity - 1) + ("top",)
    if category == "containing":
        return ("container", "payload")
    if category == "piled":
        return ("member",) * (3 + ordinal % 3)
    raise ContractError("unknown composition category")


def _piled_parent_index(
    arity: int, index: int, ordinal: int, attempt: int, seed: int
) -> int:
    """Sample an earlier provider-capable parent for one heap member."""

    if not 3 <= arity <= 5 or not 2 <= index < arity:
        raise ContractError("invalid piled parent slot")
    # Both grounded roots may carry a tagged provider pose.  Higher arities
    # add one more provider-capable branch without allowing forward parents.
    provider_count = max(2, arity - 2)
    candidate_count = min(index, provider_count)
    return int(
        _hash_u64(seed, ordinal, attempt, index, "pile-parent")
        % candidate_count
    )


def _piled_layer_counts(
    arity: int, ordinal: int, attempt: int, seed: int
) -> tuple[int, int]:
    """Return the approved concave-ground-ring / upper-drop split."""

    if arity == 3:
        return 2, 1
    if arity == 4:
        return 3, 1
    if arity == 5:
        ground = 3 + int(
            _hash_u64(seed, ordinal, attempt, "pile-five-layer-split") % 2
        )
        return ground, arity - ground
    raise ContractError("invalid piled arity")


def _role_eligible(row: InventoryRow, role: str) -> bool:
    if role == "reference":
        return bool(row.record["stable_standing"]["eligible"])
    if role == "provider":
        return bool(row.record["stack_provider"]["eligible"])
    if role == "container":
        return bool(row.record["can_contain"]["eligible"]) and (
            _upward_stability_score(row) <= STABLE_POSE_DRIFT_DEGREES_MAX
        )
    return bool(row.record["general_object"]["eligible"])


def _cavity_radius(row: InventoryRow, scale_index: int) -> float:
    witness = row.record["can_contain"]["witnesses"][0]
    return (
        _float_from_bits(witness["aperture_inradius_f64_be_bits"])
        * _float_from_bits(witness["frame"]["extent_f64_be_bits"])
        * float(SCALE_BINS[scale_index])
    )


def _payload_radius(row: InventoryRow, scale_index: int) -> float:
    return _payload_radius_base(row) * float(SCALE_BINS[scale_index])


def _payload_radius_base(row: InventoryRow) -> float:
    extents = np.asarray(
        [
            _fraction_value(value)
            for value in row.record["general_object"]["normalized_extent_xyz"]
        ],
        dtype=np.float64,
    )
    # A permissive orientation-independent proposal bound. Actual opening
    # engagement is tested after free fall; elongated/wide rim-held payloads
    # are no longer forced through their upright full-footprint bound.
    return 0.5 * float(np.linalg.norm(np.sort(extents)[:2]))


def _containment_payload_clearance(payload_count: int) -> float:
    if payload_count <= 0:
        raise ContractError("containment payload count must be positive")
    return 1.35 if payload_count == 1 else 1.35 / math.sqrt(payload_count)


def _upward_stability_score(row: InventoryRow) -> float:
    """Smallest stable-pose tilt of source +Z; yaw is intentionally ignored."""

    witnesses = row.record["stable_standing"]["witnesses"]
    if not witnesses:
        return 180.0
    return min(
        math.degrees(
            math.acos(
                float(
                    np.clip(
                        _rotation_matrix(
                            tuple(
                                float(value)
                                for value in witness["final_quaternion_wxyz"]
                            )
                        )[2, 2],
                        -1.0,
                        1.0,
                    )
                )
            )
        )
        for witness in witnesses
    )


def _eligible_scale_bins(row: InventoryRow) -> tuple[int, ...]:
    result = tuple(
        row.record["general_object"].get(
            "eligible_scale_bins", range(len(SCALE_BINS))
        )
    )
    if any(
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < len(SCALE_BINS)
        for index in result
    ):
        raise ContractError("inventory contains an invalid eligible scale bin")
    return result


def _container_partner_qualification(
    inventory: tuple[InventoryRow, ...],
    *,
    selection_index: _SelectionIndex | None = None,
) -> tuple[frozenset[tuple[str, int, int]], dict[str, Any]]:
    """Precompute container-scale rows with enough distinct payload partners."""

    scale_values = tuple(float(value) for value in SCALE_BINS)
    if selection_index is None:
        payload_rows = tuple(
            (row, _eligible_scale_bins(row), _payload_radius_base(row))
            for row in inventory
        )
        container_rows = tuple(
            (
                row,
                _eligible_scale_bins(row),
                _float_from_bits(
                    row.record["can_contain"]["witnesses"][0][
                        "aperture_inradius_f64_be_bits"
                    ]
                )
                * _float_from_bits(
                    row.record["can_contain"]["witnesses"][0]["frame"][
                        "extent_f64_be_bits"
                    ]
                ),
            )
            for row in inventory
            if _role_eligible(row, "container")
        )
    else:
        if selection_index.inventory is not inventory:
            raise ContractError("selection index does not belong to this inventory")
        payload_rows = tuple(
            (derived.row, derived.eligible_scales, derived.payload_radius_base)
            for derived in selection_index.by_role["payload"]
        )
        container_rows = tuple(
            (derived.row, derived.eligible_scales, derived.cavity_radius_base)
            for derived in selection_index.by_role["container"]
        )
    sorted_radii: list[tuple[float, ...]] = []
    radius_by_surface: list[dict[str, float]] = []
    for container_scale in range(len(SCALE_BINS)):
        by_surface: dict[str, float] = {}
        for row, eligible_scales, payload_radius_base in payload_rows:
            admissible = tuple(
                payload_scale
                for payload_scale in eligible_scales
                if _relative_scale_valid((container_scale, payload_scale))
            )
            if admissible:
                by_surface[row.surface_id] = min(
                    payload_radius_base * scale_values[payload_scale]
                    for payload_scale in admissible
                )
        radius_by_surface.append(by_surface)
        sorted_radii.append(tuple(sorted(by_surface.values())))

    qualified: set[tuple[str, int, int]] = set()
    tagged_scale_rows = 0
    qualified_counts: Counter[int] = Counter()
    for row, eligible_scales, cavity_radius_base in container_rows:
        for container_scale in eligible_scales:
            tagged_scale_rows += 1
            aperture = cavity_radius_base * scale_values[container_scale]
            radii = sorted_radii[container_scale]
            own_radius = radius_by_surface[container_scale].get(row.surface_id)
            for payload_count in range(1, 5):
                threshold = _containment_payload_clearance(payload_count) * aperture
                partner_count = bisect_right(radii, threshold)
                if own_radius is not None and own_radius <= threshold:
                    partner_count -= 1
                if partner_count >= payload_count:
                    qualified.add((row.surface_id, container_scale, payload_count))
                    qualified_counts[payload_count] += 1
    return frozenset(qualified), {
        "qualified_container_scale_rows_by_payload_count": {
            str(count): qualified_counts[count] for count in range(1, 5)
        },
        "tagged_container_scale_rows": tagged_scale_rows,
    }


def _provider_span(row: InventoryRow, scale_index: int) -> float:
    witnesses = row.record["stack_provider"]["witnesses"]
    if not witnesses:
        return 0.0
    return max(float(witness["local_extent_normalized"]) for witness in witnesses) * float(
        SCALE_BINS[scale_index]
    )


def _relative_scale_valid(scale_indices: Iterable[int]) -> bool:
    return _strict_size_bound(
        tuple(SCALE_BINS[index] for index in scale_indices)
    )


def _strict_size_bound(values: Iterable[float | Fraction]) -> bool:
    rows = tuple(values)
    return bool(rows) and min(rows) > 0 and max(rows) < 2 * min(rows)


def _provider_stability_score(row: InventoryRow) -> float:
    """Soft prior: prefer provider orientations already known to stand."""

    stable = row.record["stable_standing"]["witnesses"]
    providers = row.record["stack_provider"]["witnesses"]
    if not stable or not providers:
        return 180.0
    return min(
        _quaternion_angle_degrees(
            stable_witness["final_quaternion_wxyz"],
            provider_witness["orientation_quaternion_wxyz"],
        )
        for stable_witness in stable
        for provider_witness in providers
    )


def _proxy_complexity_ratio(row: InventoryRow) -> float:
    """Cheap soft prior for source surfaces close to their convex proxy."""

    proxy_faces = max(1, int(row.record["proxy"]["face_count"]))
    return int(row.record["general_record"]["retained_face_count"]) / proxy_faces


@dataclass(frozen=True, slots=True)
class _SelectionDerivedRow:
    """Static selection evidence computed once for one inventory surface."""

    row: InventoryRow
    ordinal: int
    surface_bytes: bytes
    eligible_scales: tuple[int, ...]
    payload_radius_base: float
    cavity_radius_base: float
    provider_span_base: float
    provider_stability_score: float
    proxy_complexity_ratio: float
    aspect_ratio: float
    stable_witnesses: bool
    canonical_stable: bool
    provider_witnesses: bool


@dataclass(frozen=True, slots=True)
class _SelectionPool:
    row_indices: np.ndarray
    scale_indices: np.ndarray


@dataclass(frozen=True, slots=True)
class _SelectionIndex:
    """Immutable category-role pools and static values for proposal selection."""

    inventory: tuple[InventoryRow, ...]
    by_role: dict[str, tuple[_SelectionDerivedRow, ...]]
    by_surface: dict[str, _SelectionDerivedRow]
    derived_rows: tuple[_SelectionDerivedRow, ...]
    stacking_first_providers: tuple[_SelectionDerivedRow, ...]
    pools: dict[str, _SelectionPool]
    surface_blob: bytes
    native_surface_layout: bool
    payload_radius_bases: np.ndarray
    cavity_radius_bases: np.ndarray
    provider_span_bases: np.ndarray
    provider_stability_scores: np.ndarray
    proxy_complexity_ratios: np.ndarray
    aspect_ratios: np.ndarray
    stable_witness_flags: np.ndarray
    canonical_stable_flags: np.ndarray
    provider_witness_flags: np.ndarray


_SELECTION_CATEGORY_ROLES = {
    ("leaning", "reference"),
    ("leaning", "subject"),
    ("stacking", "provider"),
    ("stacking", "top"),
    ("containing", "container"),
    ("containing", "payload"),
    ("touching", "member"),
    ("piled", "member"),
}


@dataclass(slots=True)
class _SelectionState:
    index: _SelectionIndex
    object_loads: dict[tuple[str, str], np.ndarray]
    failure_counts: dict[tuple[str, str], np.ndarray]
    scale_loads: dict[tuple[str, str], np.ndarray]
    container_partner_mask: np.ndarray | None

    def adjust_object(self, category: str, role: str, surface_id: str, delta: int) -> None:
        derived = self.index.by_surface[surface_id]
        values = self.object_loads[(category, role)]
        values[derived.ordinal] += delta
        if values[derived.ordinal] < 0:
            raise ContractError("selection object load accounting underflow")

    def adjust_scale(self, category: str, role: str, scale: int, delta: int) -> None:
        values = self.scale_loads[(category, role)]
        values[scale] += delta
        if values[scale] < 0:
            raise ContractError("selection scale load accounting underflow")

    def increment_failure(self, category: str, role: str, surface_id: str) -> None:
        derived = self.index.by_surface[surface_id]
        self.failure_counts[(category, role)][derived.ordinal] += 1


def _selection_pool(rows: tuple[_SelectionDerivedRow, ...]) -> _SelectionPool:
    counts = np.fromiter(
        (len(row.eligible_scales) for row in rows), dtype=np.int32, count=len(rows)
    )
    row_indices = np.repeat(
        np.fromiter((row.ordinal for row in rows), dtype=np.uint32, count=len(rows)),
        counts,
    )
    scale_indices = np.fromiter(
        (scale for row in rows for scale in row.eligible_scales),
        dtype=np.uint8,
        count=int(counts.sum()),
    )
    row_indices.flags.writeable = False
    scale_indices.flags.writeable = False
    return _SelectionPool(row_indices, scale_indices)


def _build_selection_index(
    inventory: tuple[InventoryRow, ...],
) -> _SelectionIndex:
    derived_rows: list[_SelectionDerivedRow] = []
    for ordinal, row in enumerate(inventory):
        stable_witnesses = row.record["stable_standing"]["witnesses"]
        provider_witnesses = row.record["stack_provider"]["witnesses"]
        extents = tuple(
            _fraction_value(value)
            for value in row.record["general_object"]["normalized_extent_xyz"]
        )
        cavity_witnesses = row.record["can_contain"]["witnesses"]
        cavity_radius_base = 0.0
        if cavity_witnesses:
            cavity_radius_base = _float_from_bits(
                cavity_witnesses[0]["aperture_inradius_f64_be_bits"]
            ) * _float_from_bits(
                cavity_witnesses[0]["frame"]["extent_f64_be_bits"]
            )
        derived_rows.append(
            _SelectionDerivedRow(
                row=row,
                ordinal=ordinal,
                surface_bytes=row.surface_id.encode("ascii"),
                eligible_scales=_eligible_scale_bins(row),
                payload_radius_base=_payload_radius_base(row),
                cavity_radius_base=cavity_radius_base,
                provider_span_base=max(
                    (
                        float(witness["local_extent_normalized"])
                        for witness in provider_witnesses
                    ),
                    default=0.0,
                ),
                provider_stability_score=_provider_stability_score(row),
                proxy_complexity_ratio=_proxy_complexity_ratio(row),
                aspect_ratio=max(extents) / max(1e-6, min(extents)),
                stable_witnesses=bool(stable_witnesses),
                canonical_stable=bool(stable_witnesses)
                and stable_witnesses[0]["candidate_id"] == "canonical_source_up",
                provider_witnesses=bool(provider_witnesses),
            )
        )

    by_role_lists: dict[str, list[_SelectionDerivedRow]] = {
        role: []
        for role in (
            "reference",
            "subject",
            "provider",
            "top",
            "container",
            "payload",
            "member",
        )
    }
    for derived in derived_rows:
        for role in by_role_lists:
            if _role_eligible(derived.row, role):
                by_role_lists[role].append(derived)
    by_role = {role: tuple(rows) for role, rows in by_role_lists.items()}
    stacking_first_providers = tuple(
        row
        for row in by_role["provider"]
        if row.provider_stability_score <= STABLE_POSE_DRIFT_DEGREES_MAX
    )
    derived = tuple(derived_rows)
    return _SelectionIndex(
        inventory=inventory,
        by_role=by_role,
        by_surface={row.row.surface_id: row for row in derived_rows},
        derived_rows=derived,
        stacking_first_providers=stacking_first_providers,
        pools={
            "general": _selection_pool(by_role["member"]),
            "reference": _selection_pool(by_role["reference"]),
            "provider": _selection_pool(by_role["provider"]),
            "container": _selection_pool(by_role["container"]),
            "stacking_first": _selection_pool(stacking_first_providers),
        },
        surface_blob=b"".join(row.surface_bytes for row in derived),
        native_surface_layout=all(len(row.surface_bytes) == 66 for row in derived),
        payload_radius_bases=np.asarray(
            [row.payload_radius_base for row in derived], dtype=np.float64
        ),
        cavity_radius_bases=np.asarray(
            [row.cavity_radius_base for row in derived], dtype=np.float64
        ),
        provider_span_bases=np.asarray(
            [row.provider_span_base for row in derived], dtype=np.float64
        ),
        provider_stability_scores=np.asarray(
            [row.provider_stability_score for row in derived], dtype=np.float64
        ),
        proxy_complexity_ratios=np.asarray(
            [row.proxy_complexity_ratio for row in derived], dtype=np.float64
        ),
        aspect_ratios=np.asarray(
            [row.aspect_ratio for row in derived], dtype=np.float64
        ),
        stable_witness_flags=np.asarray(
            [row.stable_witnesses for row in derived], dtype=np.bool_
        ),
        canonical_stable_flags=np.asarray(
            [row.canonical_stable for row in derived], dtype=np.bool_
        ),
        provider_witness_flags=np.asarray(
            [row.provider_witnesses for row in derived], dtype=np.bool_
        ),
    )


def _build_selection_state(
    index: _SelectionIndex,
    usage: Counter[tuple[str, str, str]],
    reservations: Counter[tuple[str, str, str]],
    failures: Counter[tuple[str, str, str]],
    scale_usage: Counter[tuple[str, str, int]],
    scale_reservations: Counter[tuple[str, str, int]],
    container_partner_keys: frozenset[tuple[str, int, int]] | None,
) -> _SelectionState:
    row_count = len(index.derived_rows)
    object_loads = {
        key: np.zeros(row_count, dtype=np.int32)
        for key in _SELECTION_CATEGORY_ROLES
    }
    failure_counts = {
        key: np.zeros(row_count, dtype=np.int32)
        for key in _SELECTION_CATEGORY_ROLES
    }
    scale_loads = {
        key: np.zeros(len(SCALE_BINS), dtype=np.int32)
        for key in _SELECTION_CATEGORY_ROLES
    }
    for source in (usage, reservations):
        for (category, role, surface_id), count in source.items():
            key = (category, role)
            if count and key in object_loads and surface_id in index.by_surface:
                object_loads[key][index.by_surface[surface_id].ordinal] += count
    for (category, role, surface_id), count in failures.items():
        key = (category, role)
        if count and key in failure_counts and surface_id in index.by_surface:
            failure_counts[key][index.by_surface[surface_id].ordinal] += count
    for source in (scale_usage, scale_reservations):
        for (category, role, scale), count in source.items():
            key = (category, role)
            if count and key in scale_loads:
                scale_loads[key][scale] += count
    partner_mask = None
    if container_partner_keys is not None:
        partner_mask = np.zeros(
            (5, row_count, len(SCALE_BINS)), dtype=np.bool_
        )
        for surface_id, scale, payload_count in container_partner_keys:
            derived = index.by_surface.get(surface_id)
            if derived is not None:
                partner_mask[payload_count, derived.ordinal, scale] = True
    return _SelectionState(
        index,
        object_loads,
        failure_counts,
        scale_loads,
        partner_mask,
    )


def _select_rows_reference(
    inventory: tuple[InventoryRow, ...],
    usage: Counter[tuple[str, str, str]],
    failures: Counter[tuple[str, str, str]],
    maximum_object_role_attempts: int,
    category: str,
    ordinal: int,
    attempt: int,
    seed: int,
    *,
    reservations: Counter[tuple[str, str, str]] | None = None,
    scale_usage: Counter[tuple[str, str, int]] | None = None,
    scale_reservations: Counter[tuple[str, str, int]] | None = None,
    container_partner_keys: frozenset[tuple[str, int, int]] | None = None,
) -> tuple[tuple[InventoryRow, str, int], ...]:
    """Pre-B1 implementation retained as the byte-equivalence oracle."""

    reservations = reservations if reservations is not None else Counter()
    scale_usage = scale_usage if scale_usage is not None else Counter()
    scale_reservations = (
        scale_reservations if scale_reservations is not None else Counter()
    )
    roles = _roles(category, ordinal)
    chosen: list[tuple[InventoryRow, str, int]] = []
    used: set[str] = set()
    local_objects: Counter[tuple[str, str, str]] = Counter()
    local_scales: Counter[tuple[str, str, int]] = Counter()
    container: tuple[InventoryRow, int] | None = None
    payload_count = roles.count("payload")
    for slot, role in enumerate(roles):
        object_candidates = [
            row
            for row in inventory
            if row.surface_id not in used
            and _role_eligible(row, role)
            and (
                category != "stacking"
                or slot != 0
                or _provider_stability_score(row)
                <= STABLE_POSE_DRIFT_DEGREES_MAX
            )
            and failures[(category, role, row.surface_id)]
            < maximum_object_role_attempts
        ]
        candidates: list[tuple[InventoryRow, int]] = []
        for row in object_candidates:
            eligible_scales = _eligible_scale_bins(row)
            for scale_index in eligible_scales:
                if (
                    role == "container"
                    and container_partner_keys is not None
                    and (row.surface_id, scale_index, payload_count)
                    not in container_partner_keys
                ):
                    continue
                proposed_scales = [selected[2] for selected in chosen] + [scale_index]
                if not _relative_scale_valid(proposed_scales):
                    continue
                if role == "payload":
                    if container is None:
                        raise ContractError("payload selection lacks its container")
                    container_row, container_scale = container
                    aperture = _cavity_radius(container_row, container_scale)
                    # Multi-payload scenes need real room for each payload;
                    # this is only a cheap pre-fit and final relations remain
                    # authoritative after settlement.
                    clearance = _containment_payload_clearance(payload_count)
                    if _payload_radius(row, scale_index) > clearance * aperture:
                        continue
                provider_parent: tuple[InventoryRow, str, int] | None = None
                if category == "stacking" and slot > 0:
                    provider_parent = chosen[-1]
                elif category == "piled" and slot >= 2:
                    provider_parent = chosen[
                        _piled_parent_index(
                            len(roles), slot, ordinal, attempt, seed
                        )
                    ]
                if provider_parent is not None:
                    parent_row, _, parent_scale = provider_parent
                    if _payload_radius(row, scale_index) > 0.72 * _provider_span(
                        parent_row, parent_scale
                    ):
                        continue
                candidates.append((row, scale_index))
        if not candidates:
            raise ContractError(f"empty_candidate_pool:{category}:{role}")
        row, scale_index = min(
            candidates,
            key=lambda candidate: (
                0
                if category != "piled"
                or _proxy_complexity_ratio(candidate[0]) <= 10.0
                else 1,
                0
                if category != "piled"
                or slot >= len(roles) - 2
                or _provider_stability_score(candidate[0]) <= 5.0
                else 1,
                0
                if category != "piled"
                or candidate[0].record["stable_standing"]["witnesses"]
                else 1,
                usage[(category, role, candidate[0].surface_id)]
                + reservations[(category, role, candidate[0].surface_id)]
                + local_objects[(category, role, candidate[0].surface_id)],
                failures[(category, role, candidate[0].surface_id)],
                0
                if role != "container"
                or payload_count >= 3
                or _cavity_radius(candidate[0], candidate[1])
                >= 0.13 + 0.045 * payload_count
                else 1,
                -_cavity_radius(candidate[0], candidate[1])
                if role == "container" and payload_count >= 3
                else 0.0,
                scale_usage[(category, role, candidate[1])]
                + scale_reservations[(category, role, candidate[1])]
                + local_scales[(category, role, candidate[1])],
                0
                if role != "container"
                or candidate[0].record["stable_standing"]["eligible"]
                and candidate[0].record["stable_standing"]["witnesses"]
                and candidate[0].record["stable_standing"]["witnesses"][0]["candidate_id"]
                == "canonical_source_up"
                else 1,
                0
                if category != "piled"
                or slot == len(roles) - 1
                or candidate[0].record["stack_provider"]["witnesses"]
                else 1,
                _provider_stability_score(candidate[0])
                if role == "provider"
                else 0
                if role not in {"member", "top", "payload"}
                or candidate[0].record["stable_standing"]["witnesses"]
                else 1,
                -(
                    max(
                        _fraction_value(value)
                        for value in candidate[0].record["general_object"]["normalized_extent_xyz"]
                    )
                    / max(
                        1e-6,
                        min(
                            _fraction_value(value)
                            for value in candidate[0].record["general_object"]["normalized_extent_xyz"]
                        ),
                    )
                )
                if role == "subject"
                else 0.0,
                _hash_u64(
                    seed,
                    category,
                    ordinal,
                    attempt,
                    slot,
                    candidate[0].surface_id,
                    candidate[1],
                ),
                candidate[0].surface_id.encode("ascii"),
                candidate[1],
            )
        )
        chosen.append((row, role, scale_index))
        used.add(row.surface_id)
        local_objects[(category, role, row.surface_id)] += 1
        local_scales[(category, role, scale_index)] += 1
        if role == "container":
            container = (row, scale_index)
    if not _relative_scale_valid(scale for _, _, scale in chosen):
        raise ContractError("relative_scale_imbalance")
    return tuple(chosen)


def _select_rows(
    inventory: tuple[InventoryRow, ...],
    usage: Counter[tuple[str, str, str]],
    failures: Counter[tuple[str, str, str]],
    maximum_object_role_attempts: int,
    category: str,
    ordinal: int,
    attempt: int,
    seed: int,
    *,
    reservations: Counter[tuple[str, str, str]] | None = None,
    scale_usage: Counter[tuple[str, str, int]] | None = None,
    scale_reservations: Counter[tuple[str, str, int]] | None = None,
    container_partner_keys: frozenset[tuple[str, int, int]] | None = None,
    selection_index: _SelectionIndex | None = None,
    selection_state: _SelectionState | None = None,
) -> tuple[tuple[InventoryRow, str, int], ...]:
    """Vectorized exact legacy argmin with native minimum-bucket SHA-256."""

    reservations = reservations if reservations is not None else Counter()
    scale_usage = scale_usage if scale_usage is not None else Counter()
    scale_reservations = (
        scale_reservations if scale_reservations is not None else Counter()
    )
    index = selection_index or _build_selection_index(inventory)
    if index.inventory is not inventory:
        raise ContractError("selection index does not belong to this inventory")
    state = selection_state or _build_selection_state(
        index,
        usage,
        reservations,
        failures,
        scale_usage,
        scale_reservations,
        container_partner_keys,
    )
    if state.index is not index:
        raise ContractError("selection state does not belong to this index")
    if container_partner_keys is not None and state.container_partner_mask is None:
        raise ContractError("selection state lacks container partner qualification")

    roles = _roles(category, ordinal)
    chosen: list[tuple[InventoryRow, str, int]] = []
    chosen_derived: list[tuple[_SelectionDerivedRow, str, int]] = []
    chosen_scales: list[int] = []
    used_ordinals: list[int] = []
    local_scale_counts: dict[str, np.ndarray] = {}
    container: tuple[_SelectionDerivedRow, int] | None = None
    payload_count = roles.count("payload")
    scale_values = np.asarray(tuple(float(value) for value in SCALE_BINS))

    def retain_minimum(
        positions: np.ndarray, values: np.ndarray
    ) -> np.ndarray:
        if not len(positions):
            return positions
        minimum = values.min()
        return positions[values == minimum]

    for slot, role in enumerate(roles):
        if category == "stacking" and slot == 0:
            pool = index.pools["stacking_first"]
        elif role == "reference":
            pool = index.pools["reference"]
        elif role == "provider":
            pool = index.pools["provider"]
        elif role == "container":
            pool = index.pools["container"]
        else:
            pool = index.pools["general"]

        allowed_scales = np.asarray(
            [
                _relative_scale_valid((*chosen_scales, scale_index))
                for scale_index in range(len(SCALE_BINS))
            ],
            dtype=np.bool_,
        )
        feasible = allowed_scales[pool.scale_indices].copy()
        for used_ordinal in used_ordinals:
            feasible &= pool.row_indices != used_ordinal
        key = (category, role)
        failure_values = state.failure_counts[key][pool.row_indices]
        feasible &= failure_values < maximum_object_role_attempts
        if role == "container" and state.container_partner_mask is not None:
            feasible &= state.container_partner_mask[
                payload_count, pool.row_indices, pool.scale_indices
            ]

        payload_limit: float | None = None
        if role == "payload":
            if container is None:
                raise ContractError("payload selection lacks its container")
            container_row, container_scale = container
            payload_limit = _containment_payload_clearance(payload_count) * (
                container_row.cavity_radius_base * scale_values[container_scale]
            )
            feasible &= (
                index.payload_radius_bases[pool.row_indices]
                * scale_values[pool.scale_indices]
                <= payload_limit
            )

        provider_parent: tuple[_SelectionDerivedRow, str, int] | None = None
        if category == "stacking" and slot > 0:
            provider_parent = chosen_derived[-1]
        if provider_parent is not None:
            parent_row, _, parent_scale = provider_parent
            provider_limit = 0.72 * (
                parent_row.provider_span_base * scale_values[parent_scale]
            )
            feasible &= (
                index.payload_radius_bases[pool.row_indices]
                * scale_values[pool.scale_indices]
                <= provider_limit
            )

        positions = np.flatnonzero(feasible)
        if not len(positions):
            raise ContractError(f"empty_candidate_pool:{category}:{role}")

        if category == "piled":
            rows = pool.row_indices[positions]
            positions = retain_minimum(
                positions,
                index.proxy_complexity_ratios[rows] > 10.0,
            )
            if slot < len(roles) - 2:
                rows = pool.row_indices[positions]
                positions = retain_minimum(
                    positions,
                    index.provider_stability_scores[rows] > 5.0,
                )
            rows = pool.row_indices[positions]
            positions = retain_minimum(
                positions, ~index.stable_witness_flags[rows]
            )

        rows = pool.row_indices[positions]
        positions = retain_minimum(
            positions, state.object_loads[key][rows]
        )
        rows = pool.row_indices[positions]
        positions = retain_minimum(
            positions, state.failure_counts[key][rows]
        )

        if role == "container":
            rows = pool.row_indices[positions]
            scales = pool.scale_indices[positions]
            cavity_radii = (
                index.cavity_radius_bases[rows] * scale_values[scales]
            )
            if payload_count < 3:
                positions = retain_minimum(
                    positions,
                    cavity_radii < 0.13 + 0.045 * payload_count,
                )
            else:
                positions = retain_minimum(positions, -cavity_radii)

        scales = pool.scale_indices[positions]
        local = local_scale_counts.setdefault(
            role, np.zeros(len(SCALE_BINS), dtype=np.int32)
        )
        positions = retain_minimum(
            positions, state.scale_loads[key][scales] + local[scales]
        )

        if role == "container":
            rows = pool.row_indices[positions]
            positions = retain_minimum(
                positions, ~index.canonical_stable_flags[rows]
            )
        if role == "provider":
            rows = pool.row_indices[positions]
            positions = retain_minimum(
                positions, index.provider_stability_scores[rows]
            )
        elif role in {"member", "top", "payload"}:
            rows = pool.row_indices[positions]
            positions = retain_minimum(
                positions, ~index.stable_witness_flags[rows]
            )
        if role == "subject":
            rows = pool.row_indices[positions]
            positions = retain_minimum(
                positions, -index.aspect_ratios[rows]
            )

        bucket_rows = np.ascontiguousarray(
            pool.row_indices[positions], dtype=np.uint32
        )
        bucket_scales = np.ascontiguousarray(
            pool.scale_indices[positions], dtype=np.uint8
        )
        if _selection_hash is not None and index.native_surface_layout:
            selected_position = _selection_hash.minimum_tie_indexed(
                _hash_prefix_bytes(seed, category, ordinal, attempt, slot),
                index.surface_blob,
                bucket_rows,
                bucket_scales,
            )
        else:
            selected_position = min(
                range(len(bucket_rows)),
                key=lambda position: (
                    _hash_u64(
                        seed,
                        category,
                        ordinal,
                        attempt,
                        slot,
                        index.derived_rows[int(bucket_rows[position])].row.surface_id,
                        int(bucket_scales[position]),
                    ),
                    index.derived_rows[int(bucket_rows[position])].surface_bytes,
                    int(bucket_scales[position]),
                ),
            )
        derived = index.derived_rows[int(bucket_rows[selected_position])]
        scale_index = int(bucket_scales[selected_position])
        row = derived.row
        chosen.append((row, role, scale_index))
        chosen_derived.append((derived, role, scale_index))
        chosen_scales.append(scale_index)
        used_ordinals.append(derived.ordinal)
        local_scale_counts[role][scale_index] += 1
        if role == "container":
            container = (derived, scale_index)
    if not _relative_scale_valid(scale for _, _, scale in chosen):
        raise ContractError("relative_scale_imbalance")
    return tuple(chosen)


def _slender_quaternion(row: InventoryRow) -> tuple[float, float, float, float]:
    extents = [_fraction_value(value) for value in row.record["general_object"]["normalized_extent_xyz"]]
    longest = int(np.argmax(extents))
    if longest == 0:
        return _axis_quaternion(1, -math.pi / 2.0)
    if longest == 1:
        return _axis_quaternion(0, math.pi / 2.0)
    return (1.0, 0.0, 0.0, 0.0)


def _rotated_bounds(obj: SceneObject) -> tuple[np.ndarray, np.ndarray]:
    # Placement boundaries follow the actual GLB/source surface after the
    # sampled orientation, not an axis-aligned collision box approximation.
    bounds_vertices = obj.materialized.bounds_vertices
    vertices = (
        obj.materialized.surface_vertices
        if bounds_vertices is None
        else bounds_vertices
    ) * obj.scale
    rotated = vertices @ _rotation_matrix(obj.quaternion).T
    return np.min(rotated, axis=0), np.max(rotated, axis=0)


def _stackable_region_world(obj: SceneObject) -> np.ndarray:
    """Recover the tagged coplanar proxy support polygon in the current pose."""

    witness = obj.provider_witness
    if witness is None:
        raise ContractError("stack provider proposal lacks its surface witness")
    polygon = witness.get("support_square_polygon_normalized") or witness.get("support_polygon_normalized")
    if polygon is not None:
        return np.asarray(polygon, dtype=float) * obj.scale @ _rotation_matrix(obj.quaternion).T + obj.position
    if obj.inventory.record.get("source") != "comob_v3_analytic_primitive_v1":
        raise ContractError("source_support_witness_required:rerun_tag_stage")
    target_origin = np.asarray(
        witness["contact_origin_normalized"], dtype=np.float64
    )
    target_normal = np.asarray(
        witness.get("normal_object", (0.0, 0.0, 0.0)), dtype=np.float64
    )
    proxy = obj.materialized.proxy
    proxy_center = np.mean(proxy.vertices, axis=0)
    candidates: list[tuple[tuple[float, float], np.ndarray, np.ndarray]] = []
    for face in proxy.faces:
        triangle = proxy.vertices[face]
        origin = np.mean(triangle, axis=0)
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        length = float(np.linalg.norm(cross))
        if length <= 1e-12:
            continue
        normal = cross / length
        if float(normal @ (origin - proxy_center)) < 0.0:
            normal = -normal
        normal_penalty = (
            1.0 - float(np.clip(normal @ target_normal, -1.0, 1.0))
            if float(np.linalg.norm(target_normal)) > 0.5
            else 0.0
        )
        candidates.append(
            (
                (normal_penalty, float(np.linalg.norm(origin - target_origin))),
                triangle,
                normal,
            )
        )
    if not candidates:
        raise ContractError("stackable_region_missing_proxy_face")
    _, seed_triangle, seed_normal = min(candidates, key=lambda row: row[0])
    seed_origin = np.mean(seed_triangle, axis=0)
    normal_cosine = float(witness.get("region_normal_cosine_min", 0.985))
    plane_band = float(
        witness.get(
            "region_plane_band_fraction", STACK_PROVIDER_PLANE_BAND_FRACTION
        )
    )
    tolerance = max(
        1e-9, float(np.ptp(proxy.vertices, axis=0).max()) * plane_band
    )
    coplanar_vertices: list[np.ndarray] = []
    for _, triangle, normal in candidates:
        if float(normal @ seed_normal) < normal_cosine:
            continue
        if float(np.max(np.abs((triangle - seed_origin) @ seed_normal))) > tolerance:
            continue
        coplanar_vertices.extend(triangle)
    unique = np.unique(np.asarray(coplanar_vertices, dtype=np.float64), axis=0)
    if len(unique) < 3:
        raise ContractError("stackable_region_degenerate_proxy_patch")
    world = (
        unique * obj.scale @ _rotation_matrix(obj.quaternion).T + obj.position
    )
    try:
        from scipy.spatial import ConvexHull, QhullError

        hull = ConvexHull(world[:, :2])
    except (QhullError, ValueError) as exc:
        raise ContractError("stackable_region_degenerate_xy_projection") from exc
    return world[hull.vertices]



def _polygon_area_xy(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    return 0.5 * abs(
        float(
            np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
            - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
        )
    )


def _clip_polygon_axis(
    polygon: np.ndarray, axis: int, boundary: float, *, keep_greater: bool
) -> np.ndarray:
    if not len(polygon):
        return polygon

    def inside(point: np.ndarray) -> bool:
        return (
            float(point[axis]) >= boundary - 1e-12
            if keep_greater
            else float(point[axis]) <= boundary + 1e-12
        )

    output: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside != previous_inside:
            denominator = float(current[axis] - previous[axis])
            if abs(denominator) > 1e-15:
                fraction = (boundary - float(previous[axis])) / denominator
                output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return (
        np.asarray(output, dtype=np.float64).reshape(-1, 2)
        if output
        else np.empty((0, 2), dtype=np.float64)
    )


def _triangle_rectangle_overlap_fraction(
    triangle_xy: np.ndarray, rectangle_minimum: np.ndarray, rectangle_maximum: np.ndarray
) -> float:
    width_height = rectangle_maximum - rectangle_minimum
    rectangle_area = float(width_height[0] * width_height[1])
    if rectangle_area <= 1e-15:
        raise ContractError("stacked_object_has_degenerate_footprint")
    clipped = np.asarray(triangle_xy, dtype=np.float64)
    clipped = _clip_polygon_axis(
        clipped, 0, float(rectangle_minimum[0]), keep_greater=True
    )
    clipped = _clip_polygon_axis(
        clipped, 0, float(rectangle_maximum[0]), keep_greater=False
    )
    clipped = _clip_polygon_axis(
        clipped, 1, float(rectangle_minimum[1]), keep_greater=True
    )
    clipped = _clip_polygon_axis(
        clipped, 1, float(rectangle_maximum[1]), keep_greater=False
    )
    return min(1.0, _polygon_area_xy(clipped) / rectangle_area)


def _point_in_convex_polygon_xy(point: np.ndarray, polygon: np.ndarray) -> bool:
    cross = []
    for index in range(len(polygon)):
        start = polygon[index]
        end = polygon[(index + 1) % len(polygon)]
        cross.append(
            float(
                (end[0] - start[0]) * (point[1] - start[1])
                - (end[1] - start[1]) * (point[0] - start[0])
            )
        )
    return min(cross) >= -1e-10 or max(cross) <= 1e-10


def _stackable_pair_evidence(
    lower: SceneObject, upper: SceneObject
) -> dict[str, Any]:
    region = _stackable_region_world(lower)
    triangle_xy = region[:, :2]
    upper_minimum, upper_maximum = _rotated_bounds(upper)
    rectangle_minimum = upper.position[:2] + upper_minimum[:2]
    rectangle_maximum = upper.position[:2] + upper_maximum[:2]
    center = 0.5 * (rectangle_minimum + rectangle_maximum)
    center_inside = _point_in_convex_polygon_xy(center, triangle_xy)
    overlap = _triangle_rectangle_overlap_fraction(
        triangle_xy, rectangle_minimum, rectangle_maximum
    )
    return {
        "center_inside_region": center_inside,
        "footprint_overlap_fraction": _json_float(overlap),
        "minimum_overlap_fraction": STACKABLE_OVERLAP_FRACTION_MIN,
        "provider": lower.object_id,
        "region_polygon_xyz_m": [_json_vector(vertex) for vertex in region],
        "upper": upper.object_id,
        "upper_footprint_center_xy_m": _json_vector(center),
        "upper_footprint_max_xy_m": _json_vector(rectangle_maximum),
        "upper_footprint_min_xy_m": _json_vector(rectangle_minimum),
    }


def _validate_stackable_regions(objects: list[SceneObject]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for lower, upper in zip(objects, objects[1:]):
        row = _stackable_pair_evidence(lower, upper)
        result.append(row)
        if not row["center_inside_region"]:
            raise ContractError(
                f"stackable_region_center_outside:{lower.object_id}:{upper.object_id}"
            )
        overlap = float(row["footprint_overlap_fraction"])
        if overlap + 1e-12 < STACKABLE_OVERLAP_FRACTION_MIN:
            raise ContractError(
                f"stackable_region_overlap:{lower.object_id}:{upper.object_id}:"
                f"fraction={overlap:.9g}:minimum={STACKABLE_OVERLAP_FRACTION_MIN:.9g}"
            )
    return result


def _collision_local_vertices(obj: SceneObject) -> np.ndarray:
    """Return the vertices of the geometry-bound collision authority."""

    if obj.materialized.collision_parts is not None:
        return (obj.materialized.surface_samples if obj.materialized.surface_samples is not None
                else obj.materialized.surface_vertices)
    if obj.cavity_witness is None:
        return obj.materialized.proxy.vertices
    signs = np.asarray(
        [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
        dtype=np.float64,
    )
    return np.concatenate(
        [center + signs * half for center, half in _cavity_boxes(obj.cavity_witness)]
    )


def _build_scene_objects(
    selected: tuple[tuple[InventoryRow, str, int], ...],
    materializer: AssetMaterializer,
    *,
    category: str,
    ordinal: int,
    attempt: int,
    seed: int,
    settled_poses: bool = False,
) -> list[SceneObject]:
    objects: list[SceneObject] = []
    for index, (row, role, scale_index) in enumerate(selected):
        materialized = materializer.get(row)
        yaw = 2.0 * math.pi * (
            _hash_u64(seed, category, ordinal, attempt, index, "yaw") / 2**64
        )
        yaw_quaternion = _axis_quaternion(2, yaw)
        stable_witnesses = row.record["stable_standing"]["witnesses"]
        stable_witness = stable_witnesses[0] if stable_witnesses else None
        if role == "container":
            upward_witnesses = tuple(
                witness
                for witness in stable_witnesses
                if math.degrees(
                    math.acos(
                        float(
                            np.clip(
                                _rotation_matrix(
                                    tuple(
                                        float(value)
                                        for value in witness[
                                            "final_quaternion_wxyz"
                                        ]
                                    )
                                )[2, 2],
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
                <= STABLE_POSE_DRIFT_DEGREES_MAX
            )
            if not upward_witnesses:
                raise ContractError("container_lacks_upward_stable_pose")
            stable_witness = min(
                upward_witnesses,
                key=lambda witness: (
                    math.acos(
                        float(
                            np.clip(
                                _rotation_matrix(
                                    tuple(
                                        float(value)
                                        for value in witness[
                                            "final_quaternion_wxyz"
                                        ]
                                    )
                                )[2, 2],
                                -1.0,
                                1.0,
                            )
                        )
                    ),
                    witness["candidate_id"],
                ),
            )
        stable_base = (
            tuple(float(value) for value in stable_witness["final_quaternion_wxyz"])
            if stable_witness is not None
            else (1.0, 0.0, 0.0, 0.0)
        )
        provider_witnesses = row.record["stack_provider"]["witnesses"]
        provider_witness = None
        use_provider_pose = role == "provider"
        if use_provider_pose:
            if not provider_witnesses:
                raise ContractError("provider role lacks its tagged surface witness")
            if category == "stacking" and index == 0:
                compatible_pairs = tuple(
                    (candidate_stable, candidate_provider)
                    for candidate_stable in stable_witnesses
                    for candidate_provider in provider_witnesses
                    if _quaternion_angle_degrees(
                        candidate_stable["final_quaternion_wxyz"],
                        candidate_provider["orientation_quaternion_wxyz"],
                    )
                    <= STABLE_POSE_DRIFT_DEGREES_MAX
                )
                if not compatible_pairs:
                    raise ContractError("stack_base_no_stable_provider_pose")
                stable_witness, provider_witness = min(
                    compatible_pairs,
                    key=lambda pair: (
                        -float(pair[1].get("area_score_normalized", 0.0)),
                        _quaternion_angle_degrees(
                            pair[0]["final_quaternion_wxyz"],
                            pair[1]["orientation_quaternion_wxyz"],
                        ),
                        _hash_u64(
                            seed,
                            category,
                            ordinal,
                            attempt,
                            index,
                            "stable-provider-pair",
                            pair[0]["final_quaternion_wxyz"],
                            pair[1]["orientation_quaternion_wxyz"],
                        ),
                    ),
                )
                stable_base = tuple(
                    float(value)
                    for value in stable_witness["final_quaternion_wxyz"]
                )
            else:
                provider_witness = min(
                    provider_witnesses,
                    key=lambda witness: (
                        -float(witness.get("area_score_normalized", 0.0))
                        if category == "stacking"
                        else 0.0,
                        _hash_u64(
                            seed,
                            category,
                            ordinal,
                            attempt,
                            index,
                            "provider-witness",
                            witness["orientation_quaternion_wxyz"],
                        ),
                    ),
                )
            base = tuple(
                float(value)
                for value in provider_witness["orientation_quaternion_wxyz"]
            )
        elif role == "reference":
            if stable_witness is None:
                raise ContractError("reference role lacks its stable-standing witness")
            base = stable_base
        elif role == "subject":
            base = _slender_quaternion(row)
        elif stable_witness is not None:
            # general_object remains the hard role pool.  A stable witness is
            # only a success-rate prior for its initial pose, never a gate.
            base = stable_base
        else:
            base = (1.0, 0.0, 0.0, 0.0)
        pose_prior=None
        if settled_poses and role != 'payload' and (category != 'piled' or index < 2):
            from .physics_stability import get as independent_pose
            prior=independent_pose(row,materialized,stable_base)
            applied=prior['valid']
            pose_prior={'cache_key':prior['cache_key'],'applied':applied, **{k:prior.get(k) for k in ('minimum_source_z_m','minimum_collision_z_m','scale_m')}}
            if applied:
                stable_base=tuple(prior['final_quaternion_wxyz'])
                stable_witness={**(stable_witness or {}),'source_candidate_id':(stable_witness or {}).get('candidate_id'),
                    'candidate_id':'physics_'+prior['cache_key'],'final_quaternion_wxyz':stable_base}
                if role!='subject':base=stable_base
        stable_world = _qmul(yaw_quaternion, stable_base)
        quaternion = _qmul(yaw_quaternion, base)
        if category == "containing" and role == "payload":
            quaternion = _uniform_quaternion(seed, category, ordinal, attempt, index, "payload-free-orientation")
        cavity_witnesses = row.record["can_contain"]["witnesses"]
        # Collision authority is capability-bound, never requested-role-bound.
        cavity_witness = cavity_witnesses[0] if cavity_witnesses else None
        if role == "container" and cavity_witness is not None:
            floor_clearance = _cavity_floor_clearance_normalized(
                cavity_witness, materialized.surface_vertices
            )
            if floor_clearance * float(SCALE_BINS[scale_index]) < -SOURCE_PENETRATION_TOLERANCE_M:
                raise ContractError(
                    f"cavity_floor_below_source_bottom:obj_{index:02d}:"
                    f"clearance_m={floor_clearance * float(SCALE_BINS[scale_index]):.9g}"
                )
        objects.append(
            SceneObject(
                object_id=f"obj_{index:02d}",
                role=role,
                inventory=row,
                materialized=materialized,
                scale_index=scale_index,
                position=np.zeros(3, dtype=np.float64),
                quaternion=quaternion,
                stable_quaternion=stable_world,
                stable_witness=stable_witness,
                provider_witness=provider_witness,
                cavity_witness=cavity_witness,
                independent_pose_prior=pose_prior,
            )
        )
    return objects


def _ground(obj: SceneObject) -> None:
    minimum, maximum = _rotated_bounds(obj)
    obj.position[:] = (
        -(minimum[0] + maximum[0]) / 2.0,
        -(minimum[1] + maximum[1]) / 2.0,
        -minimum[2] + 0.0002,
    )


def _frame_point(witness: dict[str, Any], x: float, y: float, z: float) -> np.ndarray:
    frame = witness["frame"]
    minimum = np.asarray([_float_from_bits(value) for value in frame["minimum_f64_be_bits"]])
    extent = _float_from_bits(frame["extent_f64_be_bits"])
    basis = np.asarray([_float_from_bits(value) for value in frame["basis_f64_be_bits"]]).reshape(3, 3)
    projected = minimum + np.asarray((x, y, z)) * extent
    return projected @ basis


def _cavity_floor_clearance_normalized(
    witness: dict[str, Any], source_vertices: np.ndarray
) -> float:
    """Return cavity floor height above the source bottom in cavity coordinates."""

    frame = witness["frame"]
    minimum = np.asarray(
        [_float_from_bits(value) for value in frame["minimum_f64_be_bits"]]
    )
    extent = _float_from_bits(frame["extent_f64_be_bits"])
    basis = np.asarray(
        [_float_from_bits(value) for value in frame["basis_f64_be_bits"]]
    ).reshape(3, 3)
    floor = minimum[2] + _float_from_bits(witness["floor_f64_be_bits"]) * extent
    source_minimum = float(np.min(source_vertices @ basis.T, axis=0)[2])
    return floor - source_minimum


def _place(
    objects: list[SceneObject], category: str, ordinal: int, attempt: int, seed: int
) -> dict[str, Any]:
    for obj in objects:
        _ground(obj)
    parameters: dict[str, Any] = {
        "attempt": attempt,
        "proposal_ordinal": ordinal,
        "sampler_u64": _hash_u64(seed, category, ordinal, attempt),
    }
    if category in {"touching", "leaning"}:
        first, second = objects
        axis = int(_hash_u64(seed, category, ordinal, attempt, "contact-axis") % 2)
        if category == "leaning":
            steep_band = (
                _hash_u64(seed, ordinal, attempt, "lean-angle-band") % 4 == 0
            )
            angle_degrees = (
                40 + _hash_u64(seed, ordinal, attempt, "lean-angle") % 28
                if steep_band
                else 24 + _hash_u64(seed, ordinal, attempt, "lean-angle") % 12
            )
            angle = math.radians(angle_degrees)
            # Object 1 is placed on the positive contact axis and tilted back
            # toward object 0, so gravity maintains rather than opens contact.
            tilt_axis = 1 if axis == 0 else 0
            signed_angle = -angle if axis == 0 else angle
            second.quaternion = _qmul(
                _axis_quaternion(tilt_axis, signed_angle),
                second.stable_quaternion,
            )
            _ground(second)
            parameters.update(
                {
                    "lean_angle_band": "steep_40_67" if steep_band else "low_24_35",
                    "lean_angle_degrees": math.degrees(angle),
                }
            )
        else:
            contact_height_fraction = 0.15 + 0.7 * (
                _hash_u64(seed, ordinal, attempt, "contact-height") / 2**64
            )
            roll = math.radians(
                -6.0
                + 12.0 * (_hash_u64(seed, ordinal, attempt, "contact-roll") / 2**64)
            )
            second.quaternion = _qmul(
                _axis_quaternion(1 - axis, roll), second.quaternion
            )
            _ground(second)
            second.position[2] += 0.01 * contact_height_fraction * min(
                first.scale, second.scale
            )
            parameters.update(
                {
                    "contact_height_fraction": contact_height_fraction,
                    "contact_roll_degrees": math.degrees(roll),
                }
            )
        first_minimum, first_maximum = _rotated_bounds(first)
        second_minimum, _ = _rotated_bounds(second)
        second.position[axis] = (
            first.position[axis] + first_maximum[axis] - second_minimum[axis] + 0.001
        )
        parameters.update({"contact_axis": "xy"[axis], "initial_gap_m": 0.001})
    elif category == "stacking":
        gaps: list[float] = []
        offsets: list[list[float]] = []
        barycentric_weights: list[list[float]] = []
        scale_adjustments: list[dict[str, int]] = []
        for index in range(1, len(objects)):
            lower, upper = objects[index - 1], objects[index]
            if lower.provider_witness is None:
                raise ContractError("stack provider proposal lacks its surface witness")
            region = _stackable_region_world(lower)
            raw_weights = np.asarray(
                [
                    0.8
                    + 0.4
                    * (
                        _hash_u64(seed, ordinal, attempt, index, vertex, "region")
                        / 2**64
                    )
                    for vertex in range(len(region))
                ],
                dtype=np.float64,
            )
            sampled_weights = raw_weights / np.sum(raw_weights)
            centered_weights = np.full(len(region), 1.0 / len(region))
            gap = 0.002 + 0.006 * (
                _hash_u64(seed, ordinal, attempt, index, "drop-gap") / 2**64
            )
            original_scale_index = upper.scale_index
            # Scale is coordinator-owned coverage state.  The worker may place
            # the selected scale or reject it, but must never silently move to
            # an unreserved bin.
            scale_candidates = (original_scale_index,)
            selected_weights: np.ndarray | None = None
            contact_world: np.ndarray | None = None
            for scale_index in scale_candidates:
                upper.scale_index = scale_index
                if not _relative_scale_valid(
                    obj.scale_index for obj in objects[: index + 1]
                ):
                    continue
                upper_minimum, upper_maximum = _rotated_bounds(upper)
                upper_center_xy = 0.5 * (
                    upper_minimum[:2] + upper_maximum[:2]
                )
                for weights in (sampled_weights, centered_weights):
                    candidate_contact = weights @ region
                    upper.position[:] = (
                        candidate_contact[0] - upper_center_xy[0],
                        candidate_contact[1] - upper_center_xy[1],
                        candidate_contact[2] - upper_minimum[2] + gap,
                    )
                    check = _stackable_pair_evidence(lower, upper)
                    if (
                        check["center_inside_region"]
                        and float(check["footprint_overlap_fraction"])
                        + 1e-12
                        >= STACKABLE_OVERLAP_FRACTION_MIN
                    ):
                        selected_weights = weights
                        contact_world = candidate_contact
                        break
                if selected_weights is not None:
                    break
            if selected_weights is None or contact_world is None:
                upper.scale_index = original_scale_index
                raise ContractError(
                    f"stackable_region_no_fitting_scale:{lower.object_id}:"
                    f"{upper.object_id}"
                )
            gaps.append(gap)
            offsets.append(
                (contact_world[:2] - np.mean(region[:, :2], axis=0)).tolist()
            )
            barycentric_weights.append(selected_weights.tolist())
            scale_adjustments.append(
                {
                    "object_index": index,
                    "sampled_scale_bin_index": original_scale_index,
                    "placed_scale_bin_index": upper.scale_index,
                }
            )
        initial_checks = _validate_stackable_regions(objects)
        parameters.update(
            {
                "provider_region_barycentric_weights": barycentric_weights,
                "drop_gaps_m": gaps,
                "provider_xy_offsets_m": offsets,
                "scale_adjustments": scale_adjustments,
                "stackable_region_initial_checks": initial_checks,
            }
        )
    elif category == "piled":
        ground_count, upper_count = _piled_layer_counts(
            len(objects), ordinal, attempt, seed
        )

        # Mix stable, slightly tilted foundations with fully random ground
        # orientations. Upper objects always receive a uniform SO(3) drop.
        sampled_quaternions: list[list[float]] = []
        for index, obj in enumerate(objects):
            obj.quaternion = _uniform_quaternion(
                seed, ordinal, attempt, index, "pile-orientation"
            )
            if index < ground_count and attempt % 2 == 0 and obj.stable_witness is not None:
                tilt_x = .24 * (_hash_u64(seed, ordinal, attempt, index, "pile-roll") / 2**64 - .5)
                tilt_y = .24 * (_hash_u64(seed, ordinal, attempt, index, "pile-pitch") / 2**64 - .5)
                obj.quaternion = _qmul(_axis_quaternion(0, tilt_x),
                    _qmul(_axis_quaternion(1, tilt_y), obj.stable_quaternion))
            _ground(obj)
            sampled_quaternions.append(_json_vector(obj.quaternion))

        bounds = [_rotated_bounds(obj) for obj in objects]
        bounds_centers_xy = [
            0.5 * (minimum[:2] + maximum[:2])
            for minimum, maximum in bounds
        ]
        footprint_halves = [
            0.5 * (maximum[:2] - minimum[:2])
            for minimum, maximum in bounds
        ]
        base_radius_scale = float(
            np.median(
                [
                    max(0.0005, float(np.min(half)))
                    for half in footprint_halves[:ground_count]
                ]
            )
        )
        upper_radius_scale = min(
            max(0.0005, float(np.min(half)))
            for half in footprint_halves[ground_count:]
        )
        pocket_radius = max(
            0.001,
            min(0.18 * base_radius_scale, 0.22 * upper_radius_scale),
        )
        phase = 2.0 * math.pi * (
            _hash_u64(seed, ordinal, attempt, "pile-ring-phase") / 2**64
        )
        ring_angles = [
            phase + 2.0 * math.pi * index / ground_count
            for index in range(ground_count)
        ]

        # Start with every inner AABB support plane tangent to the small
        # pocket, then make the ordered ring/arc a connected 0.2 mm contact
        # chain.  Moving along the proposed center ray until the first x/y
        # slab contact preserves the surrounding order without penetration.
        ground_pair_gap = 0.0002
        initial_centers: list[np.ndarray] = []
        for angle, half in zip(
            ring_angles, footprint_halves[:ground_count], strict=True
        ):
            direction = np.asarray((math.cos(angle), math.sin(angle)))
            radial_half = float(np.abs(direction) @ half)
            initial_centers.append(direction * (radial_half + pocket_radius))
        ground_centers = [initial_centers[0]]
        for index in range(1, ground_count):
            previous = ground_centers[-1]
            delta = initial_centers[index] - previous
            contact_extent = (
                footprint_halves[index - 1]
                + footprint_halves[index]
                + ground_pair_gap
            )
            ratios = np.abs(delta) / np.maximum(contact_extent, 1e-12)
            maximum_ratio = float(np.max(ratios))
            if maximum_ratio <= 1e-12:
                raise ContractError("piled_ground_ring_degenerate")
            ground_centers.append(previous + delta / maximum_ratio)

        # Varying object footprints make the open ring slightly asymmetric.
        # Recenter its member centers so the upper drop target stays at the
        # actual middle of the pocket.  Pairwise contact is translation
        # invariant, so the connected arc remains unchanged.
        ring_center = np.mean(np.asarray(ground_centers), axis=0)
        ground_centers = [center - ring_center for center in ground_centers]
        for obj, center, local_bounds_center in zip(
            objects[:ground_count],
            ground_centers,
            bounds_centers_xy[:ground_count],
            strict=True,
        ):
            # ``ground_centers`` are world-space AABB centers.  Source asset
            # origins are not necessarily at their local AABB center, so the
            # local center offset must be removed to preserve the intended
            # non-overlapping 0.2 mm ring gap.
            obj.position[:2] = center - local_bounds_center

        ground_contact_pairs: list[list[int]] = []
        ground_aabb_gaps: list[float] = []
        for index in range(1, ground_count):
            left = objects[index - 1]
            right = objects[index]
            left_minimum, left_maximum = bounds[index - 1]
            right_minimum, right_maximum = bounds[index]
            left_minimum = left.position[:2] + left_minimum[:2]
            left_maximum = left.position[:2] + left_maximum[:2]
            right_minimum = right.position[:2] + right_minimum[:2]
            right_maximum = right.position[:2] + right_maximum[:2]
            separation = np.maximum(
                np.maximum(right_minimum - left_maximum, left_minimum - right_maximum),
                0.0,
            )
            ground_contact_pairs.append([index - 1, index])
            ground_aabb_gaps.append(float(np.linalg.norm(separation)))

        # Drop one or two upper members at the pocket center.  For two upper
        # members, release the second just above the first so both target the
        # same pocket without starting interpenetrated.
        base_top = max(
            float(obj.position[2] + bounds[index][1][2])
            for index, obj in enumerate(objects[:ground_count])
        )
        gaps: list[float] = []
        offsets: list[list[float]] = []
        release_bottoms: list[float] = []
        support_top = base_top
        upper_direction_angle = 2.0 * math.pi * (
            _hash_u64(seed, ordinal, attempt, "pile-upper-offset-axis") / 2**64
        )
        upper_direction = np.asarray(
            (math.cos(upper_direction_angle), math.sin(upper_direction_angle))
        )
        for upper_ordinal, index in enumerate(range(ground_count, len(objects))):
            upper = objects[index]
            upper_minimum, upper_maximum = bounds[index]
            jitter_fraction = (
                _hash_u64(seed, ordinal, attempt, index, "pile-pocket-jitter")
                / 2**64
            )
            if upper_count == 1:
                signed_magnitude = (jitter_fraction - 0.5) * 0.20 * pocket_radius
            else:
                sign = -1.0 if upper_ordinal == 0 else 1.0
                signed_magnitude = sign * (
                    0.12 + 0.08 * jitter_fraction
                ) * pocket_radius
            offset = upper_direction * signed_magnitude
            gap = 0.001 + 0.002 * (
                _hash_u64(seed, ordinal, attempt, index, "pile-drop-gap") / 2**64
            )
            upper.position[:2] = offset - bounds_centers_xy[index]
            upper.position[2] = support_top - upper_minimum[2] + gap
            release_bottom = float(upper.position[2] + upper_minimum[2])
            support_top = float(upper.position[2] + upper_maximum[2])
            gaps.append(gap)
            offsets.append(_json_vector(offset))
            release_bottoms.append(release_bottom)
        parameters.update(
            {
                "ground_aabb_contact_gaps_m": ground_aabb_gaps,
                "ground_contact_pairs": ground_contact_pairs,
                "ground_layer_count": ground_count,
                "ground_pair_gap_m": ground_pair_gap,
                "ground_ring_angles_radians": ring_angles,
                "ground_ring_centers_xy_m": [
                    _json_vector(center) for center in ground_centers
                ],
                "layout_mode": "concave_ground_ring_upper_drop_v1",
                "pocket_center_xy_m": [0.0, 0.0],
                "pocket_radius_m": pocket_radius,
                "drop_gaps_m": gaps,
                "drop_release_bottom_z_m": release_bottoms,
                "rotation_mode": "mixed_stable_ground_uniform_so3_upper",
                "sampled_quaternions_wxyz": sampled_quaternions,
                "upper_layer_count": upper_count,
                "upper_xy_offsets_m": offsets,
            }
        )
    elif category == "containing":
        container, *payloads = objects
        witness = container.cavity_witness
        if witness is None:
            raise ContractError("containing proposal lacks a cavity witness")
        _reground_container(container)
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(witness["opening_mask_hex"]), dtype=np.uint8),
                             bitorder="little").reshape(64, 64)
        rows, columns = np.nonzero(mask)
        if not len(rows):
            raise ContractError("containing_empty_opening")
        center = (np.asarray(witness["center_cell_xy"]) + .5) / 64
        spill = _float_from_bits(witness["spill_f64_be_bits"])
        radius = _float_from_bits(witness["aperture_inradius_f64_be_bits"])
        rotation = _rotation_matrix(container.quaternion)
        cells = np.column_stack(((columns + .5) / 64, (rows + .5) / 64))
        # Release above the actual container. Nothing is inserted through a
        # wall or placed pre-penetrating the rim to manufacture a relation.
        _, container_top = _rotated_bounds(container)
        next_bottom = container.position[2] + container_top[2] + .01
        offsets = []
        for index, payload in enumerate(payloads):
            angle = 2 * math.pi * (index / len(payloads) + _hash_u64(seed, ordinal, attempt, "payload-ring") / 2**64)
            fraction = .15 + .50 * (_hash_u64(seed, ordinal, attempt, index, "payload-offset") / 2**64)
            desired = center + radius * fraction * np.array([math.cos(angle), math.sin(angle)])
            cell = cells[np.argmin(np.sum((cells - desired)**2, axis=1))]
            target = container.position + _frame_point(witness, *cell, spill) * container.scale @ rotation.T
            low, high = _rotated_bounds(payload)
            payload.position[:] = [target[0] - (low[0] + high[0])/2,
                                   target[1] - (low[1] + high[1])/2, next_bottom - low[2]]
            next_bottom = payload.position[2] + high[2] + .01
            offsets.append((cell - center).tolist())
        parameters.update(containment_modes=["free_drop"] * len(payloads),
                          rotation_mode="uniform_so3_payloads",
                          cavity_candidate_id=witness["candidate_id"],
                          payload_offsets_cavity_xy=offsets)
    return parameters


def _cavity_boxes(witness: dict[str, Any]) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Approximate one tagged basin with a floor and four rim walls."""

    packed = np.frombuffer(bytes.fromhex(witness["opening_mask_hex"]), dtype=np.uint8)
    mask = np.unpackbits(packed, bitorder="little")
    if len(mask) != 64 * 64:
        raise ContractError("cavity opening mask has the wrong size")
    rows, columns = np.nonzero(mask.reshape(64, 64))
    if not len(rows):
        raise ContractError("cavity opening mask is empty")
    x0, x1 = int(np.min(columns)) / 64.0, (int(np.max(columns)) + 1) / 64.0
    y0, y1 = int(np.min(rows)) / 64.0, (int(np.max(rows)) + 1) / 64.0
    floor = _float_from_bits(witness["floor_f64_be_bits"])
    spill = _float_from_bits(witness["spill_f64_be_bits"])
    frame = witness["frame"]
    extent = _float_from_bits(frame["extent_f64_be_bits"])
    if spill <= floor:
        raise ContractError("cavity witness has non-positive depth")
    low = _frame_point(witness, x0, y0, floor)
    high = _frame_point(witness, x1, y1, spill)
    minimum = np.minimum(low, high)
    maximum = np.maximum(low, high)
    thickness = max(0.02 * extent, 0.005)
    center_xy = (minimum[:2] + maximum[:2]) / 2.0
    half_xy = np.maximum((maximum[:2] - minimum[:2]) / 2.0, thickness)
    wall_center_z = (minimum[2] + maximum[2]) / 2.0
    wall_half_z = max((maximum[2] - minimum[2]) / 2.0, thickness)
    return (
        (
            np.asarray((center_xy[0], center_xy[1], minimum[2] - thickness / 2.0)),
            np.asarray((half_xy[0], half_xy[1], thickness / 2.0)),
        ),
        (
            np.asarray((minimum[0] - thickness / 2.0, center_xy[1], wall_center_z)),
            np.asarray((thickness / 2.0, half_xy[1] + thickness, wall_half_z)),
        ),
        (
            np.asarray((maximum[0] + thickness / 2.0, center_xy[1], wall_center_z)),
            np.asarray((thickness / 2.0, half_xy[1] + thickness, wall_half_z)),
        ),
        (
            np.asarray((center_xy[0], minimum[1] - thickness / 2.0, wall_center_z)),
            np.asarray((half_xy[0], thickness / 2.0, wall_half_z)),
        ),
        (
            np.asarray((center_xy[0], maximum[1] + thickness / 2.0, wall_center_z)),
            np.asarray((half_xy[0], thickness / 2.0, wall_half_z)),
        ),
    )


def _reground_container(obj: SceneObject) -> None:
    if obj.cavity_witness is None:
        return
    # The cavity boxes describe the usable interior, not the exterior bottom.
    # Ground the delivered source mesh so a deep basin is never buried.
    _ground(obj)


def _source_ground_support_box(
    obj: SceneObject,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Make a thin, initially world-horizontal support at the source bottom."""

    rotation = _rotation_matrix(obj.quaternion)
    rotated = obj.materialized.surface_vertices * obj.scale @ rotation.T
    minimum = np.min(rotated, axis=0)
    maximum = np.max(rotated, axis=0)
    thickness = 0.001
    center_world_relative = np.asarray(
        (
            0.5 * (minimum[0] + maximum[0]),
            0.5 * (minimum[1] + maximum[1]),
            minimum[2] + 0.5 * thickness,
        )
    )
    center_local = center_world_relative @ rotation
    half = np.asarray(
        (
            max(0.0005, 0.5 * (maximum[0] - minimum[0])),
            max(0.0005, 0.5 * (maximum[1] - minimum[1])),
            0.5 * thickness,
        )
    )
    w, x, y, z = obj.quaternion
    return center_local, half, (w, -x, -y, -z)


def _expected_mass(obj: SceneObject) -> float:
    record = obj.inventory.record["general_record"]["scale_rows"][obj.scale_index]["mass_kg"]
    return max(1e-5, _fraction_value(record))


def _add_collision_part(spec, body, name, vertices, faces, scale, color, *, density=500.0):
    import mujoco
    low, high = vertices.min(0), vertices.max(0)
    triangle = vertices[faces]
    volume = abs(float(np.einsum("ij,ij->i", triangle[:, 0],
                 np.cross(triangle[:, 1], triangle[:, 2])).sum())) / 6
    box_volume = float(np.prod(high - low))
    common = dict(name=name, density=density, friction=[.8, .001, .0001], condim=4, margin=0.,
                  solref=[.01, 1.], solimp=[.9, .95, .001, .5, 2.], rgba=color)
    # Geometrically identical boxes use the analytic collider to avoid the
    # mesh/plane chatter observed in the pinned engine. No hull is expanded.
    if box_volume > 1e-15 and abs(volume / box_volume - 1) < 1e-6:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=((low+high)/2*scale).tolist(),
                      size=((high-low)/2*scale).tolist(), **common)
    else:
        spec.add_mesh(name=name, scale=[scale]*3, uservert=vertices.reshape(-1).tolist(),
                      userface=faces.reshape(-1).tolist())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **common)


def _build_spec(objects: list[SceneObject], config: dict[str, Any]):
    import mujoco

    spec = mujoco.MjSpec()
    spec.compiler.usethread = False
    spec.modelname = "comob_v2_redesign_composition"
    spec.option.timestep = float(config["timestep_seconds"])
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.iterations = 80
    spec.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.05],
        friction=[0.9, 0.01, 0.001],
        solref=[0.01, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
    )
    colors = (
        (0.72, 0.31, 0.28, 1.0),
        (0.25, 0.52, 0.78, 1.0),
        (0.38, 0.68, 0.38, 1.0),
        (0.76, 0.61, 0.22, 1.0),
        (0.58, 0.37, 0.72, 1.0),
    )
    for index, obj in enumerate(objects):
        body = spec.worldbody.add_body(
            name=obj.object_id,
            pos=obj.position.tolist(),
            quat=list(obj.quaternion),
        )
        body.add_joint(
            name=f"joint_{obj.object_id}",
            type=mujoco.mjtJoint.mjJNT_FREE,
            damping=0.0,
        )
        if obj.materialized.collision_parts is None:
            raise ContractError("source_collision_decomposition_required")
        for part_index, (vertices, faces) in enumerate(obj.materialized.collision_parts):
            _add_collision_part(spec, body, f"source_collision_{index:02d}_{part_index:03d}",
                                vertices, faces, obj.scale, colors[index])
    return spec


def _body_maps(model, objects: list[SceneObject]):
    import mujoco

    body_ids: list[int] = []
    qpos_addresses: list[int] = []
    dof_addresses: list[int] = []
    for obj in objects:
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.object_id))
        if body_id < 0:
            raise ContractError("compiled composition model lost an object body")
        joint_id = int(model.body_jntadr[body_id])
        body_ids.append(body_id)
        qpos_addresses.append(int(model.jnt_qposadr[joint_id]))
        dof_addresses.append(int(model.jnt_dofadr[joint_id]))
    return tuple(body_ids), tuple(qpos_addresses), tuple(dof_addresses)


def _close_pair(
    model,
    data,
    body_ids: tuple[int, ...],
    qpos_addresses: tuple[int, ...],
    *,
    target: float = 0.00005,
    broadphase: bool = False,
) -> float:
    """Move object 1 horizontally to a small positive proxy contact gap."""

    import mujoco

    first_geoms = tuple(
        index
        for index, body in enumerate(model.geom_bodyid)
        if body == body_ids[0] and model.geom_contype[index]
    )
    second_geoms = tuple(
        index
        for index, body in enumerate(model.geom_bodyid)
        if body == body_ids[1] and model.geom_contype[index]
    )
    total = 0.0
    from .contact_distance import ProposalDistance
    query = ProposalDistance(model)
    for _ in range(32):
        mujoco.mj_forward(model, data)
        minimum = float("inf")
        if broadphase:
            left=np.asarray(first_geoms);right=np.asarray(second_geoms)
            lower=np.linalg.norm(data.geom_xpos[left,None,:]-data.geom_xpos[None,right,:],axis=2)
            lower-=model.geom_rbound[left,None]+model.geom_rbound[None,right]
            order=np.argsort(lower,axis=None)
            pairs=((first_geoms[int(k)//len(second_geoms)],second_geoms[int(k)%len(second_geoms)],
                    float(lower.flat[k])) for k in order)
        else:
            pairs=((first,second,-float('inf')) for first in first_geoms for second in second_geoms)
        segment = np.zeros(6, dtype=np.float64)
        for first,second,bound in pairs:
            # Bounding spheres give a conservative lower bound on distance.
            # They only skip pairs that cannot improve the exact closest pair.
            if bound>minimum+1e-12:break
            distance=query.distance(data,first,second,2.0,segment)
            minimum=min(minimum,distance)
        if not math.isfinite(minimum):
            raise ContractError("contact_refinement_distance_unavailable")
        if target - 0.00005 <= minimum <= target + 0.00005:
            return total
        direction = data.xpos[body_ids[1], :2] - data.xpos[body_ids[0], :2]
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            direction = np.asarray((1.0, 0.0))
            norm = 1.0
        shift = min(0.2, abs(minimum - target))
        sign = -1.0 if minimum > target else 1.0
        data.qpos[qpos_addresses[1] : qpos_addresses[1] + 2] += sign * direction / norm * shift
        total += shift
        if total > 1.5:
            raise ContractError("contact_refinement_displacement_exceeded")
    raise ContractError("contact_refinement_did_not_converge")


def _counterfactual(
    xml: str,
    final_qpos: np.ndarray,
    objects: list[SceneObject],
    reference_index: int,
    subject_index: int,
) -> CounterfactualObservation:
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    body_ids, qpos_addresses, dof_addresses = _body_maps(model, objects)
    data.qpos[:] = final_qpos
    data.qvel[:] = 0.0
    reference_body = body_ids[reference_index]
    subject_body = body_ids[subject_index]
    # Main-rollout damping is a throughput-oriented settling aid.  The
    # dependency counterfactual uses low damping so it cannot certify a lean
    # merely because artificial damping froze the subject after removal.
    subject_dof = dof_addresses[subject_index]
    model.dof_damping[subject_dof : subject_dof + 6] = 0.05
    for geom_index, body_id in enumerate(model.geom_bodyid):
        if body_id == reference_body:
            model.geom_contype[geom_index] = 0
            model.geom_conaffinity[geom_index] = 0
    model.body_gravcomp[reference_body] = 1.0
    mujoco.mj_forward(model, data)
    initial_center_z = float(data.xipos[subject_body, 2])
    qpos = qpos_addresses[subject_index]
    initial_quaternion = data.qpos[qpos + 3 : qpos + 7].copy()
    ground_steps = 0
    for step in range(500):
        mujoco.mj_step(model, data)
        if step < 450:
            continue
        touching_ground = False
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            bodies = {
                int(model.geom_bodyid[contact.geom1]),
                int(model.geom_bodyid[contact.geom2]),
            }
            if bodies == {0, subject_body}:
                touching_ground = True
        ground_steps += int(touching_ground)
    final_quaternion = data.qpos[qpos + 3 : qpos + 7]
    return CounterfactualObservation(
        objects[reference_index].object_id,
        objects[subject_index].object_id,
        _quaternion_angle_degrees(initial_quaternion, final_quaternion),
        max(0.0, initial_center_z - float(data.xipos[subject_body, 2])),
        ground_steps / 50.0 < GROUND_FRACTION_MIN,
    )


def _relations_json(relations: SceneRelations) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "ground": row.ground,
                "inclined": row.inclined,
                "object_id": row.object_id,
                "stable_ground": row.stable_ground,
            }
            for row in relations.nodes
        ],
        "pairs": [
            {
                name: getattr(row, name)
                for name in (
                    "source",
                    "target",
                    "observed_contact",
                    "lateral",
                    "oblique",
                    "support_source_to_target",
                    "support_target_to_source",
                    "lean_source_to_target",
                    "lean_target_to_source",
                    "full_contains_source_to_target",
                    "full_contains_target_to_source",
                    "rim_held_source_to_target",
                    "rim_held_target_to_source",
                )
            }
            for row in relations.pairs
        ],
    }


def _source_separation_directions(
    objects: list[SceneObject], left: int, right: int
) -> tuple[np.ndarray, ...]:
    """Return category-independent bounded probes for shallow intersection."""

    left_minimum, left_maximum = _rotated_bounds(objects[left])
    right_minimum, right_maximum = _rotated_bounds(objects[right])
    left_center = objects[left].position + 0.5 * (left_minimum + left_maximum)
    right_center = objects[right].position + 0.5 * (right_minimum + right_maximum)
    delta = right_center - left_center
    length = float(np.linalg.norm(delta))
    candidates: list[np.ndarray] = []
    if length > 1e-12:
        candidates.extend((delta / length, -delta / length))
    for axis in range(3):
        direction = np.zeros(3, dtype=np.float64)
        direction[axis] = 1.0
        candidates.extend((direction, -direction))
    unique: list[np.ndarray] = []
    for candidate in candidates:
        if any(np.allclose(candidate, previous, rtol=0.0, atol=1e-12) for previous in unique):
            continue
        unique.append(candidate)
    return tuple(unique)


def _source_mesh_contact_distances(
    objects: list[SceneObject],
    pairs: list[PairObservation],
    category: str | None = None,
    *,
    reuse_collision_managers: bool = False,
) -> list[dict[str, Any]]:
    """Validate final geometry without consulting the requested category label.

    ``reuse_collision_managers`` is kept off at the call site until the B5a-only
    benchmark finishes.  The cached path keeps one FCL object per scene object
    and changes only its rigid transform for the existing queries.
    """

    import trimesh
    from trimesh.collision import CollisionManager

    meshes = [
        trimesh.Trimesh(
            # python-fcl transforms are rigid.  Bake scale into vertices so
            # the distance query sees exactly the geometry exported to GLB.
            vertices=obj.materialized.surface_vertices * obj.scale,
            faces=obj.materialized.surface_faces,
            process=False,
            validate=False,
        )
        for obj in objects
    ]
    transforms: list[np.ndarray] = []
    for obj in objects:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = _rotation_matrix(obj.quaternion)
        transform[:3, 3] = obj.position
        transforms.append(transform)
    collision_managers: list[CollisionManager | None] | None = None
    manager_source_transforms: list[np.ndarray] | None = None
    if reuse_collision_managers:
        collision_managers = [None] * len(objects)
        manager_source_transforms = [
            np.asarray(transform, dtype=np.float32) for transform in transforms
        ]

    def cached_manager(index: int) -> CollisionManager:
        assert collision_managers is not None
        manager = collision_managers[index]
        if manager is None:
            manager = CollisionManager()
            manager.add_object(
                objects[index].object_id,
                meshes[index],
                transform=transforms[index],
            )
            collision_managers[index] = manager
        return manager

    object_index = {obj.object_id: index for index, obj in enumerate(objects)}
    result: list[dict[str, Any]] = []
    for pair in pairs:
        left = object_index[pair.source]
        right = object_index[pair.target]
        distance: float | None = None
        source_point: list[float] | None = None
        target_point: list[float] | None = None
        try:
            if collision_managers is None:
                manager = CollisionManager()
                manager.add_object(
                    pair.source, meshes[left], transform=transforms[left]
                )
                intersecting = bool(
                    manager.in_collision_single(
                        meshes[right], transform=transforms[right]
                    )
                )
            else:
                manager = cached_manager(left)
                right_manager = cached_manager(right)
                assert manager_source_transforms is not None
                manager.set_transform(
                    pair.source, manager_source_transforms[left]
                )
                right_manager.set_transform(pair.target, transforms[right])
                intersecting = bool(manager.in_collision_other(right_manager))
            directions = _source_separation_directions(objects, left, right)
            direction = directions[0]
            persistent_intersection = False
            penetration_clearance = 0.0
            if intersecting:
                clearances: list[tuple[float, np.ndarray]] = []
                try:
                    for candidate_direction in directions:
                        shifted = transforms[right].copy()
                        shifted[:3, 3] += candidate_direction * (
                            SOURCE_PENETRATION_TOLERANCE_M + 1e-6
                        )
                        if collision_managers is None:
                            shifted_intersection = manager.in_collision_single(
                                meshes[right], transform=shifted
                            )
                        else:
                            right_manager.set_transform(pair.target, shifted)
                            shifted_intersection = manager.in_collision_other(
                                right_manager
                            )
                        if shifted_intersection:
                            continue
                        lower_clearance = 0.0
                        upper_clearance = SOURCE_PENETRATION_TOLERANCE_M + 1e-6
                        for _ in range(12):
                            middle = 0.5 * (lower_clearance + upper_clearance)
                            candidate = transforms[right].copy()
                            candidate[:3, 3] += candidate_direction * middle
                            if collision_managers is None:
                                middle_intersection = manager.in_collision_single(
                                    meshes[right], transform=candidate
                                )
                            else:
                                right_manager.set_transform(pair.target, candidate)
                                middle_intersection = manager.in_collision_other(
                                    right_manager
                                )
                            if middle_intersection:
                                lower_clearance = middle
                            else:
                                upper_clearance = middle
                        clearances.append((upper_clearance, candidate_direction))
                finally:
                    if collision_managers is not None:
                        right_manager.set_transform(pair.target, transforms[right])
                persistent_intersection = not clearances
                if clearances:
                    penetration_clearance, direction = min(
                        clearances, key=lambda row: row[0]
                    )
                distance = 0.0
                source_point = None
                target_point = None
            else:
                if pair.contact_fraction >= CONTACT_FRACTION_MIN:
                    if collision_managers is None:
                        distance, data = manager.min_distance_single(
                            meshes[right],
                            transform=transforms[right],
                            return_data=True,
                        )
                        target_name = "__external"
                    else:
                        distance, data = manager.min_distance_other(
                            right_manager, return_data=True
                        )
                        target_name = pair.target
                    source_point = _json_vector(data.point(pair.source))
                    target_point = _json_vector(data.point(target_name))
        except Exception as exc:
            raise ContractError(
                f"source_mesh_distance_error:{type(exc).__name__}:{exc}"
            ) from exc
        if persistent_intersection:
            raise ContractError(
                f"source_mesh_penetration:{pair.source}:{pair.target}:"
                f"persists_after={SOURCE_PENETRATION_TOLERANCE_M:.9g}:"
                f"directions={len(directions)}"
            )
        if pair.contact_fraction < CONTACT_FRACTION_MIN:
            continue
        if distance is None:
            distance = 0.0
        distance = float(distance)
        if not math.isfinite(distance):
            raise ContractError("source_mesh_distance_nonfinite")
        row = {
            "distance_m": _json_float(distance),
            "intersecting_before_tolerance_shift": intersecting,
            "intersecting_after_tolerance_shift": persistent_intersection,
            "penetration_clearance_m": _json_float(penetration_clearance),
            "penetration_separation_direction_xyz": _json_vector(direction),
            "penetration_tolerance_m": SOURCE_PENETRATION_TOLERANCE_M,
            "source": pair.source,
            "source_point_xyz_m": source_point,
            "target": pair.target,
            "target_point_xyz_m": target_point,
            "tolerance_m": SOURCE_CONTACT_TOLERANCE_M,
        }
        result.append(row)
        if distance > SOURCE_CONTACT_TOLERANCE_M:
            raise ContractError(
                f"source_mesh_contact_gap:{pair.source}:{pair.target}:"
                f"distance={distance:.9g}:tolerance={SOURCE_CONTACT_TOLERANCE_M:.9g}"
            )
    return result


def _source_ground_evidence(
    objects: list[SceneObject], relations: SceneRelations
) -> list[dict[str, Any]]:
    """Validate the delivered source geometry against the world ground plane."""

    nodes = relations.node_map
    result: list[dict[str, Any]] = []
    for obj in objects:
        world = (
            obj.materialized.surface_vertices
            * obj.scale
            @ _rotation_matrix(obj.quaternion).T
            + obj.position
        )
        minimum_z = float(np.min(world[:, 2]))
        if minimum_z < -SOURCE_PENETRATION_TOLERANCE_M:
            raise ContractError(
                f"source_ground_penetration:{obj.object_id}:"
                f"minimum_z={minimum_z:.9g}:"
                f"tolerance={SOURCE_PENETRATION_TOLERANCE_M:.9g}"
            )
        grounded = nodes[obj.object_id].ground
        if grounded and minimum_z > SOURCE_GROUND_FLOAT_TOLERANCE_M:
            raise ContractError(
                f"source_ground_gap:{obj.object_id}:"
                f"minimum_z={minimum_z:.9g}:"
                f"tolerance={SOURCE_GROUND_FLOAT_TOLERANCE_M:.9g}"
            )
        result.append(
            {
                "floating_tolerance_m": SOURCE_GROUND_FLOAT_TOLERANCE_M,
                "ground_relation": grounded,
                "minimum_source_z_m": _json_float(minimum_z),
                "object_id": obj.object_id,
                "penetration_tolerance_m": SOURCE_PENETRATION_TOLERANCE_M,
            }
        )
    return result


def _simulate(
    objects: list[SceneObject],
    *,
    proposal_category: str,
    config: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Run one rollout; category is used only for pre-rollout contact proposal."""

    global _PARALLEL_QUIET_WINDOW_DIAGNOSTIC

    import mujoco

    spec = _build_spec(objects, config)
    try:
        xml = spec.to_xml()
        model = spec.compile()
    except ValueError as exc:
        raise ContractError(
            f"mujoco_model_compile_error:{type(exc).__name__}:{exc}"
        ) from exc
    data = mujoco.MjData(model)
    body_ids, qpos_addresses, dof_addresses = _body_maps(model, objects)
    body_to_index = {body_id: index for index, body_id in enumerate(body_ids)}
    collision_geoms = {
        index: tuple(
            geom_index
            for geom_index, geom_body in enumerate(model.geom_bodyid)
            if geom_body == body_id and model.geom_contype[geom_index]
        )
        for index, body_id in enumerate(body_ids)
    }
    collision_indices = {index: np.asarray(geoms, dtype=int) for index, geoms in collision_geoms.items()}
    proximity_index = None
    if config.get('optimize_proposals'):
        from .proximity_index import ProximityIndex, contact_graph_possible
        proximity_index = ProximityIndex(model, body_ids, collision_indices)
    contact_refinement = 0.0
    if proposal_category in {"leaning", "touching"}:
        contact_refinement = _close_pair(model, data, body_ids, qpos_addresses,
            broadphase=bool(config.get('optimize_proposals')))
    balance = None
    if config.get("region_interactions"):
        if config.get('placement_policy') == 'regions-v4':
            from .region_placement_v4 import BalanceRecorder
        else:
            from .region_placement import BalanceRecorder
        balance = BalanceRecorder(model, body_ids, [o.object_id for o in objects],
                                  [o.scale for o in objects], [False]*len(objects), proposal_category)
        balance.start(data)
    settle_steps = int(
        config["piled_settle_steps"]
        if proposal_category == "piled"
        else config["settle_steps"]
    )
    quiet_steps = int(config["quiet_steps"])
    record_quiet_window = bool(
        config.get("record_quiet_window_diagnostic", False)
        and proposal_category == "piled"
    )
    quiet_streak = 0
    first_quiet_window_end_step: int | None = None
    pair_keys = tuple((left, right) for left in range(len(objects)) for right in range(left + 1, len(objects)))
    contact_steps: Counter[tuple[int, int]] = Counter()
    lateral_steps: Counter[tuple[int, int]] = Counter()
    ground_steps: Counter[int] = Counter()
    minimum_pair_distance = {key: float("inf") for key in pair_keys}
    minimum_ground_distance = float("inf")
    contact_z_sum: Counter[tuple[int, int]] = Counter()
    contact_z_count: Counter[tuple[int, int]] = Counter()
    support_force_sum: Counter[tuple[int, int]] = Counter()
    maximum_linear = [0.0] * len(objects)
    maximum_angular = [0.0] * len(objects)
    trajectory = []
    quiet_start_positions = None
    quiet_start_quaternions = None
    max_window_translation = 0.0
    max_window_angle = 0.0
    trajectory_stride = max(1, round(.1 / float(config['timestep_seconds']))) if balance else max(1, settle_steps // 80)
    skip_until = 0
    batch_rollout = bool(config.get('optimize_proposals')) and not record_quiet_window
    dense_end = math.floor(2.0 / float(config['timestep_seconds']) + 1e-9)
    dense_stride = max(1, round(.02 / float(config['timestep_seconds'])))
    for step in range(settle_steps):
        if step < skip_until:
            continue
        early_frame = balance and step*float(config['timestep_seconds']) <= 2.0 and step % max(1, round(.02/float(config['timestep_seconds']))) == 0
        if step % trajectory_stride == 0 or early_frame or step == settle_steps - quiet_steps:
            trajectory.append({"step": step, "time_seconds": float(data.time),
                               "qpos": data.qpos.tolist()})
        if step == settle_steps - quiet_steps:
            quiet_start_positions = [data.qpos[q:q+3].copy() for q in qpos_addresses]
            quiet_start_quaternions = [data.qpos[q+3:q+7].copy() for q in qpos_addresses]
        batch_steps = 1
        if batch_rollout and step < settle_steps - quiet_steps:
            next_frame = (step // trajectory_stride + 1) * trajectory_stride
            next_dense = (step // dense_stride + 1) * dense_stride
            if balance and next_dense <= dense_end:
                next_frame = min(next_frame,next_dense)
            batch_steps = min(next_frame, settle_steps-quiet_steps) - step
        mujoco.mj_step(model, data, nstep=batch_steps)
        skip_until = step + batch_steps
        if record_quiet_window and first_quiet_window_end_step is None:
            step_is_quiet = all(
                float(np.linalg.norm(data.qvel[dof : dof + 3]))
                <= QUIET_LINEAR_SPEED_MAX
                and float(np.linalg.norm(data.qvel[dof + 3 : dof + 6]))
                <= QUIET_ANGULAR_SPEED_MAX
                for dof in dof_addresses
            )
            quiet_streak = quiet_streak + 1 if step_is_quiet else 0
            if quiet_streak >= quiet_steps:
                # 1-based end step makes the value directly comparable with
                # settle budgets such as 1,000/2,000/3,000/4,000.
                first_quiet_window_end_step = step + 1
        if step < settle_steps - quiet_steps:
            continue
        if balance and ((step-(settle_steps-quiet_steps)) % 25 == 0 or step == settle_steps-1):
            balance.capture(data)
            if proximity_index is not None:
                balance.finish()  # Maxima can only worsen; reject a doomed window now.
        for index, qpos in enumerate(qpos_addresses):
            max_window_translation = max(max_window_translation, float(np.linalg.norm(
                data.qpos[qpos:qpos+3] - quiet_start_positions[index])))
            max_window_angle = max(max_window_angle, _quaternion_angle_degrees(
                data.qpos[qpos+3:qpos+7], quiet_start_quaternions[index]))
        for index, dof in enumerate(dof_addresses):
            maximum_linear[index] = max(maximum_linear[index], float(np.linalg.norm(data.qvel[dof:dof+3])))
            maximum_angular[index] = max(maximum_angular[index], float(np.linalg.norm(data.qvel[dof+3:dof+6])))
        if proximity_index is not None:
            if max_window_translation > .002 or max_window_angle > 2.0:
                raise ContractError(f"quiet_window_pose_drift:translation={max_window_translation}:angle={max_window_angle}")
            if max(maximum_linear) > QUIET_LINEAR_SPEED_MAX or max(maximum_angular) > QUIET_ANGULAR_SPEED_MAX:
                raise ContractError('scene_not_quiet:monotone_speed_bound')
        step_contacts: set[tuple[int, int]] = set()
        step_lateral: set[tuple[int, int]] = set()
        step_ground: set[int] = set()
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            left_body = int(model.geom_bodyid[contact.geom1])
            right_body = int(model.geom_bodyid[contact.geom2])
            left = body_to_index.get(left_body)
            right = body_to_index.get(right_body)
            if left is None and right is None:
                continue
            if left is None or right is None:
                member = right if left is None else left
                if member is not None:
                    step_ground.add(member)
                    minimum_ground_distance = min(minimum_ground_distance, float(contact.dist))
                continue
            if left == right:
                continue
            key = tuple(sorted((left, right)))
            step_contacts.add(key)
            minimum_pair_distance[key] = min(minimum_pair_distance[key], float(contact.dist))
            contact_z_sum[key] += float(contact.pos[2])
            contact_z_count[key] += 1
            normal = np.asarray(contact.frame[:3], dtype=np.float64)
            if abs(float(normal[2])) < 0.6:
                step_lateral.add(key)
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, contact_index, force)
            # The contact frame points from geom1 to geom2. Use the
            # signed world force, not the bodies' COM heights: a payload
            # inside a deep container often has a lower COM than its holder.
            world_force = np.asarray(contact.frame).reshape(3, 3).T @ force[:3]
            vertical_force = float(world_force[2])
            if abs(vertical_force) > 0.0:
                source, target = (left, right) if vertical_force > 0 else (right, left)
                support_force_sum[(source, target)] += abs(vertical_force)
        # MuJoCo may omit a zero-load side contact from ``data.contact`` even
        # when two settled collision surfaces are within numerical contact
        # tolerance.  Measure that same geometry for every pair, independent
        # of proposal label; support still requires an actual contact force.
        for key in pair_keys:
            if key in step_contacts:
                continue
            left, right = key
            best_distance = float("inf")
            best_segment: np.ndarray | None = None
            left_geoms, right_geoms = collision_indices[left], collision_indices[right]
            # Exact broad-phase rejection: a pair of bounding spheres farther
            # apart than contact tolerance cannot contain a close surface pair.
            if proximity_index is not None:
                possible = proximity_index.pairs(data, left, right, PROXIMITY_CONTACT_TOLERANCE_M)
            else:
                delta = data.geom_xpos[left_geoms, None, :] - data.geom_xpos[right_geoms][None, :, :]
                radius = (model.geom_rbound[left_geoms, None] + model.geom_rbound[right_geoms][None, :]
                          + PROXIMITY_CONTACT_TOLERANCE_M * 1.01 + 1e-9)
                possible = np.argwhere(np.einsum("ijk,ijk->ij", delta, delta) <= radius**2)
            for left_index, right_index in possible:
                    left_geom, right_geom = int(left_geoms[left_index]), int(right_geoms[right_index])
                    segment = np.zeros(6, dtype=np.float64)
                    distance = float(
                        mujoco.mj_geomDistance(
                            model,
                            data,
                            left_geom,
                            right_geom,
                            PROXIMITY_CONTACT_TOLERANCE_M * 1.01,
                            segment,
                        )
                    )
                    if distance < best_distance:
                        best_distance = distance
                        best_segment = segment
            if (
                best_segment is not None
                and best_distance <= PROXIMITY_CONTACT_TOLERANCE_M
            ):
                step_contacts.add(key)
                minimum_pair_distance[key] = min(
                    minimum_pair_distance[key], best_distance
                )
                midpoint = 0.5 * (best_segment[:3] + best_segment[3:])
                contact_z_sum[key] += float(midpoint[2])
                contact_z_count[key] += 1
                direction = best_segment[3:] - best_segment[:3]
                length = float(np.linalg.norm(direction))
                if length <= 1e-12 or abs(float(direction[2])) / length < 0.6:
                    step_lateral.add(key)
        for key in step_contacts:
            contact_steps[key] += 1
        for key in step_lateral:
            lateral_steps[key] += 1
        for index in step_ground:
            ground_steps[index] += 1
        if proximity_index is not None:
            if minimum_ground_distance < -.001:
                raise ContractError(f'ground_penetration:distance={minimum_ground_distance:.9g}')
            remaining = settle_steps - step - 1
            if not contact_graph_possible(contact_steps, len(objects), remaining, quiet_steps, CONTACT_FRACTION_MIN):
                raise ContractError('interaction_unclassified:contact_graph_unreachable')
    if record_quiet_window:
        _PARALLEL_QUIET_WINDOW_DIAGNOSTIC = {
            "first_quiet_window_end_step": first_quiet_window_end_step,
            "quiet_steps": quiet_steps,
            "settle_steps": settle_steps,
        }
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise ContractError("composition_nonfinite_state")
    if minimum_ground_distance < -0.001:
        raise ContractError(
            f"ground_penetration:distance={minimum_ground_distance:.9g}"
        )

    bad_warnings = {str(kind): int(data.warning[kind].number) for kind in
                    (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)
                    if data.warning[kind].number}
    if bad_warnings:
        raise ContractError(f"simulation_solver_warning:{bad_warnings}")
    if max_window_translation > .002 or max_window_angle > 2.0:
        raise ContractError(f"quiet_window_pose_drift:translation={max_window_translation}:angle={max_window_angle}")
    trajectory.append({"step": settle_steps, "time_seconds": float(data.time), "qpos": data.qpos.tolist()})
    object_observations: list[ObjectObservation] = []
    for index, obj in enumerate(objects):
        qpos = qpos_addresses[index]
        position = data.qpos[qpos : qpos + 3].copy()
        quaternion = tuple(float(value) for value in data.qpos[qpos + 3 : qpos + 7])
        obj.position[:] = position
        obj.quaternion = quaternion
        rotation = _rotation_matrix(quaternion)
        world_vertices = (
            _collision_local_vertices(obj) * obj.scale @ rotation.T + position
        )
        cavity_witnesses = tuple(obj.inventory.record["can_contain"]["witnesses"])
        stable_drift = _quaternion_angle_degrees(obj.stable_quaternion, quaternion)
        isolated_stable = (
            ground_steps[index] / quiet_steps >= GROUND_FRACTION_MIN
            and stable_drift <= 12.0
            and maximum_linear[index] <= 0.025
            and maximum_angular[index] <= 0.12
        )
        object_observations.append(
            ObjectObservation(
                obj.object_id,
                tuple(float(value) for value in data.xipos[body_ids[index]]),
                tuple(float(value) for value in position),
                quaternion,
                obj.scale,
                float(model.body_mass[body_ids[index]]),
                ground_steps[index] / quiet_steps,
                isolated_stable,
                stable_drift,
                maximum_linear[index],
                maximum_angular[index],
                tuple(tuple(float(value) for value in vertex) for vertex in world_vertices),
                cavity_witnesses,
            )
        )

    pair_observations: list[PairObservation] = []
    for left, right in pair_keys:
        key = (left, right)
        source, target = objects[left].object_id, objects[right].object_id
        mean_z = (
            contact_z_sum[key] / contact_z_count[key]
            if contact_z_count[key]
            else 0.5
            * (
                object_observations[left].center_xyz[2]
                + object_observations[right].center_xyz[2]
            )
        )
        pair_observations.append(
            PairObservation(
                source,
                target,
                contact_steps[key] / quiet_steps,
                lateral_steps[key] / quiet_steps,
                minimum_pair_distance[key]
                if math.isfinite(minimum_pair_distance[key])
                else 1.0,
                mean_z,
                support_force_sum[(left, right)] / quiet_steps,
                support_force_sum[(right, left)] / quiet_steps,
            )
        )

    counterfactuals: tuple[CounterfactualObservation, ...] = ()
    if len(objects) == 2:
        pair = pair_observations[0]
        cheap_trigger = (
            pair.contact_fraction >= CONTACT_FRACTION_MIN
            and pair.lateral_contact_fraction >= LATERAL_FRACTION_MIN
            and all(row.ground_contact_fraction >= GROUND_FRACTION_MIN for row in object_observations)
            and any(
                object_observations[reference].isolated_stable
                and object_observations[reference].stable_pose_drift_degrees <= 12.0
                and object_observations[subject].stable_pose_drift_degrees >= INCLINED_DEGREES_MIN
                for reference, subject in ((0, 1), (1, 0))
            )
        )
        if cheap_trigger:
            final_qpos = data.qpos.copy()
            counterfactuals = tuple(
                _counterfactual(xml, final_qpos, objects, reference, subject)
                for reference, subject in ((0, 1), (1, 0))
            )

    relations = reduce_relations(object_observations, pair_observations, counterfactuals)
    classification = classify_relations(relations)
    if classification.rejection_code is not None:
        raise ContractError(
            f"{classification.rejection_code}:matches={classification.matches}:"
            f"nodes={[(row.object_id, row.ground, row.stable_ground, row.inclined) for row in relations.nodes]}:"
            f"pairs={[(row.source, row.target, row.observed_contact, row.lateral, row.support_source_to_target, row.support_target_to_source, row.lean_source_to_target, row.lean_target_to_source) for row in relations.pairs]}:"
            f"counterfactuals={[(row.reference, row.subject, row.orientation_change_degrees, row.center_drop_m, row.lost_ground_contact) for row in counterfactuals]}"
        )
    if classification.primary != proposal_category:
        raise ContractError(
            f"requested_interaction_collapsed:requested={proposal_category}:"
            f"observed={classification.primary}"
        )
    source_ground = _source_ground_evidence(objects, relations)
    stackable_region_checks = (
        _validate_stackable_regions(objects)
        if proposal_category == "stacking" and config.get('placement_policy') != 'regions-v4'
        else []
    )
    source_mesh_distances = _source_mesh_contact_distances(
        objects,
        pair_observations,
        proposal_category,
        reuse_collision_managers=True,
    )
    containment_measurements = []
    if proposal_category == "containing":
        from comob_v2.interactions.reducer import _payload_in_cavity_frame
        container = object_observations[0]
        witness = objects[0].cavity_witness
        for payload in object_observations[1:]:
            points, opening, floor, spill = _payload_in_cavity_frame(container, payload, witness)
            extent_m = _float_from_bits(witness["frame"]["extent_f64_be_bits"]) * container.scale_m
            minimum, maximum = points.min(0), points.max(0)
            above = maximum[2] > spill + .02
            clearance = float((minimum[2] - floor) * extent_m)
            containment_measurements.append({
                "payload": payload.object_id,
                "placement": ("fully_contained" if not above else
                              "rim_supported" if clearance > .005 else "partially_inserted"),
                "surface_fraction_below_rim": float(np.mean(points[:, 2] < spill)),
                "vertical_extent_below_rim_fraction": float(np.clip((spill-minimum[2]) / max(1e-12, maximum[2]-minimum[2]), 0, 1)),
                "source_z_tilt_degrees": math.degrees(math.acos(float(np.clip(_rotation_matrix(payload.quaternion_wxyz)[2, 2], -1, 1)))),
                "floor_clearance_m": clearance,
                "payload_footprint_to_aperture_ratio": float(max(maximum[:2]-minimum[:2]) / (2*_float_from_bits(witness["aperture_inradius_f64_be_bits"]))),
            })
    evidence = {
        "classification": classification.primary,
        "balance": balance.finish() if balance else None,
        "quality_policy": "source-physics-v2",
        "pose_corrections_after_release": 0,
        "velocity_resets_after_release": 0,
        "joint_damping": 0.0,
        "quiet_window_seconds": quiet_steps * float(config["timestep_seconds"]),
        "quiet_window_translation_m": max_window_translation,
        "quiet_window_angle_degrees": max_window_angle,
        "trajectory": trajectory,
        "collision_metadata": {o.object_id: o.materialized.collision_metadata for o in objects},
        "containment_measurements": containment_measurements,
        "contact_refinement_m": _json_float(contact_refinement),
        "counterfactuals": [
            {
                "center_drop_m": _json_float(row.center_drop_m),
                "lost_ground_contact": row.lost_ground_contact,
                "orientation_change_degrees": _json_float(row.orientation_change_degrees),
                "reference": row.reference,
                "subject": row.subject,
            }
            for row in counterfactuals
        ],
        "maximum_angular_speed_rad_s": _json_float(max(maximum_angular)),
        "maximum_linear_speed_m_s": _json_float(max(maximum_linear)),
        "minimum_ground_distance_m": None
        if not math.isfinite(minimum_ground_distance)
        else _json_float(minimum_ground_distance),
        "object_observations": [
            {
                "ground_contact_fraction": _json_float(row.ground_contact_fraction),
                "isolated_stable": row.isolated_stable,
                "maximum_angular_speed_rad_s": _json_float(
                    row.maximum_angular_speed_rad_s
                ),
                "maximum_linear_speed_m_s": _json_float(
                    row.maximum_linear_speed_m_s
                ),
                "object_id": row.object_id,
                "stable_pose_drift_degrees": _json_float(
                    row.stable_pose_drift_degrees
                ),
            }
            for row in object_observations
        ],
        "pair_observations": [
            {
                "contact_fraction": _json_float(row.contact_fraction),
                "lateral_contact_fraction": _json_float(row.lateral_contact_fraction),
                "minimum_distance_m": _json_float(row.minimum_distance_m),
                "source": row.source,
                "support_force_source_to_target_n": _json_float(
                    row.support_force_source_to_target_n
                ),
                "support_force_target_to_source_n": _json_float(
                    row.support_force_target_to_source_n
                ),
                "target": row.target,
            }
            for row in pair_observations
        ],
        "relations": _relations_json(relations),
        "source_ground_evidence": source_ground,
        "source_mesh_contact_distances": source_mesh_distances,
        "stackable_region_checks": stackable_region_checks,
        "steps": settle_steps,
    }
    spec.add_key(
        name="settled_final_pose",
        time=float(data.time),
        qpos=data.qpos.tolist(),
        qvel=data.qvel.tolist(),
    )
    return evidence, spec.to_xml()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{time.time_ns()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
    temporary.replace(path)


def _preview_glb(
    record: dict[str, Any],
    inventory_by_item: dict[str, InventoryRow],
    materializer: AssetMaterializer,
) -> bytes:
    """Export actual normalized source meshes at the accepted final poses."""

    import trimesh

    colors = (
        (184, 79, 71, 255),
        (64, 133, 199, 255),
        (97, 173, 97, 255),
        (194, 156, 56, 255),
        (148, 94, 184, 255),
    )
    scene = trimesh.Scene()
    for index, object_record in enumerate(record["objects"]):
        item_id = object_record["item_id"]
        try:
            inventory = inventory_by_item[item_id]
        except KeyError as exc:
            raise ContractError("preview object is absent from composition inventory") from exc
        materialized = materializer.get(inventory)
        mesh = trimesh.Trimesh(
            vertices=materialized.surface_vertices.copy(),
            faces=materialized.surface_faces.copy(),
            process=False,
            validate=False,
        )
        mesh.visual.vertex_colors = colors[index % len(colors)]
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = (
            _rotation_matrix(tuple(object_record["quaternion_wxyz"]))
            * float(object_record["scale_m"])
        )
        transform[:3, 3] = np.asarray(object_record["position_xyz_m"], dtype=np.float64)
        mesh.apply_transform(transform)
        scene.add_geometry(
            mesh,
            geom_name=f"{object_record['object_id']}_mesh",
            node_name=object_record["object_id"],
        )
    payload = scene.export(file_type="glb")
    if not isinstance(payload, bytes) or not payload.startswith(b"glTF"):
        raise ContractError("composition preview GLB export failed")
    return payload


def _failure_code(exc: ContractError) -> str:
    message = str(exc).replace("\n", " ")
    return (message.split(":", 1)[0] or type(exc).__name__)[:120]


def _failure_object_indices(message: str, object_count: int) -> tuple[int, ...]:
    """Attribute an object-specific rejection only to named scene objects."""

    named = sorted(
        {
            int(match)
            for match in re.findall(r"\bobj_(\d+)\b", message)
            if int(match) < object_count
        }
    )
    return tuple(named) if named else tuple(range(object_count))


def _nearest_rank(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def _coverage_diagnostic(
    inventory: tuple[InventoryRow, ...],
    categories: tuple[str, ...],
    usage: Counter[tuple[str, str, str]],
    attempt_counts: Counter[tuple[str, str, str]],
    failures: Counter[tuple[str, str, str]],
    failure_reasons: dict[tuple[str, str, str], Counter[str]],
    scale_usage: Counter[tuple[str, str, int]],
    scale_attempt_counts: Counter[tuple[str, str, int]],
    maximum_object_role_attempts: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    object_rows: dict[str, Any] = {}
    scale_rows: dict[str, Any] = {}
    for category in categories:
        roles = tuple(
            dict.fromkeys(
                role
                for ordinal in range(4)
                for role in _roles(category, ordinal)
            )
        )
        for role in roles:
            eligible = tuple(row for row in inventory if _role_eligible(row, role))
            counts = [usage[(category, role, row.surface_id)] for row in eligible]
            attempted = [
                row
                for row in eligible
                if attempt_counts[(category, role, row.surface_id)] > 0
            ]
            exhausted = [
                row
                for row in eligible
                if failures[(category, role, row.surface_id)]
                >= maximum_object_role_attempts
            ]
            accepted_slots = sum(counts)
            reasons: Counter[str] = Counter()
            for row in exhausted:
                reasons.update(failure_reasons[(category, role, row.surface_id)])
            key = f"{category}:{role}"
            object_rows[key] = {
                "accepted_reuse_max": max(counts, default=0),
                "accepted_reuse_p50": _nearest_rank(counts, 0.50),
                "accepted_reuse_p95": _nearest_rank(counts, 0.95),
                "accepted_slots": accepted_slots,
                "accepted_unique": sum(count > 0 for count in counts),
                "attempted_unique": len(attempted),
                "eligible_unique": len(eligible),
                "exhausted_reasons": dict(reasons.most_common()),
                "exhausted_unique": len(exhausted),
                "structural_slot_shortfall": max(0, len(eligible) - accepted_slots),
                "zero_use_unique": sum(count == 0 for count in counts),
            }
            eligible_scales = sorted(
                {
                    int(scale)
                    for row in eligible
                    for scale in row.record["general_object"].get(
                        "eligible_scale_bins", range(len(SCALE_BINS))
                    )
                }
            )
            scale_counts = [scale_usage[(category, role, scale)] for scale in eligible_scales]
            scale_rows[key] = {
                "accepted_reuse": {
                    str(scale): scale_usage[(category, role, scale)]
                    for scale in eligible_scales
                },
                "accepted_unique_bins": sum(count > 0 for count in scale_counts),
                "attempted_unique_bins": sum(
                    scale_attempt_counts[(category, role, scale)] > 0
                    for scale in eligible_scales
                ),
                "eligible_bins": eligible_scales,
                "zero_use_bins": sum(count == 0 for count in scale_counts),
            }
    return object_rows, scale_rows


def _execute_attempt(
    materializer: AssetMaterializer,
    selected: tuple[tuple[InventoryRow, str, int], ...],
    category: str,
    ordinal: int,
    attempt: int,
    seed: int,
    composition_config: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    objects = _build_scene_objects(
        selected,
        materializer,
        category=category,
        ordinal=ordinal,
        attempt=attempt,
        seed=seed,
        settled_poses=bool(composition_config.get('settled_poses') or (category in ('piled','touching') and composition_config.get('optimize_proposals'))),
    )
    if composition_config.get("region_interactions"):
        if composition_config.get('placement_policy') == 'regions-v4':
            from .region_placement_v4 import place
        else:
            from .region_placement import place
        parameters = place(objects, category, ordinal, attempt, seed, composition_config)
    else:
        parameters = _place(objects, category, ordinal, attempt, seed)
    parameters["initial_poses"] = [{"object_id": o.object_id, "position_xyz_m": o.position.tolist(),
                                    "quaternion_wxyz": list(o.quaternion)} for o in objects]
    if composition_config.get('settled_poses') or (category in ('piled','touching') and composition_config.get('optimize_proposals')):
        parameters['independent_pose_priors']=[{'object_id':o.object_id,
            'cache_key':(o.independent_pose_prior or {}).get('cache_key'),
            'applied':(o.independent_pose_prior or {}).get('applied',False)} for o in objects]
    scale_values = [obj.scale for obj in objects]
    extent_values = [
        float(np.max(maximum - minimum))
        for minimum, maximum in (_rotated_bounds(obj) for obj in objects)
    ]
    region_sizes = composition_config.get('placement_policy') == 'regions-v4' or (composition_config.get("region_interactions") and category in {"stacking", "containing"})
    if not region_sizes and (not _strict_size_bound(scale_values) or not _strict_size_bound(extent_values)):
        raise ContractError("relative_scale_imbalance")
    simulation, xml = _simulate(
        objects,
        proposal_category=category,
        config=composition_config,
    )
    extent_values = [
        float(np.max(maximum - minimum))
        for minimum, maximum in (_rotated_bounds(obj) for obj in objects)
    ]
    if not region_sizes and not _strict_size_bound(extent_values):
        raise ContractError("relative_scale_imbalance_after_settle")
    if composition_config.get('placement_policy') == 'regions-v4':
        ratio=max(extent_values)/min(extent_values)
        if ratio > float(composition_config.get('maximum_final_size_ratio',1.5))+1e-9:
            raise ContractError(f'final_comparable_size_ratio:{ratio:.6g}')
        parameters['final_world_size_ratio']=ratio
    core: dict[str, Any] = {
        "category": category,
        "objects": [
            {
                "asset_id": obj.inventory.asset_id,
                "item_id": obj.inventory.item_id,
                "collision_proxy_mode": obj.collision_authority,
                "object_id": obj.object_id,
                "position_xyz_m": _json_vector(obj.position),
                "quaternion_wxyz": _json_vector(obj.quaternion),
                "role": obj.role,
                "scale_bin_index": obj.scale_index,
                "scale_bin_is_reference_only": obj.scale_m_override is not None,
                "scale_m": _json_float(obj.scale),
                "world_aabb_max_extent_m": _json_float(extent_values[index]),
                "source": materializer.source_locator(obj.inventory),
                "surface_equivalence_id": obj.inventory.surface_id,
                "tag_witnesses": {
                    "cavity": obj.cavity_witness,
                    "provider": obj.provider_witness,
                    "stable": obj.stable_witness,
                },
            }
            for index, obj in enumerate(objects)
        ],
        "parameters": parameters,
        "relative_scale_ratio": _json_float(min(extent_values) / max(extent_values)),
        "sampled_scale_ratio": _json_float(min(scale_values) / max(scale_values)),
        "seed": seed,
        "simulation": simulation,
    }
    return core, xml


_PARALLEL_MATERIALIZER: AssetMaterializer | None = None
_PARALLEL_COMPOSITION_CONFIG: dict[str, Any] | None = None
_PARALLEL_QUIET_WINDOW_DIAGNOSTIC: dict[str, int | None] | None = None


def _parallel_initialize(
    tasks: tuple[tagging_pipeline.TagTask, ...],
    trellis_roots: tuple[str, ...],
    front_root: str,
    proxy_vertex_limit: int,
    composition_config: dict[str, Any],
    asset_cache_root: str | None = None,
) -> None:
    global _PARALLEL_MATERIALIZER, _PARALLEL_COMPOSITION_CONFIG
    _PARALLEL_MATERIALIZER = AssetMaterializer(
        tasks,
        trellis_roots=trellis_roots,
        front_root=front_root,
        proxy_vertex_limit=proxy_vertex_limit,
        asset_cache_root=Path(asset_cache_root) if asset_cache_root else None,
    )
    _PARALLEL_COMPOSITION_CONFIG = composition_config


def _parallel_attempt(payload):
    global _PARALLEL_QUIET_WINDOW_DIAGNOSTIC
    if _PARALLEL_MATERIALIZER is None or _PARALLEL_COMPOSITION_CONFIG is None:
        raise ContractError("composition worker was not initialized")
    _PARALLEL_QUIET_WINDOW_DIAGNOSTIC = None
    selected, category, ordinal, attempt, seed = payload
    cache_metrics_before = _PARALLEL_MATERIALIZER.cache_metrics.copy()
    try:
        core, xml = _execute_attempt(
            _PARALLEL_MATERIALIZER,
            selected,
            category,
            ordinal,
            attempt,
            seed,
            _PARALLEL_COMPOSITION_CONFIG,
        )
    except ContractError as exc:
        result = {"error": str(exc)[:2000], "ok": False}
    else:
        result = {"core": core, "ok": True, "xml": xml}
    if _PARALLEL_QUIET_WINDOW_DIAGNOSTIC is not None:
        result["quiet_window_diagnostic"] = dict(
            _PARALLEL_QUIET_WINDOW_DIAGNOSTIC
        )
    result["materialization_cache_metrics"] = {
        key: count - cache_metrics_before[key]
        for key, count in _PARALLEL_MATERIALIZER.cache_metrics.items()
        if count > cache_metrics_before[key]
    }
    return result


def build_smoke_examples(
    *,
    tag_results: Path,
    tasks: tuple[tagging_pipeline.TagTask, ...],
    output_root: Path,
    trellis_roots: tuple[str, ...],
    front_root: str,
    config: dict[str, Any],
    examples_per_category: int,
    maximum_attempts_per_category: int,
    seed: int,
    categories: tuple[str, ...] = CATEGORY_ORDER,
    workers: int = 1,
    asset_cache_root: Path | None = None,
) -> dict[str, Any]:
    if examples_per_category <= 0:
        raise ContractError("examples per category must be positive")
    if maximum_attempts_per_category < examples_per_category:
        raise ContractError("maximum attempts must cover requested examples")
    inventory = load_inventory(tag_results)
    if not inventory:
        raise ContractError("composition inventory is empty")
    selection_index = _build_selection_index(inventory)
    task_ids = {task.item_id for task in tasks}
    missing_task_count = sum(row.item_id not in task_ids for row in inventory)
    if missing_task_count:
        raise ContractError(
            "composition inventory is not covered by the selected membership:"
            f"missing_items={missing_task_count}:inventory_items={len(inventory)}"
        )
    if workers <= 0:
        raise ContractError("composition workers must be positive")
    composition_config = config["composition"]
    maximum_object_role_attempts = int(
        composition_config["maximum_object_role_attempts"]
    )
    usage: Counter[tuple[str, str, str]] = Counter()
    reservations: Counter[tuple[str, str, str]] = Counter()
    scale_usage: Counter[tuple[str, str, int]] = Counter()
    scale_reservations: Counter[tuple[str, str, int]] = Counter()
    attempt_counts: Counter[tuple[str, str, str]] = Counter()
    scale_attempt_counts: Counter[tuple[str, str, int]] = Counter()
    arity_usage: Counter[tuple[str, int]] = Counter()
    arity_reservations: Counter[tuple[str, int]] = Counter()
    arity_attempt_counts: Counter[tuple[str, int]] = Counter()
    arity_failures: Counter[tuple[str, int]] = Counter()
    object_failures: Counter[tuple[str, str, str]] = Counter()
    object_failure_reasons: dict[
        tuple[str, str, str], Counter[str]
    ] = defaultdict(Counter)
    failure_reasons: Counter[str] = Counter()
    materialization_cache_metrics: Counter[str] = Counter()
    failure_reasons_by_category: dict[str, Counter[str]] = defaultdict(Counter)
    failure_examples: dict[str, list[str]] = defaultdict(list)
    if not categories or any(category not in CATEGORY_ORDER for category in categories):
        raise ContractError("smoke categories are empty or invalid")
    if len(set(categories)) != len(categories):
        raise ContractError("smoke categories contain duplicates")
    accepted_by_category: dict[str, list[dict[str, Any]]] = {
        category: [] for category in categories
    }
    attempts_by_category: dict[str, int] = {}
    started = time.monotonic()
    container_partner_keys: frozenset[tuple[str, int, int]] | None = None
    container_partner_summary: dict[str, Any] | None = None
    if "containing" in categories:
        container_partner_keys, container_partner_summary = (
            _container_partner_qualification(
                inventory, selection_index=selection_index
            )
        )
    selection_state = _build_selection_state(
        selection_index,
        usage,
        reservations,
        object_failures,
        scale_usage,
        scale_reservations,
        container_partner_keys,
    )
    worker_count = min(workers, maximum_attempts_per_category)
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
        initializer=_parallel_initialize,
        initargs=(
            tasks,
            trellis_roots,
            front_root,
            int(config["stable_standing"]["proxy_vertex_limit"]),
            composition_config,
            str(asset_cache_root.resolve()) if asset_cache_root is not None else None,
        ),
    ) as executor:
        for category in categories:
            attempt = 0
            while (
                len(accepted_by_category[category]) < examples_per_category
                and attempt < maximum_attempts_per_category
            ):
                batch: list[
                    tuple[
                        tuple[tuple[InventoryRow, str, int], ...],
                        str,
                        int,
                        int,
                        int,
                    ]
                ] = []
                while (
                    len(batch) < worker_count
                    and attempt < maximum_attempts_per_category
                ):
                    attempt_id = attempt
                    attempt += 1
                    period = 4 if category in {"stacking", "containing"} else 3 if category == "piled" else 1
                    bootstrap_failure_limit = min(
                        16,
                        max(4, examples_per_category * 2),
                    )
                    variant = min(
                        range(period),
                        key=lambda value: (
                            0
                            if arity_usage[(category, value)]
                            + arity_reservations[(category, value)]
                            == 0
                            and arity_failures[(category, value)]
                            < bootstrap_failure_limit
                            else 1,
                            arity_failures[(category, value)],
                            arity_usage[(category, value)]
                            + arity_reservations[(category, value)],
                            arity_attempt_counts[(category, value)],
                            _hash_u64(seed, category, attempt_id, "arity", value),
                        ),
                    )
                    proposal_ordinal = period * attempt_id + variant
                    arity_attempt_counts[(category, variant)] += 1
                    try:
                        selected = _select_rows(
                            inventory,
                            usage,
                            object_failures,
                            maximum_object_role_attempts,
                            category,
                            proposal_ordinal,
                            attempt_id,
                            seed,
                            reservations=reservations,
                            scale_usage=scale_usage,
                            scale_reservations=scale_reservations,
                            container_partner_keys=container_partner_keys,
                            selection_index=selection_index,
                            selection_state=selection_state,
                        )
                    except ContractError as exc:
                        arity_failures[(category, variant)] += 1
                        code = _failure_code(exc)
                        failure_reasons[code] += 1
                        failure_reasons_by_category[category][code] += 1
                        key = f"{category}:{code}"
                        if len(failure_examples[key]) < 3:
                            failure_examples[key].append(str(exc)[:800])
                        continue
                    for row, role, scale_index in selected:
                        object_key = (category, role, row.surface_id)
                        scale_key = (category, role, scale_index)
                        reservations[object_key] += 1
                        scale_reservations[scale_key] += 1
                        selection_state.adjust_object(
                            category, role, row.surface_id, 1
                        )
                        selection_state.adjust_scale(
                            category, role, scale_index, 1
                        )
                        attempt_counts[object_key] += 1
                        scale_attempt_counts[scale_key] += 1
                    arity_reservations[(category, variant)] += 1
                    batch.append(
                        (selected, category, proposal_ordinal, attempt_id, seed)
                    )
                if not batch:
                    continue
                results = tuple(executor.map(_parallel_attempt, batch))
                for payload, result in zip(batch, results, strict=True):
                    materialization_cache_metrics.update(
                        result.get("materialization_cache_metrics", {})
                    )
                    selected = payload[0]
                    proposal_ordinal = payload[2]
                    period = 4 if category in {"stacking", "containing"} else 3 if category == "piled" else 1
                    variant = proposal_ordinal % period
                    arity_reservations[(category, variant)] -= 1
                    if arity_reservations[(category, variant)] < 0:
                        raise ContractError("composition arity reservation accounting underflow")
                    for row, role, scale_index in selected:
                        object_key = (category, role, row.surface_id)
                        scale_key = (category, role, scale_index)
                        reservations[object_key] -= 1
                        scale_reservations[scale_key] -= 1
                        selection_state.adjust_object(
                            category, role, row.surface_id, -1
                        )
                        selection_state.adjust_scale(
                            category, role, scale_index, -1
                        )
                        if reservations[object_key] < 0 or scale_reservations[scale_key] < 0:
                            raise ContractError("composition reservation accounting underflow")
                    if not result["ok"]:
                        arity_failures[(category, variant)] += 1
                        message = str(result["error"])
                        code = (message.split(":", 1)[0] or "composition_error")[:120]
                        failure_reasons[code] += 1
                        failure_reasons_by_category[category][code] += 1
                        key = f"{category}:{code}"
                        if len(failure_examples[key]) < 3:
                            failure_examples[key].append(message[:800])
                        implicated = set(
                            _failure_object_indices(message, len(selected))
                        )
                        for index, (row, role, _) in enumerate(selected):
                            if index not in implicated:
                                continue
                            key = (category, role, row.surface_id)
                            object_failures[key] += 1
                            selection_state.increment_failure(
                                category, role, row.surface_id
                            )
                            object_failure_reasons[key][code] += 1
                        continue
                    if len(accepted_by_category[category]) >= examples_per_category:
                        continue
                    ordinal = len(accepted_by_category[category])
                    scene_id = f"{category}-{ordinal:03d}"
                    record = dict(result["core"])
                    record.update(
                        {
                            "schema": "comob-v2-composition-smoke-v2",
                            "scene_id": scene_id,
                        }
                    )
                    _atomic_write(
                        output_root / category / f"{scene_id}.json",
                        canonical_dumps(record) + b"\n",
                    )
                    _atomic_write(
                        output_root / category / f"{scene_id}.xml",
                        str(result["xml"]).encode("utf-8"),
                    )
                    accepted_by_category[category].append(record)
                    arity_usage[(category, variant)] += 1
                    for (row, role, _), object_record in zip(
                        selected, record["objects"], strict=True
                    ):
                        usage[(category, role, row.surface_id)] += 1
                        selection_state.adjust_object(
                            category, role, row.surface_id, 1
                        )
                        scale_usage[
                            (
                                category,
                                role,
                                int(object_record["scale_bin_index"]),
                            )
                        ] += 1
                        selection_state.adjust_scale(
                            category,
                            role,
                            int(object_record["scale_bin_index"]),
                            1,
                        )
                    print(
                        f"composition-smoke: {category} "
                        f"{len(accepted_by_category[category])}/{examples_per_category} "
                        f"attempt={attempt}",
                        flush=True,
                    )
            attempts_by_category[category] = attempt

    generation_elapsed = time.monotonic() - started
    inventory_by_item = {row.item_id: row for row in inventory}
    preview_materializer = AssetMaterializer(
        tasks,
        trellis_roots=trellis_roots,
        front_root=front_root,
        proxy_vertex_limit=int(config["stable_standing"]["proxy_vertex_limit"]),
        asset_cache_root=asset_cache_root,
    )
    preview_categories: list[str] = []
    for category in categories:
        if not accepted_by_category[category]:
            continue
        for record in accepted_by_category[category]:
            _atomic_write(
                output_root / category / f"{record['scene_id']}.glb",
                _preview_glb(record, inventory_by_item, preview_materializer),
            )
        preview_categories.append(category)

    elapsed = time.monotonic() - started
    accepted = sum(len(rows) for rows in accepted_by_category.values())
    exhausted = sum(
        count >= maximum_object_role_attempts for count in object_failures.values()
    )
    coverage, scale_coverage = _coverage_diagnostic(
        inventory,
        categories,
        usage,
        attempt_counts,
        object_failures,
        object_failure_reasons,
        scale_usage,
        scale_attempt_counts,
        maximum_object_role_attempts,
    )
    summary: dict[str, Any] = {
        "accepted_count": accepted,
        "accepted_per_category": {
            category: len(rows) for category, rows in accepted_by_category.items()
        },
        "accepted_generation_elapsed_seconds": _json_float(generation_elapsed),
        "accepted_throughput_per_hour": _json_float(
            accepted / generation_elapsed * 3600.0
        ),
        "attempts_per_category": attempts_by_category,
        "accepted_arity_variants": {
            category: {
                str(variant): arity_usage[(category, variant)]
                for variant in range(
                    4 if category in {"stacking", "containing"} else 3 if category == "piled" else 1
                )
            }
            for category in categories
        },
        "composition_exhausted_role_objects": exhausted,
        "container_partner_prequalification": container_partner_summary,
        "coverage_by_category_role": coverage,
        "elapsed_seconds": _json_float(elapsed),
        "failure_reasons": dict(failure_reasons.most_common()),
        "failure_reasons_by_category": {
            category: dict(failure_reasons_by_category[category].most_common())
            for category in categories
        },
        "failure_examples": dict(sorted(failure_examples.items())),
        "inventory_unique_geometry": len(inventory),
        "maximum_object_role_attempts": maximum_object_role_attempts,
        "materialization_cache_metrics": dict(materialization_cache_metrics),
        "preview_glb_categories": preview_categories,
        "preview_glb_count": accepted,
        "scale_coverage_by_category_role": scale_coverage,
        "worker_count": worker_count,
        "schema": "comob-v2-composition-smoke-summary-v2",
    }
    _atomic_write(output_root / "summary.json", canonical_dumps(summary) + b"\n")
    lines = [
        "# COMOB-v2 redesign composition smoke",
        "",
        f"- accepted: {accepted}",
        f"- elapsed: {elapsed:.3f} s",
        f"- accepted generation throughput: {accepted / generation_elapsed * 3600.0:.1f} scenes/hour",
        f"- inspection export time: {elapsed - generation_elapsed:.3f} s",
        f"- exhausted category-role objects: {exhausted}",
        f"- GLB previews: {', '.join(preview_categories)}",
        "",
        "| category | accepted | attempts |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {category} | {len(accepted_by_category[category])} | {attempts_by_category[category]} |"
        for category in categories
    )
    lines.extend(
        (
            "",
            "## Object coverage",
            "",
            "| category:role | eligible | attempted | accepted unique | zero use | structural shortfall | exhausted | p50 | p95 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for key, row in coverage.items():
        lines.append(
            f"| `{key}` | {row['eligible_unique']} | {row['attempted_unique']} | "
            f"{row['accepted_unique']} | {row['zero_use_unique']} | "
            f"{row['structural_slot_shortfall']} | {row['exhausted_unique']} | "
            f"{row['accepted_reuse_p50']} | {row['accepted_reuse_p95']} | "
            f"{row['accepted_reuse_max']} |"
        )
    lines.extend(("", "## Failure reasons", ""))
    lines.extend(f"- `{name}`: {count}" for name, count in failure_reasons.most_common())
    _atomic_write(output_root / "README.md", ("\n".join(lines) + "\n").encode("utf-8"))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag-results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--front-root", required=True)
    parser.add_argument("--trellis-root", action="append", default=[])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--asset-cache-root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/redesign-v1.json"))
    parser.add_argument("--examples-per-category", type=int, default=10)
    parser.add_argument("--maximum-attempts-per-category", type=int, default=500)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--category", action="append", choices=CATEGORY_ORDER)
    args = parser.parse_args()

    config = load_redesign_config(args.config)
    inventory = load_inventory(args.tag_results)
    item_ids = {row.item_id for row in inventory}
    tasks = tuple(
        task
        for task in tagging_pipeline.load_tasks(
            args.manifest, args.front_groups, sample_membership_path=args.membership
        )
        if task.item_id in item_ids
    )
    roots = tuple(args.trellis_root) or tagging_pipeline.DEFAULT_TRELLIS_ROOTS
    tasks = tagging_pipeline.bind_gltf_inputs(tasks, roots, workers=args.workers)
    summary = build_smoke_examples(
        tag_results=args.tag_results,
        tasks=tasks,
        output_root=args.output_root,
        trellis_roots=roots,
        front_root=args.front_root,
        config=config,
        examples_per_category=args.examples_per_category,
        maximum_attempts_per_category=args.maximum_attempts_per_category,
        seed=args.seed,
        categories=tuple(args.category) if args.category else CATEGORY_ORDER,
        workers=args.workers,
        asset_cache_root=args.asset_cache_root,
    )
    print(canonical_dumps(summary).decode("utf-8"), flush=True)
    expected = len(args.category or CATEGORY_ORDER) * args.examples_per_category
    return int(summary["accepted_count"] != expected)


if __name__ == "__main__":
    raise SystemExit(main())
