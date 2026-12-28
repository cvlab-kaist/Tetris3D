"""Bounded MuJoCo smoke examples drawn from the materialized tag inventory."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from comob_v2.assets.canonical import canonicalize_mesh
from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.rational import Rational
from comob_v2.contracts.scale import (
    ExtentSource,
    build_relative_scale_evidence,
    passes_relative_scale,
)
from comob_v2.descriptors.cavity import build_cavity_descriptors
from comob_v2.descriptors.core import SCALE_BINS, build_asset_descriptors
from comob_v2.descriptors.proxy import (
    build_collision_proxy,
    build_surface_collision_proxy,
)
from comob_v2.interactions.classifier import require_requested_classification
from comob_v2.interactions.relations import NodeRelations, PairRelations, SceneRelations
from comob_v2.pipeline import tagging as tagging_pipeline
from comob_v2.pipeline.statistics import CATEGORY_ROLES
from comob_v2.tags.general import build_general_rigid_bundle
from comob_v2.tags.surface_cavity import detect_surface_cavities


CATEGORY_ORDER = ("leaning", "stacking", "containing", "touching", "piled")


@dataclass(slots=True)
class InventoryRow:
    item_id: str
    asset_id: str
    record: dict[str, Any]

    @property
    def quota_object_id(self) -> str:
        return self.record["general_rigid"]["surface_equivalence_id"]


@dataclass(slots=True)
class MaterializedAsset:
    solid: Any | None
    surface: Any
    proxy: Any
    descriptors: Any | None
    cavities: Any | None = None
    surface_candidates: tuple[Any, ...] = ()


@dataclass(slots=True)
class SceneObject:
    object_id: str
    role: str
    inventory: InventoryRow
    materialized: MaterializedAsset
    scale_bin_index: int
    quaternion: tuple[float, float, float, float]
    position: np.ndarray
    local_minimum: np.ndarray
    local_maximum: np.ndarray
    surface_cavity_candidate: Any | None = None

    @property
    def scale(self) -> Fraction:
        return SCALE_BINS[self.scale_bin_index]


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _hash_u64(*values: object) -> int:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big")


def _roles(category: str, ordinal: int) -> tuple[str, ...]:
    if category == "leaning":
        return ("reference", "subject")
    if category == "touching":
        return ("member", "member")
    if category == "stacking":
        arity = 2 + ordinal % 4
        return ("base",) + ("upper",) * (arity - 1)
    if category == "containing":
        # Multiple payloads are a production capability; the bounded visual
        # smoke keeps one payload so a failed pair is locally diagnosable.
        return ("container", "payload")
    if category == "piled":
        return ("member",) * (3 + ordinal % 3)
    raise ContractError("unknown example category")


def _eligible_bins(
    record: dict[str, Any], expression: dict[str, tuple[str, ...]]
) -> tuple[int, ...]:
    all_of = set(expression["all_of"])
    any_of = set(expression["any_of"])
    by_scale: dict[int, set[str]] = {}
    for decision in record["scale_tags"]:
        if decision["eligible"]:
            by_scale.setdefault(int(decision["scale_bin_index"]), set()).add(
                decision["tag"]
            )
    general = record["general_rigid"]
    surface = record.get("surface_cavity")
    for scale in range(8):
        tags = by_scale.setdefault(scale, set())
        if general["scale_rows"][scale]["eligible"]:
            tags.add("general_rigid")
        if "cavity_container" in tags:
            tags.add("cavity_simulation_ready")
        if surface is not None:
            if surface["eligible"]:
                tags.add("surface_cavity_candidate")
            if surface["scale_rows"][scale]["eligible"]:
                tags.add("cavity_simulation_ready")
    return tuple(
        scale
        for scale, tags in sorted(by_scale.items())
        if all_of <= tags and (not any_of or bool(any_of & tags))
    )


def load_inventory(path: Path) -> tuple[InventoryRow, ...]:
    rows: dict[str, InventoryRow] = {}
    for raw in path.read_bytes().splitlines():
        record = json.loads(raw)
        if record["status"] != "tagged":
            continue
        row = InventoryRow(record["item_id"], record["asset_id"], record)
        quota_object_id = row.quota_object_id
        previous = rows.get(quota_object_id)
        if previous is None or row.item_id.encode("ascii") < previous.item_id.encode("ascii"):
            rows[quota_object_id] = row
    return tuple(
        sorted(rows.values(), key=lambda row: row.quota_object_id.encode("ascii"))
    )


def _candidate_pools(
    inventory: tuple[InventoryRow, ...]
) -> dict[tuple[str, str], tuple[tuple[InventoryRow, tuple[int, ...]], ...]]:
    result: dict[tuple[str, str], tuple[tuple[InventoryRow, tuple[int, ...]], ...]] = {}
    for category, roles in CATEGORY_ROLES.items():
        for role, expression in roles.items():
            rows = tuple(
                (row, bins)
                for row in inventory
                if (bins := _eligible_bins(row.record, expression))
            )
            result[(category, role)] = rows
    return result


def _select_scene_rows(
    pools: dict[tuple[str, str], tuple[tuple[InventoryRow, tuple[int, ...]], ...]],
    usage: Counter[str],
    category: str,
    ordinal: int,
    attempt: int,
    seed: int,
) -> tuple[tuple[InventoryRow, int, str], ...]:
    roles = _roles(category, ordinal)
    chosen: list[tuple[InventoryRow, tuple[int, ...], str]] = []
    used_assets: set[str] = set()
    for slot, role in enumerate(roles):
        candidates = [
            row
            for row in pools[(category, role)]
            if row[0].quota_object_id not in used_assets
        ]
        if not candidates:
            raise ContractError(f"empty unique example pool for {category}:{role}")
        candidates.sort(
            key=lambda value: (
                usage[value[0].quota_object_id],
                _hash_u64(
                    seed,
                    category,
                    ordinal,
                    attempt,
                    slot,
                    value[0].quota_object_id,
                ),
                value[0].quota_object_id.encode("ascii"),
            )
        )
        row, bins = candidates[0]
        chosen.append((row, bins, role))
        used_assets.add(row.quota_object_id)

    combinations = product(*(row[1] for row in chosen))
    passing = tuple(
        scales
        for scales in combinations
        if min(SCALE_BINS[index] for index in scales)
        * 10
        >= max(SCALE_BINS[index] for index in scales) * 3
    )
    if not passing:
        raise ContractError("selected example assets have no relative-scale-compatible bins")
    if category == "containing":
        # Prefer a smaller payload while keeping the user-approved 0.3 gate.
        key = lambda scales: (
            SCALE_BINS[scales[1]] / SCALE_BINS[scales[0]],
            _hash_u64(seed, category, ordinal, attempt, scales),
        )
    elif category == "piled":
        # A larger branch base and smaller members improve bounded heap yield
        # while the global 0.3 relative-extent gate remains authoritative.
        key = lambda scales: (
            -SCALE_BINS[scales[0]],
            sum(SCALE_BINS[index] for index in scales[1:]),
            _hash_u64(seed, category, ordinal, attempt, scales),
        )
    else:
        key = lambda scales: (
            max(SCALE_BINS[index] for index in scales)
            - min(SCALE_BINS[index] for index in scales),
            _hash_u64(seed, category, ordinal, attempt, scales),
        )
    scales = min(passing, key=key)
    return tuple(
        (row, scale, role)
        for (row, _, role), scale in zip(chosen, scales, strict=True)
    )


class AssetMaterializer:
    def __init__(
        self,
        tasks: tuple[Any, ...],
        *,
        trellis_roots: tuple[str, ...],
        front_root: str,
        tag_contract_path: str,
    ) -> None:
        self.tasks = {row.item_id: row for row in tasks}
        self.trellis_roots = tuple(Path(value) for value in trellis_roots)
        self.front_root = Path(front_root)
        self.cache: dict[str, MaterializedAsset] = {}
        tagging_pipeline._worker_initialize(
            trellis_roots, front_root, tag_contract_path, False
        )

    def source_locator(self, row: InventoryRow) -> dict[str, Any]:
        try:
            task = self.tasks[row.item_id]
        except KeyError as exc:
            raise ContractError("example source locator lacks its task") from exc
        if task.trellis is not None:
            candidates = [
                root / task.trellis.shared_suffix for root in self.trellis_roots
            ]
            path = next((value for value in candidates if value.is_file()), None)
            if path is None:
                raise ContractError("example Trellis source path is unavailable")
            return {
                "archive_member": task.trellis.member_path,
                "kind": "trellis",
                "path": str(path.resolve()),
            }
        if task.front is not None:
            path = self.front_root / task.front.room_relative_path
            if not path.is_file():
                raise ContractError("example 3D-FRONT room path is unavailable")
            return {
                "archive_member": None,
                "kind": "front",
                "path": str(path.resolve()),
            }
        raise ContractError("example task has no source locator")

    def get(self, row: InventoryRow, *, need_cavity: bool) -> MaterializedAsset:
        cached = self.cache.get(row.item_id)
        if cached is None:
            try:
                task = self.tasks[row.item_id]
            except KeyError as exc:
                raise ContractError("example inventory item is absent from source catalog") from exc
            imported, _ = tagging_pipeline._decode_task(task)
            _, surface = build_general_rigid_bundle(
                row.asset_id, imported.vertices, imported.faces
            )
            if surface.surface_equivalence_id != row.quota_object_id:
                raise ContractError("example re-decode surface identity mismatch")
            solid = None
            descriptors = None
            proxy = None
            strict = row.record["strict_evidence"]
            if strict["status"] == "available":
                strict_solid = canonicalize_mesh(imported.vertices, imported.faces)
                if strict_solid.asset_id != strict["asset_id"]:
                    raise ContractError("example re-decode strict identity mismatch")
                solid = replace(strict_solid, asset_id=row.asset_id)
                proxy = build_collision_proxy(solid, repeat_determinism_check=False)
                if proxy.valid:
                    descriptors = build_asset_descriptors(
                        solid, global_proxy_valid=True
                    )
            surface_candidates = (
                detect_surface_cavities(row.asset_id, surface)
                if row.record.get("surface_cavity", {}).get("eligible", False)
                else ()
            )
            recorded_proxy = row.record.get("surface_cavity", {}).get(
                "readiness_proxy", {}
            )
            if proxy is None or not proxy.valid:
                proxy = build_surface_collision_proxy(
                    row.asset_id, surface, repeat_determinism_check=False
                )
            if not proxy.valid:
                raise ContractError("example asset no longer has a valid collision proxy")
            if recorded_proxy.get("valid") and proxy.proxy_hash != recorded_proxy.get(
                "proxy_hash"
            ):
                raise ContractError("example re-decode readiness proxy mismatch")
            cached = MaterializedAsset(
                solid,
                surface,
                proxy,
                descriptors,
                surface_candidates=surface_candidates,
            )
            self.cache[row.item_id] = cached
        if need_cavity and cached.cavities is None:
            if cached.descriptors is None:
                raise ContractError("selected strict container has no descriptors")
            cached.cavities = build_cavity_descriptors(cached.descriptors)
            if not cached.cavities.cavities:
                raise ContractError("selected container has no reproducible cavity")
        return cached


def _qmul(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    row = (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )
    length = math.sqrt(sum(value * value for value in row))
    return tuple(value / length for value in row)  # type: ignore[return-value]


def _axis_quaternion(axis: str, angle: float) -> tuple[float, float, float, float]:
    half = angle / 2
    sine = math.sin(half)
    if axis == "x":
        return (math.cos(half), sine, 0.0, 0.0)
    if axis == "y":
        return (math.cos(half), 0.0, sine, 0.0)
    return (math.cos(half), 0.0, 0.0, sine)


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


def _matrix_quaternion(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Convert one proper row-major rotation matrix to canonical WXYZ."""

    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ContractError("example cavity frame rotation is invalid")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = (
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        )
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = (
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            )
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = (
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            )
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = (
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            )
    norm = math.sqrt(sum(value * value for value in quaternion))
    normalized = tuple(value / norm for value in quaternion)
    if normalized[0] < 0.0:
        normalized = tuple(-value for value in normalized)
    return normalized  # type: ignore[return-value]


def _selected_pose_id(record: dict[str, Any], scale: int, tag: str) -> str | None:
    for decision in record["scale_tags"]:
        if (
            decision["tag"] == tag
            and decision["scale_bin_index"] == scale
            and decision["eligible"]
        ):
            for value in decision["selected_witness"] or ():
                if value.startswith("sp_"):
                    return value
    return None


def _qualified_tags(record: dict[str, Any], scale: int) -> tuple[str, ...]:
    tags = {
        decision["tag"]
        for decision in record["scale_tags"]
        if decision["scale_bin_index"] == scale and decision["eligible"]
    }
    if record["general_rigid"]["scale_rows"][scale]["eligible"]:
        tags.add("general_rigid")
    if "cavity_container" in tags:
        tags.add("cavity_simulation_ready")
    surface = record.get("surface_cavity")
    if surface is not None:
        if surface["eligible"]:
            tags.add("surface_cavity_candidate")
        if surface["scale_rows"][scale]["eligible"]:
            tags.add("cavity_simulation_ready")
    return tuple(tag for tag in STAT_EXAMPLE_TAG_ORDER if tag in tags)


STAT_EXAMPLE_TAG_ORDER = (
    "ground_candidate",
    "support_provider",
    "support_receiver",
    "lateral_contact",
    "lean_subject",
    "cavity_container",
    "bounded_payload",
    "pile_member",
    "general_rigid",
    "surface_cavity_candidate",
    "cavity_simulation_ready",
)


def _surface_candidate_for_scale(
    row: InventoryRow, materialized: MaterializedAsset, scale: int
) -> Any | None:
    surface = row.record.get("surface_cavity")
    if surface is None:
        return None
    ready_ids = surface["scale_rows"][scale]["candidate_ids"]
    if not ready_ids:
        return None
    by_id = {candidate.candidate_id: candidate for candidate in materialized.surface_candidates}
    try:
        return by_id[ready_ids[0]]
    except KeyError as exc:
        raise ContractError("selected surface cavity candidate did not reproduce") from exc


def _output_role(category: str, index: int, role: str) -> str:
    if category == "stacking":
        return f"level_{index}"
    if category == "containing" and role == "payload":
        return f"payload_{index - 1}"
    if category in {"touching", "piled"}:
        return f"member_{index}"
    return role


def _pose_for(
    category: str,
    role: str,
    row: InventoryRow,
    materialized: MaterializedAsset,
    scale: int,
    ordinal: int,
    seed: int,
) -> tuple[float, float, float, float]:
    tag = {
        "reference": "lateral_contact",
        "subject": "lean_subject",
        "base": "support_provider",
        "upper": "support_receiver",
        "container": "cavity_container",
        "payload": "bounded_payload",
        "member": "lateral_contact" if category == "touching" else "pile_member",
    }[role]
    pose_id = _selected_pose_id(row.record, scale, tag)
    poses = (
        {
            value.stable_pose_id: value
            for value in materialized.descriptors.stable_poses
        }
        if materialized.descriptors is not None
        else {}
    )
    pose = poses.get(pose_id) if pose_id is not None else None
    quaternion = pose.quaternion_wxyz if pose is not None else (1.0, 0.0, 0.0, 0.0)
    yaw = 2 * math.pi * (_hash_u64(seed, category, ordinal, row.asset_id) / 2**64)
    return _qmul(_axis_quaternion("z", yaw), quaternion)


def _proxy_bounds(
    materialized: MaterializedAsset,
    quaternion: tuple[float, float, float, float],
    scale: Fraction,
) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.concatenate(tuple(part.vertices for part in materialized.proxy.parts), axis=0)
    transformed = (vertices * float(scale)) @ _rotation_matrix(quaternion).T
    return np.min(transformed, axis=0), np.max(transformed, axis=0)


def _scene_objects(
    selected: tuple[tuple[InventoryRow, int, str], ...],
    materializer: AssetMaterializer,
    category: str,
    ordinal: int,
    seed: int,
) -> list[SceneObject]:
    result: list[SceneObject] = []
    for index, (row, scale, role) in enumerate(selected):
        surface_record = row.record.get("surface_cavity")
        has_surface_ready = (
            role == "container"
            and surface_record is not None
            and surface_record["scale_rows"][scale]["eligible"]
        )
        strict_ready = role == "container" and any(
            decision["tag"] == "cavity_container"
            and decision["scale_bin_index"] == scale
            and decision["eligible"]
            for decision in row.record["scale_tags"]
        )
        use_surface = has_surface_ready and (not strict_ready or ordinal % 2 == 0)
        materialized = materializer.get(
            row, need_cavity=role == "container" and not use_surface
        )
        surface_candidate = (
            _surface_candidate_for_scale(row, materialized, scale)
            if use_surface
            else None
        )
        quaternion = _pose_for(category, role, row, materialized, scale, ordinal, seed)
        if category == "leaning" and role == "subject":
            angle = math.radians(18 + _hash_u64(seed, ordinal, row.asset_id) % 16)
            quaternion = _qmul(_axis_quaternion("y", angle), quaternion)
        if role == "container" and surface_candidate is not None:
            quaternion = _matrix_quaternion(surface_candidate.frame.basis)
        elif role == "container":
            cavity = materialized.cavities.cavities[0]
            pose = next(
                value
                for value in materialized.descriptors.stable_poses
                if value.stable_pose_id == cavity.stable_pose_id
            )
            quaternion = pose.quaternion_wxyz
        minimum, maximum = _proxy_bounds(
            materialized, quaternion, SCALE_BINS[scale]
        )
        result.append(
            SceneObject(
                f"obj_{index:02d}",
                role,
                row,
                materialized,
                scale,
                quaternion,
                np.zeros(3, dtype=np.float64),
                minimum,
                maximum,
                surface_candidate,
            )
        )
    return result


def _center_ground(row: SceneObject) -> None:
    row.position[:] = (
        -(row.local_minimum[0] + row.local_maximum[0]) / 2,
        -(row.local_minimum[1] + row.local_maximum[1]) / 2,
        -row.local_minimum[2],
    )


def _place(
    objects: list[SceneObject], category: str, ordinal: int, attempt: int, seed: int
) -> dict[str, Any]:
    for row in objects:
        _center_ground(row)
    parameters: dict[str, Any] = {
        "attempt": attempt,
        "sampler_u64": _hash_u64(seed, category, ordinal, attempt),
    }
    if category in {"touching", "leaning"}:
        axis = _hash_u64(seed, category, ordinal, attempt, "axis") % 2
        first, second = objects
        second.position[axis] = (
            first.position[axis]
            + first.local_maximum[axis]
            - second.local_minimum[axis]
        )
        parameters.update({"contact_axis": "xy"[axis], "initial_gap_m": 0.0})
    elif category == "stacking":
        for index in range(1, len(objects)):
            lower, upper = objects[index - 1], objects[index]
            jitter = (
                (_hash_u64(seed, ordinal, attempt, index, "x") / 2**64 - 0.5)
                * 0.08
                * float(min(lower.scale, upper.scale))
            )
            upper.position[0] = lower.position[0] + jitter
            upper.position[1] = lower.position[1] - jitter / 2
            upper.position[2] = (
                lower.position[2]
                + lower.local_maximum[2]
                - upper.local_minimum[2]
                + 0.0002
            )
        parameters.update({"level_xy_jitter_fraction": 0.08, "initial_gap_m": 0.0002})
    elif category == "piled":
        base = objects[0]
        base_center = base.position + (base.local_minimum + base.local_maximum) / 2
        base_span = np.maximum(0.02, base.local_maximum - base.local_minimum)
        branch_offsets = (
            (-0.24, -0.10),
            (0.24, 0.10),
            (-0.10, 0.24),
            (0.10, -0.24),
        )
        for index, upper in enumerate(objects[1:], start=1):
            offset = branch_offsets[index - 1]
            upper_center = (upper.local_minimum + upper.local_maximum) / 2
            upper.position[0] = (
                base_center[0] - upper_center[0] + offset[0] * base_span[0]
            )
            upper.position[1] = (
                base_center[1] - upper_center[1] + offset[1] * base_span[1]
            )
            upper.position[2] = (
                base.position[2]
                + base.local_maximum[2]
                - upper.local_minimum[2]
                + 0.002
            )
        parameters.update(
            {
                "branch_offset_fractions": [list(row) for row in branch_offsets],
                "initial_gap_m": 0.002,
            }
        )
    elif category == "containing":
        container, payload = objects
        scale = float(container.scale)
        translation = container.position
        mode = "inside" if ordinal % 2 == 0 else "single_lip"
        candidate = container.surface_cavity_candidate
        if candidate is not None:
            column, row = candidate.center_cell_xy
            center = np.asarray(
                ((column + 0.5) / 64, (row + 0.5) / 64), dtype=np.float64
            )
            center_projected = candidate.frame.minimum[:2] + (
                center * candidate.frame.extent
            )
            if mode == "single_lip":
                angle = 2.0 * math.pi * (
                    _hash_u64(seed, ordinal, attempt, "lip") / 2**64
                )
                center_projected += (
                    np.asarray((math.cos(angle), math.sin(angle)))
                    * candidate.aperture_inradius
                    * candidate.frame.extent
                )
                parameters["lip_angle_rad"] = angle
            payload.position[0] = (
                center_projected[0] * scale
                + translation[0]
                - (payload.local_minimum[0] + payload.local_maximum[0]) / 2
            )
            payload.position[1] = (
                center_projected[1] * scale
                + translation[1]
                - (payload.local_minimum[1] + payload.local_maximum[1]) / 2
            )
            target_z = candidate.floor if mode == "inside" else candidate.spill
            payload_anchor_z = (
                payload.local_minimum[2]
                if mode == "inside"
                else (payload.local_minimum[2] + payload.local_maximum[2]) / 2
            )
            payload.position[2] = (
                (candidate.frame.minimum[2] + target_z * candidate.frame.extent)
                * scale
                + translation[2]
                - payload_anchor_z
                + (0.0002 if mode == "inside" else 0.0)
            )
            parameters["container_evidence"] = "surface_cavity_candidate"
            parameters["surface_candidate_id"] = candidate.candidate_id
        else:
            cavity = container.materialized.cavities.cavities[0].fine
            parameters["container_evidence"] = "strict_cavity_container"
        if candidate is None and mode == "inside":
            columns = cavity.component_columns
            x = sum(
                float(cavity.grid_origin_xy[0] + column[1] * cavity.grid_pitch)
                for column in columns
            ) / len(columns)
            y = sum(
                float(cavity.grid_origin_xy[1] + column[0] * cavity.grid_pitch)
                for column in columns
            ) / len(columns)
            target_x, target_y = x * scale + translation[0], y * scale + translation[1]
            payload.position[0] = target_x - (
                payload.local_minimum[0] + payload.local_maximum[0]
            ) / 2
            payload.position[1] = target_y - (
                payload.local_minimum[1] + payload.local_maximum[1]
            ) / 2
            payload.position[2] = (
                float(cavity.floor.floor_z) * scale
                + translation[2]
                - payload.local_minimum[2]
                + 0.0002
            )
        elif candidate is None:
            loop = cavity.opening_loops[0]
            segment_index = _hash_u64(seed, ordinal, attempt, "lip") % len(loop)
            start, end = loop[segment_index], loop[(segment_index + 1) % len(loop)]
            target_x = float((start[0] + end[0]) / 2) * scale + translation[0]
            target_y = float((start[1] + end[1]) / 2) * scale + translation[1]
            payload.position[0] = target_x - (
                payload.local_minimum[0] + payload.local_maximum[0]
            ) / 2
            payload.position[1] = target_y - (
                payload.local_minimum[1] + payload.local_maximum[1]
            ) / 2
            payload.position[2] = (
                float(cavity.spill_z) * scale
                + translation[2]
                - (payload.local_minimum[2] + payload.local_maximum[2]) / 2
            )
            parameters["lip_segment_index"] = int(segment_index)
        parameters["containment_mode"] = mode
    return parameters


def _build_mujoco_spec(objects: list[SceneObject], category: str):
    import mujoco

    spec = mujoco.MjSpec()
    spec.modelname = "comob_v2_example"
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.iterations = 100
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.05],
        friction=[0.9, 0.01, 0.001],
        solref=[0.002, 1.0],
        solimp=[0.99, 0.99, 0.001, 0.5, 2.0],
    )
    colors = (
        (0.72, 0.31, 0.28, 1.0),
        (0.25, 0.52, 0.78, 1.0),
        (0.38, 0.68, 0.38, 1.0),
        (0.76, 0.61, 0.22, 1.0),
        (0.58, 0.37, 0.72, 1.0),
    )
    for object_index, row in enumerate(objects):
        mass_record = row.inventory.record["general_rigid"]["scale_rows"][
            row.scale_bin_index
        ]["mass_kg"]
        mass_kg = Fraction(mass_record["num"], mass_record["den"])
        body = spec.worldbody.add_body(
            name=row.object_id,
            pos=row.position.tolist(),
            quat=list(row.quaternion),
        )
        body.add_joint(
            name=f"joint_{row.object_id}",
            type=mujoco.mjtJoint.mjJNT_FREE,
            # Short mass-scaled velocity time constants settle the bounded
            # smoke without changing gravity, contact, or final geometry.
            damping=float((20 if category == "piled" else 10) * mass_kg),
        )
        part_density = 500.0 / max(1, len(row.materialized.proxy.parts))
        for part_index, part in enumerate(row.materialized.proxy.parts):
            mesh_name = f"mesh_{object_index:02d}_{part_index:02d}"
            spec.add_mesh(
                name=mesh_name,
                scale=[float(row.scale)] * 3,
                uservert=np.asarray(part.vertices, dtype=np.float64).reshape(-1).tolist(),
                userface=np.asarray(part.faces, dtype=np.int32).reshape(-1).tolist(),
            )
            body.add_geom(
                name=f"geom_{object_index:02d}_{part_index:02d}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                density=part_density,
                friction=[0.9, 0.01, 0.001],
                gap=0.0002 if category in {"leaning", "touching"} else 0.0,
                margin=0.0002 if category in {"leaning", "touching"} else 0.0,
                solref=[0.002, 1.0],
                solimp=[0.99, 0.99, 0.001, 0.5, 2.0],
                rgba=colors[object_index],
            )
    return spec


def _refine_touching_contact(model, data, body_to_object, axis: str) -> tuple[float, Any]:
    import mujoco

    body_by_object = {index: body_id for body_id, index in body_to_object.items()}
    first_body = body_by_object[0]
    second_body = body_by_object[1]
    second_joint = int(model.body_jntadr[second_body])
    qpos_address = int(model.jnt_qposadr[second_joint])
    first_geoms = tuple(
        geom_id for geom_id, body_id in enumerate(model.geom_bodyid) if body_id == first_body
    )
    second_geoms = tuple(
        geom_id for geom_id, body_id in enumerate(model.geom_bodyid) if body_id == second_body
    )
    if not first_geoms or not second_geoms:
        raise ContractError("touching refinement has no object proxy geoms")
    data.qvel[:] = 0.0
    total_shift = 0.0
    target_distance = 0.00005
    for _ in range(32):
        mujoco.mj_forward(model, data)
        state = _contact_state(model, data, body_to_object)
        if (0, 1) in state[0]:
            distance = state[2]
            if distance is None or distance < -0.0001:
                raise ContractError("touching refinement crossed the penetration tolerance")
            if distance <= 0.0001:
                return total_shift, state
            axis_index = "xy".index(axis)
            direction = (
                -1.0
                if data.xpos[second_body, axis_index]
                >= data.xpos[first_body, axis_index]
                else 1.0
            )
            shift = distance - target_distance
            data.qpos[qpos_address + axis_index] += direction * shift
            total_shift += shift
            continue
        best_distance = float("inf")
        best_segment: np.ndarray | None = None
        for first_geom in first_geoms:
            for second_geom in second_geoms:
                segment = np.zeros(6, dtype=np.float64)
                distance = float(
                    mujoco.mj_geomDistance(
                        model, data, first_geom, second_geom, 10.0, segment
                    )
                )
                if distance < best_distance:
                    best_distance = distance
                    best_segment = segment
        if best_segment is None or not math.isfinite(best_distance):
            raise ContractError("touching refinement could not measure proxy separation")
        direction = best_segment[3:] - best_segment[:3]
        direction[2] = 0.0
        length = float(np.linalg.norm(direction))
        if length <= 1e-12:
            direction[:] = 0.0
            direction["xy".index(axis)] = (
                1.0
                if data.xpos[second_body, "xy".index(axis)]
                >= data.xpos[first_body, "xy".index(axis)]
                else -1.0
            )
            length = 1.0
        shift = max(0.00001, best_distance - target_distance)
        if total_shift + shift > 1.5:
            raise ContractError("touching refinement exceeded its 1.5 m displacement bound")
        data.qpos[qpos_address : qpos_address + 2] -= direction[:2] / length * shift
        total_shift += shift
    raise ContractError("touching refinement did not converge to a proxy contact")


def _contact_state(model, data, object_body_ids: dict[int, int]):
    object_edges: set[tuple[int, int]] = set()
    ground: set[int] = set()
    minimum_object_distance: float | None = None
    minimum_ground_distance: float | None = None
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        left_body = int(model.geom_bodyid[contact.geom1])
        right_body = int(model.geom_bodyid[contact.geom2])
        left = object_body_ids.get(left_body)
        right = object_body_ids.get(right_body)
        if left is None and right is None:
            continue
        if left is None or right is None:
            member = right if left is None else left
            if member is not None:
                ground.add(member)
                minimum_ground_distance = (
                    contact.dist
                    if minimum_ground_distance is None
                    else min(minimum_ground_distance, contact.dist)
                )
            continue
        if left == right:
            continue
        object_edges.add(tuple(sorted((left, right))))
        minimum_object_distance = (
            contact.dist
            if minimum_object_distance is None
            else min(minimum_object_distance, contact.dist)
        )
    return object_edges, ground, minimum_object_distance, minimum_ground_distance


def _relations_from_replay(
    objects: list[SceneObject],
    category: str,
    contact_edges: set[tuple[int, int]],
    ground_indices: set[int],
    body_heights: tuple[float, ...],
) -> SceneRelations:
    nodes: list[NodeRelations] = []
    for index, row in enumerate(objects):
        ground = index in ground_indices
        stable = ground and not (category == "leaning" and row.role == "subject")
        inclined = category == "leaning" and row.role == "subject"
        nodes.append(NodeRelations(row.object_id, ground, stable, inclined))

    pairs: list[PairRelations] = []
    for left in range(len(objects)):
        for right in range(left + 1, len(objects)):
            observed = (left, right) in contact_edges
            values: dict[str, Any] = {
                "observed_contact": observed,
                "lateral": False,
                "oblique": False,
                "support_source_to_target": False,
                "support_target_to_source": False,
                "lean_source_to_target": False,
                "lean_target_to_source": False,
                "full_contains_source_to_target": False,
                "full_contains_target_to_source": False,
                "rim_held_source_to_target": False,
                "rim_held_target_to_source": False,
            }
            if observed:
                if category == "touching":
                    values["lateral"] = True
                elif category == "leaning":
                    values["lateral"] = True
                    reference = left if objects[left].role == "reference" else right
                    key = (
                        "lean_source_to_target"
                        if reference == left
                        else "lean_target_to_source"
                    )
                    values[key] = True
                elif category == "stacking" and right == left + 1:
                    values["support_source_to_target"] = True
                elif category == "containing":
                    # Contact alone is not containment evidence. Exact full/rim-held
                    # evidence is a later C4 gate and must never be inferred from the
                    # requested label or sampled placement mode.
                    values["oblique"] = True
                elif category == "piled":
                    lower, upper = (
                        (left, right)
                        if body_heights[left] <= body_heights[right]
                        else (right, left)
                    )
                    key = (
                        "support_source_to_target"
                        if lower == left
                        else "support_target_to_source"
                    )
                    values[key] = True
                else:
                    values["oblique"] = True
            pairs.append(
                PairRelations(
                    objects[left].object_id,
                    objects[right].object_id,
                    **values,
                )
            )
    return SceneRelations.build(nodes, pairs)


def _relation_json(relations: SceneRelations) -> dict[str, Any]:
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


def _simulate(
    objects: list[SceneObject],
    category: str,
    parameters: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    import mujoco

    spec = _build_mujoco_spec(objects, category)
    model = spec.compile()
    data = mujoco.MjData(model)
    body_to_object = {
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, row.object_id)): index
        for index, row in enumerate(objects)
    }
    quiet_edges: set[tuple[int, int]] = set()
    quiet_ground: set[int] = set()
    maximum_linear_speed = 0.0
    maximum_angular_speed = 0.0
    minimum_object_distance: float | None = None
    minimum_ground_distance: float | None = None
    step_count = 3000 if category == "piled" else 2000
    quiet_start = step_count - 250
    for step in range(step_count):
        mujoco.mj_step(model, data)
        if step < quiet_start:
            continue
        edges, ground, object_distance, ground_distance = _contact_state(
            model, data, body_to_object
        )
        quiet_edges.update(edges)
        quiet_ground.update(ground)
        if object_distance is not None:
            minimum_object_distance = (
                object_distance
                if minimum_object_distance is None
                else min(minimum_object_distance, object_distance)
            )
        if ground_distance is not None:
            minimum_ground_distance = (
                ground_distance
                if minimum_ground_distance is None
                else min(minimum_ground_distance, ground_distance)
            )
        for body_id in body_to_object:
            joint_id = int(model.body_jntadr[body_id])
            dof = int(model.jnt_dofadr[joint_id])
            maximum_linear_speed = max(
                maximum_linear_speed, float(np.linalg.norm(data.qvel[dof : dof + 3]))
            )
            maximum_angular_speed = max(
                maximum_angular_speed,
                float(np.linalg.norm(data.qvel[dof + 3 : dof + 6])),
            )
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise ContractError("example replay produced a non-finite state")
    if maximum_linear_speed > 0.01 or maximum_angular_speed > 0.05:
        raise ContractError(
            "example replay did not reach the quiet window "
            f"(linear={maximum_linear_speed:.9g}, angular={maximum_angular_speed:.9g})"
        )
    contact_refinement_m = 0.0
    if category in {"leaning", "touching"} and (0, 1) not in quiet_edges:
        contact_refinement_m, refined = _refine_touching_contact(
            model, data, body_to_object, parameters["contact_axis"]
        )
        refined_edges, refined_ground, refined_object_distance, refined_ground_distance = refined
        quiet_edges.update(refined_edges)
        quiet_ground.update(refined_ground)
        minimum_object_distance = refined_object_distance
        if refined_ground_distance is not None:
            minimum_ground_distance = (
                refined_ground_distance
                if minimum_ground_distance is None
                else min(minimum_ground_distance, refined_ground_distance)
            )
    if minimum_object_distance is not None and minimum_object_distance < -0.0001:
        raise ContractError("example proxy contact exceeds penetration smoke tolerance")
    if minimum_ground_distance is not None and minimum_ground_distance < -0.0001:
        raise ContractError("example ground contact exceeds penetration smoke tolerance")
    body_heights = tuple(float(data.xipos[body_id, 2]) for body_id in body_to_object)
    relations = _relations_from_replay(
        objects,
        category,
        quiet_edges,
        quiet_ground,
        body_heights,
    )
    require_requested_classification(relations, category)
    for body_id, object_index in body_to_object.items():
        joint_id = int(model.body_jntadr[body_id])
        qpos_address = int(model.jnt_qposadr[joint_id])
        objects[object_index].position[:] = data.qpos[qpos_address : qpos_address + 3]
        objects[object_index].quaternion = tuple(
            float(value) for value in data.qpos[qpos_address + 3 : qpos_address + 7]
        )
    spec.add_key(
        name="final_replay_pose",
        time=float(data.time),
        qpos=data.qpos.tolist(),
        qvel=data.qvel.tolist(),
    )
    evidence = {
        "contact_edges": [list(row) for row in sorted(quiet_edges)],
        "contact_refinement_m": contact_refinement_m,
        "ground_object_indices": sorted(quiet_ground),
        "maximum_angular_speed_rad_s": maximum_angular_speed,
        "maximum_linear_speed_m_s": maximum_linear_speed,
        "minimum_ground_proxy_contact_distance_m": minimum_ground_distance,
        "minimum_object_proxy_contact_distance_m": minimum_object_distance,
        "relations": _relation_json(relations),
        "replay_seconds": float(data.time),
        "steps": step_count,
    }
    return evidence, spec.to_xml()


def _scale_evidence(objects: list[SceneObject]) -> dict[str, Any]:
    sources: list[ExtentSource] = []
    for row in objects:
        intrinsic = row.inventory.record["canonical"]["intrinsic_extent"]
        span_numerator = int(intrinsic["num"]) * 1_000_000_000
        denominator = int(intrinsic["den"])
        if span_numerator % denominator:
            raise ContractError("tagged intrinsic extent is off the canonical grid")
        sources.append(
            ExtentSource(
                row.object_id,
                span_numerator // denominator,
                Rational(row.scale.numerator, row.scale.denominator),
            )
        )
    evidence = build_relative_scale_evidence(sources)
    if not passes_relative_scale(evidence):
        raise ContractError("relative_scale_imbalance")
    return evidence.to_json()


def build_examples(
    *,
    tag_results: Path,
    tasks: tuple[Any, ...],
    output_root: Path,
    trellis_roots: tuple[str, ...],
    front_root: str,
    tag_contract_path: str,
    examples_per_category: int,
    maximum_attempts_per_category: int,
    seed: int,
) -> dict[str, Any]:
    if examples_per_category <= 0 or maximum_attempts_per_category < examples_per_category:
        raise ContractError("example count/attempt bounds are invalid")
    started = time.monotonic()
    inventory = load_inventory(tag_results)
    pools = _candidate_pools(inventory)
    for category, roles in CATEGORY_ROLES.items():
        for role in roles:
            if not pools[(category, role)]:
                raise ContractError(f"no tagged candidates for {category}:{role}")
    materializer = AssetMaterializer(
        tasks,
        trellis_roots=trellis_roots,
        front_root=front_root,
        tag_contract_path=tag_contract_path,
    )
    draw_usage: Counter[str] = Counter()
    accepted_usage: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    category_rows: dict[str, list[dict[str, Any]]] = {
        category: [] for category in CATEGORY_ORDER
    }
    attempts_by_category: dict[str, int] = {}
    for category in CATEGORY_ORDER:
        attempt = 0
        while (
            len(category_rows[category]) < examples_per_category
            and attempt < maximum_attempts_per_category
        ):
            ordinal = len(category_rows[category])
            try:
                selected = _select_scene_rows(
                    pools, draw_usage, category, ordinal, attempt, seed
                )
                for row, _, _ in selected:
                    draw_usage[row.quota_object_id] += 1
                objects = _scene_objects(
                    selected, materializer, category, ordinal, seed
                )
                parameters = _place(objects, category, ordinal, attempt, seed)
                scale_evidence = _scale_evidence(objects)
                simulation, xml = _simulate(objects, category, parameters)
            except Exception as exc:
                code = type(exc).__name__ + ":" + str(exc)
                failures[code[:240]] += 1
                attempt += 1
                continue
            scene_id = f"{category}-{ordinal:03d}"
            record = {
                "acceptance_level": "mujoco_proxy_smoke_v1",
                "category": category,
                "objects": [
                    {
                        "asset_id": row.inventory.asset_id,
                        "item_id": row.inventory.item_id,
                        "object_id": row.object_id,
                        "position_xyz": row.position.tolist(),
                        "quaternion_wxyz": list(row.quaternion),
                        "qualified_tags": list(
                            _qualified_tags(row.inventory.record, row.scale_bin_index)
                        ),
                        "role": _output_role(category, index, row.role),
                        "scale_bin_index": row.scale_bin_index,
                        "source_locator": materializer.source_locator(row.inventory),
                        "surface_equivalence_id": row.inventory.quota_object_id,
                    }
                    for index, row in enumerate(objects)
                ],
                "placement_parameters": parameters,
                "relative_scale_evidence": scale_evidence,
                "scene_id": scene_id,
                "schema": "comob-v2-example-scene-v1",
                "simulation": simulation,
            }
            category_root = output_root / category
            _atomic_write(
                category_root / f"{scene_id}.json", canonical_dumps(record) + b"\n"
            )
            _atomic_write(category_root / f"{scene_id}.xml", xml.encode("utf-8"))
            category_rows[category].append(record)
            for row in objects:
                accepted_usage[row.inventory.quota_object_id] += 1
            attempt += 1
        attempts_by_category[category] = attempt

    elapsed = time.monotonic() - started
    accepted = sum(map(len, category_rows.values()))
    summary: dict[str, Any] = {
        "accepted_count": accepted,
        "accepted_per_category": {
            category: len(rows) for category, rows in category_rows.items()
        },
        "attempts_per_category": attempts_by_category,
        "elapsed_seconds": elapsed,
        "failure_digest_counts": dict(sorted(failures.items())),
        "maximum_asset_reuse": max(accepted_usage.values(), default=0),
        "schema": "comob-v2-example-summary-v1",
        "seed": seed,
        "throughput_accepted_per_second": accepted / max(elapsed, 1e-9),
        "unique_assets": len(accepted_usage),
    }
    _atomic_write(output_root / "summary.json", canonical_dumps(summary) + b"\n")
    markdown = [
        "# COMOB-v2 category examples",
        "",
        f"- accepted: **{accepted}**",
        f"- elapsed: **{elapsed:.2f} s**",
        f"- throughput: **{summary['throughput_accepted_per_second']:.3f} accepted/s**",
        f"- unique assets: **{summary['unique_assets']}**",
        f"- maximum asset reuse: **{summary['maximum_asset_reuse']}**",
        "",
        "| category | accepted | attempts |",
        "|---|---:|---:|",
    ]
    for category in CATEGORY_ORDER:
        markdown.append(
            f"| {category} | {len(category_rows[category])} | "
            f"{attempts_by_category[category]} |"
        )
    markdown.extend(
        [
            "",
            "각 JSON은 parameterized placement, relative-scale evidence, final replay contact graph를 담고,",
            "같은 basename의 MJCF XML은 `final_replay_pose` keyframe을 포함합니다.",
            "이 50개는 bounded proxy smoke이며 production authoritative acceptance와 구분됩니다.",
            "",
        ]
    )
    _atomic_write(output_root / "example_report.md", "\n".join(markdown).encode("utf-8"))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag-results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--membership", type=Path)
    parser.add_argument("--front-root", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--trellis-root", action="append", default=[])
    parser.add_argument("--tag-contract", default="configs/tags/tag-contract-v1.json")
    parser.add_argument("--examples-per-category", type=int, default=10)
    parser.add_argument("--maximum-attempts-per-category", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--binding-workers", type=int, default=32)
    args = parser.parse_args()
    tasks = tagging_pipeline.load_tasks(
        args.manifest,
        args.front_groups,
        sample_membership_path=args.membership,
    )
    inventory_ids = {
        json.loads(raw)["item_id"]
        for raw in args.tag_results.read_bytes().splitlines()
        if json.loads(raw)["status"] == "tagged"
    }
    tasks = tuple(task for task in tasks if task.item_id in inventory_ids)
    roots = tuple(args.trellis_root) or tagging_pipeline.DEFAULT_TRELLIS_ROOTS
    tasks = tagging_pipeline.bind_gltf_inputs(
        tasks, roots, workers=args.binding_workers
    )
    summary = build_examples(
        tag_results=args.tag_results,
        tasks=tasks,
        output_root=args.output_root,
        trellis_roots=roots,
        front_root=args.front_root,
        tag_contract_path=args.tag_contract,
        examples_per_category=args.examples_per_category,
        maximum_attempts_per_category=args.maximum_attempts_per_category,
        seed=args.seed,
    )
    print(canonical_dumps(summary).decode("utf-8"), flush=True)
    return 0 if summary["accepted_count"] == 5 * args.examples_per_category else 2


if __name__ == "__main__":
    raise SystemExit(main())
