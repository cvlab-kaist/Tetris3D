"""Alpha-detached 3D-FRONT materialization for masked-null SS training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
import zipfile

import numpy as np
from PIL import Image

from data_toolkit.object_level_scene_preprocessing.contracts import ArtifactReference
from data_toolkit.object_level_scene_preprocessing.layout import root_confined_path
from data_toolkit.scene_object_training_pairs import three_d_front as front
from pixal3d.inference.atomic_io import (
    StableFileSnapshot,
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from pixal3d.utils.occluded_amodal_conditioning import (
    OccludedAmodalConditioningError,
    audit_r16_open_interior,
    make_pair_key,
)
from pixal3d.utils.storage_guard import ensure_min_free_space

from .geometry import build_visible_derived_pair_geometry
from .geometry import (
    ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES,
    OccludedAmodalPairGeometryError,
)


REQUEST_KEYS = ("object_id", "scene_id", "view_index")
CONSUMED_SOURCE_ROW_KEYS = (
    "device",
    "inode",
    "mtime_ns",
    "path",
    "sha256",
    "size_bytes",
)

ALLOWED_3DFRONT_REJECTION_CODES = frozenset(
    {
        "camera_convention_mismatch",
        "camera_resolution_mismatch",
        "camera_transform_invalid",
        "camera_views_invalid",
        "depth_background_mismatch",
        "depth_background_missing",
        "done_camera_object_mismatch",
        "empty_valid_depth",
        "evaluation_room",
        "excluded_object",
        "excluded_room",
        "exr_channel_mismatch",
        "exr_channels_not_identical",
        "exr_decode_failed",
        "exr_shape_or_dtype_mismatch",
        "image_contract_mismatch",
        "image_decode_failed",
        "instance_contract_mismatch",
        "instance_decode_failed",
        "instance_depth_support_mismatch",
        "instance_id_out_of_inventory",
        "intrinsics_invalid",
        "invalid_json",
        "mesh_axis_policy_mismatch",
        "mesh_decode_failed",
        "mesh_geometry_invalid",
        "midi_schema_invalid",
        "object_mapping_invalid",
        "target_not_rendered",
    }
)

ALLOWED_PRIMARY_PAIR_REJECTION_CODES = frozenset(
    {
        "done_camera_object_mismatch",
        "empty_r64_surface",
        "image_contract_mismatch",
        "instance_depth_support_mismatch",
        "instance_id_out_of_inventory",
        "r64_boundary_contact",
        "r64_coordinate_out_of_range",
        "target_containment_failed",
        "target_not_rendered",
        "visible_cube_target_boundary_contact",
        "visible_cube_target_outside",
    }
)

ALLOWED_CONDITIONING_REJECTION_CODES = frozenset(
    {
        "insufficient_target_visible_support",
        "instance_inventory_invalid",
        "segmentation_contract_mismatch",
        "segmentation_unknown_label",
        "target_instance_absent",
        "target_mesh_geometry_invalid",
        "void_inventory_invalid",
        "void_inventory_overlap",
    }
)

ALLOWED_PAIR_REJECTION_CODES = frozenset().union(
    ALLOWED_3DFRONT_REJECTION_CODES,
    ALLOWED_PRIMARY_PAIR_REJECTION_CODES,
    ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES,
    ALLOWED_CONDITIONING_REJECTION_CODES,
)


class OccludedAmodalMaterializationError(RuntimeError):
    """Stable materialization failure before a pair enters the sealed index."""


class OccludedAmodalPairRejected(ValueError):
    """Allowlisted, machine-readable data-policy rejection for one pair."""

    def __init__(
        self,
        code: str,
        *,
        consumed_source_inventory_sha256: str | None = None,
        consumed_source_inventory: Iterable[Mapping[str, Any]] | None = None,
    ) -> None:
        if code not in ALLOWED_PAIR_REJECTION_CODES:
            raise ValueError(f"unreviewed pair rejection code: {code!r}")
        normalized_inventory = (
            tuple(dict(row) for row in consumed_source_inventory)
            if consumed_source_inventory is not None
            else None
        )
        if normalized_inventory is not None:
            actual_sha256 = _consumed_source_inventory_digest(
                normalized_inventory
            )
            if (
                consumed_source_inventory_sha256 is not None
                and consumed_source_inventory_sha256 != actual_sha256
            ):
                raise ValueError(
                    "consumed source inventory digest does not match its rows"
                )
            consumed_source_inventory_sha256 = actual_sha256
        if consumed_source_inventory_sha256 is not None and (
            not isinstance(consumed_source_inventory_sha256, str)
            or len(consumed_source_inventory_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in consumed_source_inventory_sha256
            )
        ):
            raise ValueError("consumed source inventory identity is invalid")
        super().__init__(code)
        self.code = code
        self.consumed_source_inventory_sha256 = (
            consumed_source_inventory_sha256
        )
        self.consumed_source_inventory = normalized_inventory


@dataclass(frozen=True)
class DetachedVisibilityLocator:
    """Bounded report-only state retained after a decoded pair is released."""

    pair_key: str
    target_amodal_path: Path
    visible_pixels: int


def _consumed_source_inventory_digest(
    rows: Iterable[Mapping[str, Any]],
) -> str:
    """Hash one sorted exact raw-source inventory with canonical JSONL bytes."""
    normalized = [dict(row) for row in rows]
    if not normalized or any(
        tuple(sorted(row)) != CONSUMED_SOURCE_ROW_KEYS for row in normalized
    ):
        raise OccludedAmodalMaterializationError(
            "consumed source inventory schema mismatch"
        )
    paths = [str(row["path"]) for row in normalized]
    if paths != sorted(paths, key=lambda value: value.encode("utf-8")) or len(
        paths
    ) != len(set(paths)):
        raise OccludedAmodalMaterializationError(
            "consumed source inventory must be sorted and unique"
        )
    digest = hashlib.sha256()
    for row in normalized:
        digest.update(_canonical_json(row) + b"\n")
    return digest.hexdigest()


def consumed_source_inventory_sha256(
    rows: Iterable[Mapping[str, Any]],
) -> str:
    """Public canonical identity for one exhaustive raw-source inventory."""
    return _consumed_source_inventory_digest(rows)


def detached_visibility_locator(pair: Any) -> DetachedVisibilityLocator:
    """Drop RGB/depth/mesh payloads while retaining only alpha-audit metadata."""
    return DetachedVisibilityLocator(
        pair_key=make_pair_key(pair.scene_id, pair.object_id, pair.view_index),
        target_amodal_path=Path(pair.target_amodal_path),
        visible_pixels=int(
            (np.asarray(pair.instance_map) == int(pair.target_instance_id)).sum()
        ),
    )


def pair_rejection_code(error: BaseException) -> str | None:
    """Return a stable allowlisted data code, else require whole-run abort."""
    if isinstance(error, OccludedAmodalPairRejected):
        return (
            error.code
            if error.code in ALLOWED_PAIR_REJECTION_CODES
            else None
        )
    if isinstance(error, OccludedAmodalPairGeometryError):
        return (
            error.code
            if error.code
            in ALLOWED_OCCLUDED_AMODAL_GEOMETRY_REJECTION_CODES
            else None
        )
    if isinstance(error, front.ThreeDFrontAdapterError):
        return (
            error.code
            if error.code in ALLOWED_3DFRONT_REJECTION_CODES
            else None
        )
    if isinstance(error, OccludedAmodalConditioningError):
        message = str(error)
        allowed_prefixes = {
            "insufficient_target_visible_support": (
                "insufficient_target_visible_support"
            ),
            "segmentation must be": "segmentation_contract_mismatch",
            "sealed segmentation contains": "segmentation_unknown_label",
            "target_instance_id is absent": "target_instance_absent",
            "void_ids must be disjoint": "void_inventory_overlap",
            "instance_inventory": "instance_inventory_invalid",
            "void_ids": "void_inventory_invalid",
            "vertices_local": "target_mesh_geometry_invalid",
        }
        for prefix, code in allowed_prefixes.items():
            if message.startswith(prefix):
                return (
                    code
                    if code in ALLOWED_CONDITIONING_REJECTION_CODES
                    else None
                )
    return None


def collect_materialization_results(
    requests: Iterable[Mapping[str, Any]],
    *,
    load_pair: Callable[[Mapping[str, Any]], Any],
    materialize_pair: Callable[[Any], tuple[Mapping[str, Any], Mapping[str, Any]]],
    audit_locator: Callable[[Any], DetachedVisibilityLocator] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, DetachedVisibilityLocator],
]:
    """Process exact requests while rejecting only allowlisted data failures."""
    candidates: list[dict[str, Any]] = []
    dispositions: list[dict[str, Any]] = []
    audit_locators: dict[str, DetachedVisibilityLocator] = {}
    for request in requests:
        pair_key = make_pair_key(
            request["scene_id"], request["object_id"], request["view_index"]
        )
        pair = None
        try:
            pair = load_pair(request)
            if audit_locator is not None:
                locator = audit_locator(pair)
                if (
                    not isinstance(locator, DetachedVisibilityLocator)
                    or locator.pair_key != pair_key
                ):
                    raise OccludedAmodalMaterializationError(
                        "detached audit locator does not match the pair"
                    )
                audit_locators[pair_key] = locator
            candidate, receipt = materialize_pair(pair)
            candidates.append(dict(candidate))
            dispositions.append(
                {"pair_key": pair_key, "status": "accepted", "receipt": dict(receipt)}
            )
        except Exception as exc:
            reason_code = pair_rejection_code(exc)
            if reason_code is None:
                raise
            source_sha256 = getattr(
                exc, "consumed_source_inventory_sha256", None
            )
            source_inventory = getattr(
                exc, "consumed_source_inventory", None
            )
            if pair is not None and hasattr(pair, "consumed_source_inventory"):
                source_inventory = tuple(
                    dict(row) for row in pair.consumed_source_inventory
                )
                source_sha256 = consumed_source_inventory_sha256(source_inventory)
            if source_sha256 is None or source_inventory is None:
                raise OccludedAmodalMaterializationError(
                    "allowlisted rejection omitted exhaustive source identity"
                ) from exc
            disposition = {
                "pair_key": pair_key,
                "status": "rejected",
                "reason_code": reason_code,
                "consumed_source_inventory_sha256": source_sha256,
                "consumed_source_inventory": [
                    dict(row) for row in source_inventory
                ],
            }
            dispositions.append(disposition)
    return candidates, dispositions, audit_locators


@dataclass(frozen=True)
class Primary3DFrontPair:

    dataset_root: Path
    upstream_root: Path
    scene_id: str
    object_id: str
    view_index: int
    target_instance_id: int
    instance_inventory: tuple[int, ...]
    scene_rgb8: np.ndarray
    instance_map: np.ndarray
    metric_depth: np.ndarray
    intrinsics: np.ndarray
    cam2world: np.ndarray
    target_mesh: front.DecodedWorldMesh
    context_meshes: tuple[front.DecodedWorldMesh, ...]
    scene_rgb_path: str
    scene_instance_path: str
    consumed_source_inventory: tuple[Mapping[str, Any], ...]
    target_amodal_path: Path


@dataclass(frozen=True)
class _Primary3DFrontSourceSnapshot:
    """Complete alpha-free raw snapshot used by one pair decode attempt.

    The inventory is captured before any data-policy decision.  Consequently,
    even an allowlisted loader rejection carries the same exhaustive source
    identity as a successful decode; no partially consumed prefix can silently
    stand in for the pair's raw evidence.
    """

    root: Path
    upstream_root: Path
    room: Path
    scene_id: str
    view_index: int
    snapshots_by_path: Mapping[Path, StableFileSnapshot]
    consumed_source_inventory: tuple[Mapping[str, Any], ...]


def _consumed_source_row(
    *,
    path: Path,
    upstream_root: Path,
    snapshot: StableFileSnapshot,
) -> dict[str, Any]:
    try:
        relative = path.relative_to(upstream_root).as_posix()
    except ValueError as exc:
        raise OccludedAmodalMaterializationError(
            "consumed source escapes upstream root"
        ) from exc
    return {
        "device": snapshot.device,
        "inode": snapshot.inode,
        "mtime_ns": snapshot.mtime_ns,
        "path": relative,
        "sha256": snapshot.sha256,
        "size_bytes": snapshot.size_bytes,
    }


def _validate_split_payloads(
    *,
    exclude_payload: bytes,
    midi_payload: bytes,
    room_id: str,
    target_object: str,
) -> None:
    """Apply the existing split policy to the exact consumed snapshots."""
    exclude = front._decode_json(exclude_payload, label="exclude list")
    rooms = exclude.get("exclude_rooms")
    objects = exclude.get("exclude_objects")
    if not isinstance(rooms, Mapping) or not isinstance(objects, Mapping):
        raise front.ThreeDFrontAdapterError(
            "invalid_json", "exclude schema changed"
        )
    room_ids = rooms.get("room_ids")
    object_rows = objects.get("objects")
    if not isinstance(room_ids, list) or rooms.get("count") != len(room_ids):
        raise front.ThreeDFrontAdapterError(
            "invalid_json", "exclude room count changed"
        )
    if not isinstance(object_rows, list) or objects.get("count") != len(
        object_rows
    ):
        raise front.ThreeDFrontAdapterError(
            "invalid_json", "exclude object count changed"
        )
    if room_id in set(room_ids):
        raise front.ThreeDFrontAdapterError(
            "excluded_room", f"room is excluded: {room_id}"
        )
    for row in object_rows:
        if (
            isinstance(row, Mapping)
            and row.get("room_id") == room_id
            and row.get("object") == target_object
        ):
            raise front.ThreeDFrontAdapterError(
                "excluded_object", f"object is excluded: {target_object}"
            )
    try:
        midi = json.loads(midi_payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise front.ThreeDFrontAdapterError(
            "midi_schema_invalid", "invalid MIDI list"
        ) from exc
    if not isinstance(midi, list) or len(midi) < 1000 or any(
        not isinstance(item, str) for item in midi
    ):
        raise front.ThreeDFrontAdapterError(
            "midi_schema_invalid", "MIDI list changed"
        )
    if room_id in set(midi[-1000:]):
        raise front.ThreeDFrontAdapterError(
            "evaluation_room", "MIDI test room is read-only"
        )


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def deterministic_occluded_npz_bytes(
    arrays: Mapping[str, np.ndarray],
) -> bytes:
    """Serialize byte-stably while preserving zero-dimensional counters."""
    if not arrays:
        raise OccludedAmodalMaterializationError("cannot serialize empty arrays")
    output = io.BytesIO()
    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for name in sorted(arrays):
            if not isinstance(name, str) or not name or "/" in name or "\\" in name:
                raise OccludedAmodalMaterializationError("invalid NPZ member name")
            array = np.asarray(arrays[name])
            if array.dtype.hasobject:
                raise OccludedAmodalMaterializationError("object arrays are forbidden")
            if array.ndim:
                array = np.ascontiguousarray(array)
            member = io.BytesIO()
            np.save(member, array, allow_pickle=False)
            info = zipfile.ZipInfo(
                f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            archive.writestr(
                info,
                member.getvalue(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return output.getvalue()


def _safe_component(value: str, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or any(ord(character) < 32 for character in value)
    ):
        raise OccludedAmodalMaterializationError(
            f"{label} is not one safe path component"
        )
    return value


def _mesh_source_relatives(room: Path) -> tuple[str, ...]:
    """Enumerate only alpha-independent per-object mesh inputs.

    Object RGB/alpha files are deliberately invisible to this namespace scan.
    Repeating the scan around stable file reads detects a concurrent mesh
    add/remove without letting detached amodal imagery affect eligibility.
    """
    objects = room / "objects"
    if objects.is_symlink() or not objects.is_dir():
        raise OccludedAmodalMaterializationError(
            "objects root must be a real directory, not a symlink"
        )
    relatives = []
    for child in sorted(objects.iterdir(), key=lambda value: value.name.encode("utf-8")):
        if child.is_symlink():
            raise OccludedAmodalMaterializationError(
                "object source namespace contains a symlink"
            )
        if not child.is_dir():
            continue
        _safe_component(child.name, label="source object directory")
        mesh = child / "mesh.glb"
        if mesh.is_symlink():
            raise OccludedAmodalMaterializationError(
                "object mesh source cannot be a symlink"
            )
        if mesh.exists():
            if not mesh.is_file():
                raise OccludedAmodalMaterializationError(
                    "object mesh source is not a regular file"
                )
            relatives.append(f"objects/{child.name}/mesh.glb")
    return tuple(relatives)


def _snapshot_primary_3dfront_sources(
    *,
    dataset_root: str | Path,
    scene_id: str,
    object_id: str,
    view_index: int,
) -> _Primary3DFrontSourceSnapshot:
    """Stable-read the complete alpha-free input set before pair decoding."""
    raw_root = Path(dataset_root).expanduser()
    if raw_root.is_symlink() or not raw_root.is_dir():
        raise OccludedAmodalMaterializationError(
            "dataset root must be a real directory, not a symlink"
        )
    root = raw_root.resolve(strict=True)
    if root.name != "dataset_v1" or not root.is_dir():
        raise OccludedAmodalMaterializationError(
            "dataset root must be the real dataset_v1 directory"
        )
    room_parts = Path(scene_id).parts
    if len(room_parts) != 2 or any(part in {"", ".", ".."} for part in room_parts):
        raise OccludedAmodalMaterializationError(
            "scene_id must be <scene-uuid>/<Room-id>"
        )
    _safe_component(object_id, label="object_id")
    raw_room = root.joinpath(*room_parts)
    if raw_room.is_symlink() or not raw_room.is_dir():
        raise OccludedAmodalMaterializationError(
            "scene room must be a real directory, not a symlink"
        )
    room = raw_room.resolve(strict=True)
    try:
        room.relative_to(root)
    except ValueError as exc:
        raise OccludedAmodalMaterializationError(
            "scene escapes dataset root"
        ) from exc

    upstream_root = root.parent.parent
    mesh_relatives_before = _mesh_source_relatives(room)
    fixed_relatives = (
        "cameras.json",
        "done.json",
        f"scene/depth_{view_index:04d}.exr",
        f"scene/instance_{view_index:04d}.png",
        f"scene/rgb_{view_index:04d}.webp",
    )
    paths = [
        root.parent / "dataset_v1_exclude.json",
        upstream_root / "midi_room_ids.json",
        *(root_confined_path(room, value) for value in fixed_relatives),
        *(root_confined_path(room, value) for value in mesh_relatives_before),
    ]
    consumed_by_path: dict[str, dict[str, Any]] = {}
    snapshots_by_path: dict[Path, StableFileSnapshot] = {}
    for path in paths:
        snapshot = read_stable_regular_file(path)
        row = _consumed_source_row(
            path=path,
            upstream_root=upstream_root,
            snapshot=snapshot,
        )
        previous = consumed_by_path.setdefault(row["path"], row)
        if previous != row:
            raise OccludedAmodalMaterializationError(
                "same source path changed within one pair snapshot"
            )
        snapshots_by_path[path] = snapshot
    if _mesh_source_relatives(room) != mesh_relatives_before:
        raise OccludedAmodalMaterializationError(
            "mesh source namespace changed during one pair snapshot"
        )
    inventory = tuple(
        consumed_by_path[path]
        for path in sorted(consumed_by_path, key=lambda value: value.encode("utf-8"))
    )
    consumed_source_inventory_sha256(inventory)
    return _Primary3DFrontSourceSnapshot(
        root=root,
        upstream_root=upstream_root,
        room=room,
        scene_id=scene_id,
        view_index=view_index,
        snapshots_by_path=snapshots_by_path,
        consumed_source_inventory=inventory,
    )


def _decode_primary_3dfront_pair(
    source: _Primary3DFrontSourceSnapshot,
    *,
    object_id: str,
) -> Primary3DFrontPair:
    """Decode only bytes from one complete, already stable source snapshot."""
    root = source.root
    room = source.room
    upstream_root = source.upstream_root
    scene_id = source.scene_id
    view_index = source.view_index

    def snapshot(path: Path) -> StableFileSnapshot:
        try:
            return source.snapshots_by_path[path]
        except KeyError as exc:
            raise OccludedAmodalMaterializationError(
                f"required path was absent from exhaustive source snapshot: {path}"
            ) from exc

    def read(relative: str) -> StableFileSnapshot:
        return snapshot(root_confined_path(room, relative))

    exclude_snapshot = snapshot(root.parent / "dataset_v1_exclude.json")
    midi_snapshot = snapshot(upstream_root / "midi_room_ids.json")
    _validate_split_payloads(
        exclude_payload=exclude_snapshot.payload,
        midi_payload=midi_snapshot.payload,
        room_id=scene_id,
        target_object=object_id,
    )

    cameras = front._decode_json(
        read("cameras.json").payload, label="cameras.json"
    )
    done = front._decode_json(read("done.json").payload, label="done.json")
    resolution, intrinsics, cam2world, object_names = front._validate_camera(
        cameras, view_index=view_index
    )
    if done.get("objects") != list(object_names) or done.get("views") != 8:
        raise OccludedAmodalPairRejected("done_camera_object_mismatch")
    if object_id not in object_names:
        raise OccludedAmodalPairRejected("target_not_rendered")
    target_index = object_names.index(object_id)
    target_instance_id = target_index + 1

    scene_rgb_relative = f"scene/rgb_{view_index:04d}.webp"
    scene_instance_relative = f"scene/instance_{view_index:04d}.png"
    scene_depth_relative = f"scene/depth_{view_index:04d}.exr"
    scene_rgba = front._decode_rgba(
        read(scene_rgb_relative).payload, label="scene RGB"
    )
    if scene_rgba.shape[:2] != resolution:
        raise OccludedAmodalPairRejected("image_contract_mismatch")
    depth, depth_valid = front._decode_exr_snapshot(
        read(scene_depth_relative).payload, resolution=resolution
    )
    instance = front._decode_instance(
        read(scene_instance_relative).payload, resolution=resolution
    )
    if int(instance.max()) > len(object_names):
        raise OccludedAmodalPairRejected("instance_id_out_of_inventory")
    if ((instance > 0) & ~depth_valid).any():
        raise OccludedAmodalPairRejected("instance_depth_support_mismatch")

    meshes: list[front.DecodedWorldMesh] = []
    for instance_id, name in enumerate(object_names, start=1):
        _safe_component(name, label="rendered object name")
        relative = f"objects/{name}/mesh.glb"
        mesh_snapshot = read(relative)
        meshes.append(
            front._decode_mesh(
                mesh_snapshot.payload,
                instance_id=instance_id,
                object_name=name,
                artifact=ArtifactReference(
                    path=f"{scene_id}/{relative}",
                    sha256=mesh_snapshot.sha256,
                ),
            )
        )
    target_mesh = meshes[target_index]
    return Primary3DFrontPair(
        dataset_root=root,
        upstream_root=upstream_root,
        scene_id=scene_id,
        object_id=object_id,
        view_index=view_index,
        target_instance_id=target_instance_id,
        instance_inventory=tuple(range(1, len(object_names) + 1)),
        scene_rgb8=np.ascontiguousarray(scene_rgba[..., :3]),
        instance_map=instance,
        metric_depth=depth,
        intrinsics=intrinsics,
        cam2world=cam2world,
        target_mesh=target_mesh,
        context_meshes=tuple(
            mesh for mesh in meshes if mesh.instance_id != target_instance_id
        ),
        scene_rgb_path=f"{scene_id}/{scene_rgb_relative}",
        scene_instance_path=f"{scene_id}/{scene_instance_relative}",
        consumed_source_inventory=source.consumed_source_inventory,
        target_amodal_path=(room / f"objects/{object_id}/rgb_{view_index:04d}.webp"),
    )


def load_primary_3dfront_pair(
    *,
    dataset_root: str | Path,
    scene_id: str,
    object_id: str,
    view_index: int,
) -> Primary3DFrontPair:
    """Decode a 3D-FRONT pair without reading any per-object RGBA bytes."""
    source = _snapshot_primary_3dfront_sources(
        dataset_root=dataset_root,
        scene_id=scene_id,
        object_id=object_id,
        view_index=view_index,
    )
    source_sha256 = consumed_source_inventory_sha256(
        source.consumed_source_inventory
    )
    try:
        return _decode_primary_3dfront_pair(source, object_id=object_id)
    except Exception as exc:
        code = pair_rejection_code(exc)
        if code is None:
            raise
        raise OccludedAmodalPairRejected(
            code,
            consumed_source_inventory_sha256=source_sha256,
            consumed_source_inventory=source.consumed_source_inventory,
        ) from exc


def target_vertices_in_local_cube(
    vertices_world: np.ndarray, local_to_world: np.ndarray
) -> np.ndarray:
    """Apply the visible-derived cube transform without renormalizing."""
    transform = np.asarray(local_to_world, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise OccludedAmodalMaterializationError("local_to_world is invalid")
    world_to_local = np.linalg.inv(transform)
    vertices = np.asarray(vertices_world, dtype=np.float64)
    homogeneous = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
    )
    local = (homogeneous @ world_to_local.T)[:, :3]
    audit = audit_r16_open_interior(local)
    if not audit.accepted:
        raise OccludedAmodalPairRejected(
            audit.stable_reason or "target_containment_failed"
        )
    return np.ascontiguousarray(local, dtype=np.float32)


def voxelize_target_surface_r64(
    vertices_local: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Rasterize the exact local mesh and reject boundary coords; never clip."""
    import o_voxel
    import torch

    vertices = np.asarray(vertices_local, dtype=np.float32)
    triangles = np.asarray(faces, dtype=np.int64)
    audit = audit_r16_open_interior(vertices.astype(np.float64))
    if not audit.accepted:
        raise OccludedAmodalPairRejected(
            audit.stable_reason or "target_containment_failed"
        )
    indices, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=torch.from_numpy(vertices).float().contiguous(),
        faces=torch.from_numpy(triangles).long().contiguous(),
        grid_size=64,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1.0e-2,
        timing=False,
    )
    coords = np.asarray(indices.cpu().numpy(), dtype=np.int64)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
        raise OccludedAmodalPairRejected("empty_r64_surface")
    if (coords < 0).any() or (coords >= 64).any():
        raise OccludedAmodalPairRejected("r64_coordinate_out_of_range")
    if (coords == 0).any() or (coords == 63).any():
        raise OccludedAmodalPairRejected("r64_boundary_contact")
    coords = np.unique(coords, axis=0)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    return np.ascontiguousarray(coords[order], dtype=np.uint8)


def encode_surface_x0(
    encoder: Any,
    coords: np.ndarray,
    *,
    device: str,
) -> np.ndarray:
    """Encode one strict R64 surface support into deterministic SS x0."""
    from data_toolkit.scene_object_training_pairs.ss_latent_sidecar import (
        encode_occupancy_batch,
    )

    latent = encode_occupancy_batch(
        encoder,
        [np.asarray(coords, dtype=np.uint8)],
        device=device,
        batch_size=1,
    )[0]
    if latent.shape != (8, 16, 16, 16) or not np.isfinite(latent).all():
        raise OccludedAmodalMaterializationError("invalid_ss_latent")
    return np.ascontiguousarray(latent, dtype=np.float32)


def write_exact_artifact(path: Path, payload: bytes) -> str:
    """Publish once, or accept only an exact existing artifact on resume."""
    ensure_min_free_space(path, estimated_write_bytes=len(payload))
    if path.exists():
        snapshot = read_stable_regular_file(path)
        if snapshot.payload != payload:
            raise OccludedAmodalMaterializationError(
                f"existing artifact has another identity: {path}"
            )
        return "existing-final-reused"
    atomic_write_bytes_noreplace(path, payload)
    return "published"


def materialize_primary_pair(
    pair: Primary3DFrontPair,
    *,
    geometry_root: Path,
    latent_root: Path,
    encoder: Any,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create deterministic condition/x0 artifacts and an index candidate."""
    geometry = build_visible_derived_pair_geometry(
        scene_rgb8=pair.scene_rgb8,
        segmentation=pair.instance_map,
        metric_depth=pair.metric_depth,
        intrinsics=pair.intrinsics,
        cam2world=pair.cam2world,
        target_instance_id=pair.target_instance_id,
        instance_inventory=pair.instance_inventory,
        target_vertices_world=pair.target_mesh.vertices_world,
        context_meshes=pair.context_meshes,
    )
    if geometry.target_containment is None:
        raise OccludedAmodalMaterializationError(
            "training materialization lost target containment QA"
        )
    vertices_local = target_vertices_in_local_cube(
        pair.target_mesh.vertices_world,
        geometry.arrays["local_to_world"],
    )
    coords = voxelize_target_surface_r64(vertices_local, pair.target_mesh.faces)
    latent = encode_surface_x0(encoder, coords, device=device)

    relative_base = (
        Path(pair.scene_id)
        / "objects"
        / pair.object_id
        / f"view_{pair.view_index:04d}.npz"
    ).as_posix()
    condition_payload = deterministic_occluded_npz_bytes(geometry.arrays)
    latent_payload = deterministic_occluded_npz_bytes({"z": latent})
    write_exact_artifact(
        geometry_root / relative_base,
        condition_payload,
    )
    write_exact_artifact(
        latent_root / relative_base,
        latent_payload,
    )
    candidate = {
        "condition_artifact": {
            "path": relative_base,
            "sha256": hashlib.sha256(condition_payload).hexdigest(),
            "size_bytes": len(condition_payload),
        },
        "consumed_source_inventory": [
            dict(row) for row in pair.consumed_source_inventory
        ],
        "instance_inventory": list(pair.instance_inventory),
        "latent_artifact": {
            "path": relative_base,
            "sha256": hashlib.sha256(latent_payload).hexdigest(),
            "size_bytes": len(latent_payload),
        },
        "object_id": pair.object_id,
        "scene_id": pair.scene_id,
        "scene_instance_path": pair.scene_instance_path,
        "scene_rgb_path": pair.scene_rgb_path,
        "target_instance_id": pair.target_instance_id,
        "view_index": pair.view_index,
        "void_ids": [],
    }
    receipt = {
        "schema_version": "occluded-amodal-primary-pair-materialization-v1",
        "pair_key": make_pair_key(pair.scene_id, pair.object_id, pair.view_index),
        "target_containment_max_abs": geometry.target_containment.max_abs_local,
        "target_visible_pixel_count": int(
            geometry.arrays["source_target_visible_pixel_count"]
        ),
        "target_depth_pixel_count": int(
            geometry.arrays["source_target_depth_pixel_count"]
        ),
        "r64_surface_voxel_count": int(len(coords)),
        "r64_coordinate_min": int(coords.min()),
        "r64_coordinate_max": int(coords.max()),
        "condition_sha256": hashlib.sha256(condition_payload).hexdigest(),
        "latent_sha256": hashlib.sha256(latent_payload).hexdigest(),
        "consumed_source_inventory_sha256": (
            consumed_source_inventory_sha256(pair.consumed_source_inventory)
        ),
        "consumed_source_inventory": [
            dict(row) for row in pair.consumed_source_inventory
        ],
    }
    return candidate, receipt


def detached_visibility_row(
    pair: Primary3DFrontPair | DetachedVisibilityLocator | Any,
    *,
    primary_accepted: bool,
) -> dict[str, Any]:
    """Read target alpha only for a report that cannot affect primary output."""
    locator = (
        pair
        if isinstance(pair, DetachedVisibilityLocator)
        else detached_visibility_locator(pair)
    )
    base = {
        "pair_key": locator.pair_key,
        "primary_accepted": bool(primary_accepted),
        "status": "visibility_audit_unavailable",
    }
    try:
        snapshot = read_stable_regular_file(locator.target_amodal_path)
        with Image.open(io.BytesIO(snapshot.payload)) as image:
            if image.format != "WEBP" or image.mode != "RGBA":
                raise ValueError("target amodal image is not RGBA WEBP")
            alpha = np.asarray(image, dtype=np.uint8)[..., 3]
        visible = locator.visible_pixels
        amodal = int((alpha > 0).sum())
        if amodal <= 0 or visible <= 0 or visible > amodal:
            raise ValueError("visibility ratio is outside (0,1]")
        visibility = visible / amodal
        bin_index = min(int(visibility * 4.0), 3)
        return {
            **base,
            "status": "ok",
            "alpha_path": str(locator.target_amodal_path),
            "alpha_size_bytes": snapshot.size_bytes,
            "alpha_sha256": snapshot.sha256,
            "visible_pixels": visible,
            "amodal_pixels": amodal,
            "visibility": visibility,
            "visibility_bin": [
                "[0,.25)",
                "[.25,.5)",
                "[.5,.75)",
                "[.75,1]",
            ][bin_index],
        }
    except Exception as exc:
        return {**base, "warning": f"{type(exc).__name__}: {exc}"}


__all__ = [
    "ALLOWED_CONDITIONING_REJECTION_CODES",
    "OccludedAmodalMaterializationError",
    "OccludedAmodalPairRejected",
    "Primary3DFrontPair",
    "REQUEST_KEYS",
    "ALLOWED_3DFRONT_REJECTION_CODES",
    "ALLOWED_PAIR_REJECTION_CODES",
    "ALLOWED_PRIMARY_PAIR_REJECTION_CODES",
    "CONSUMED_SOURCE_ROW_KEYS",
    "DetachedVisibilityLocator",
    "collect_materialization_results",
    "consumed_source_inventory_sha256",
    "detached_visibility_locator",
    "detached_visibility_row",
    "deterministic_occluded_npz_bytes",
    "encode_surface_x0",
    "load_primary_3dfront_pair",
    "materialize_primary_pair",
    "pair_rejection_code",
    "target_vertices_in_local_cube",
    "voxelize_target_surface_r64",
    "write_exact_artifact",
]
