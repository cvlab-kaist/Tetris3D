"""Storage-efficient per-object meshes synchronized to camera-aligned R16 pairs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from data_toolkit.object_level_scene_preprocessing.contracts import (
    deterministic_npz_bytes,
)
from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.storage_guard import ensure_min_free_space


MESH_SIDECAR_RUN_SCHEMA = "3dfront-camera-r16-mesh-sidecar-run-v2"
MESH_SIDECAR_ROOM_SCHEMA = "3dfront-camera-r16-mesh-sidecar-room-v2"
MESH_SIDECAR_OBJECT_SCHEMA = "3dfront-camera-r16-mesh-sidecar-object-v2"
MESH_SIDECAR_ARRAY_SCHEMA = "affine-coded-world-mesh-to-r16-local-v1"
MIN_FREE_SPACE_GIB = 20.0
PAIR_KEY_SEPARATOR = "\x1f"


class MeshSidecarError(RuntimeError):
    """Stable failure for inventory, mesh decode, join, or publication drift."""


@dataclass(frozen=True)
class MeshInventory:
    """Sealed expected set without retaining every pair record in memory."""

    geometry_root: Path
    dataset_root: Path
    room_ids: tuple[str, ...]
    room_set_sha256: str
    object_set_sha256: str
    pair_set_sha256: str
    geometry_manifest_sha256: str
    geometry_run_config_sha256: str
    object_count: int
    pair_count: int
    train_room_count: int
    evaluation_room_count: int
    source_mesh_bytes: int

    @property
    def conservative_output_upper_bound_bytes(self) -> int:
        return 4 * self.source_mesh_bytes + 5 * 1024 ** 3


@dataclass(frozen=True)
class MeshRoomResult:
    scene_id: str
    object_count: int
    pair_count: int
    output_bytes: int
    elapsed_seconds: float
    status: str
    manifest_sha256: str


@dataclass(frozen=True)
class R16LocalMesh:
    """One target mesh in the exact camera-aligned R16 local cube."""

    vertices_local: np.ndarray
    faces: np.ndarray
    local_to_world: np.ndarray
    world_to_local: np.ndarray


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    header = canonical_json_bytes(
        {"dtype": array.dtype.str, "shape": list(array.shape)}
    )
    return sha256_bytes(header + b"\0" + array.tobytes(order="C"))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MeshSidecarError(f"cannot read JSON: {path}") from exc
    if not isinstance(value, dict):
        raise MeshSidecarError(f"JSON root must be an object: {path}")
    return value


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    _write_new(path, canonical_json_bytes(dict(value)) + b"\n")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = canonical_json_bytes(dict(value)) + b"\n"
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _validate_scene_id(scene_id: str) -> tuple[str, str]:
    path = Path(scene_id)
    if len(path.parts) != 2 or any(part in ("", ".", "..") for part in path.parts):
        raise MeshSidecarError(f"invalid scene ID: {scene_id!r}")
    return path.parts[0], path.parts[1]


def _room_ids(geometry_root: Path) -> tuple[str, ...]:
    path = geometry_root / "room_results.jsonl"
    values: list[str] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("status") != "completed":
                    raise MeshSidecarError(
                        f"room_results row {line_number} is not completed"
                    )
                scene_id = row.get("room_id")
                if not isinstance(scene_id, str):
                    raise MeshSidecarError(
                        f"room_results row {line_number} has no room ID"
                    )
                _validate_scene_id(scene_id)
                values.append(scene_id)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MeshSidecarError(f"cannot read {path}") from exc
    if len(values) != len(set(values)):
        raise MeshSidecarError("room_results contains duplicate room IDs")
    return tuple(sorted(values, key=lambda value: value.encode("utf-8")))


def _validate_object_record(
    *,
    geometry_root: Path,
    dataset_root: Path,
    scene_id: str,
    object_path: Path,
) -> tuple[dict[str, Any], Path, tuple[int, ...]]:
    record = _read_json(object_path)
    object_id = object_path.parent.name
    if record.get("object_id") != object_id or PAIR_KEY_SEPARATOR in object_id:
        raise MeshSidecarError(f"object ID/path mismatch: {object_path}")
    expected_source = f"{scene_id}/objects/{object_id}/mesh.glb"
    if record.get("source_mesh") != expected_source:
        raise MeshSidecarError(f"source mesh path drift: {object_path}")
    source_mesh = (dataset_root / expected_source).resolve()
    if not source_mesh.is_file() or dataset_root not in source_mesh.parents:
        raise MeshSidecarError(f"source mesh is missing or escapes root: {source_mesh}")
    successful = record.get("successful_views")
    pairs = record.get("pairs")
    if not isinstance(successful, list) or not isinstance(pairs, dict):
        raise MeshSidecarError(f"object pair table is invalid: {object_path}")
    try:
        views = tuple(sorted(int(value) for value in successful))
        pair_views = tuple(sorted(int(value) for value in pairs))
    except (TypeError, ValueError) as exc:
        raise MeshSidecarError(f"object view index is invalid: {object_path}") from exc
    if (
        views != pair_views
        or len(set(views)) != len(views)
        or any(view < 0 or view > 7 for view in views)
    ):
        raise MeshSidecarError(f"successful view/pair mismatch: {object_path}")
    for view in views:
        pair = pairs.get(str(view))
        if not isinstance(pair, Mapping):
            raise MeshSidecarError(f"pair record is invalid: {object_path}: {view}")
        for name in ("crop_sha256", "condition_sha256"):
            value = pair.get(name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise MeshSidecarError(
                    f"pair {name} is invalid: {object_path}: {view}"
                )
        data_root = object_path.parent / "data"
        if not (data_root / f"{view:04d}.webp").is_file() or not (
            data_root / f"{view:04d}.npz"
        ).is_file():
            raise MeshSidecarError(f"pair payload is missing: {object_path}: {view}")
    return record, source_mesh, views


def build_mesh_inventory(
    geometry_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
) -> MeshInventory:
    """Scan and seal the exact room/object/pair/source-mesh expected set."""
    root = Path(geometry_root).expanduser().resolve()
    root_manifest_path = root / "manifest.json"
    run_config_path = root / "run_config.json"
    root_manifest = _read_json(root_manifest_path)
    run_config = _read_json(run_config_path)
    if root_manifest.get("complete") is not True:
        raise MeshSidecarError("geometry root is not complete")
    dataset_value = run_config.get("dataset_root")
    if not isinstance(dataset_value, str) or not dataset_value:
        raise MeshSidecarError("geometry run_config lacks dataset_root")
    dataset_root = Path(dataset_value).expanduser().resolve()
    all_rooms = _room_ids(root)
    if room_ids is None:
        selected = all_rooms
    else:
        requested = tuple(
            sorted(set(room_ids), key=lambda value: value.encode("utf-8"))
        )
        unknown = sorted(set(requested) - set(all_rooms))
        if unknown:
            raise MeshSidecarError(f"unknown requested rooms: {unknown[:3]}")
        selected = requested

    room_digest = hashlib.sha256()
    object_digest = hashlib.sha256()
    pair_digest = hashlib.sha256()
    object_count = 0
    pair_count = 0
    source_mesh_bytes = 0
    train_rooms = 0
    evaluation_rooms = 0
    for scene_id in selected:
        _validate_scene_id(scene_id)
        room_root = root / Path(scene_id)
        room_manifest_path = room_root / "manifest.json"
        room_manifest = _read_json(room_manifest_path)
        split = room_manifest.get("split")
        if room_manifest.get("complete") is not True or split not in (
            "train",
            "evaluation",
        ):
            raise MeshSidecarError(f"room is incomplete or has bad split: {scene_id}")
        train_rooms += split == "train"
        evaluation_rooms += split == "evaluation"
        object_paths = sorted(
            (room_root / "objects").glob("*/object.json"),
            key=lambda path: path.as_posix().encode("utf-8"),
        )
        if int(room_manifest.get("object_count", -1)) != len(object_paths):
            raise MeshSidecarError(f"room object_count mismatch: {scene_id}")
        current_pairs = 0
        room_digest.update(scene_id.encode("utf-8"))
        room_digest.update(b"\x1f")
        room_digest.update(sha256_file(room_manifest_path).encode("ascii"))
        room_digest.update(b"\n")
        for object_path in object_paths:
            record, source_mesh, views = _validate_object_record(
                geometry_root=root,
                dataset_root=dataset_root,
                scene_id=scene_id,
                object_path=object_path,
            )
            object_id = object_path.parent.name
            object_sha = sha256_file(object_path)
            source_size = source_mesh.stat().st_size
            object_digest.update(scene_id.encode("utf-8"))
            object_digest.update(b"\x1f")
            object_digest.update(object_id.encode("utf-8"))
            object_digest.update(b"\x1f")
            object_digest.update(object_sha.encode("ascii"))
            object_digest.update(b"\x1f")
            object_digest.update(str(source_size).encode("ascii"))
            object_digest.update(b"\n")
            for view in views:
                pair = record["pairs"][str(view)]
                pair_digest.update(scene_id.encode("utf-8"))
                pair_digest.update(b"\x1f")
                pair_digest.update(object_id.encode("utf-8"))
                pair_digest.update(b"\x1f")
                pair_digest.update(f"{view:04d}".encode("ascii"))
                pair_digest.update(b"\x1f")
                pair_digest.update(pair["crop_sha256"].encode("ascii"))
                pair_digest.update(b"\x1f")
                pair_digest.update(pair["condition_sha256"].encode("ascii"))
                pair_digest.update(b"\n")
            object_count += 1
            current_pairs += len(views)
            source_mesh_bytes += source_size
        if int(room_manifest.get("pair_count", -1)) != current_pairs:
            raise MeshSidecarError(f"room pair_count mismatch: {scene_id}")
        pair_count += current_pairs

    if room_ids is None:
        for name, actual in (
            ("completed_rooms", len(selected)),
            ("object_count", object_count),
            ("pair_count", pair_count),
        ):
            if int(root_manifest.get(name, -1)) != actual:
                raise MeshSidecarError(f"geometry root {name} mismatch")
    return MeshInventory(
        geometry_root=root,
        dataset_root=dataset_root,
        room_ids=selected,
        room_set_sha256=room_digest.hexdigest(),
        object_set_sha256=object_digest.hexdigest(),
        pair_set_sha256=pair_digest.hexdigest(),
        geometry_manifest_sha256=sha256_file(root_manifest_path),
        geometry_run_config_sha256=sha256_file(run_config_path),
        object_count=object_count,
        pair_count=pair_count,
        train_room_count=train_rooms,
        evaluation_room_count=evaluation_rooms,
        source_mesh_bytes=source_mesh_bytes,
    )


def _decode_world_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, str, bytes]:
    payload = path.read_bytes()
    source_sha = sha256_bytes(payload)
    try:
        import trimesh

        decoded = trimesh.load(
            io.BytesIO(payload),
            file_type="glb",
            force="mesh",
            process=False,
        )
    except Exception as exc:
        raise MeshSidecarError(f"cannot decode source mesh: {path}") from exc
    vertices = np.ascontiguousarray(np.asarray(decoded.vertices), dtype="<f8")
    faces64 = np.asarray(decoded.faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) == 0
        or not np.isfinite(vertices).all()
        or faces64.ndim != 2
        or faces64.shape[1] != 3
        or len(faces64) == 0
        or (faces64 < 0).any()
        or (faces64 >= len(vertices)).any()
        or int(faces64.max()) > np.iinfo(np.int32).max
    ):
        raise MeshSidecarError(f"decoded mesh geometry is invalid: {path}")
    return (
        vertices,
        np.ascontiguousarray(faces64, dtype="<i4"),
        source_sha,
        payload,
    )


def _load_condition_transform(
    condition_path: Path,
    *,
    expected_sha256: str,
) -> tuple[np.ndarray, np.ndarray]:
    payload = condition_path.read_bytes()
    if sha256_bytes(payload) != expected_sha256:
        raise MeshSidecarError(f"condition bytes drifted: {condition_path}")
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            local_to_world = np.asarray(archive["local_to_world"], dtype="<f8")
    except (OSError, ValueError, KeyError) as exc:
        raise MeshSidecarError(f"cannot read condition transform: {condition_path}") from exc
    if (
        local_to_world.shape != (4, 4)
        or not np.isfinite(local_to_world).all()
        or not np.allclose(local_to_world[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    ):
        raise MeshSidecarError(f"invalid local_to_world: {condition_path}")
    try:
        world_to_local = np.linalg.inv(local_to_world)
    except np.linalg.LinAlgError as exc:
        raise MeshSidecarError(f"singular local_to_world: {condition_path}") from exc
    error = float(np.max(np.abs(world_to_local @ local_to_world - np.eye(4))))
    if error > 1e-10:
        raise MeshSidecarError(f"condition transform inverse error {error:.3g}")
    return (
        np.ascontiguousarray(local_to_world, dtype="<f8"),
        np.ascontiguousarray(world_to_local, dtype="<f8"),
    )


def _pair_key(scene_id: str, object_id: str, view_index: int) -> str:
    return PAIR_KEY_SEPARATOR.join((scene_id, object_id, f"{view_index:04d}"))


def _runtime_identity() -> dict[str, Any]:
    import trimesh

    repository_root = Path(__file__).resolve().parents[2]
    source_files = {}
    for relative in (
        "data_toolkit/scene_object_training_pairs/mesh_sidecar.py",
        "data_toolkit/object_level_scene_preprocessing/contracts.py",
        "pixal3d/utils/adaptive_scene_conditioning_contract.py",
        "pixal3d/utils/storage_guard.py",
    ):
        source_files[relative] = sha256_file(repository_root / relative)
    return {
        "schema_version": MESH_SIDECAR_RUN_SCHEMA,
        "source_files": source_files,
        "python": os.sys.version,
        "numpy": str(np.__version__),
        "trimesh": str(trimesh.__version__),
        "decoder": "trimesh-glb-force-mesh-process-false-v1",
        "axis_conversion": "none-mesh-already-world-z-up-v1",
        "array_schema": MESH_SIDECAR_ARRAY_SCHEMA,
    }


def build_run_identity(
    inventory: MeshInventory,
    *,
    run_mode: str,
) -> tuple[dict[str, Any], str]:
    if run_mode not in ("pilot", "full"):
        raise MeshSidecarError("run_mode must be pilot or full")
    identity = {
        "schema_version": MESH_SIDECAR_RUN_SCHEMA,
        "run_mode": run_mode,
        "geometry_root": str(inventory.geometry_root),
        "dataset_root": str(inventory.dataset_root),
        "geometry_manifest_sha256": inventory.geometry_manifest_sha256,
        "geometry_run_config_sha256": inventory.geometry_run_config_sha256,
        "room_set_sha256": inventory.room_set_sha256,
        "object_set_sha256": inventory.object_set_sha256,
        "pair_set_sha256": inventory.pair_set_sha256,
        "room_count": len(inventory.room_ids),
        "object_count": inventory.object_count,
        "pair_count": inventory.pair_count,
        "runtime_identity": _runtime_identity(),
    }
    return identity, sha256_bytes(canonical_json_bytes(identity))


def _prepare_root(
    output_root: Path,
    *,
    run_identity: Mapping[str, Any],
    run_identity_sha256: str,
) -> None:
    if output_root.is_symlink():
        raise MeshSidecarError("mesh sidecar root cannot be a symlink")
    output_root.mkdir(parents=True, exist_ok=True)
    identity_path = output_root / "run_identity.json"
    payload = canonical_json_bytes(
        {
            "run_identity_sha256": run_identity_sha256,
            "identity": dict(run_identity),
        }
    ) + b"\n"
    if identity_path.exists():
        if identity_path.read_bytes() != payload:
            raise MeshSidecarError("output root has another run identity")
    else:
        _write_new(identity_path, payload)


def _object_tensor_schema(pair_count: int, vertex_count: int, face_count: int) -> dict[str, Any]:
    return {
        "vertices_world": {"shape": [vertex_count, 3], "dtype": "float64"},
        "faces": {"shape": [face_count, 3], "dtype": "int32"},
        "view_indices": {"shape": [pair_count], "dtype": "uint8"},
        "local_to_world": {"shape": [pair_count, 4, 4], "dtype": "float64"},
        "world_to_local": {"shape": [pair_count, 4, 4], "dtype": "float64"},
    }


def _validate_npz_schema(path: Path, schema: Mapping[str, Any]) -> None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(schema):
                raise MeshSidecarError("mesh NPZ key set differs from schema")
            for name, expected in schema.items():
                value = np.asarray(archive[name])
                if list(value.shape) != expected["shape"] or value.dtype.name != expected["dtype"]:
                    raise MeshSidecarError(f"mesh NPZ header mismatch: {name}")
    except MeshSidecarError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise MeshSidecarError(f"cannot inspect mesh NPZ: {path}") from exc


def _load_and_validate_object_payload(
    path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Validate real arrays and their per-view affine digests, then return them."""
    schema = manifest.get("tensor_schema")
    if not isinstance(schema, Mapping):
        raise MeshSidecarError("mesh object tensor schema is invalid")
    _validate_npz_schema(path, schema)
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {
                name: np.ascontiguousarray(np.asarray(archive[name]))
                for name in archive.files
            }
    except (OSError, ValueError, KeyError) as exc:
        raise MeshSidecarError(f"cannot load mesh NPZ: {path}") from exc
    vertices = arrays["vertices_world"]
    faces = arrays["faces"]
    views = arrays["view_indices"]
    local_to_world = arrays["local_to_world"]
    world_to_local = arrays["world_to_local"]
    if (
        len(vertices) != int(manifest.get("vertex_count", -1))
        or len(faces) != int(manifest.get("face_count", -1))
        or not np.isfinite(vertices).all()
        or (faces < 0).any()
        or (faces >= len(vertices)).any()
    ):
        raise MeshSidecarError("mesh object geometry arrays are invalid")
    rows = manifest.get("pairs")
    if not isinstance(rows, list) or len(rows) != len(views):
        raise MeshSidecarError("mesh object payload pair count mismatch")
    for row_index, row in enumerate(rows):
        if (
            not isinstance(row, Mapping)
            or row.get("row_index") != row_index
            or row.get("view_index") != int(views[row_index])
            or row.get("local_to_world_sha256")
            != _array_sha256(local_to_world[row_index])
            or row.get("world_to_local_sha256")
            != _array_sha256(world_to_local[row_index])
        ):
            raise MeshSidecarError("mesh object affine row/hash mismatch")
        inverse_error = float(
            np.max(
                np.abs(
                    world_to_local[row_index]
                    @ local_to_world[row_index]
                    - np.eye(4)
                )
            )
        )
        if inverse_error > 1e-10:
            raise MeshSidecarError("mesh object affine inverse drift")
    return arrays


def _process_object(
    *,
    geometry_root: Path,
    dataset_root: Path,
    scene_id: str,
    split: str,
    object_path: Path,
    destination: Path,
    run_identity_sha256: str,
) -> dict[str, Any]:
    record, source_mesh, views = _validate_object_record(
        geometry_root=geometry_root,
        dataset_root=dataset_root,
        scene_id=scene_id,
        object_path=object_path,
    )
    object_id = object_path.parent.name
    vertices, faces, source_sha, source_payload = _decode_world_mesh(source_mesh)
    local_to_world_rows: list[np.ndarray] = []
    world_to_local_rows: list[np.ndarray] = []
    pair_rows: list[dict[str, Any]] = []
    for row_index, view in enumerate(views):
        pair = record["pairs"][str(view)]
        data_root = object_path.parent / "data"
        condition_path = data_root / f"{view:04d}.npz"
        crop_path = data_root / f"{view:04d}.webp"
        if sha256_file(crop_path) != pair["crop_sha256"]:
            raise MeshSidecarError(f"crop bytes drifted: {crop_path}")
        local_to_world, world_to_local = _load_condition_transform(
            condition_path,
            expected_sha256=pair["condition_sha256"],
        )
        containment = pair.get("target_containment")
        if (
            not isinstance(containment, Mapping)
            or int(containment.get("vertex_count", -1)) != len(vertices)
            or int(containment.get("outside_count", -1)) != 0
            or float(containment.get("max_abs_local", 1.0)) > 0.50001
        ):
            raise MeshSidecarError(
                f"geometry containment receipt is incompatible: {scene_id}/{object_id}/{view}"
            )
        local_to_world_rows.append(local_to_world)
        world_to_local_rows.append(world_to_local)
        pair_rows.append(
            {
                "pair_key": _pair_key(scene_id, object_id, view),
                "row_index": row_index,
                "view_index": view,
                "split": split,
                "geometry_crop_sha256": pair["crop_sha256"],
                "geometry_condition_sha256": pair["condition_sha256"],
                "local_to_world_sha256": _array_sha256(local_to_world),
                "world_to_local_sha256": _array_sha256(world_to_local),
                "target_containment": dict(containment),
            }
        )
    pair_count = len(views)
    arrays = {
        "vertices_world": vertices,
        "faces": faces,
        "view_indices": np.asarray(views, dtype=np.uint8),
        "local_to_world": (
            np.stack(local_to_world_rows).astype("<f8", copy=False)
            if local_to_world_rows
            else np.empty((0, 4, 4), dtype="<f8")
        ),
        "world_to_local": (
            np.stack(world_to_local_rows).astype("<f8", copy=False)
            if world_to_local_rows
            else np.empty((0, 4, 4), dtype="<f8")
        ),
    }
    source_copy_path = destination / "mesh_source.glb"
    _write_new(source_copy_path, source_payload)
    if sha256_file(source_copy_path) != source_sha:
        raise MeshSidecarError(f"source mesh copy SHA mismatch: {source_copy_path}")

    payload = deterministic_npz_bytes(arrays)
    mesh_path = destination / "mesh_r16.npz"
    _write_new(mesh_path, payload)
    schema = _object_tensor_schema(pair_count, len(vertices), len(faces))
    manifest = {
        "schema_version": MESH_SIDECAR_OBJECT_SCHEMA,
        "complete": True,
        "run_identity_sha256": run_identity_sha256,
        "scene_id": scene_id,
        "object_id": object_id,
        "split": split,
        "instance_label": int(record["instance_label"]),
        "geometry_object_json_sha256": sha256_file(object_path),
        "source_mesh_path": str(source_mesh),
        "source_mesh_sha256": source_sha,
        "source_mesh_size_bytes": len(source_payload),
        "source_mesh_copy": "mesh_source.glb",
        "source_mesh_copy_sha256": source_sha,
        "mesh_payload_sha256": sha256_bytes(payload),
        "mesh_payload_size_bytes": len(payload),
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "pair_count": pair_count,
        "tensor_schema": schema,
        "pairs": pair_rows,
        "representation": (
            "byte-exact source GLB plus vertices_world and exact per-view "
            "world_to_local; loader returns the materialized camera-aligned "
            "R16-local mesh"
        ),
    }
    _write_json_new(destination / "manifest.json", manifest)
    _load_and_validate_object_payload(mesh_path, manifest)
    return {
        "object_id": object_id,
        "pair_count": pair_count,
        "manifest_sha256": sha256_file(destination / "manifest.json"),
        "mesh_payload_sha256": manifest["mesh_payload_sha256"],
        "source_mesh_copy_sha256": source_sha,
        "output_bytes": _directory_size(destination),
    }


def _validate_room(
    room_root: Path,
    *,
    geometry_root: Path,
    dataset_root: Path,
    scene_id: str,
    run_identity_sha256: str,
) -> str:
    manifest_path = room_root / "manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema_version") != MESH_SIDECAR_ROOM_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("scene_id") != scene_id
        or manifest.get("run_identity_sha256") != run_identity_sha256
    ):
        raise MeshSidecarError(f"mesh room manifest mismatch: {scene_id}")
    geometry_room = geometry_root / Path(scene_id)
    geometry_manifest = _read_json(geometry_room / "manifest.json")
    if manifest.get("geometry_room_manifest_sha256") != sha256_file(
        geometry_room / "manifest.json"
    ):
        raise MeshSidecarError(f"geometry room manifest drift: {scene_id}")
    object_paths = sorted(
        (geometry_room / "objects").glob("*/object.json"),
        key=lambda path: path.as_posix().encode("utf-8"),
    )
    rows = manifest.get("objects")
    if not isinstance(rows, list) or [row.get("object_id") for row in rows] != [
        path.parent.name for path in object_paths
    ]:
        raise MeshSidecarError(f"mesh room object set drift: {scene_id}")
    pair_count = 0
    for object_path, row in zip(object_paths, rows):
        record, source_mesh, views = _validate_object_record(
            geometry_root=geometry_root,
            dataset_root=dataset_root,
            scene_id=scene_id,
            object_path=object_path,
        )
        object_root = room_root / "objects" / object_path.parent.name
        object_manifest_path = object_root / "manifest.json"
        object_manifest = _read_json(object_manifest_path)
        if sha256_file(object_manifest_path) != row.get("manifest_sha256"):
            raise MeshSidecarError(f"mesh object manifest SHA drift: {object_path}")
        if (
            object_manifest.get("run_identity_sha256") != run_identity_sha256
            or object_manifest.get("geometry_object_json_sha256")
            != sha256_file(object_path)
            or object_manifest.get("source_mesh_sha256") != sha256_file(source_mesh)
            or object_manifest.get("source_mesh_size_bytes") != source_mesh.stat().st_size
            or object_manifest.get("source_mesh_copy") != "mesh_source.glb"
            or object_manifest.get("source_mesh_copy_sha256")
            != object_manifest.get("source_mesh_sha256")
            or object_manifest.get("pair_count") != len(views)
        ):
            raise MeshSidecarError(f"mesh object identity drift: {object_path}")
        source_copy_path = object_root / "mesh_source.glb"
        if (
            not source_copy_path.is_file()
            or source_copy_path.is_symlink()
            or source_copy_path.stat().st_size
            != object_manifest.get("source_mesh_size_bytes")
            or sha256_file(source_copy_path)
            != object_manifest.get("source_mesh_copy_sha256")
        ):
            raise MeshSidecarError(f"mesh source copy drift: {object_path}")
        mesh_path = object_root / "mesh_r16.npz"
        if sha256_file(mesh_path) != object_manifest.get("mesh_payload_sha256"):
            raise MeshSidecarError(f"mesh object payload SHA drift: {object_path}")
        _load_and_validate_object_payload(mesh_path, object_manifest)
        pair_rows = object_manifest.get("pairs")
        if not isinstance(pair_rows, list) or [r.get("view_index") for r in pair_rows] != list(views):
            raise MeshSidecarError(f"mesh object pair rows drift: {object_path}")
        for view, pair_row in zip(views, pair_rows):
            geometry_pair = record["pairs"][str(view)]
            if (
                pair_row.get("geometry_crop_sha256") != geometry_pair["crop_sha256"]
                or pair_row.get("geometry_condition_sha256")
                != geometry_pair["condition_sha256"]
            ):
                raise MeshSidecarError(f"mesh pair join drift: {object_path}: {view}")
        pair_count += len(views)
    if (
        manifest.get("object_count") != len(object_paths)
        or manifest.get("pair_count") != pair_count
        or int(geometry_manifest.get("object_count", -1)) != len(object_paths)
        or int(geometry_manifest.get("pair_count", -1)) != pair_count
    ):
        raise MeshSidecarError(f"mesh room aggregate drift: {scene_id}")
    return sha256_file(manifest_path)


def publish_mesh_room(
    *,
    geometry_root: Path,
    dataset_root: Path,
    output_root: Path,
    scene_id: str,
    run_identity_sha256: str,
    min_free_space_gib: float,
) -> MeshRoomResult:
    """Publish one immutable room or strictly validate its existing output."""
    started = time.perf_counter()
    _validate_scene_id(scene_id)
    final_root = output_root / Path(scene_id)
    geometry_room = geometry_root / Path(scene_id)
    geometry_manifest_path = geometry_room / "manifest.json"
    geometry_manifest = _read_json(geometry_manifest_path)
    if final_root.exists() or final_root.is_symlink():
        manifest_sha = _validate_room(
            final_root,
            geometry_root=geometry_root,
            dataset_root=dataset_root,
            scene_id=scene_id,
            run_identity_sha256=run_identity_sha256,
        )
        return MeshRoomResult(
            scene_id,
            int(geometry_manifest["object_count"]),
            int(geometry_manifest["pair_count"]),
            _directory_size(final_root),
            time.perf_counter() - started,
            "resume-validated",
            manifest_sha,
        )
    object_paths = sorted(
        (geometry_room / "objects").glob("*/object.json"),
        key=lambda path: path.as_posix().encode("utf-8"),
    )
    source_bytes = 0
    for object_path in object_paths:
        record = _read_json(object_path)
        source_bytes += (dataset_root / str(record["source_mesh"])).stat().st_size
    ensure_min_free_space(
        output_root,
        estimated_write_bytes=4 * source_bytes + 64 * 1024 ** 2,
        min_free_space_gib=min_free_space_gib,
    )
    staging_root = output_root / "._staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="mesh-room-", dir=staging_root))
    try:
        object_rows = []
        pair_count = 0
        for object_path in object_paths:
            object_id = object_path.parent.name
            result = _process_object(
                geometry_root=geometry_root,
                dataset_root=dataset_root,
                scene_id=scene_id,
                split=str(geometry_manifest["split"]),
                object_path=object_path,
                destination=stage / "objects" / object_id,
                run_identity_sha256=run_identity_sha256,
            )
            object_rows.append(result)
            pair_count += int(result["pair_count"])
            ensure_min_free_space(output_root, min_free_space_gib=min_free_space_gib)
        if (
            int(geometry_manifest.get("object_count", -1)) != len(object_rows)
            or int(geometry_manifest.get("pair_count", -1)) != pair_count
        ):
            raise MeshSidecarError(f"room aggregate mismatch: {scene_id}")
        manifest = {
            "schema_version": MESH_SIDECAR_ROOM_SCHEMA,
            "complete": True,
            "run_identity_sha256": run_identity_sha256,
            "scene_id": scene_id,
            "split": geometry_manifest["split"],
            "geometry_room_manifest_sha256": sha256_file(geometry_manifest_path),
            "object_count": len(object_rows),
            "pair_count": pair_count,
            "objects": object_rows,
        }
        _write_json_new(stage / "manifest.json", manifest)
        final_root.parent.mkdir(parents=True, exist_ok=True)
        if final_root.exists() or final_root.is_symlink():
            raise MeshSidecarError(f"foreign room path appeared: {final_root}")
        os.replace(stage, final_root)
        manifest_sha = _validate_room(
            final_root,
            geometry_root=geometry_root,
            dataset_root=dataset_root,
            scene_id=scene_id,
            run_identity_sha256=run_identity_sha256,
        )
        return MeshRoomResult(
            scene_id,
            len(object_rows),
            pair_count,
            _directory_size(final_root),
            time.perf_counter() - started,
            "completed",
            manifest_sha,
        )
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


class R16MeshSidecar:
    """Fail-closed loader that materializes one synchronized local mesh."""

    def __init__(
        self,
        object_root: str | Path,
        *,
        expected_run_identity_sha256: str,
        verify_payload_sha256: bool = True,
    ) -> None:
        self.object_root = Path(object_root).expanduser().resolve()
        self.manifest = _read_json(self.object_root / "manifest.json")
        if (
            self.manifest.get("schema_version") != MESH_SIDECAR_OBJECT_SCHEMA
            or self.manifest.get("complete") is not True
            or self.manifest.get("run_identity_sha256")
            != expected_run_identity_sha256
        ):
            raise MeshSidecarError("mesh object sidecar identity mismatch")
        self.mesh_path = self.object_root / "mesh_r16.npz"
        self.source_mesh_path = self.object_root / "mesh_source.glb"
        if (
            not self.source_mesh_path.is_file()
            or self.source_mesh_path.is_symlink()
            or self.source_mesh_path.stat().st_size
            != self.manifest.get("source_mesh_size_bytes")
            or sha256_file(self.source_mesh_path)
            != self.manifest.get("source_mesh_copy_sha256")
        ):
            raise MeshSidecarError("mesh source GLB copy mismatch")
        if verify_payload_sha256 and sha256_file(self.mesh_path) != self.manifest.get(
            "mesh_payload_sha256"
        ):
            raise MeshSidecarError("mesh object payload SHA mismatch")
        arrays = _load_and_validate_object_payload(self.mesh_path, self.manifest)
        rows = self.manifest.get("pairs")
        if not isinstance(rows, list):
            raise MeshSidecarError("mesh object pair table is invalid")
        self._rows = {int(row["view_index"]): row for row in rows}
        if len(self._rows) != len(rows):
            raise MeshSidecarError("mesh object pair table has duplicate views")
        self._vertices_world = arrays["vertices_world"]
        self._faces = arrays["faces"]
        self._view_indices = arrays["view_indices"]
        self._local_to_world = arrays["local_to_world"]
        self._world_to_local = arrays["world_to_local"]

    def load_view(
        self,
        view_index: int,
        *,
        condition_path: str | Path,
        expected_condition_sha256: str,
        crop_path: str | Path | None = None,
        expected_crop_sha256: str | None = None,
    ) -> R16LocalMesh:
        """Return mesh vertices in the same R16 local frame as depth/crop."""
        row = self._rows.get(int(view_index))
        if row is None:
            raise MeshSidecarError("requested view is absent from mesh sidecar")
        if row.get("geometry_condition_sha256") != expected_condition_sha256:
            raise MeshSidecarError("mesh/condition join SHA mismatch")
        if crop_path is not None:
            if row.get("geometry_crop_sha256") != expected_crop_sha256:
                raise MeshSidecarError("mesh/crop join SHA mismatch")
            if sha256_file(crop_path) != expected_crop_sha256:
                raise MeshSidecarError("current crop bytes drifted")
        condition_local_to_world, condition_world_to_local = _load_condition_transform(
            Path(condition_path),
            expected_sha256=expected_condition_sha256,
        )
        row_index = int(row["row_index"])
        if int(self._view_indices[row_index]) != int(view_index):
            raise MeshSidecarError("mesh view row index drift")
        if not np.array_equal(
            self._local_to_world[row_index], condition_local_to_world
        ):
            raise MeshSidecarError("stored local_to_world differs from condition")
        if not np.allclose(
            self._world_to_local[row_index],
            condition_world_to_local,
            atol=1e-12,
            rtol=0.0,
        ):
            raise MeshSidecarError("stored world_to_local differs from condition")
        homogeneous = np.concatenate(
            [
                self._vertices_world,
                np.ones((len(self._vertices_world), 1), dtype=np.float64),
            ],
            axis=1,
        )
        vertices_local64 = (
            homogeneous @ self._world_to_local[row_index].T
        )[:, :3]
        if not np.isfinite(vertices_local64).all():
            raise MeshSidecarError("materialized local mesh contains NaN or Inf")
        max_abs = float(np.abs(vertices_local64).max())
        expected_max = float(row["target_containment"]["max_abs_local"])
        if max_abs > 0.50001 or abs(max_abs - expected_max) > 1e-10:
            raise MeshSidecarError(
                f"materialized mesh containment drift: {max_abs} vs {expected_max}"
            )
        return R16LocalMesh(
            vertices_local=np.ascontiguousarray(vertices_local64, dtype="<f4"),
            faces=np.ascontiguousarray(self._faces, dtype="<i4"),
            local_to_world=np.ascontiguousarray(
                self._local_to_world[row_index], dtype="<f8"
            ),
            world_to_local=np.ascontiguousarray(
                self._world_to_local[row_index], dtype="<f8"
            ),
        )


def run_mesh_sidecar(
    geometry_root: str | Path,
    output_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
    min_free_space_gib: float = MIN_FREE_SPACE_GIB,
) -> dict[str, Any]:
    started = time.perf_counter()
    inventory = build_mesh_inventory(geometry_root, room_ids=room_ids)
    run_mode = "full" if room_ids is None else "pilot"
    output = Path(output_root).expanduser().resolve()
    manifest_path = output / "manifest.json"
    run_identity, run_identity_sha = build_run_identity(
        inventory, run_mode=run_mode
    )
    if not manifest_path.exists():
        ensure_min_free_space(
            output,
            estimated_write_bytes=inventory.conservative_output_upper_bound_bytes,
            min_free_space_gib=min_free_space_gib,
        )
    _prepare_root(
        output,
        run_identity=run_identity,
        run_identity_sha256=run_identity_sha,
    )
    stop_path = output / "STOP"
    if stop_path.exists():
        raise MeshSidecarError(f"stop marker exists: {stop_path}")
    if manifest_path.exists():
        existing = _read_json(manifest_path)
        if (
            existing.get("complete") is not True
            or existing.get("run_identity_sha256") != run_identity_sha
        ):
            raise MeshSidecarError("existing root manifest identity mismatch")
        expected_fields = {
            "expected_room_count": len(inventory.room_ids),
            "completed_room_count": len(inventory.room_ids),
            "object_count": inventory.object_count,
            "pair_count": inventory.pair_count,
            "train_room_count": inventory.train_room_count,
            "evaluation_room_count": inventory.evaluation_room_count,
            "room_set_sha256": inventory.room_set_sha256,
            "object_set_sha256": inventory.object_set_sha256,
            "pair_set_sha256": inventory.pair_set_sha256,
        }
        for name, expected in expected_fields.items():
            if existing.get(name) != expected:
                raise MeshSidecarError(f"existing root manifest drift: {name}")
        room_rows = existing.get("rooms")
        if not isinstance(room_rows, list) or [
            row.get("scene_id") for row in room_rows
        ] != list(inventory.room_ids):
            raise MeshSidecarError("existing root room set/order drift")
        digest = hashlib.sha256()
        for scene_id, row in zip(inventory.room_ids, room_rows):
            manifest_sha = _validate_room(
                output / Path(scene_id),
                geometry_root=inventory.geometry_root,
                dataset_root=inventory.dataset_root,
                scene_id=scene_id,
                run_identity_sha256=run_identity_sha,
            )
            if row.get("manifest_sha256") != manifest_sha:
                raise MeshSidecarError(f"existing room manifest SHA drift: {scene_id}")
            digest.update(scene_id.encode("utf-8"))
            digest.update(b"\x1f")
            digest.update(manifest_sha.encode("ascii"))
            digest.update(b"\n")
        if existing.get("room_manifest_digest_aggregate_sha256") != digest.hexdigest():
            raise MeshSidecarError("existing root room-manifest aggregate drift")
        return existing

    results: list[MeshRoomResult] = []
    try:
        for scene_id in inventory.room_ids:
            if stop_path.exists():
                raise MeshSidecarError("stop requested")
            result = publish_mesh_room(
                geometry_root=inventory.geometry_root,
                dataset_root=inventory.dataset_root,
                output_root=output,
                scene_id=scene_id,
                run_identity_sha256=run_identity_sha,
                min_free_space_gib=min_free_space_gib,
            )
            results.append(result)
            _atomic_json(
                output / "progress.json",
                {
                    "schema_version": MESH_SIDECAR_RUN_SCHEMA,
                    "run_identity_sha256": run_identity_sha,
                    "completed_room_count": len(results),
                    "expected_room_count": len(inventory.room_ids),
                    "object_count": sum(row.object_count for row in results),
                    "pair_count": sum(row.pair_count for row in results),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
    except Exception:
        stop_path.touch(exist_ok=True)
        raise
    if (
        sum(row.object_count for row in results) != inventory.object_count
        or sum(row.pair_count for row in results) != inventory.pair_count
    ):
        raise MeshSidecarError("completed mesh aggregate differs from inventory")
    room_manifest_digest = hashlib.sha256()
    for row in results:
        room_manifest_digest.update(row.scene_id.encode("utf-8"))
        room_manifest_digest.update(b"\x1f")
        room_manifest_digest.update(row.manifest_sha256.encode("ascii"))
        room_manifest_digest.update(b"\n")
    root_manifest = {
        "schema_version": MESH_SIDECAR_RUN_SCHEMA,
        "complete": True,
        "run_identity_sha256": run_identity_sha,
        "run_mode": run_mode,
        "geometry_root": str(inventory.geometry_root),
        "dataset_root": str(inventory.dataset_root),
        "expected_room_count": len(inventory.room_ids),
        "completed_room_count": len(results),
        "object_count": inventory.object_count,
        "pair_count": inventory.pair_count,
        "train_room_count": inventory.train_room_count,
        "evaluation_room_count": inventory.evaluation_room_count,
        "room_set_sha256": inventory.room_set_sha256,
        "object_set_sha256": inventory.object_set_sha256,
        "pair_set_sha256": inventory.pair_set_sha256,
        "room_manifest_digest_aggregate_sha256": (
            room_manifest_digest.hexdigest()
        ),
        "source_mesh_bytes": inventory.source_mesh_bytes,
        "conservative_output_upper_bound_bytes": (
            inventory.conservative_output_upper_bound_bytes
        ),
        "output_bytes_before_manifest": _directory_size(output),
        "elapsed_seconds": time.perf_counter() - started,
        "rooms": [row.__dict__ for row in results],
    }
    _write_json_new(manifest_path, root_manifest)
    return root_manifest


__all__ = [
    "MESH_SIDECAR_ARRAY_SCHEMA",
    "MESH_SIDECAR_OBJECT_SCHEMA",
    "MESH_SIDECAR_ROOM_SCHEMA",
    "MESH_SIDECAR_RUN_SCHEMA",
    "MeshInventory",
    "MeshRoomResult",
    "MeshSidecarError",
    "R16LocalMesh",
    "R16MeshSidecar",
    "build_mesh_inventory",
    "build_run_identity",
    "publish_mesh_room",
    "run_mesh_sidecar",
    "sha256_file",
]
