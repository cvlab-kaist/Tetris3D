"""Small authenticated room-level object-bottom index.

Only object IDs and world-space minimum Z values are loaded during training;
raw GLBs are inspected once by the offline builder.  This is the sole new
dataset sidecar required by exact-depth/floor V1.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any, Iterable, Mapping


OBJECT_BOTTOM_ROOT_SCHEMA = "pixal3d-3dfront-object-bottom-root-v1"
OBJECT_BOTTOM_ROOM_SCHEMA = "pixal3d-3dfront-object-bottom-room-v1"
OBJECT_BOTTOM_RECORD_SCHEMA = "pixal3d-3dfront-object-bottom-record-v1"


class ObjectBottomIndexError(RuntimeError):
    """Raised when the room index or a source mesh differs from its receipt."""


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_scene_id(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or "\0" in value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ObjectBottomIndexError(f"unsafe scene id: {value!r}")
    return value


def _safe_object_id(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or "\0" in value
        or path.is_absolute()
        or len(path.parts) != 1
        or path.parts[0] in {".", ".."}
    ):
        raise ObjectBottomIndexError(f"unsafe object id: {value!r}")
    return value


def _atomic_publish(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class RoomObjectBottoms:
    """Resolved room inventory in renderer world coordinates."""

    scene_id: str
    object_min_world_z: Mapping[str, float]

    def context_floor(self, target_object_id: str) -> float | None:
        values = [
            float(value)
            for object_id, value in self.object_min_world_z.items()
            if object_id != target_object_id
        ]
        return min(values) if values else None


class ObjectBottomIndex:
    """Lazy SHA-verified reader for room-level object-bottom files."""

    def __init__(
        self,
        root: str | Path,
        *,
        raw_root: str | Path,
        expected_manifest_sha256: str,
        allow_raw_root_relocation: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve(strict=True)
        self.raw_root = Path(raw_root).expanduser().resolve(strict=True)
        manifest_path = self.root / "manifest.json"
        payload = manifest_path.read_bytes()
        if _sha256_bytes(payload) != expected_manifest_sha256:
            raise ObjectBottomIndexError("object-bottom manifest SHA differs")
        try:
            manifest = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ObjectBottomIndexError("object-bottom manifest cannot decode") from exc
        required = {
            "schema_version",
            "complete",
            "raw_root",
            "records_filename",
            "records_sha256",
            "room_count",
            "object_count",
        }
        if (
            not isinstance(manifest, dict)
            or set(manifest) != required
            or manifest.get("schema_version") != OBJECT_BOTTOM_ROOT_SCHEMA
            or manifest.get("complete") is not True
        ):
            raise ObjectBottomIndexError("object-bottom root schema differs")
        if not isinstance(allow_raw_root_relocation, bool):
            raise TypeError("allow_raw_root_relocation must be bool")
        if (
            not allow_raw_root_relocation
            and Path(str(manifest["raw_root"])).resolve() != self.raw_root
        ):
            raise ObjectBottomIndexError("object-bottom index binds another raw root")
        records_path = self.root / str(manifest["records_filename"])
        records_payload = records_path.read_bytes()
        if _sha256_bytes(records_payload) != manifest["records_sha256"]:
            raise ObjectBottomIndexError("object-bottom records SHA differs")
        records: dict[str, tuple[str, str, int]] = {}
        object_count = 0
        for line_number, line in enumerate(records_payload.splitlines(), start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ObjectBottomIndexError(
                    f"object-bottom record {line_number} cannot decode"
                ) from exc
            if (
                not isinstance(row, dict)
                or set(row)
                != {"schema_version", "scene_id", "relative_path", "sha256", "object_count"}
                or row.get("schema_version") != OBJECT_BOTTOM_RECORD_SCHEMA
            ):
                raise ObjectBottomIndexError("object-bottom record schema differs")
            scene_id = _safe_scene_id(str(row["scene_id"]))
            if scene_id in records:
                raise ObjectBottomIndexError("duplicate room in object-bottom index")
            relative = PurePosixPath(str(row["relative_path"]))
            if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
                raise ObjectBottomIndexError("unsafe object-bottom room path")
            digest = str(row["sha256"])
            try:
                digest_bytes = bytes.fromhex(digest)
            except ValueError as exc:
                raise ObjectBottomIndexError(
                    "object-bottom room SHA is malformed"
                ) from exc
            count = row["object_count"]
            if len(digest_bytes) != 32:
                raise ObjectBottomIndexError("object-bottom room SHA is malformed")
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count <= 0
            ):
                raise ObjectBottomIndexError("object-bottom room count is invalid")
            records[scene_id] = (relative.as_posix(), digest, count)
            object_count += count
        if len(records) != int(manifest["room_count"]) or object_count != int(
            manifest["object_count"]
        ):
            raise ObjectBottomIndexError("object-bottom inventory counts differ")
        self._records = records
        self.manifest_sha256 = expected_manifest_sha256

    @lru_cache(maxsize=128)
    def room(self, scene_id: str) -> RoomObjectBottoms:
        scene_id = _safe_scene_id(scene_id)
        if scene_id not in self._records:
            raise ObjectBottomIndexError(f"room absent from object-bottom index: {scene_id}")
        relative, expected_sha, expected_count = self._records[scene_id]
        path = self.root / relative
        payload = path.read_bytes()
        if _sha256_bytes(payload) != expected_sha:
            raise ObjectBottomIndexError(f"object-bottom room SHA differs: {scene_id}")
        try:
            row = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ObjectBottomIndexError(
                f"object-bottom room cannot decode: {scene_id}"
            ) from exc
        if (
            not isinstance(row, dict)
            or set(row) != {"schema_version", "scene_id", "objects"}
            or row.get("schema_version") != OBJECT_BOTTOM_ROOM_SCHEMA
            or row.get("scene_id") != scene_id
            or not isinstance(row.get("objects"), list)
        ):
            raise ObjectBottomIndexError(f"object-bottom room schema differs: {scene_id}")
        values: dict[str, float] = {}
        for item in row["objects"]:
            required = {
                "object_id",
                "min_world_z",
                "mesh_relative_path",
                "mesh_size_bytes",
                "mesh_sha256",
            }
            if not isinstance(item, dict) or set(item) != required:
                raise ObjectBottomIndexError("object-bottom object schema differs")
            object_id = _safe_object_id(str(item["object_id"]))
            minimum = float(item["min_world_z"])
            if object_id in values or not (-1.0e6 < minimum < 1.0e6):
                raise ObjectBottomIndexError("object-bottom value is invalid")
            mesh_relative = PurePosixPath(str(item["mesh_relative_path"]))
            if mesh_relative.is_absolute() or any(
                part in {"", ".", ".."} for part in mesh_relative.parts
            ):
                raise ObjectBottomIndexError("object-bottom mesh path is unsafe")
            values[object_id] = minimum
        if len(values) != expected_count:
            raise ObjectBottomIndexError(
                f"object-bottom room count differs: {scene_id}"
            )
        return RoomObjectBottoms(scene_id=scene_id, object_min_world_z=values)


def _room_job(arguments: tuple[str, str]) -> tuple[str, bytes, int]:
    raw_root_text, camera_text = arguments
    raw_root = Path(raw_root_text)
    camera_path = Path(camera_text)
    room = camera_path.parent
    scene_id = room.relative_to(raw_root).as_posix()
    try:
        camera = json.loads(camera_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ObjectBottomIndexError(f"camera inventory cannot decode: {scene_id}") from exc
    objects = camera.get("objects_rendered")
    if not isinstance(objects, list) or not objects or any(
        not isinstance(value, str) or not value for value in objects
    ):
        raise ObjectBottomIndexError(f"room object inventory is invalid: {scene_id}")
    if len(set(objects)) != len(objects):
        raise ObjectBottomIndexError(f"room object inventory has duplicates: {scene_id}")
    import trimesh

    rows = []
    for object_id_value in objects:
        object_id = _safe_object_id(object_id_value)
        mesh = room / "objects" / object_id / "mesh.glb"
        if not mesh.is_file() or mesh.stat().st_size <= 0:
            raise ObjectBottomIndexError(f"object mesh is absent: {scene_id}/{object_id}")
        loaded = trimesh.load(mesh, force="scene", process=False)
        bounds = loaded.bounds
        if bounds is None or bounds.shape != (2, 3):
            raise ObjectBottomIndexError(f"object mesh bounds are invalid: {scene_id}/{object_id}")
        minimum = float(bounds[0, 2])
        if not (-1.0e6 < minimum < 1.0e6):
            raise ObjectBottomIndexError(f"object mesh minimum Z is invalid: {scene_id}/{object_id}")
        rows.append(
            {
                "object_id": object_id,
                "min_world_z": minimum,
                "mesh_relative_path": mesh.relative_to(raw_root).as_posix(),
                "mesh_size_bytes": mesh.stat().st_size,
                "mesh_sha256": _file_sha256(mesh),
            }
        )
    payload = _canonical_json(
        {
            "schema_version": OBJECT_BOTTOM_ROOM_SCHEMA,
            "scene_id": scene_id,
            "objects": rows,
        }
    )
    return scene_id, payload, len(rows)


def build_object_bottom_index(
    *,
    raw_root: str | Path,
    output_root: str | Path,
    workers: int,
) -> Mapping[str, Any]:
    """Build a new immutable root; an existing destination is never replaced."""
    raw = Path(raw_root).expanduser().resolve(strict=True)
    destination = Path(output_root).expanduser().resolve(strict=False)
    if destination.exists():
        raise ObjectBottomIndexError(f"output root already exists: {destination}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ObjectBottomIndexError("workers must be positive")
    cameras = sorted(raw.glob("*/*/cameras.json"))
    if not cameras:
        raise ObjectBottomIndexError("raw root has no room cameras")
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    object_count = 0
    try:
        work: Iterable[tuple[str, str]] = (
            (str(raw), str(camera)) for camera in cameras
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for completed, (scene_id, payload, count) in enumerate(
                pool.map(_room_job, work, chunksize=1), start=1
            ):
                relative = PurePosixPath("rooms") / PurePosixPath(scene_id) / "object_bottoms.json"
                _atomic_publish(destination / relative, payload)
                records.append(
                    {
                        "schema_version": OBJECT_BOTTOM_RECORD_SCHEMA,
                        "scene_id": scene_id,
                        "relative_path": relative.as_posix(),
                        "sha256": _sha256_bytes(payload),
                        "object_count": count,
                    }
                )
                object_count += count
                if completed == 1 or completed % 100 == 0 or completed == len(cameras):
                    print(
                        "[OBJECT-BOTTOM-INDEX] "
                        f"rooms={completed:,}/{len(cameras):,} "
                        f"objects={object_count:,}",
                        flush=True,
                    )
        records.sort(key=lambda row: row["scene_id"])
        records_payload = b"".join(_canonical_json(row) for row in records)
        _atomic_publish(destination / "records.jsonl", records_payload)
        manifest = {
            "schema_version": OBJECT_BOTTOM_ROOT_SCHEMA,
            "complete": True,
            "raw_root": str(raw),
            "records_filename": "records.jsonl",
            "records_sha256": _sha256_bytes(records_payload),
            "room_count": len(records),
            "object_count": object_count,
        }
        manifest_payload = _canonical_json(manifest)
        _atomic_publish(destination / "manifest.json", manifest_payload)
    except Exception:
        raise
    return {
        **manifest,
        "manifest_sha256": _sha256_bytes(manifest_payload),
        "output_root": str(destination),
    }


__all__ = [
    "OBJECT_BOTTOM_RECORD_SCHEMA",
    "OBJECT_BOTTOM_ROOM_SCHEMA",
    "OBJECT_BOTTOM_ROOT_SCHEMA",
    "ObjectBottomIndex",
    "ObjectBottomIndexError",
    "RoomObjectBottoms",
    "build_object_bottom_index",
]
