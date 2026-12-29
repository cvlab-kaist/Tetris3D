"""Fail-closed 3D-FRONT exact-depth sidecar training dataset."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np

from data_toolkit.scene_object_training_pairs.exact_depth_3dfront_sidecar import (
    EXACT_DEPTH_3DFRONT_OBJECT_SCHEMA,
    EXACT_DEPTH_3DFRONT_ROOM_SCHEMA,
    EXACT_DEPTH_3DFRONT_ROOT_SCHEMA,
    EXACT_DEPTH_ARRAY_NAMES,
    FLATTEN_ORDER,
    GRID_RESOLUTION,
    SPLAT_POLICY,
)

from ..amodal_robustness_v1.record_index import (
    PinnedRecordIndex,
    PinnedRecordIndexError,
    load_pinned_record_index,
)
from ..exact_depth_floor_v1 import geometry as exact_geometry
from ..exact_depth_floor_v1.datasets import (
    ExactDepthFloorDatasetError,
    ExactDepthFloorFixedGridDataset,
)
from ..exact_depth_floor_v1.geometry import ExactSurfaceField
from ..inference.atomic_io import read_stable_regular_file


EXACT_DEPTH_FLOOR_SIDECAR_DATASET_NAME = (
    "3dfront-fixed-grid-exact-depth-floor-sidecar-v1"
)
EXACT_DEPTH_FLOOR_SIDECAR_RESUME_SCHEMA = (
    "fixed-grid-exact-depth-floor-sidecar-resume-v1"
)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative(value: object, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ExactDepthFloorDatasetError(f"invalid {label}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ExactDepthFloorDatasetError(f"unsafe {label}: {value!r}")
    return path


def _safe_file(root: Path, relative: PurePosixPath, *, label: str) -> Path:
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ExactDepthFloorDatasetError(
                f"{label} contains a symlink component"
            )
    path = root.joinpath(*relative.parts).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ExactDepthFloorDatasetError(f"{label} escapes root") from exc
    if path.is_symlink() or not path.is_file():
        raise ExactDepthFloorDatasetError(f"{label} is not a regular file")
    return path


def _json_snapshot(path: Path, *, label: str) -> tuple[dict[str, Any], str]:
    import json

    snapshot = read_stable_regular_file(path)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExactDepthFloorDatasetError(f"cannot decode {label}") from exc
    if not isinstance(value, dict):
        raise ExactDepthFloorDatasetError(f"{label} is not an object")
    return value, snapshot.sha256


def _decode_exact_field(
    payload: bytes, *, source_visible_pixel_count: int
) -> ExactSurfaceField:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if tuple(sorted(archive.files)) != EXACT_DEPTH_ARRAY_NAMES:
                raise ValueError("array schema differs")
            arrays = {
                name: np.array(archive[name], copy=True, order="C")
                for name in archive.files
            }
    except (OSError, ValueError, KeyError) as exc:
        raise ExactDepthFloorDatasetError(
            "cannot decode exact-depth sidecar NPZ"
        ) from exc
    valid_u8 = arrays["exact_depth_valid_mask"]
    offsets = arrays["surface_offset_cells"]
    rays = arrays["ray_direction_local"]
    points = arrays["surface_point_local"]
    source_ids = arrays["source_pixel_id"]
    count = GRID_RESOLUTION**3
    if (
        valid_u8.dtype != np.uint8
        or valid_u8.shape != (count,)
        or not np.isin(valid_u8, [0, 1]).all()
        or offsets.dtype != np.float32
        or offsets.shape != (count, 3)
        or rays.dtype != np.float32
        or rays.shape != (count, 3)
        or points.dtype != np.float32
        or points.shape != (count, 3)
        or source_ids.dtype != np.int64
        or source_ids.shape != (count,)
        or not np.isfinite(offsets).all()
        or not np.isfinite(rays).all()
        or not np.isfinite(points).all()
    ):
        raise ExactDepthFloorDatasetError("exact-depth sidecar array contract differs")
    valid = valid_u8.astype(np.bool_)
    if (
        np.any(offsets[~valid] != 0)
        or np.any(rays[~valid] != 0)
        or np.any(points[~valid] != 0)
        or np.any(source_ids[~valid] != -1)
        or np.any(source_ids[valid] < 0)
        or np.any(source_ids[valid] >= 768 * 768)
        or np.any(np.abs(offsets[valid]) > 0.500001)
    ):
        raise ExactDepthFloorDatasetError("exact-depth sidecar cell contract differs")
    if valid.any():
        if not np.allclose(
            np.linalg.norm(rays[valid], axis=1),
            1.0,
            rtol=0.0,
            atol=2.0e-6,
        ):
            raise ExactDepthFloorDatasetError("exact-depth sidecar rays are not unit")
        axis = np.linspace(-0.5, 0.5, GRID_RESOLUTION, dtype=np.float64)
        centers = np.stack(
            np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        reconstructed = centers + offsets.astype(np.float64) / float(
            GRID_RESOLUTION - 1
        )
        if not np.allclose(
            reconstructed[valid],
            points[valid].astype(np.float64),
            rtol=0.0,
            atol=2.0e-8,
        ):
            raise ExactDepthFloorDatasetError(
                "exact-depth point/offset reconstruction differs"
            )
    if (
        isinstance(source_visible_pixel_count, bool)
        or not isinstance(source_visible_pixel_count, int)
        or source_visible_pixel_count < 0
    ):
        raise ExactDepthFloorDatasetError(
            "exact-depth source visible count is invalid"
        )
    return ExactSurfaceField(
        depth_valid_mask=np.ascontiguousarray(valid),
        surface_offset_cells=np.ascontiguousarray(offsets),
        ray_direction_local=np.ascontiguousarray(rays),
        source_pixel_id=np.ascontiguousarray(source_ids),
        surface_point_local=np.ascontiguousarray(points),
        source_visible_pixel_count=source_visible_pixel_count,
    )


class ExactDepthFloorSidecarFixedGridDataset(ExactDepthFloorFixedGridDataset):
    """Exact-depth/floor dataset whose physical fields are root-pinned."""

    dataset_name = EXACT_DEPTH_FLOOR_SIDECAR_DATASET_NAME

    def __init__(
        self,
        *args,
        exact_depth_sidecar_root: str | Path,
        expected_exact_depth_sidecar_manifest_sha256: str,
        verify_exact_depth_pair_sha256: bool = True,
        max_cached_exact_rooms: int = 32,
        max_cached_exact_objects: int = 256,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not _is_sha256(expected_exact_depth_sidecar_manifest_sha256):
            raise ValueError(
                "expected exact-depth sidecar manifest SHA must be lowercase"
            )
        if verify_exact_depth_pair_sha256 is not True:
            raise ValueError("root-pinned exact-depth pair verification is required")
        for name, value in (
            ("max_cached_exact_rooms", max_cached_exact_rooms),
            ("max_cached_exact_objects", max_cached_exact_objects),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be positive")
        root = Path(exact_depth_sidecar_root).expanduser()
        if root.is_symlink():
            raise ExactDepthFloorDatasetError("exact-depth root cannot be symlink")
        self.exact_depth_sidecar_root = root.resolve(strict=True)
        manifest, manifest_sha256 = _json_snapshot(
            self.exact_depth_sidecar_root / "manifest.json",
            label="exact-depth root manifest",
        )
        if manifest_sha256 != expected_exact_depth_sidecar_manifest_sha256:
            raise ExactDepthFloorDatasetError(
                "exact-depth root manifest differs from caller pin"
            )
        current_geometry_sha256 = read_stable_regular_file(
            Path(exact_geometry.__file__).resolve()
        ).sha256
        if (
            manifest.get("schema_version") != EXACT_DEPTH_3DFRONT_ROOT_SCHEMA
            or manifest.get("complete") is not True
            or manifest.get("selection_mode") != "all"
            or manifest.get("training_index_manifest_sha256")
            != self._expected["manifest"]
            or manifest.get("training_records_sha256")
            != self.receipt["base_records_sha256"]
            or manifest.get("geometry_manifest_sha256")
            != self.manifest["geometry_manifest_sha256"]
            or Path(str(manifest.get("raw_root", ""))).resolve()
            != self.raw_root
            or Path(str(manifest.get("geometry_root", ""))).resolve()
            != self.geometry_root
            or manifest.get("geometry_source_sha256")
            != current_geometry_sha256
            or manifest.get("grid_resolution") != GRID_RESOLUTION
            or manifest.get("flatten_order") != FLATTEN_ORDER
            or manifest.get("splat_policy") != SPLAT_POLICY
            or manifest.get("pair_count") != self.manifest["record_count"]
        ):
            raise ExactDepthFloorDatasetError(
                "exact-depth root/base/source coordinate identity differs"
            )
        try:
            record_index = load_pinned_record_index(
                self.exact_depth_sidecar_root, manifest
            )
        except PinnedRecordIndexError as exc:
            raise ExactDepthFloorDatasetError(
                "exact-depth root membership index is invalid"
            ) from exc
        if len(record_index.records) != manifest["pair_count"]:
            raise ExactDepthFloorDatasetError("exact-depth membership count differs")
        rooms = manifest.get("rooms")
        if not isinstance(rooms, list) or len(rooms) != manifest.get("room_count"):
            raise ExactDepthFloorDatasetError("exact-depth room inventory differs")
        room_references: dict[str, dict[str, Any]] = {}
        for room in rooms:
            if (
                not isinstance(room, dict)
                or not isinstance(room.get("scene_id"), str)
                or not _is_sha256(room.get("manifest_sha256"))
                or room["scene_id"] in room_references
            ):
                raise ExactDepthFloorDatasetError(
                    "exact-depth room reference is invalid or duplicate"
                )
            _safe_relative(room["scene_id"], label="exact-depth scene id")
            room_references[room["scene_id"]] = dict(room)
        self.exact_depth_sidecar_manifest = manifest
        self.exact_depth_sidecar_manifest_sha256 = manifest_sha256
        self.exact_depth_record_index: PinnedRecordIndex = record_index
        self._exact_room_references = room_references
        self.max_cached_exact_rooms = max_cached_exact_rooms
        self.max_cached_exact_objects = max_cached_exact_objects
        self._exact_room_cache: OrderedDict[str, dict[str, dict[str, Any]]] = (
            OrderedDict()
        )
        self._exact_object_cache: OrderedDict[
            str, tuple[dict[int, dict[str, Any]], PurePosixPath]
        ] = OrderedDict()
        self.header = {
            **self.header,
            "exact_depth_sidecar_manifest_sha256": manifest_sha256,
            "exact_depth_record_index_sha256": record_index.index_sha256,
        }

    def __getstate__(self):
        state = super().__getstate__()
        state["_exact_room_cache"] = OrderedDict()
        state["_exact_object_cache"] = OrderedDict()
        return state

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": EXACT_DEPTH_FLOOR_SIDECAR_RESUME_SCHEMA,
            "parent": super().resume_identity,
            "exact_depth_sidecar_manifest_sha256": (
                self.exact_depth_sidecar_manifest_sha256
            ),
            "exact_depth_record_index_sha256": (
                self.exact_depth_record_index.index_sha256
            ),
            "sidecar_schema_version": EXACT_DEPTH_3DFRONT_ROOT_SCHEMA,
        }

    def _room_objects(self, scene_id: str) -> dict[str, dict[str, Any]]:
        cached = self._exact_room_cache.pop(scene_id, None)
        if cached is not None:
            self._exact_room_cache[scene_id] = cached
            return cached
        reference = self._exact_room_references.get(scene_id)
        if reference is None:
            raise ExactDepthFloorDatasetError("pair room is absent from sidecar")
        scene = _safe_relative(scene_id, label="exact-depth scene id")
        room_path = _safe_file(
            self.exact_depth_sidecar_root,
            scene.joinpath("manifest.json"),
            label="exact-depth room manifest",
        )
        room, observed_sha256 = _json_snapshot(
            room_path, label="exact-depth room manifest"
        )
        objects = room.get("objects")
        if (
            observed_sha256 != reference["manifest_sha256"]
            or room.get("schema_version") != EXACT_DEPTH_3DFRONT_ROOM_SCHEMA
            or room.get("complete") is not True
            or room.get("scene_id") != scene_id
            or not isinstance(objects, list)
            or room.get("object_count") != len(objects)
            or room.get("pair_count") != reference.get("pair_count")
        ):
            raise ExactDepthFloorDatasetError("exact-depth room manifest differs")
        result: dict[str, dict[str, Any]] = {}
        for row in objects:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("object_id"), str)
                or "/" in row["object_id"]
                or not _is_sha256(row.get("manifest_sha256"))
                or row["object_id"] in result
            ):
                raise ExactDepthFloorDatasetError(
                    "exact-depth object inventory differs"
                )
            result[row["object_id"]] = dict(row)
        self._exact_room_cache[scene_id] = result
        while len(self._exact_room_cache) > self.max_cached_exact_rooms:
            self._exact_room_cache.popitem(last=False)
        return result

    def _object_pairs(
        self, record: Mapping[str, Any]
    ) -> tuple[dict[int, dict[str, Any]], PurePosixPath]:
        scene_id = str(record["scene_id"])
        object_id = str(record["object_id"])
        key = f"{scene_id}\x1f{object_id}"
        cached = self._exact_object_cache.pop(key, None)
        if cached is not None:
            self._exact_object_cache[key] = cached
            return cached
        object_reference = self._room_objects(scene_id).get(object_id)
        if object_reference is None:
            raise ExactDepthFloorDatasetError("pair object is absent from sidecar")
        scene = _safe_relative(scene_id, label="exact-depth scene id")
        object_relative = scene.joinpath("objects", object_id)
        object_path = _safe_file(
            self.exact_depth_sidecar_root,
            object_relative.joinpath("manifest.json"),
            label="exact-depth object manifest",
        )
        object_manifest, observed_sha256 = _json_snapshot(
            object_path, label="exact-depth object manifest"
        )
        rows = object_manifest.get("pairs")
        if (
            observed_sha256 != object_reference["manifest_sha256"]
            or object_manifest.get("schema_version")
            != EXACT_DEPTH_3DFRONT_OBJECT_SCHEMA
            or object_manifest.get("complete") is not True
            or object_manifest.get("scene_id") != scene_id
            or object_manifest.get("object_id") != object_id
            or not isinstance(rows, list)
            or object_manifest.get("pair_count") != len(rows)
            or len(rows) != object_reference.get("pair_count")
        ):
            raise ExactDepthFloorDatasetError("exact-depth object manifest differs")
        pairs: dict[int, dict[str, Any]] = {}
        for row in rows:
            view = row.get("view_index") if isinstance(row, dict) else None
            if (
                isinstance(view, bool)
                or not isinstance(view, int)
                or view in pairs
            ):
                raise ExactDepthFloorDatasetError(
                    "exact-depth pair inventory is invalid or duplicate"
                )
            pairs[view] = dict(row)
        result = (pairs, object_relative)
        self._exact_object_cache[key] = result
        while len(self._exact_object_cache) > self.max_cached_exact_objects:
            self._exact_object_cache.popitem(last=False)
        return result

    def _cached_exact_surface_field(
        self,
        *,
        record: Mapping[str, Any],
        visible_mask: np.ndarray,
        local_to_world: np.ndarray,
    ) -> tuple[ExactSurfaceField, dict[str, Any]]:
        pairs, object_relative = self._object_pairs(record)
        view = int(record["view_index"])
        pair = pairs.get(view)
        if (
            pair is None
            or pair.get("pair_key") != record["pair_key"]
            or pair.get("grid_resolution") != GRID_RESOLUTION
            or pair.get("flatten_order") != FLATTEN_ORDER
            or pair.get("splat_policy") != SPLAT_POLICY
            or pair.get("source_condition_sha256")
            != record["condition_sha256"]
            or pair.get("target_instance_pixel_count")
            != int(visible_mask.sum())
            or not _is_sha256(pair.get("npz_sha256"))
            or not isinstance(pair.get("npz_size_bytes"), int)
        ):
            raise ExactDepthFloorDatasetError("exact-depth pair metadata differs")
        transform_sha256 = hashlib.sha256(
            np.ascontiguousarray(local_to_world).tobytes(order="C")
        ).hexdigest()
        if pair.get("source_local_to_world_sha256") != transform_sha256:
            raise ExactDepthFloorDatasetError(
                "exact-depth sidecar canonical transform differs"
            )
        relative = object_relative.joinpath(str(pair["npz_path"]))
        try:
            expected_sha256 = self.exact_depth_record_index.expected_sha256(
                relative.as_posix()
            )
        except PinnedRecordIndexError as exc:
            raise ExactDepthFloorDatasetError(
                "exact-depth pair is absent from root membership"
            ) from exc
        if expected_sha256 != pair["npz_sha256"]:
            raise ExactDepthFloorDatasetError(
                "object manifest differs from root membership"
            )
        path = _safe_file(
            self.exact_depth_sidecar_root,
            relative,
            label="exact-depth pair NPZ",
        )
        snapshot = read_stable_regular_file(path)
        if (
            snapshot.sha256 != expected_sha256
            or snapshot.size_bytes != pair["npz_size_bytes"]
        ):
            raise ExactDepthFloorDatasetError(
                "exact-depth pair bytes differ from root membership"
            )
        field = _decode_exact_field(
            snapshot.payload,
            source_visible_pixel_count=int(pair["source_visible_pixel_count"]),
        )
        if int(field.depth_valid_mask.sum()) != pair.get("valid_cell_count"):
            raise ExactDepthFloorDatasetError("exact-depth valid-cell count differs")
        return field, pair

    def _resolve_exact_surface_field(
        self,
        *,
        record: Mapping[str, Any],
        visible_mask: np.ndarray,
        local_to_world: np.ndarray,
        include_debug: bool,
    ) -> tuple[ExactSurfaceField, dict[str, Any]]:
        synthetic = self._last_synthetic_result
        if synthetic is not None and synthetic.accepted:
            field, audit = super()._resolve_exact_surface_field(
                record=record,
                visible_mask=visible_mask,
                local_to_world=local_to_world,
                include_debug=include_debug,
            )
            audit["field_source"] = "runtime-synthetic-effective-visible-resplat"
            return field, audit
        field, pair = self._cached_exact_surface_field(
            record=record,
            visible_mask=visible_mask,
            local_to_world=local_to_world,
        )
        if include_debug:
            intrinsics, cam2world, scene_depth = self._scene_camera_depth(record)
        else:
            intrinsics = cam2world = scene_depth = None
        return field, {
            "field_source": "root-pinned-physical-visibility-sidecar",
            "scene_depth": scene_depth,
            "intrinsics": intrinsics,
            "cam2world": cam2world,
            "sidecar_pair_metadata": pair,
        }


__all__ = [
    "EXACT_DEPTH_FLOOR_SIDECAR_DATASET_NAME",
    "ExactDepthFloorSidecarFixedGridDataset",
]
