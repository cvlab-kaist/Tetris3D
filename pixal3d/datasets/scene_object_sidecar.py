"""Training dataset over sealed 3D-FRONT geometry/DINO/SS sidecars."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from data_toolkit.scene_object_training_pairs.bulk_preprocess import PAIR_ARRAY_NAMES
from data_toolkit.scene_object_training_pairs.dino_dual_sidecar import (
    DualDinoRoomSidecar,
)
from data_toolkit.scene_object_training_pairs.dino_sidecar import (
    GeometryPairSpec,
    sha256_file,
)
from data_toolkit.scene_object_training_pairs.training_index import (
    RECORDS_FILENAME,
    TRAINING_INDEX_SCHEMA,
    TRAINING_RECORD_SCHEMA,
)


class SceneObjectSidecarDatasetError(RuntimeError):
    """Stable failure for index, pair join, or tensor-contract drift."""


class SceneObjectSidecarDataset(Dataset):
    """Return one camera-aligned R16 object pair without online preprocessing."""

    RESUME_IDENTITY_VERSION = "3dfront-scene-object-sidecar-resume-v1"

    def __init__(
        self,
        root: str | Path,
        *,
        expected_manifest_sha256: str | None = None,
        verify_pair_sha256: bool = False,
        verify_dino_tensor_sha256: bool = False,
        max_cached_rooms: int = 16,
    ) -> None:
        super().__init__()
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        self.manifest_sha256 = sha256_file(manifest_path)
        if (
            expected_manifest_sha256 is not None
            and self.manifest_sha256 != expected_manifest_sha256
        ):
            raise SceneObjectSidecarDatasetError("training index SHA mismatch")
        try:
            self.header = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SceneObjectSidecarDatasetError("cannot read training index") from exc
        if (
            not isinstance(self.header, dict)
            or self.header.get("schema_version") != TRAINING_INDEX_SCHEMA
            or self.header.get("complete") is not True
            or self.header.get("split") != "train"
        ):
            raise SceneObjectSidecarDatasetError("training index is incomplete or foreign")

        self.geometry_root = Path(self.header["geometry_root"]).resolve()
        self.dino_root = Path(self.header["dino_root"]).resolve()
        self.latent_root = Path(self.header["latent_root"]).resolve()
        self.dino_run_identity_sha256 = self.header[
            "dino_run_identity_sha256"
        ]
        for path in (self.geometry_root, self.dino_root, self.latent_root):
            if not path.is_dir():
                raise SceneObjectSidecarDatasetError(f"sidecar root is missing: {path}")

        self.records_path = self.root / self.header.get(
            "records_filename", RECORDS_FILENAME
        )
        self._offsets: list[int] = []
        digest = hashlib.sha256()
        offset = 0
        try:
            with self.records_path.open("rb") as handle:
                for line in handle:
                    if not line.endswith(b"\n"):
                        raise SceneObjectSidecarDatasetError(
                            "training record is not newline terminated"
                        )
                    self._offsets.append(offset)
                    digest.update(line)
                    offset += len(line)
        except OSError as exc:
            raise SceneObjectSidecarDatasetError("cannot scan training records") from exc
        if (
            len(self._offsets) != self.header.get("record_count")
            or digest.hexdigest() != self.header.get("records_sha256")
        ):
            raise SceneObjectSidecarDatasetError("training record set digest mismatch")
        if not self._offsets:
            raise SceneObjectSidecarDatasetError("training index is empty")

        if (
            isinstance(max_cached_rooms, bool)
            or not isinstance(max_cached_rooms, int)
            or max_cached_rooms <= 0
        ):
            raise ValueError("max_cached_rooms must be a positive integer")
        self.verify_pair_sha256 = bool(verify_pair_sha256)
        self.verify_dino_tensor_sha256 = bool(verify_dino_tensor_sha256)
        self.max_cached_rooms = max_cached_rooms
        self._reader_process_id: int | None = None
        self._record_handle = None
        self._room_readers: OrderedDict[str, DualDinoRoomSidecar] = OrderedDict()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_record_handle"] = None
        state["_room_readers"] = OrderedDict()
        state["_reader_process_id"] = None
        return state

    def __len__(self) -> int:
        return len(self._offsets)

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": self.RESUME_IDENTITY_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "records_sha256": self.header["records_sha256"],
            "dataset_length": len(self),
            "prefetch_data": False,
        }

    def _ensure_process_state(self) -> None:
        process_id = os.getpid()
        if self._reader_process_id == process_id and self._record_handle is not None:
            return
        if self._record_handle is not None:
            self._record_handle.close()
        self._record_handle = self.records_path.open("rb")
        self._room_readers = OrderedDict()
        self._reader_process_id = process_id

    def _record(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._ensure_process_state()
        self._record_handle.seek(self._offsets[index])
        try:
            value = json.loads(self._record_handle.readline())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SceneObjectSidecarDatasetError("cannot decode training record") from exc
        if (
            not isinstance(value, dict)
            or value.get("schema_version") != TRAINING_RECORD_SCHEMA
            or value.get("split") != "train"
        ):
            raise SceneObjectSidecarDatasetError("training record schema mismatch")
        return value

    def _dino_reader(self, scene_id: str) -> DualDinoRoomSidecar:
        reader = self._room_readers.pop(scene_id, None)
        if reader is None:
            reader = DualDinoRoomSidecar(
                self.dino_root / scene_id,
                expected_run_identity_sha256=self.dino_run_identity_sha256,
                verify_tensor_sha256=self.verify_dino_tensor_sha256,
            )
        self._room_readers[scene_id] = reader
        while len(self._room_readers) > self.max_cached_rooms:
            self._room_readers.popitem(last=False)
        return reader

    @staticmethod
    def _condition_arrays(path: Path) -> dict[str, np.ndarray]:
        try:
            with np.load(path, allow_pickle=False) as archive:
                if tuple(sorted(archive.files)) != PAIR_ARRAY_NAMES:
                    raise SceneObjectSidecarDatasetError(
                        f"condition array schema mismatch: {path}"
                    )
                return {name: np.asarray(archive[name]).copy() for name in archive.files}
        except (OSError, ValueError) as exc:
            raise SceneObjectSidecarDatasetError(f"cannot read condition: {path}") from exc

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self._record(index)
        scene_id = str(record["scene_id"])
        object_id = str(record["object_id"])
        view_index = int(record["view_index"])
        object_root = self.geometry_root / scene_id / "objects" / object_id
        crop_path = object_root / "data" / f"{view_index:04d}.webp"
        condition_path = object_root / "data" / f"{view_index:04d}.npz"
        latent_path = (
            self.latent_root
            / scene_id
            / "objects"
            / object_id
            / "ss_latent"
            / f"{view_index:04d}.npz"
        )
        pair = GeometryPairSpec(
            pair_key=str(record["pair_key"]),
            scene_id=scene_id,
            object_id=object_id,
            view_index=view_index,
            split="train",
            crop_path=crop_path,
            condition_path=condition_path,
            crop_sha256=str(record["crop_sha256"]),
            condition_sha256=str(record["condition_sha256"]),
        )
        if self.verify_pair_sha256:
            if sha256_file(condition_path) != pair.condition_sha256:
                raise SceneObjectSidecarDatasetError("condition SHA drift")
            if sha256_file(latent_path) != record["latent_sha256"]:
                raise SceneObjectSidecarDatasetError("latent SHA drift")

        dino = self._dino_reader(scene_id).load_scene_training_pair(
            pair,
            split="train",
            verify_geometry_bytes=self.verify_pair_sha256,
        )
        arrays = self._condition_arrays(condition_path)
        try:
            with np.load(latent_path, allow_pickle=False) as archive:
                if set(archive.files) != {"z"}:
                    raise SceneObjectSidecarDatasetError("latent schema mismatch")
                latent = np.asarray(archive["z"])
        except (OSError, ValueError) as exc:
            raise SceneObjectSidecarDatasetError("cannot read SS latent") from exc
        if (
            latent.shape != (8, 16, 16, 16)
            or latent.dtype != np.float32
            or not np.isfinite(latent).all()
        ):
            raise SceneObjectSidecarDatasetError("SS latent tensor contract mismatch")

        expected_dtypes = {
            "feature_queries_ndc": np.dtype("float32"),
            "in_camera_mask": np.dtype("uint8"),
            "sampled_surface_depth": np.dtype("float32"),
            "depth_surface_valid_mask": np.dtype("uint8"),
            "depth_delta_cells": np.dtype("float32"),
            "preoccupied_mask": np.dtype("uint8"),
            "preoccupied_normal_local": np.dtype("float32"),
        }
        if any(arrays[name].dtype != dtype for name, dtype in expected_dtypes.items()):
            raise SceneObjectSidecarDatasetError("cached pair dtype contract mismatch")

        queries = np.asarray(arrays["feature_queries_ndc"], dtype=np.float32)
        in_camera = np.asarray(arrays["in_camera_mask"], dtype=np.uint8).astype(bool)
        sampled_depth = np.asarray(arrays["sampled_surface_depth"], dtype=np.float32)
        depth_support = np.asarray(
            arrays["depth_surface_valid_mask"], dtype=np.uint8
        ).astype(bool)
        depth_delta = np.asarray(arrays["depth_delta_cells"], dtype=np.float32)
        if (
            queries.shape != (4096, 2)
            or in_camera.shape != (4096,)
            or sampled_depth.shape != (4096,)
            or depth_support.shape != (4096,)
            or depth_delta.shape != (4096,)
            or not np.isfinite(queries).all()
            or not np.isfinite(depth_delta).all()
            or not np.array_equal(depth_support, sampled_depth > 0)
        ):
            raise SceneObjectSidecarDatasetError("cached R16 depth/query contract mismatch")

        occupied = np.asarray(arrays["preoccupied_mask"], dtype=np.uint8).astype(bool)
        normal = np.asarray(arrays["preoccupied_normal_local"], dtype=np.float32)
        if occupied.shape != (4096,) or normal.shape != (4096, 3):
            raise SceneObjectSidecarDatasetError("occupancy field shape mismatch")
        if not np.isfinite(normal).all() or np.any(normal[~occupied] != 0):
            raise SceneObjectSidecarDatasetError("occupancy normal contract mismatch")

        return {
            "x_0": torch.from_numpy(latent.copy()),
            "cond": dino.crop_global,
            "cached_scene_patch_q": dino.scene_patch_q,
            "cached_scene_patch_scale": dino.scene_patch_scale,
            "scene_feature_queries_ndc": torch.from_numpy(queries.copy()),
            "scene_in_camera_mask": torch.from_numpy(in_camera.copy()),
            "cached_sampled_depth": torch.from_numpy(sampled_depth.copy()),
            "cached_depth_delta_cells": torch.from_numpy(depth_delta.copy()),
            "cached_depth_support_mask": torch.from_numpy(depth_support.copy()),
            "preoccupied_mask": torch.from_numpy(occupied.reshape(16, 16, 16).copy()),
            "preoccupied_surface_normal": torch.from_numpy(
                normal.reshape(16, 16, 16, 3).copy()
            ),
            "_dataset_name": "3dfront-scene-object-sidecar",
            "_sha256": record["pair_key"],
        }


__all__ = ["SceneObjectSidecarDataset", "SceneObjectSidecarDatasetError"]
