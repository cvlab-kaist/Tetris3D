"""Sealed 3D-FRONT dataset for occluded-amodal Shape-SLat training."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from ..inference.atomic_io import read_stable_regular_file
from ..modules import sparse as sp
from ..modules.slat_surface_field import SurfaceFieldSpec
from ..modules.slat_surface_field.bounded_cache import (
    materialize_bounded_surface_field,
)
from ..utils.data_utils import load_balanced_group_indices
from ..utils.slat_3dfront_training import project_sparse_coords_original_camera
from ..utils.slat_occluded_amodal_contract import (
    JOIN_ROOT_SCHEMA,
    JOIN_ROW_SCHEMA,
    LOGICAL_PERIOD,
    array_payload_sha256,
    build_controlled_image_pair,
    canonical_json_bytes,
    logical_variant,
    make_sample_key,
    resize_dino_input,
    square_crop_affine,
    validate_join_root_record,
    validate_join_row_record,
    warp_variant,
)
from .fixed_grid_occluded_amodal import (
    _camera_contract,
    _decode_amodal_rgba,
    _decode_instance,
    _decode_rgb,
)
from .slat_surface_field_bounded_sidecar import (
    BoundedPairLogicalKey,
    load_bounded_pair_from_scene,
)


class ThreeDFrontSLatOccludedAmodalDatasetError(RuntimeError):
    """Stable fail-closed error; invalid rows are never resampled."""


class _ActiveJoinIndexGuard:
    """Expose the strict native-resume hook expected by the surface trainer."""

    def __init__(self, dataset: "ThreeDFrontSLatOccludedAmodalDataset") -> None:
        self.dataset = dataset

    def validate_current_bytes(self, *, include_sidecars: bool) -> None:
        if include_sidecars is not True:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "native active resume must include joined sidecar closure"
            )
        self.dataset.validate_join_closure()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_digest(value: Any, *, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ThreeDFrontSLatOccludedAmodalDatasetError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            f"{label} is not SHA-256"
        ) from exc
    return text


def _pair_keys_are_strictly_utf8_sorted(pair_keys: tuple[str, ...]) -> bool:
    """Return whether adjacent pair keys are strictly increasing UTF-8 bytes."""

    return all(
        left.encode("utf-8") < right.encode("utf-8")
        for left, right in zip(pair_keys, pair_keys[1:])
    )


def _safe_source(root: Path, relative: str) -> Path:
    value = PurePosixPath(relative)
    if (
        not relative
        or value.is_absolute()
        or value.as_posix() != relative
        or any(part in {"", ".", ".."} for part in value.parts)
    ):
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "join source path is not canonical relative POSIX"
        )
    cursor = root
    for part in value.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "join source path contains a symlink"
            )
    path = cursor.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "join source escaped its root"
        ) from exc
    return path


def _scan_join_rows(
    path: Path,
    *,
    expected_size_bytes: int,
    expected_sha256: str,
    max_tokens: int,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[str, ...],
    tuple[int, ...],
    tuple[str, ...],
]:
    """Validate/index a large NDJSON join without retaining all bytes in RAM."""

    try:
        path_before = os.lstat(path)
    except OSError as exc:
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "cannot stat completed join rows"
        ) from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "completed join rows are not a regular file"
        )
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    offsets: list[tuple[int, int]] = []
    pair_keys: list[str] = []
    physical_loads: list[int] = []
    row_sha256: list[str] = []
    digest = hashlib.sha256()
    cursor = 0
    try:
        descriptor_before = os.fstat(descriptor)
        if not stat.S_ISREG(descriptor_before.st_mode):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "completed join descriptor is not regular"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            for line in handle:
                digest.update(line)
                if not line.endswith(b"\n") or line == b"\n":
                    raise ThreeDFrontSLatOccludedAmodalDatasetError(
                        "join row is not one canonical JSON line"
                    )
                try:
                    row = json.loads(line.decode("utf-8"))
                except Exception as exc:
                    raise ThreeDFrontSLatOccludedAmodalDatasetError(
                        "cannot parse joined row"
                    ) from exc
                if (
                    row.get("schema_version") != JOIN_ROW_SCHEMA
                    or canonical_json_bytes(row) != line
                ):
                    raise ThreeDFrontSLatOccludedAmodalDatasetError(
                        "join row schema/canonical bytes differ"
                    )
                try:
                    validate_join_row_record(row)
                except Exception as exc:
                    raise ThreeDFrontSLatOccludedAmodalDatasetError(
                        "join row literal ABI differs"
                    ) from exc
                key = str(row["pair_key"])
                token_count = int(row["latent"]["coords_shape"][0])
                if token_count <= 0 or token_count > int(max_tokens):
                    raise ThreeDFrontSLatOccludedAmodalDatasetError(
                        "joined latent token count exceeds policy"
                    )
                offsets.append((cursor, len(line)))
                pair_keys.append(key)
                physical_loads.append(token_count)
                row_sha256.append(hashlib.sha256(line).hexdigest())
                cursor += len(line)
        descriptor_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        path_after = os.lstat(path)
    except OSError as exc:
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "completed join rows disappeared while scanning"
        ) from exc

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (
            int(value.st_dev),
            int(value.st_ino),
            int(value.st_size),
            int(value.st_mtime_ns),
        )

    if not (
        identity(path_before)
        == identity(descriptor_before)
        == identity(descriptor_after)
        == identity(path_after)
    ):
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "completed join rows changed while scanning"
        )
    if (
        cursor != int(expected_size_bytes)
        or cursor != int(descriptor_before.st_size)
        or digest.hexdigest() != _validate_digest(
            expected_sha256, label="joined rows"
        )
    ):
        raise ThreeDFrontSLatOccludedAmodalDatasetError(
            "joined rows bytes differ"
        )
    return (
        tuple(offsets),
        tuple(pair_keys),
        tuple(physical_loads),
        tuple(row_sha256),
    )


class ThreeDFrontSLatOccludedAmodalDataset(Dataset):
    """Load the completed metadata join and expose its exact logical stream."""

    requires_exact_unprefetched_resume = True
    allows_strict_native_resume_after_topology_migration = True

    def __init__(
        self,
        join_root: str,
        *,
        expected_join_identity_sha256: str,
        expected_final_runtime_sha256: str,
        expected_semantic_topology_sha256: str,
        final_runtime_expectation_path: str,
        max_tokens: int = 32768,
        normalization: Mapping[str, Any],
        surface_field_control: Mapping[str, Any],
        generic_interaction_type_id: int = 0,
        launch_mode: str = "artifact_test",
    ) -> None:
        super().__init__()
        if launch_mode not in {"artifact_test", "training", "gpu0_smoke"}:
            raise ThreeDFrontSLatOccludedAmodalDatasetError("unknown launch mode")
        if int(generic_interaction_type_id) != 0:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "3D-FRONT active interaction type must be generic 0"
            )
        self.launch_mode = launch_mode
        self.max_tokens = int(max_tokens)
        self.generic_interaction_type_id = 0
        self.join_root = Path(join_root).resolve(strict=True)
        manifest_path = self.join_root / "manifest.json"
        manifest_snapshot = read_stable_regular_file(manifest_path)
        try:
            self.join_manifest = json.loads(
                manifest_snapshot.payload.decode("utf-8")
            )
        except Exception as exc:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "cannot parse completed join manifest"
            ) from exc
        root = self.join_manifest
        try:
            validate_join_root_record(root)
        except Exception as exc:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "completed join root literal ABI differs"
            ) from exc
        identity = _validate_digest(
            root.get("identity_sha256"), label="join identity"
        )
        unsigned = dict(root)
        unsigned.pop("identity_sha256", None)
        if (
            root.get("schema_version") != JOIN_ROOT_SCHEMA
            or root.get("status") != "complete"
            or canonical_json_bytes(root) != manifest_snapshot.payload
            or hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest() != identity
            or identity != expected_join_identity_sha256
            or int(root.get("row_count", -1)) != 120_624
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "completed join manifest identity/count differs"
            )
        self.join_identity_sha256 = identity
        self.final_runtime_expectation_path = Path(
            final_runtime_expectation_path
        ).resolve(strict=True)
        if _sha256_file(self.final_runtime_expectation_path) != (
            expected_final_runtime_sha256
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "final runtime expectation bytes differ"
            )
        self.final_runtime_sha256 = expected_final_runtime_sha256
        self.semantic_topology_sha256 = _validate_digest(
            expected_semantic_topology_sha256,
            label="semantic topology",
        )
        self.source_roots = {
            name: Path(path).resolve(strict=True)
            for name, path in root["source_roots"].items()
        }
        if set(self.source_roots) != {"raw", "geometry", "latent", "surface"}:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "join source root inventory differs"
            )
        rows_meta = root["rows_file"]
        self.rows_path = _safe_source(
            self.join_root, rows_meta["relative_path"]
        )
        if rows_meta["sha256"] != root["ordered_row_sha256"]:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined row manifest digests differ"
            )
        offsets, pair_keys, physical_loads, row_sha256 = _scan_join_rows(
            self.rows_path,
            expected_size_bytes=int(rows_meta["size_bytes"]),
            expected_sha256=str(rows_meta["sha256"]),
            max_tokens=self.max_tokens,
        )
        if (
            len(offsets) != int(root["row_count"])
            or not _pair_keys_are_strictly_utf8_sorted(pair_keys)
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined row count/order/uniqueness differs"
            )
        pair_lf = "".join(f"{key}\n" for key in pair_keys).encode("utf-8")
        if hashlib.sha256(pair_lf).hexdigest() != root[
            "ordered_pair_key_lf_sha256"
        ]:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined pair order digest differs"
            )
        self._row_offsets = offsets
        self._row_sha256 = row_sha256
        self.pair_keys = pair_keys
        self.physical_loads = physical_loads
        self._expected_row_source_artifacts = {
            "eligibility_receipt": root["source_artifacts"]["eligibility"][
                "sha256"
            ],
            "latent_snapshot": root["source_artifacts"]["latent_snapshot"][
                "sha256"
            ],
            "surface_index": root["source_artifacts"]["surface"]["sha256"],
            "geometry_manifest": root["source_artifacts"]["geometry"]["sha256"],
        }
        self.loads = tuple(
            load
            for load in self.physical_loads
            for _ in range(LOGICAL_PERIOD)
        )
        self.mean = torch.tensor(
            normalization["mean"], dtype=torch.float32
        ).reshape(1, 32)
        self.std = torch.tensor(
            normalization["std"], dtype=torch.float32
        ).reshape(1, 32)
        if (
            self.mean.shape != (1, 32)
            or self.std.shape != (1, 32)
            or not bool(torch.isfinite(self.mean).all())
            or not bool((self.std > 0).all())
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "latent normalization differs"
            )
        self.surface_field_spec = SurfaceFieldSpec.from_value(
            surface_field_control,
            nominal_grid_resolution=64,
        )
        self.surface_query_runtime_digest = root["source_artifacts"][
            "surface"
        ].get("query_runtime_identity_digest") if isinstance(
            root["source_artifacts"].get("surface"), Mapping
        ) else None
        surface_index_path = Path(
            root["source_artifacts"]["surface"]["path"]
        ).resolve(strict=True)
        surface_index = json.loads(surface_index_path.read_text(encoding="utf-8"))
        self.surface_query_runtime_digest = surface_index[
            "query_runtime_identity_digest"
        ]
        self.surface_field_dataset_identity = {
            "schema_version": "pixal3d_slat_occluded_amodal_dataset_identity_v1",
            "join_identity_sha256": self.join_identity_sha256,
            "final_runtime_sha256": self.final_runtime_sha256,
            "semantic_topology_sha256": self.semantic_topology_sha256,
            "field_contract_digest": self.surface_field_spec.digest_hex,
            "model_nominal_grid_resolution": 64,
            "model_pe_mode": "rope",
            "dino_projection_grid_resolution": 64,
            "logical_period": LOGICAL_PERIOD,
            "complete_occurrences": 3,
            "partial_occurrences": 7,
        }
        self._last_debug_sample: dict[str, Any] | None = None
        self.surface_field_index = _ActiveJoinIndexGuard(self)

    def validate_join_closure(self) -> None:
        """Re-hash the immutable root closure used by strict native resume."""
        manifest = read_stable_regular_file(self.join_root / "manifest.json")
        if json.loads(manifest.payload.decode("utf-8")) != self.join_manifest:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "completed join manifest changed"
            )
        rows = read_stable_regular_file(self.rows_path)
        rows_meta = self.join_manifest["rows_file"]
        if (
            rows.size_bytes != int(rows_meta["size_bytes"])
            or rows.sha256 != rows_meta["sha256"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "completed join rows changed"
            )
        for label, identity in self.join_manifest["source_artifacts"].items():
            snapshot = read_stable_regular_file(identity["path"])
            if (
                snapshot.size_bytes != int(identity["size_bytes"])
                or snapshot.sha256 != identity["sha256"]
                or snapshot.device != int(identity["st_dev"])
            ):
                raise ThreeDFrontSLatOccludedAmodalDatasetError(
                    f"joined root artifact changed: {label}"
                )
        from ..utils.slat_occluded_amodal_runtime import (
            validate_final_runtime_expectation,
        )

        validate_final_runtime_expectation(
            self.final_runtime_expectation_path,
            expected_file_sha256=self.final_runtime_sha256,
            expected_join_identity_sha256=self.join_identity_sha256,
            expected_semantic_topology_sha256=self.semantic_topology_sha256,
        )

    def validate_before_model_construction(self) -> None:
        """Revalidate final runtime closure before allocating the 1.3B model."""
        if self.launch_mode == "artifact_test":
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "artifact-test dataset cannot enter train.py"
            )
        from ..utils.slat_occluded_amodal_runtime import (
            validate_final_runtime_expectation,
        )

        validate_final_runtime_expectation(
            self.final_runtime_expectation_path,
            expected_file_sha256=self.final_runtime_sha256,
            expected_join_identity_sha256=self.join_identity_sha256,
            expected_semantic_topology_sha256=self.semantic_topology_sha256,
            execution_profile=(
                "production" if self.launch_mode == "training" else "gpu0_smoke"
            ),
            world_size=(
                torch.distributed.get_world_size()
                if torch.distributed.is_available()
                and torch.distributed.is_initialized()
                else 1
            ),
        )

    def resume_identity(self) -> dict[str, Any]:
        return dict(self.surface_field_dataset_identity)

    def __len__(self) -> int:
        return len(self.pair_keys) * LOGICAL_PERIOD

    def variant_at(self, logical_index: int) -> str:
        return logical_variant(int(logical_index))[0]

    def sample_key_at(self, logical_index: int) -> str:
        variant, occurrence, pair_index = logical_variant(int(logical_index))
        return make_sample_key(self.pair_keys[pair_index], variant, occurrence)

    def _row(self, physical_index: int) -> dict[str, Any]:
        index = int(physical_index)
        offset, length = self._row_offsets[index]
        before_path = os.lstat(self.rows_path)
        descriptor = os.open(
            self.rows_path,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            before_descriptor = os.fstat(descriptor)
            payload = os.pread(descriptor, length, offset)
            after_descriptor = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        after_path = os.lstat(self.rows_path)
        identity = lambda value: (
            int(value.st_dev),
            int(value.st_ino),
            int(value.st_size),
            int(value.st_mtime_ns),
        )
        if (
            stat.S_ISLNK(before_path.st_mode)
            or not stat.S_ISREG(before_path.st_mode)
            or identity(before_path) != identity(before_descriptor)
            or identity(before_descriptor) != identity(after_descriptor)
            or identity(after_descriptor) != identity(after_path)
            or len(payload) != length
            or hashlib.sha256(payload).hexdigest() != self._row_sha256[index]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined row descriptor/digest changed after indexing"
            )
        try:
            row = json.loads(payload.decode("utf-8"))
        except Exception as exc:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "cannot reread joined row"
            ) from exc
        if (
            canonical_json_bytes(row) != payload
            or row.get("pair_key") != self.pair_keys[index]
            or row.get("source_artifact_sha256")
            != self._expected_row_source_artifacts
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined row changed after construction"
            )
        try:
            validate_join_row_record(row)
        except Exception as exc:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined row literal ABI changed"
            ) from exc
        return row

    @staticmethod
    def _read_bound_file(root: Path, record: Mapping[str, Any]) -> bytes:
        path = _safe_source(root, str(record["relative_path"]))
        snapshot = read_stable_regular_file(path)
        identity = record["file"]
        if (
            snapshot.size_bytes != int(identity["size_bytes"])
            or snapshot.sha256 != identity["sha256"]
            or snapshot.device != int(identity["st_dev"])
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "joined source bytes/inode changed"
            )
        return snapshot.payload

    def __getitem__(self, logical_index: int) -> dict[str, Any]:
        variant, occurrence, physical_index = logical_variant(int(logical_index))
        row = self._row(physical_index)
        try:
            sample = self._load_row(row, variant=variant, occurrence=occurrence)
        except ThreeDFrontSLatOccludedAmodalDatasetError:
            raise
        except Exception as exc:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                f"joined sample failed without resampling: {row['pair_key']}"
            ) from exc
        return sample

    @staticmethod
    def _build_controlled_pair(
        scene_rgb: np.ndarray,
        target_rgb: np.ndarray,
        target_alpha: np.ndarray,
        owner: np.ndarray,
        *,
        target_instance_id: int,
        declared_instance_ids: tuple[int, ...],
    ):
        return build_controlled_image_pair(
            scene_rgb,
            target_rgb,
            target_alpha,
            owner,
            target_instance_id=target_instance_id,
            declared_instance_ids=declared_instance_ids,
        )

    def _load_row(
        self,
        row: Mapping[str, Any],
        *,
        variant: str,
        occurrence: int,
    ) -> dict[str, Any]:
        latent_payload = self._read_bound_file(
            self.source_roots["latent"], row["latent"]
        )
        with np.load(io.BytesIO(latent_payload), allow_pickle=False) as archive:
            if set(archive.files) != {"coords", "feats"}:
                raise ThreeDFrontSLatOccludedAmodalDatasetError(
                    "latent NPZ schema differs"
                )
            coords = np.ascontiguousarray(archive["coords"])
            feats = np.ascontiguousarray(archive["feats"])
        if (
            array_payload_sha256(coords)
            != row["latent"]["coords_payload_sha256"]
            or array_payload_sha256(feats)
            != row["latent"]["feats_payload_sha256"]
            or array_payload_sha256(coords, feats)
            != row["latent"]["coords_feats_payload_sha256"]
            or str(coords.dtype) != row["latent"]["coords_dtype"]
            or list(coords.shape) != row["latent"]["coords_shape"]
            or str(feats.dtype) != row["latent"]["feats_dtype"]
            or list(feats.shape) != row["latent"]["feats_shape"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "latent array payload changed"
            )
        scene_payload = self._read_bound_file(
            self.source_roots["raw"], row["image_sources"]["scene_rgb"]
        )
        owner_payload = self._read_bound_file(
            self.source_roots["raw"], row["image_sources"]["owner"]
        )
        target_payload = self._read_bound_file(
            self.source_roots["raw"], row["image_sources"]["target_rgba"]
        )
        camera_payload = self._read_bound_file(
            self.source_roots["raw"], row["camera"]
        )
        scene_rgb = _decode_rgb(scene_payload)
        owner = _decode_instance(owner_payload)
        target_rgb, target_alpha, _ = _decode_amodal_rgba(target_payload)
        target_rgba = np.ascontiguousarray(
            np.concatenate([target_rgb, target_alpha[..., None]], axis=-1)
        )
        if (
            array_payload_sha256(scene_rgb)
            != row["image_sources"]["scene_rgb"]["decoded_payload_sha256"]
            or array_payload_sha256(owner)
            != row["image_sources"]["owner"]["decoded_payload_sha256"]
            or array_payload_sha256(target_rgba)
            != row["image_sources"]["target_rgba"]["decoded_payload_sha256"]
            or str(scene_rgb.dtype)
            != row["image_sources"]["scene_rgb"]["decoded_dtype"]
            or list(scene_rgb.shape)
            != row["image_sources"]["scene_rgb"]["decoded_shape"]
            or str(owner.dtype)
            != row["image_sources"]["owner"]["decoded_dtype"]
            or list(owner.shape)
            != row["image_sources"]["owner"]["decoded_shape"]
            or str(target_rgba.dtype)
            != row["image_sources"]["target_rgba"]["decoded_dtype"]
            or list(target_rgba.shape)
            != row["image_sources"]["target_rgba"]["decoded_shape"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "decoded source raster changed"
            )
        camera, declared_objects = _camera_contract(camera_payload)
        pair = self._build_controlled_pair(
            scene_rgb,
            target_rgb,
            target_alpha,
            owner,
            target_instance_id=int(row["target_instance_id"]),
            declared_instance_ids=tuple(range(1, len(declared_objects) + 1)),
        )
        if (
            int(pair.roles.visible.sum()) != row["eligibility"]["visible_pixels"]
            or int(pair.roles.amodal.sum()) != row["eligibility"]["amodal_pixels"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "runtime role counts differ from eligibility"
            )
        _, full_to_crop = square_crop_affine(pair.roles.amodal)
        if (
            not np.array_equal(
                full_to_crop,
                np.ascontiguousarray(row["geometry"]["full_to_crop"], dtype=np.float64),
            )
            or array_payload_sha256(full_to_crop)
            != row["geometry"]["full_to_crop_payload_sha256"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "fixed amodal crop affine differs"
            )
        geometry = row["geometry"]
        condition_payload = self._read_bound_file(
            self.source_roots["geometry"],
            {
                "relative_path": geometry["condition_relative_path"],
                "file": geometry["condition_file"],
            },
        )
        with np.load(io.BytesIO(condition_payload), allow_pickle=False) as archive:
            if "full_to_crop" not in archive or "local_to_world" not in archive:
                raise ThreeDFrontSLatOccludedAmodalDatasetError(
                    "geometry condition lacks canonical transforms"
                )
            sealed_crop = np.ascontiguousarray(archive["full_to_crop"])
            sealed_transform = np.ascontiguousarray(archive["local_to_world"])
        object_payload = self._read_bound_file(
            self.source_roots["geometry"],
            {
                "relative_path": geometry[
                    "object_manifest_relative_path"
                ],
                "file": geometry["object_manifest_file"],
            },
        )
        try:
            object_manifest = json.loads(object_payload.decode("utf-8"))
            pair_source = object_manifest["pairs"][str(row["view_index"])]
        except Exception as exc:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "geometry object pair cannot be decoded"
            ) from exc
        if (
            not np.array_equal(sealed_crop, full_to_crop)
            or not np.array_equal(
                sealed_transform,
                np.ascontiguousarray(
                    geometry["local_to_world"], dtype=np.float64
                ),
            )
            or pair_source.get("schema_version")
            != geometry["pair_identity"]["pair_schema_version"]
            or hashlib.sha256(
                canonical_json_bytes(dict(pair_source))
            ).hexdigest()
            != geometry["pair_identity"]["pair_payload_sha256"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "geometry pair identity/transform changed"
            )
        if variant == "partial":
            raw_rgb = pair.partial_rgb8
            ignore = pair.roles.partial_ignore
        elif variant == "complete":
            raw_rgb = pair.complete_rgb8
            ignore = pair.roles.complete_ignore
        else:
            raise ThreeDFrontSLatOccludedAmodalDatasetError("unknown variant")
        warped = warp_variant(raw_rgb, ignore, full_to_crop=full_to_crop)
        dino_rgb = resize_dino_input(warped.rgb8)

        intrinsics = np.ascontiguousarray(camera["intrinsics_K"], dtype=np.float64)
        cam2world = np.ascontiguousarray(
            camera["views"][int(row["view_index"])]["cam2world"],
            dtype=np.float64,
        )
        local_to_world = np.ascontiguousarray(
            row["geometry"]["local_to_world"], dtype=np.float64
        )
        if (
            str(intrinsics.dtype) != row["camera"]["intrinsics_dtype"]
            or list(intrinsics.shape) != row["camera"]["intrinsics_shape"]
            or array_payload_sha256(intrinsics)
            != row["camera"]["intrinsics_payload_sha256"]
            or str(cam2world.dtype) != row["camera"]["cam2world_dtype"]
            or list(cam2world.shape) != row["camera"]["cam2world_shape"]
            or array_payload_sha256(cam2world)
            != row["camera"]["cam2world_payload_sha256"]
            or str(local_to_world.dtype)
            != row["geometry"]["local_to_world_dtype"]
            or list(local_to_world.shape)
            != row["geometry"]["local_to_world_shape"]
            or array_payload_sha256(local_to_world)
            != row["geometry"]["local_to_world_payload_sha256"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "runtime camera/transform ABI differs"
            )
        projection = project_sparse_coords_original_camera(
            coords,
            local_to_world=local_to_world,
            cam2world=cam2world,
            intrinsics=intrinsics,
            full_to_crop=full_to_crop,
            grid_resolution=64,
            crop_size=512,
        )
        finite = np.isfinite(projection["feature_queries_ndc"]).all(axis=1) & np.isfinite(
            projection["camera_depth"]
        )
        front = np.ascontiguousarray(
            finite & (projection["camera_depth"] > np.float32(0.0)),
            dtype=np.uint8,
        )
        in_crop = np.ascontiguousarray(projection["in_crop_mask"], dtype=np.uint8)
        if (
            str(projection["feature_queries_ndc"].dtype)
            != geometry["feature_queries_ndc_dtype"]
            or list(projection["feature_queries_ndc"].shape)
            != geometry["feature_queries_ndc_shape"]
            or array_payload_sha256(projection["feature_queries_ndc"])
            != geometry["feature_queries_ndc_payload_sha256"]
            or str(front.dtype) != geometry["front_mask_dtype"]
            or list(front.shape) != geometry["front_mask_shape"]
            or array_payload_sha256(front) != geometry["front_mask_payload_sha256"]
            or str(in_crop.dtype) != geometry["in_crop_mask_dtype"]
            or list(in_crop.shape) != geometry["in_crop_mask_shape"]
            or array_payload_sha256(in_crop)
            != geometry["in_crop_mask_payload_sha256"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "runtime R64 projection differs from sealed geometry"
            )

        surface_row = row["surface"]
        scene_path = _safe_source(
            self.source_roots["surface"], surface_row["relative_path"]
        )
        latent_path = _safe_source(
            self.source_roots["latent"], row["latent"]["relative_path"]
        )
        latent_identity = {
            "path": str(latent_path),
            "size_bytes": int(row["latent"]["file"]["size_bytes"]),
            "sha256": row["latent"]["file"]["sha256"],
            "st_dev": int(row["latent"]["file"]["st_dev"]),
        }
        cache = load_bounded_pair_from_scene(
            scene_path=scene_path,
            scene_sha256=surface_row["file"]["sha256"],
            pair_ordinal=int(surface_row["pair_ordinal"]),
            expected_logical_key=BoundedPairLogicalKey.from_mapping(
                surface_row["logical_key"]
            ),
            expected_pair_key=row["pair_key"],
            expected_query_runtime_identity_digest=self.surface_query_runtime_digest,
            expected_latent_file_identity=latent_identity,
            expected_latent_coords_sha256=surface_row["latent_coords_sha256"],
            expected_latent_payload_sha256=surface_row["latent_payload_sha256"],
            expected_target_transform_sha256=surface_row["target_transform_sha256"],
            expected_context_closure_sha256=surface_row["context_closure_sha256"],
            allow_latent_file_relocation=bool(
                getattr(self, "allow_portable_source_relocation", False)
            ),
        )
        surface_features = materialize_bounded_surface_field(
            coords=coords,
            cache=cache,
            spec=self.surface_field_spec,
        )
        if (
            surface_row["row_start"] < 0
            or surface_row["row_stop"] < surface_row["row_start"]
            or surface_row["row_stop"] - surface_row["row_start"]
            != int(cache.row_index.shape[0])
            or str(coords.dtype) != surface_row["coords_dtype"]
            or list(coords.shape) != surface_row["coords_shape"]
            or array_payload_sha256(coords)
            != surface_row["coords_payload_sha256"]
            or str(surface_features.dtype) != surface_row["features_dtype"]
            or list(surface_features.shape) != surface_row["features_shape"]
            or array_payload_sha256(surface_features)
            != surface_row["features_payload_sha256"]
        ):
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "materialized surface coords/features ABI differs"
            )
        normalized = (torch.from_numpy(feats.copy()).float() - self.mean) / self.std
        sample_key = make_sample_key(row["pair_key"], variant, occurrence)
        sample = {
            "coords": torch.from_numpy(coords.copy()).to(torch.int32),
            "feats": normalized.contiguous(),
            "surface_field_coords": torch.from_numpy(coords.copy()).to(torch.int32),
            "surface_field_features": torch.from_numpy(surface_features.copy()).float(),
            "interaction_type_ids": torch.zeros(len(coords), dtype=torch.int64),
            "projection_coords": torch.from_numpy(coords.copy()).to(torch.int32),
            "projection_queries": torch.from_numpy(
                projection["feature_queries_ndc"].copy()
            ).float(),
            "projection_front_mask": torch.from_numpy(front.astype(np.bool_, copy=True)),
            "projection_in_crop_mask": torch.from_numpy(
                in_crop.astype(np.bool_, copy=True)
            ),
            "cond": {
                "image_512": torch.from_numpy(warped.rgb8.copy()).permute(2, 0, 1).float().div_(255.0),
                "image_1024": torch.from_numpy(dino_rgb.copy()).permute(2, 0, 1).float().div_(255.0),
                "valid_high": torch.from_numpy(warped.valid_high.copy()).float(),
            },
            "stage_runtime_grid_resolution": torch.tensor(64, dtype=torch.int32),
            "surface_field_contract_digest": self.surface_field_spec.digest_hex,
            "pair_key": row["pair_key"],
            "sample_key": sample_key,
            "variant": variant,
            "variant_occurrence": torch.tensor(occurrence, dtype=torch.int32),
            "visible_fraction": torch.tensor(
                row["eligibility"]["visible_pixels"]
                / row["eligibility"]["amodal_pixels"],
                dtype=torch.float32,
            ),
            "surface_field_logical_key": json.dumps(
                surface_row["logical_key"], sort_keys=True, separators=(",", ":")
            ),
            "view_idx": torch.tensor(row["view_index"], dtype=torch.int32),
            "_dataset_name": "3dfront-slat-occluded-amodal-v1",
            "_sha256": hashlib.sha256(sample_key.encode("utf-8")).hexdigest(),
        }
        self._last_debug_sample = {
            "row": dict(row),
            "scene_rgb": scene_rgb,
            "owner": owner,
            "target_rgb": target_rgb,
            "target_alpha": target_alpha,
            "roles": pair.roles,
            "raw_rgb": raw_rgb,
            "warped": warped,
            "dino_rgb": dino_rgb,
            "projection": projection,
            "surface_features": surface_features,
            "model_sample": sample,
        }
        return sample

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        if not batch:
            raise ThreeDFrontSLatOccludedAmodalDatasetError(
                "cannot collate empty active batch"
            )
        groups = (
            [list(range(len(batch)))]
            if split_size is None
            else load_balanced_group_indices(
                [sample["coords"].shape[0] for sample in batch], split_size
            )
        )
        packs = []
        for group in groups:
            samples = [batch[index] for index in group]
            coords_parts = []
            latent_parts = []
            surface_parts = []
            query_parts = []
            front_parts = []
            crop_parts = []
            type_parts = []
            layout = []
            start = 0
            for batch_index, sample in enumerate(samples):
                rows = int(sample["coords"].shape[0])
                if not (
                    torch.equal(sample["coords"], sample["surface_field_coords"])
                    and torch.equal(sample["coords"], sample["projection_coords"])
                ):
                    raise ThreeDFrontSLatOccludedAmodalDatasetError(
                        "pre-collate sparse row order differs"
                    )
                prefix = torch.full((rows, 1), batch_index, dtype=torch.int32)
                coords_parts.append(torch.cat([prefix, sample["coords"]], dim=1))
                latent_parts.append(sample["feats"])
                surface_parts.append(sample["surface_field_features"])
                query_parts.append(sample["projection_queries"])
                front_parts.append(sample["projection_front_mask"])
                crop_parts.append(sample["projection_in_crop_mask"])
                type_parts.append(sample["interaction_type_ids"])
                layout.append(slice(start, start + rows))
                start += rows
            coords = torch.cat(coords_parts).contiguous()
            x_0 = sp.SparseTensor(coords=coords, feats=torch.cat(latent_parts).contiguous())
            surface = sp.SparseTensor(coords=coords, feats=torch.cat(surface_parts).contiguous())
            queries = sp.SparseTensor(coords=coords, feats=torch.cat(query_parts).contiguous())
            x_0._shape = torch.Size([len(samples), 32])
            surface._shape = torch.Size([len(samples), 10])
            queries._shape = torch.Size([len(samples), 2])
            for value in (x_0, surface, queries):
                value.register_spatial_cache("layout", layout)
            pack: dict[str, Any] = {
                "x_0": x_0,
                "coords": coords,
                "surface_field": surface,
                "projection_queries": queries,
                "projection_front_mask": torch.cat(front_parts).contiguous(),
                "projection_in_crop_mask": torch.cat(crop_parts).contiguous(),
                "interaction_type_ids": torch.cat(type_parts).contiguous(),
                "cond": {
                    name: torch.stack([sample["cond"][name] for sample in samples])
                    for name in ("image_512", "image_1024", "valid_high")
                },
            }
            excluded = {
                "coords", "feats", "surface_field_coords", "surface_field_features",
                "projection_coords", "projection_queries", "projection_front_mask",
                "projection_in_crop_mask", "interaction_type_ids", "cond",
            }
            for key in [key for key in samples[0] if key not in excluded]:
                first = samples[0][key]
                if isinstance(first, torch.Tensor):
                    pack[key] = torch.stack([sample[key] for sample in samples])
                else:
                    pack[key] = [sample[key] for sample in samples]
            packs.append(pack)
        return packs[0] if split_size is None else packs


__all__ = [
    "ThreeDFrontSLatOccludedAmodalDataset",
    "ThreeDFrontSLatOccludedAmodalDatasetError",
]
