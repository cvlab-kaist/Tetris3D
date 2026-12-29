from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from ..modules.spatial_control import (
    SCENE_ROI_ALGORITHM_VERSION,
    compute_depth_aware_field,
    compute_scene_roi_geometry,
    select_scene_roi_from_depth,
)
from ..utils.comob_spatial_control_contract import (
    ComobContractError,
    load_sealed_jsonl,
    require_manifest_header,
    resolve_artifact_path,
    sha256_file,
    validate_encoder_implementation_identity,
    verify_sealed_file,
)
from ..utils.scene_roi_image_preprocessing import (
    scene_roi_image_preprocessing_contract,
)
from ..utils.scene_roi_provenance import (
    LATENT_CONTRACT,
    SCENE_ROI_DEPTH_INDEX_SCHEMA,
    SCENE_ROI_LATENT_INDEX_SCHEMA,
    canonical_float32_sha256,
    scene_roi_cache_derivation_identity,
    validate_artifact_receipt,
    validate_depth_index_header,
    validate_depth_receipt,
    validate_dino_identity,
    validate_latent_index_header,
    validate_latent_receipt,
    validate_sha256,
)


OBJAVERSE_SCENE_ROI_SCHEMA = "objaverse-scene-roi-training-v1"
OBJAVERSE_SCENE_ROI_SOURCE_SCHEMA = "objaverse-scene-roi-source-v1"
OBJAVERSE_SCENE_ROI_REJECTION_SCHEMA = "objaverse-scene-roi-rejections-v1"
LOCAL_GRID_RESOLUTION = 16
LOCAL_TOKEN_COUNT = LOCAL_GRID_RESOLUTION ** 3
PROVENANCE_ARTIFACT_NAMES = (
    "source_rgb",
    "processed_scene_rgb",
    "processed_crop_rgb",
    "estimated_depth",
    "target_visible_support",
    "roi_aligned_x0",
    "target_mesh",
)


class ObjaverseSceneRoiDatasetError(ComobContractError):
    """Raised when a sealed scene-ROI sample violates its contract."""


def _require_array(
    arrays: Mapping[str, np.ndarray],
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype,
    logical_key: str,
) -> np.ndarray:
    if name not in arrays:
        raise ObjaverseSceneRoiDatasetError(
            f"cache lacks {name} for {logical_key}"
        )
    value = np.asarray(arrays[name])
    if value.shape != shape or value.dtype != dtype:
        raise ObjaverseSceneRoiDatasetError(
            f"{name} contract mismatch for {logical_key}: "
            f"{value.shape}/{value.dtype} != {shape}/{dtype}"
        )
    if np.issubdtype(dtype, np.floating) and not np.isfinite(value).all():
        raise ObjaverseSceneRoiDatasetError(
            f"{name} contains non-finite values for {logical_key}"
        )
    return np.ascontiguousarray(value)


def _nearest_sample(
    image: np.ndarray,
    queries_ndc: np.ndarray,
) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(image.astype(np.float32)))[
        None, None
    ]
    queries = torch.from_numpy(np.ascontiguousarray(queries_ndc))[None]
    sampled = F.grid_sample(
        tensor,
        queries.reshape(1, -1, 1, 2),
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )
    return sampled.reshape(-1).numpy()


def _load_rgb8_artifact(
    path: Path,
    *,
    expected_size: int,
    label: str,
) -> np.ndarray:
    """Decode one sealed RGB artifact without implicit mode conversion."""
    try:
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (expected_size, expected_size):
                raise ObjaverseSceneRoiDatasetError(
                    f"{label} decoded image contract mismatch"
                )
            return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    except (OSError, ValueError) as exc:
        raise ObjaverseSceneRoiDatasetError(
            f"failed to decode sealed {label}: {path}"
        ) from exc


def _load_array_artifact(
    path: Path,
    artifact: Mapping[str, Any],
    *,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype,
    label: str,
) -> np.ndarray:
    """Decode an array artifact while honoring an NPZ ``array_key`` receipt."""
    try:
        if path.suffix.lower() == ".npy":
            value = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".npz":
            key = artifact.get("array_key")
            if not isinstance(key, str) or not key:
                raise ObjaverseSceneRoiDatasetError(
                    f"{label}.array_key is required for NPZ"
                )
            with np.load(path, allow_pickle=False) as archive:
                if key not in archive.files:
                    raise ObjaverseSceneRoiDatasetError(
                        f"{label} NPZ lacks array_key {key!r}"
                    )
                value = np.asarray(archive[key])
        else:
            raise ObjaverseSceneRoiDatasetError(
                f"{label} must use .npy or .npz"
            )
    except (OSError, ValueError, KeyError) as exc:
        raise ObjaverseSceneRoiDatasetError(
            f"failed to decode sealed {label}: {path}"
        ) from exc
    value = np.asarray(value)
    if value.shape != expected_shape or value.dtype != expected_dtype:
        raise ObjaverseSceneRoiDatasetError(
            f"{label} decoded array contract mismatch"
        )
    return np.ascontiguousarray(value)


class ObjaverseSceneRoiDataset(Dataset):
    """Load ROI-aligned SS targets and original-scene projection geometry."""

    RESUME_IDENTITY_VERSION = "objaverse-scene-roi-resume-v1"

    def __init__(
        self,
        manifest_path: str,
        *,
        verify_cache_on_first_access: bool = True,
        expected_scene_grid_resolution: int = 128,
        expected_scene_image_size: int = 1024,
        expected_crop_image_size: int = 512,
        expected_latent_index_sha256: str | None = None,
        expected_depth_index_sha256: str | None = None,
    ) -> None:
        if verify_cache_on_first_access is not True:
            raise ValueError("scene ROI cache verification cannot be disabled")
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest_sha256 = verify_sealed_file(self.manifest_path)
        records = load_sealed_jsonl(self.manifest_path)
        self.header = dict(
            require_manifest_header(records, OBJAVERSE_SCENE_ROI_SCHEMA)
        )
        expected_latent_index_sha256 = (
            expected_latent_index_sha256
            or os.environ.get("PIXAL3D_EXPECTED_LATENT_INDEX_SHA256")
        )
        expected_depth_index_sha256 = (
            expected_depth_index_sha256
            or os.environ.get("PIXAL3D_EXPECTED_DEPTH_INDEX_SHA256")
        )
        if expected_latent_index_sha256 is None or expected_depth_index_sha256 is None:
            raise ObjaverseSceneRoiDatasetError(
                "caller-pinned latent/depth receipt index SHA-256 values are required"
            )
        validate_sha256(
            expected_latent_index_sha256, label="expected latent receipt index"
        )
        validate_sha256(
            expected_depth_index_sha256, label="expected depth receipt index"
        )
        expected_header = {
            "feature_source": "original_scene_rgb",
            "scene_grid_resolution": expected_scene_grid_resolution,
            "local_grid_resolution": LOCAL_GRID_RESOLUTION,
            "scene_image_size": expected_scene_image_size,
            "crop_image_size": expected_crop_image_size,
            "roi_algorithm_version": SCENE_ROI_ALGORITHM_VERSION,
        }
        for field, expected in expected_header.items():
            if self.header.get(field) != expected:
                raise ObjaverseSceneRoiDatasetError(
                    f"manifest {field} mismatch: "
                    f"{self.header.get(field)!r} != {expected!r}"
                )
        if self.header.get("sample_count") != len(records) - 1:
            raise ObjaverseSceneRoiDatasetError("manifest sample_count mismatch")
        source_manifest_path = self.header.get("source_manifest_path")
        source_manifest_sha256 = self.header.get("source_manifest_sha256")
        if not isinstance(source_manifest_path, str) or not source_manifest_path:
            raise ObjaverseSceneRoiDatasetError("manifest lacks source_manifest_path")
        validate_sha256(source_manifest_sha256, label="source manifest")
        self.source_manifest_path = resolve_artifact_path(
            self.manifest_path, source_manifest_path
        )
        if (
            verify_sealed_file(self.source_manifest_path)
            != source_manifest_sha256
        ):
            raise ObjaverseSceneRoiDatasetError("source manifest seal mismatch")
        source_records = load_sealed_jsonl(self.source_manifest_path)
        source_header = require_manifest_header(
            source_records, OBJAVERSE_SCENE_ROI_SOURCE_SCHEMA
        )
        if source_header.get("sample_count") != len(source_records) - 1:
            raise ObjaverseSceneRoiDatasetError(
                "source manifest sample_count mismatch"
            )
        source_by_key: dict[str, dict[str, Any]] = {}
        for raw_source_record in source_records[1:]:
            source_record = dict(raw_source_record)
            logical_key = source_record.get("logical_key")
            if (
                source_record.get("record_type") != "sample"
                or not isinstance(logical_key, str)
                or not logical_key
            ):
                raise ObjaverseSceneRoiDatasetError(
                    "source manifest contains an invalid sample record"
                )
            if logical_key in source_by_key:
                raise ObjaverseSceneRoiDatasetError(
                    f"duplicate source logical_key: {logical_key}"
                )
            source_by_key[logical_key] = source_record
        for field in (
            "feature_source",
            "scene_grid_resolution",
            "local_grid_resolution",
            "scene_image_size",
            "crop_image_size",
            "roi_algorithm_version",
            "latent_contract",
            "dino_identity",
            "image_preprocessing_contract",
        ):
            if source_header.get(field) != self.header.get(field):
                raise ObjaverseSceneRoiDatasetError(
                    f"source/training header {field} mismatch"
                )
        self.source_records = source_by_key

        rejection_manifest_path = self.header.get("rejection_manifest_path")
        rejection_manifest_sha256 = self.header.get(
            "rejection_manifest_sha256"
        )
        if (
            not isinstance(rejection_manifest_path, str)
            or not rejection_manifest_path
        ):
            raise ObjaverseSceneRoiDatasetError(
                "manifest lacks rejection_manifest_path"
            )
        validate_sha256(
            rejection_manifest_sha256, label="rejection manifest"
        )
        self.rejection_manifest_path = resolve_artifact_path(
            self.manifest_path, rejection_manifest_path
        )
        if (
            verify_sealed_file(self.rejection_manifest_path)
            != rejection_manifest_sha256
        ):
            raise ObjaverseSceneRoiDatasetError(
                "rejection manifest seal mismatch"
            )
        rejection_records = load_sealed_jsonl(self.rejection_manifest_path)
        rejection_header = require_manifest_header(
            rejection_records, OBJAVERSE_SCENE_ROI_REJECTION_SCHEMA
        )
        if (
            rejection_header.get("source_manifest_sha256")
            != source_manifest_sha256
            or rejection_header.get("rejection_count")
            != len(rejection_records) - 1
        ):
            raise ObjaverseSceneRoiDatasetError(
                "rejection manifest header mismatch"
            )
        rejected_keys: set[str] = set()
        for rejection in rejection_records[1:]:
            logical_key = rejection.get("logical_key")
            if (
                rejection.get("record_type") != "rejection"
                or not isinstance(logical_key, str)
                or not logical_key
                or logical_key in rejected_keys
            ):
                raise ObjaverseSceneRoiDatasetError(
                    "rejection manifest contains an invalid/duplicate key"
                )
            rejected_keys.add(logical_key)
        self.rejected_keys = rejected_keys
        if self.header.get("latent_contract") != LATENT_CONTRACT:
            raise ObjaverseSceneRoiDatasetError("manifest latent_contract mismatch")
        validate_encoder_implementation_identity(
            self.header.get("latent_encoder_implementation"),
            label="scene ROI training manifest",
        )
        validate_dino_identity(self.header.get("dino_identity"))
        if (
            self.header.get("image_preprocessing_contract")
            != scene_roi_image_preprocessing_contract()
        ):
            raise ObjaverseSceneRoiDatasetError(
                "image preprocessing implementation identity mismatch"
            )
        validate_sha256(
            self.header.get("packer_sha256"), label="scene ROI packer"
        )
        if (
            self.header.get("cache_derivation_identity")
            != scene_roi_cache_derivation_identity()
        ):
            raise ObjaverseSceneRoiDatasetError(
                "cache derivation implementation identity mismatch"
            )

        latent_index_artifact = self.header.get("latent_receipt_index")
        depth_index_artifact = self.header.get("depth_receipt_index")
        latent_receipts: dict[str, dict[str, Any]] = {}
        depth_receipts: dict[str, dict[str, Any]] = {}
        latent_index_path: Path | None = None
        depth_index_path: Path | None = None
        for name, artifact, expected_digest in (
            (
                "latent_receipt_index",
                latent_index_artifact,
                expected_latent_index_sha256,
            ),
            (
                "depth_receipt_index",
                depth_index_artifact,
                expected_depth_index_sha256,
            ),
        ):
            if not isinstance(artifact, Mapping):
                raise ObjaverseSceneRoiDatasetError(f"manifest lacks {name}")
            path_value = artifact.get("path")
            digest = artifact.get("sha256")
            if not isinstance(path_value, str) or not path_value:
                raise ObjaverseSceneRoiDatasetError(f"manifest {name}.path invalid")
            validate_sha256(digest, label=f"manifest {name}")
            path = resolve_artifact_path(self.manifest_path, path_value)
            actual = verify_sealed_file(path)
            if actual != digest or actual != expected_digest:
                raise ObjaverseSceneRoiDatasetError(
                    f"manifest {name} does not match caller pin"
                )
            index_records = load_sealed_jsonl(path)
            if name == "latent_receipt_index":
                latent_index_path = path
                index_header = require_manifest_header(
                    index_records, SCENE_ROI_LATENT_INDEX_SCHEMA
                )
                validate_latent_index_header(index_header)
                if index_header["latent_count"] != len(index_records) - 1:
                    raise ObjaverseSceneRoiDatasetError(
                        "latent receipt index count mismatch"
                    )
                for raw_receipt in index_records[1:]:
                    receipt = dict(raw_receipt)
                    validate_latent_receipt(receipt)
                    logical_key = str(receipt["logical_key"])
                    if logical_key in latent_receipts:
                        raise ObjaverseSceneRoiDatasetError(
                            f"duplicate latent receipt logical_key: {logical_key}"
                        )
                    latent_receipts[logical_key] = receipt
                if (
                    index_header["implementation"]
                    != self.header["latent_encoder_implementation"]
                ):
                    raise ObjaverseSceneRoiDatasetError(
                        "latent encoder identity differs from sealed index"
                    )
            else:
                depth_index_path = path
                index_header = require_manifest_header(
                    index_records, SCENE_ROI_DEPTH_INDEX_SCHEMA
                )
                validate_depth_index_header(index_header)
                if index_header["receipt_count"] != len(index_records) - 1:
                    raise ObjaverseSceneRoiDatasetError(
                        "depth receipt index count mismatch"
                    )
                for raw_receipt in index_records[1:]:
                    receipt = dict(raw_receipt)
                    validate_depth_receipt(receipt)
                    logical_key = str(receipt["logical_key"])
                    if logical_key in depth_receipts:
                        raise ObjaverseSceneRoiDatasetError(
                            f"duplicate depth receipt logical_key: {logical_key}"
                        )
                    depth_receipts[logical_key] = receipt
                if (
                    index_header["implementation"]
                    != self.header.get("depth_estimator_identity")
                ):
                    raise ObjaverseSceneRoiDatasetError(
                        "depth identity differs from sealed index"
                    )
        self.latent_index_sha256 = expected_latent_index_sha256
        self.depth_index_sha256 = expected_depth_index_sha256
        if latent_index_path is None or depth_index_path is None:
            raise AssertionError("receipt index paths were not initialized")
        self.latent_index_path = latent_index_path
        self.depth_index_path = depth_index_path
        self.latent_receipts = latent_receipts
        self.depth_receipts = depth_receipts

        self.scene_grid_resolution = expected_scene_grid_resolution
        self.scene_image_size = expected_scene_image_size
        self.crop_image_size = expected_crop_image_size
        self.records = [dict(record) for record in records[1:]]
        if not self.records:
            raise ObjaverseSceneRoiDatasetError("manifest has no samples")
        keys = []
        for record in self.records:
            self._validate_record(record)
            keys.append(record["logical_key"])
        if len(keys) != len(set(keys)):
            raise ObjaverseSceneRoiDatasetError(
                "manifest contains duplicate logical_key values"
            )
        training_keys = set(keys)
        source_keys = set(self.source_records)
        latent_keys = set(self.latent_receipts)
        depth_keys = set(self.depth_receipts)
        if source_keys != latent_keys or source_keys != depth_keys:
            raise ObjaverseSceneRoiDatasetError(
                "source and latent/depth receipt logical key sets differ"
            )
        if (
            training_keys & self.rejected_keys
            or training_keys | self.rejected_keys != source_keys
        ):
            raise ObjaverseSceneRoiDatasetError(
                "training/rejection keys do not exactly partition source keys"
            )
        self._verified_paths: set[Path] = set()
        self._validated_samples: set[str] = set()

    def _validate_record(self, record: Mapping[str, Any]) -> None:
        if record.get("record_type") != "sample":
            raise ObjaverseSceneRoiDatasetError(
                "manifest contains a non-sample record"
            )
        logical_key = record.get("logical_key")
        if not isinstance(logical_key, str) or not logical_key:
            raise ObjaverseSceneRoiDatasetError("sample lacks logical_key")
        validate_sha256(record.get("cache_key"), label=f"{logical_key} cache_key")
        if record.get("latent_receipt_index_sha256") != self.latent_index_sha256:
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} latent receipt index mismatch"
            )
        if record.get("depth_receipt_index_sha256") != self.depth_index_sha256:
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} depth receipt index mismatch"
            )
        validate_sha256(
            record.get("r64_coordinate_sha256"),
            label=f"{logical_key} R64 coordinates",
        )
        r64_count = record.get("r64_coordinate_count")
        if isinstance(r64_count, bool) or not isinstance(r64_count, int) or r64_count < 1:
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} has invalid R64 coordinate count"
            )
        roi_start = np.asarray(record.get("roi_start_ijk"))
        if (
            roi_start.shape != (3,)
            or not np.issubdtype(roi_start.dtype, np.integer)
            or (roi_start < 0).any()
            or (roi_start > self.scene_grid_resolution - LOCAL_GRID_RESOLUTION).any()
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} has invalid roi_start_ijk"
            )
        support_count = record.get("roi_support_point_count")
        if (
            isinstance(support_count, bool)
            or not isinstance(support_count, int)
            or support_count < 64
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} has invalid roi_support_point_count"
            )
        for field in ("data_cache", "geometry_cache"):
            artifact = record.get(field)
            if not isinstance(artifact, Mapping):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} lacks {field}"
                )
            for required in ("path", "sha256"):
                value = artifact.get(required)
                if not isinstance(value, str) or not value:
                    raise ObjaverseSceneRoiDatasetError(
                        f"{logical_key} {field} lacks {required}"
                    )
        provenance = record.get("provenance_artifacts")
        if not isinstance(provenance, Mapping):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} lacks provenance_artifacts"
            )
        for artifact_name in PROVENANCE_ARTIFACT_NAMES:
            artifact = provenance.get(artifact_name)
            if not isinstance(artifact, Mapping):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} lacks provenance artifact {artifact_name}"
                )
            path = artifact.get("path")
            digest = artifact.get("sha256")
            if not isinstance(path, str) or not path:
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has invalid {artifact_name} path"
                )
            if not isinstance(digest, str):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has invalid {artifact_name} digest"
                )
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has invalid {artifact_name} digest"
                )
        for field in (
            "source_intrinsics_float64",
            "intrinsics_float64",
            "cam2world_float64",
            "scene_grid_to_world_float64",
            "object_to_world_float64",
            "local_to_world_float64",
            "world_to_local_float64",
        ):
            value = np.asarray(record.get(field), dtype=np.float64)
            expected_shape = (
                (3, 3)
                if field in {"source_intrinsics_float64", "intrinsics_float64"}
                else (4, 4)
            )
            if value.shape != expected_shape or not np.isfinite(value).all():
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has invalid {field}"
                )
            if abs(float(np.linalg.det(value[:3, :3]))) < 1e-12:
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has singular {field}"
                )
            if expected_shape == (4, 4) and not np.allclose(
                value[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-9
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has non-affine {field}"
                )
        for field, shape in (
            ("crop_box_xyxy_float64", (4,)),
            ("scene_source_to_processed_affine_float64", (3, 3)),
            ("crop_source_to_processed_affine_float64", (3, 3)),
        ):
            value = np.asarray(record.get(field), dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} has invalid {field}"
                )
        source_intrinsics = np.asarray(
            record["source_intrinsics_float64"], dtype=np.float64
        )
        processed_intrinsics = np.asarray(
            record["intrinsics_float64"], dtype=np.float64
        )
        scene_affine = np.asarray(
            record["scene_source_to_processed_affine_float64"],
            dtype=np.float64,
        )
        if not np.allclose(
            processed_intrinsics,
            scene_affine @ source_intrinsics,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} has inconsistent processed intrinsics"
            )
        crop_box = np.asarray(record["crop_box_xyxy_float64"], dtype=np.float64)
        if not (
            crop_box[2] > crop_box[0]
            and crop_box[3] > crop_box[1]
            and crop_box[0] >= 0
            and crop_box[1] >= 0
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} has invalid crop_box_xyxy_float64"
            )
        crop_affine = np.asarray(
            record["crop_source_to_processed_affine_float64"],
            dtype=np.float64,
        )
        expected_crop_affine = np.array(
            [
                [
                    self.crop_image_size / (crop_box[2] - crop_box[0]),
                    0.0,
                    -self.crop_image_size
                    * crop_box[0]
                    / (crop_box[2] - crop_box[0]),
                ],
                [
                    0.0,
                    self.crop_image_size / (crop_box[3] - crop_box[1]),
                    -self.crop_image_size
                    * crop_box[1]
                    / (crop_box[3] - crop_box[1]),
                ],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if not np.allclose(
            crop_affine, expected_crop_affine, rtol=0.0, atol=1e-9
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} has inconsistent crop preprocessing affine"
            )
        containment = record.get("target_mesh_vertex_containment")
        if not isinstance(containment, (float, int)) or not math.isclose(
            float(containment), 1.0, rel_tol=0.0, abs_tol=0.0
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} target mesh containment is not 1.0"
            )

        self._validate_receipt_binding(record, provenance, logical_key)

    def _validate_receipt_binding(
        self,
        record: Mapping[str, Any],
        provenance: Mapping[str, Any],
        logical_key: str,
    ) -> None:
        """Re-bind a final-manifest sample to the caller-pinned GPU receipts."""
        latent_receipt = self.latent_receipts.get(logical_key)
        depth_receipt = self.depth_receipts.get(logical_key)
        source_record = self.source_records.get(logical_key)
        if (
            latent_receipt is None
            or depth_receipt is None
            or source_record is None
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} is absent from sealed source/receipt records"
            )

        def require_same_artifact(
            record_artifact: Mapping[str, Any],
            receipt_artifact: Mapping[str, Any],
            *,
            index_path: Path,
            label: str,
        ) -> None:
            validate_artifact_receipt(record_artifact, label=f"{label} manifest")
            validate_artifact_receipt(receipt_artifact, label=f"{label} receipt")
            record_path = resolve_artifact_path(
                self.manifest_path, record_artifact["path"]
            )
            receipt_path = resolve_artifact_path(
                index_path, receipt_artifact["path"]
            )
            if (
                record_path != receipt_path
                or record_artifact["sha256"] != receipt_artifact["sha256"]
                or record_artifact.get("array_key")
                != receipt_artifact.get("array_key")
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} {label} differs from pinned receipt"
                )

        for artifact_name in PROVENANCE_ARTIFACT_NAMES:
            source_artifact = source_record.get(artifact_name)
            if not isinstance(source_artifact, Mapping):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} sealed source lacks {artifact_name}"
                )
            require_same_artifact(
                provenance[artifact_name],
                source_artifact,
                index_path=self.source_manifest_path,
                label=f"{artifact_name} source artifact",
            )
        for field in (
            "source_intrinsics_float64",
            "intrinsics_float64",
            "cam2world_float64",
            "scene_grid_to_world_float64",
            "object_to_world_float64",
            "crop_box_xyxy_float64",
            "scene_source_to_processed_affine_float64",
            "crop_source_to_processed_affine_float64",
        ):
            if not np.array_equal(
                np.asarray(record[field], dtype=np.float64),
                np.asarray(source_record.get(field), dtype=np.float64),
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} {field} differs from sealed source record"
                )

        if (
            provenance["target_mesh"]["sha256"]
            != latent_receipt["target_mesh_sha256"]
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} target mesh differs from latent receipt"
            )
        require_same_artifact(
            provenance["roi_aligned_x0"],
            latent_receipt["x0_artifact"],
            index_path=self.latent_index_path,
            label="ROI-aligned x0 artifact",
        )
        require_same_artifact(
            provenance["estimated_depth"],
            depth_receipt["depth_artifact"],
            index_path=self.depth_index_path,
            label="estimated depth artifact",
        )
        if (
            provenance["processed_scene_rgb"]["sha256"]
            != depth_receipt["processed_scene_rgb_sha256"]
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} scene RGB differs from depth receipt"
            )
        for record_name in ("object_to_world_float64", "local_to_world_float64"):
            if not np.allclose(
                np.asarray(record[record_name], dtype=np.float64),
                np.asarray(latent_receipt[record_name], dtype=np.float64),
                rtol=0.0,
                atol=2e-6,
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} {record_name} differs from latent receipt"
                )
        for record_name in ("intrinsics_float64", "cam2world_float64"):
            if not np.array_equal(
                np.asarray(record[record_name], dtype=np.float64),
                np.asarray(depth_receipt[record_name], dtype=np.float64),
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"{logical_key} {record_name} differs from depth receipt"
                )
        if (
            record["r64_coordinate_count"]
            != latent_receipt["r64_coordinate_count"]
            or record["r64_coordinate_sha256"]
            != latent_receipt["r64_coordinate_sha256"]
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"{logical_key} R64 support differs from latent receipt"
            )

    def __len__(self) -> int:
        return len(self.records)

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": self.RESUME_IDENTITY_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "dataset_length": len(self),
            "scene_grid_resolution": self.scene_grid_resolution,
            "scene_image_size": self.scene_image_size,
            "crop_image_size": self.crop_image_size,
        }

    def _artifact_path(self, artifact: Mapping[str, Any]) -> Path:
        return resolve_artifact_path(self.manifest_path, artifact["path"])

    def _verify_artifact_once(
        self,
        artifact: Mapping[str, Any],
        logical_key: str,
    ) -> Path:
        path = self._artifact_path(artifact)
        if path not in self._verified_paths:
            actual = sha256_file(path)
            if actual != artifact["sha256"]:
                raise ObjaverseSceneRoiDatasetError(
                    f"cache digest mismatch for {logical_key}: {path}"
                )
            self._verified_paths.add(path)
        return path

    def _verify_provenance_once(
        self,
        artifact: Mapping[str, Any],
        *,
        logical_key: str,
        artifact_name: str,
    ) -> Path:
        """Verify one immutable source/preprocessing artifact once per worker."""
        path = resolve_artifact_path(self.manifest_path, artifact["path"])
        if path not in self._verified_paths:
            if not path.is_file():
                raise ObjaverseSceneRoiDatasetError(
                    f"{artifact_name} is missing for {logical_key}: {path}"
                )
            if sha256_file(path) != artifact["sha256"]:
                raise ObjaverseSceneRoiDatasetError(
                    f"{artifact_name} digest mismatch for {logical_key}: {path}"
                )
            self._verified_paths.add(path)
        return path

    def _verify_receipt_artifact_once(
        self,
        index_path: Path,
        artifact: Mapping[str, Any],
        *,
        logical_key: str,
        label: str,
    ) -> Path:
        """Verify an artifact whose relative path is owned by a receipt index."""
        validate_artifact_receipt(artifact, label=label)
        path = resolve_artifact_path(index_path, artifact["path"])
        if path not in self._verified_paths:
            if not path.is_file() or sha256_file(path) != artifact["sha256"]:
                raise ObjaverseSceneRoiDatasetError(
                    f"{label} receipt artifact mismatch for {logical_key}: {path}"
                )
            self._verified_paths.add(path)
        return path

    def _audit_condition_cache(
        self,
        record: Mapping[str, Any],
        data_arrays: Mapping[str, np.ndarray],
        logical_key: str,
    ) -> None:
        """Compare cached model conditions with decoded sealed artifacts."""
        provenance = record["provenance_artifacts"]
        for artifact_name, cache_name, expected_size in (
            ("processed_crop_rgb", "crop_rgb", self.crop_image_size),
            ("processed_scene_rgb", "scene_rgb", self.scene_image_size),
        ):
            artifact = provenance[artifact_name]
            path = resolve_artifact_path(self.manifest_path, artifact["path"])
            decoded = _load_rgb8_artifact(
                path,
                expected_size=expected_size,
                label=f"{artifact_name} for {logical_key}",
            )
            if not np.array_equal(data_arrays[cache_name], decoded):
                raise ObjaverseSceneRoiDatasetError(
                    f"cached {cache_name} differs from sealed {artifact_name}: "
                    f"{logical_key}"
                )

        visible_artifact = provenance["target_visible_support"]
        visible_path = resolve_artifact_path(
            self.manifest_path, visible_artifact["path"]
        )
        decoded_visible = _load_array_artifact(
            visible_path,
            visible_artifact,
            expected_shape=(self.scene_image_size, self.scene_image_size),
            expected_dtype=np.dtype(np.bool_),
            label=f"target_visible_support for {logical_key}",
        )
        if not np.array_equal(
            data_arrays["target_visible_support"], decoded_visible
        ):
            raise ObjaverseSceneRoiDatasetError(
                "cached target_visible_support differs from sealed artifact: "
                f"{logical_key}"
            )

    def _load_and_validate(
        self,
        record: Mapping[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        logical_key = str(record["logical_key"])
        for artifact_name in PROVENANCE_ARTIFACT_NAMES:
            self._verify_provenance_once(
                record["provenance_artifacts"][artifact_name],
                logical_key=logical_key,
                artifact_name=artifact_name,
            )
        data_path = self._verify_artifact_once(record["data_cache"], logical_key)
        geometry_path = self._verify_artifact_once(
            record["geometry_cache"], logical_key
        )
        try:
            with np.load(data_path, allow_pickle=False) as source:
                data = {name: np.asarray(source[name]) for name in source.files}
            with np.load(geometry_path, allow_pickle=False) as source:
                geometry = {name: np.asarray(source[name]) for name in source.files}
        except (OSError, ValueError, KeyError) as exc:
            raise ObjaverseSceneRoiDatasetError(
                f"cache decode failed for {logical_key}"
            ) from exc

        s = self.scene_image_size
        r = LOCAL_GRID_RESOLUTION
        data_arrays = {
            "crop_rgb": _require_array(
                data,
                "crop_rgb",
                (self.crop_image_size, self.crop_image_size, 3),
                np.dtype(np.uint8),
                logical_key,
            ),
            "scene_rgb": _require_array(
                data, "scene_rgb", (s, s, 3), np.dtype(np.uint8), logical_key
            ),
            "estimated_depth": _require_array(
                data, "estimated_depth", (s, s), np.dtype(np.float32), logical_key
            ),
            "target_visible_support": _require_array(
                data,
                "target_visible_support",
                (s, s),
                np.dtype(np.bool_),
                logical_key,
            ),
            "depth_estimator_valid_support": _require_array(
                data,
                "depth_estimator_valid_support",
                (s, s),
                np.dtype(np.bool_),
                logical_key,
            ),
            "roi_selection_support": _require_array(
                data,
                "roi_selection_support",
                (s, s),
                np.dtype(np.bool_),
                logical_key,
            ),
            "intrinsics": _require_array(
                data, "intrinsics", (3, 3), np.dtype(np.float32), logical_key
            ),
            "cam2world": _require_array(
                data, "cam2world", (4, 4), np.dtype(np.float32), logical_key
            ),
            "scene_grid_to_world": _require_array(
                data,
                "scene_grid_to_world",
                (4, 4),
                np.dtype(np.float32),
                logical_key,
            ),
            "roi_start_ijk": _require_array(
                data, "roi_start_ijk", (3,), np.dtype(np.int32), logical_key
            ),
            "local_to_world": _require_array(
                data,
                "local_to_world",
                (4, 4),
                np.dtype(np.float32),
                logical_key,
            ),
            "world_to_local": _require_array(
                data,
                "world_to_local",
                (4, 4),
                np.dtype(np.float32),
                logical_key,
            ),
            "x_0": _require_array(
                data,
                "x_0",
                (8, r, r, r),
                np.dtype(np.float32),
                logical_key,
            ),
        }
        geometry_arrays = {
            "scene_indices_xyz": _require_array(
                geometry,
                "scene_indices_xyz",
                (LOCAL_TOKEN_COUNT, 3),
                np.dtype(np.uint16),
                logical_key,
            ),
            "feature_queries_ndc": _require_array(
                geometry,
                "feature_queries_ndc",
                (LOCAL_TOKEN_COUNT, 2),
                np.dtype(np.float32),
                logical_key,
            ),
            "depth_queries_ndc": _require_array(
                geometry,
                "depth_queries_ndc",
                (LOCAL_TOKEN_COUNT, 2),
                np.dtype(np.float32),
                logical_key,
            ),
            "grid_camera_depth": _require_array(
                geometry,
                "grid_camera_depth",
                (LOCAL_TOKEN_COUNT,),
                np.dtype(np.float32),
                logical_key,
            ),
            "sampled_metric_depth": _require_array(
                geometry,
                "sampled_metric_depth",
                (LOCAL_TOKEN_COUNT,),
                np.dtype(np.float32),
                logical_key,
            ),
            "in_camera_mask": _require_array(
                geometry,
                "in_camera_mask",
                (LOCAL_TOKEN_COUNT,),
                np.dtype(np.bool_),
                logical_key,
            ),
            "target_support_mask": _require_array(
                geometry,
                "target_support_mask",
                (LOCAL_TOKEN_COUNT,),
                np.dtype(np.bool_),
                logical_key,
            ),
            "depth_valid_mask": _require_array(
                geometry,
                "depth_valid_mask",
                (LOCAL_TOKEN_COUNT,),
                np.dtype(np.bool_),
                logical_key,
            ),
            "ray_valid_mask": _require_array(
                geometry,
                "ray_valid_mask",
                (LOCAL_TOKEN_COUNT,),
                np.dtype(np.bool_),
                logical_key,
            ),
            "cell_size_camera_metric": _require_array(
                geometry,
                "cell_size_camera_metric",
                (1,),
                np.dtype(np.float32),
                logical_key,
            ),
        }

        if logical_key not in self._validated_samples:
            latent_receipt = self.latent_receipts[logical_key]
            depth_receipt = self.depth_receipts[logical_key]
            if (
                canonical_float32_sha256(data_arrays["x_0"])
                != latent_receipt["x0_array_sha256"]
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"cached x_0 differs from pinned latent receipt: {logical_key}"
                )
            if (
                canonical_float32_sha256(data_arrays["estimated_depth"])
                != depth_receipt["depth_array_sha256"]
            ):
                raise ObjaverseSceneRoiDatasetError(
                    f"cached depth differs from pinned depth receipt: {logical_key}"
                )
            self._verify_receipt_artifact_once(
                self.latent_index_path,
                latent_receipt["r64_coordinates_artifact"],
                logical_key=logical_key,
                label="latent R64 coordinates",
            )

        if logical_key in self._validated_samples:
            return data_arrays, geometry_arrays

        self._audit_condition_cache(record, data_arrays, logical_key)

        expected_selection = (
            data_arrays["target_visible_support"]
            & data_arrays["depth_estimator_valid_support"]
        )
        if not np.array_equal(
            data_arrays["roi_selection_support"], expected_selection
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"roi_selection_support is not the exact support intersection: {logical_key}"
            )
        depth_valid = np.isfinite(data_arrays["estimated_depth"]) & (
            data_arrays["estimated_depth"] > 0
        )
        if not np.array_equal(
            data_arrays["depth_estimator_valid_support"], depth_valid
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"depth estimator validity mask mismatch: {logical_key}"
            )
        if int(expected_selection.sum()) < 64:
            raise ObjaverseSceneRoiDatasetError(
                f"ROI selection support is too small: {logical_key}"
            )

        selected = select_scene_roi_from_depth(
            data_arrays["estimated_depth"],
            data_arrays["target_visible_support"],
            data_arrays["depth_estimator_valid_support"],
            np.asarray(record["intrinsics_float64"], dtype=np.float64),
            np.asarray(record["cam2world_float64"], dtype=np.float64),
            np.asarray(record["scene_grid_to_world_float64"], dtype=np.float64),
            scene_grid_resolution=self.scene_grid_resolution,
            local_grid_resolution=LOCAL_GRID_RESOLUTION,
            margin_nodes=1,
            minimum_points=64,
        )
        record_start = np.asarray(record["roi_start_ijk"], dtype=np.int32)
        if (
            not np.array_equal(selected.roi_start_ijk, data_arrays["roi_start_ijk"])
            or not np.array_equal(selected.roi_start_ijk, record_start)
            or selected.support_point_count != record["roi_support_point_count"]
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"depth-selected ROI/cache/manifest mismatch: {logical_key}"
            )

        rebuilt = compute_scene_roi_geometry(
            intrinsics=torch.from_numpy(data_arrays["intrinsics"]),
            cam2world=torch.from_numpy(data_arrays["cam2world"]),
            scene_grid_to_world=torch.from_numpy(
                data_arrays["scene_grid_to_world"]
            ),
            roi_start_ijk=torch.from_numpy(data_arrays["roi_start_ijk"]),
            image_resolution=(s, s),
            scene_grid_resolution=self.scene_grid_resolution,
            local_grid_resolution=LOCAL_GRID_RESOLUTION,
        )
        expected_geometry = {
            "scene_indices_xyz": rebuilt.scene_indices_xyz[0].numpy().astype(
                np.uint16
            ),
            "feature_queries_ndc": rebuilt.projection.feature_queries_ndc[0].numpy(),
            "depth_queries_ndc": rebuilt.projection.depth_queries_ndc[0].numpy(),
            "grid_camera_depth": rebuilt.projection.grid_depth[0].numpy(),
            "in_camera_mask": rebuilt.projection.in_camera[0].numpy(),
            "cell_size_camera_metric": rebuilt.projection.cell_size[0].numpy(),
        }
        for name, expected in expected_geometry.items():
            actual = geometry_arrays[name]
            equal = (
                np.array_equal(actual, expected)
                if actual.dtype == np.bool_ or np.issubdtype(actual.dtype, np.integer)
                else np.allclose(actual, expected, rtol=0.0, atol=2e-6)
            )
            if not equal:
                raise ObjaverseSceneRoiDatasetError(
                    f"derived geometry mismatch for {name}: {logical_key}"
                )
        for name, actual, expected in (
            (
                "local_to_world",
                data_arrays["local_to_world"],
                rebuilt.local_to_world[0].numpy(),
            ),
            (
                "world_to_local",
                data_arrays["world_to_local"],
                rebuilt.world_to_local[0].numpy(),
            ),
        ):
            if not np.allclose(actual, expected, rtol=0.0, atol=2e-6):
                raise ObjaverseSceneRoiDatasetError(
                    f"{name} does not match ROI geometry: {logical_key}"
                )

        masked_depth = np.where(
            data_arrays["roi_selection_support"],
            data_arrays["estimated_depth"],
            0.0,
        ).astype(np.float32)
        target_support = _nearest_sample(
            data_arrays["roi_selection_support"],
            geometry_arrays["depth_queries_ndc"],
        ) > 0.5
        if not np.array_equal(
            geometry_arrays["target_support_mask"], target_support
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"target_support_mask mismatch: {logical_key}"
            )
        field = compute_depth_aware_field(
            torch.from_numpy(masked_depth)[None, None],
            rebuilt.projection,
            depth_band_radius=2,
        )
        if not np.allclose(
            geometry_arrays["sampled_metric_depth"],
            field.sampled_depth[0].numpy(),
            rtol=0.0,
            atol=2e-6,
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"sampled_metric_depth mismatch: {logical_key}"
            )
        if not np.array_equal(
            geometry_arrays["depth_valid_mask"],
            field.depth_valid_mask[0, :, 0].numpy(),
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"depth_valid_mask mismatch: {logical_key}"
            )
        if not np.array_equal(
            geometry_arrays["ray_valid_mask"],
            geometry_arrays["in_camera_mask"],
        ):
            raise ObjaverseSceneRoiDatasetError(
                f"baseline ray_valid_mask must equal in_camera_mask: {logical_key}"
            )
        if (
            geometry_arrays["depth_valid_mask"]
            & ~geometry_arrays["target_support_mask"]
        ).any():
            raise ObjaverseSceneRoiDatasetError(
                f"depth_valid_mask escapes target support: {logical_key}"
            )

        manifest_pairs = (
            ("intrinsics_float64", "intrinsics"),
            ("cam2world_float64", "cam2world"),
            ("scene_grid_to_world_float64", "scene_grid_to_world"),
            ("local_to_world_float64", "local_to_world"),
            ("world_to_local_float64", "world_to_local"),
        )
        for manifest_name, cache_name in manifest_pairs:
            expected = np.asarray(record[manifest_name], dtype=np.float64).astype(
                np.float32
            )
            if not np.array_equal(expected, data_arrays[cache_name]):
                raise ObjaverseSceneRoiDatasetError(
                    f"manifest/cache {cache_name} mismatch: {logical_key}"
                )
        return data_arrays, geometry_arrays

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        logical_key = str(record["logical_key"])
        data, geometry = self._load_and_validate(record)
        self._validated_samples.add(logical_key)
        masked_depth = np.where(
            data["roi_selection_support"], data["estimated_depth"], 0.0
        ).astype(np.float32)
        return {
            "x_0": torch.from_numpy(data["x_0"]),
            "cond": torch.from_numpy(data["crop_rgb"]).permute(2, 0, 1).float().div_(255.0),
            "scene_cond": torch.from_numpy(data["scene_rgb"]).permute(2, 0, 1).float().div_(255.0),
            "depth": torch.from_numpy(masked_depth[None]),
            "scene_feature_queries_ndc": torch.from_numpy(
                geometry["feature_queries_ndc"]
            ),
            "scene_depth_queries_ndc": torch.from_numpy(
                geometry["depth_queries_ndc"]
            ),
            "scene_grid_camera_depth": torch.from_numpy(
                geometry["grid_camera_depth"]
            ),
            "scene_in_camera_mask": torch.from_numpy(
                geometry["in_camera_mask"]
            ),
            "scene_cell_size_camera_metric": torch.from_numpy(
                geometry["cell_size_camera_metric"]
            ),
            "scene_target_support_mask": torch.from_numpy(
                geometry["target_support_mask"]
            ),
            "scene_depth_estimator_valid_mask": torch.from_numpy(
                data["depth_estimator_valid_support"]
            ),
            "scene_roi_start_ijk": torch.from_numpy(data["roi_start_ijk"]).long(),
            "scene_grid_resolution": torch.tensor(
                self.scene_grid_resolution, dtype=torch.int64
            ),
            "_dataset_name": "objaverse-scene-roi",
            "_sha256": logical_key,
        }

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - Samples: {len(self):,}\n"
            f"  - Scene grid: R{self.scene_grid_resolution}\n"
            f"  - Local grid: R{LOCAL_GRID_RESOLUTION}\n"
            f"  - Scene image: {self.scene_image_size}\n"
            f"  - Manifest: {self.manifest_sha256}"
        )


__all__ = [
    "OBJAVERSE_SCENE_ROI_SCHEMA",
    "PROVENANCE_ARTIFACT_NAMES",
    "ObjaverseSceneRoiDataset",
    "ObjaverseSceneRoiDatasetError",
]
