"""Fail-closed adaptive scene-conditioning dataset."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from ..pipelines.adaptive_scene_conditioning import (
    AdaptiveSceneConditioningRequest,
    prepare_adaptive_scene_conditioning_request,
)
from ..utils.adaptive_scene_conditioning_contract import (
    ADAPTIVE_SCENE_CACHE_SCHEMA,
    ADAPTIVE_SCENE_MANIFEST_SCHEMA,
    DEVELOPMENT_MANIFEST_PUBLICATION_TIER,
    AdaptiveSceneContractError,
    AdaptiveSceneRunContract,
    ordered_logical_key_sha256,
    sha256_file,
    validate_manifest_header,
    validate_scoped_mesh_policy,
)
from ..utils.adaptive_scene_preprocessing import (
    adaptive_scene_source_from_bundle,
)


class AdaptiveSceneConditioningDatasetError(AdaptiveSceneContractError):
    """Raised before an unsealed/mixed adaptive sample reaches training."""


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as exc:
        raise AdaptiveSceneConditioningDatasetError(
            f"failed to read JSON artifact: {path}"
        ) from exc
    if not isinstance(value, Mapping):
        raise AdaptiveSceneConditioningDatasetError(
            f"JSON root must be a mapping: {path}"
        )
    return value


def _load_npz_bytes(payload: bytes, *, label: str) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            return {
                name: np.ascontiguousarray(np.asarray(archive[name]))
                for name in archive.files
            }
    except (OSError, ValueError) as exc:
        raise AdaptiveSceneConditioningDatasetError(
            f"failed to read NPZ artifact: {label}"
        ) from exc


def _load_json_bytes(payload: bytes, *, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise AdaptiveSceneConditioningDatasetError(
            f"failed to read JSON artifact: {label}"
        ) from exc
    if not isinstance(value, Mapping):
        raise AdaptiveSceneConditioningDatasetError(
            f"JSON root must be a mapping: {label}"
        )
    return value


def _float32_array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value, dtype="<f4"))
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


class AdaptiveSceneConditioningDataset(Dataset):
    """Load one crop-global/original-camera R16 sample per logical object."""

    RESUME_IDENTITY_VERSION = "adaptive-scene-conditioning-resume-v2"
    requires_exact_unprefetched_resume = True

    def __init__(
        self,
        manifest_path: str,
        *,
        verify_cache_on_first_access: bool = True,
        expected_manifest_sha256: str | None = None,
        expected_run_contract_sha256: str | None = None,
    ) -> None:
        if verify_cache_on_first_access is not True:
            raise ValueError("adaptive cache verification cannot be disabled")
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.root = self.manifest_path.parent
        self.manifest_sha256 = sha256_file(self.manifest_path)
        if expected_manifest_sha256 is None:
            raise AdaptiveSceneConditioningDatasetError(
                "caller-pinned expected_manifest_sha256 is required"
            )
        if expected_manifest_sha256 != self.manifest_sha256:
            raise AdaptiveSceneConditioningDatasetError(
                "caller-pinned manifest SHA mismatch"
            )
        manifest = _read_json(self.manifest_path)
        if set(manifest) != {"header", "records"}:
            raise AdaptiveSceneConditioningDatasetError(
                "adaptive manifest root schema mismatch"
            )
        header = manifest["header"]
        records = manifest["records"]
        if not isinstance(header, Mapping) or not isinstance(records, list):
            raise AdaptiveSceneConditioningDatasetError(
                "adaptive manifest header/records types are invalid"
            )
        self.run_contract = validate_manifest_header(header)
        self.header = dict(header)
        if expected_run_contract_sha256 is None:
            raise AdaptiveSceneConditioningDatasetError(
                "caller-pinned expected_run_contract_sha256 is required"
            )
        if expected_run_contract_sha256 != self.run_contract.sha256:
            raise AdaptiveSceneConditioningDatasetError(
                "caller-pinned run contract SHA mismatch"
            )
        validate_scoped_mesh_policy(
            parent_contract_sha256=self.run_contract.parent_contract_sha256,
            contract_precedence_identity=(
                self.run_contract.contract_precedence_identity
            ),
            input_profile=self.run_contract.input_profile,
            roi_algorithm=self.run_contract.roi_algorithm,
            target_mesh_containment_policy=(
                self.run_contract.target_mesh_containment_policy
            ),
        )
        if header["sample_count"] != len(records):
            raise AdaptiveSceneConditioningDatasetError(
                "adaptive manifest sample_count mismatch"
            )
        expected_record_keys = {
            "record_type",
            "logical_key",
            "run_contract_sha256",
            "source_metadata",
            "source_bundle",
            "conditioning_cache",
            "point_audit",
            "receipt",
            "x0",
            "x0_receipt",
            "x0_array_sha256",
            "raw_artifact_set_sha256",
            "source_provenance_sha256",
            "points_to_world_sha256",
            "latent_encoder_identity_sha256",
            "target_mesh_containment_policy",
            "local_to_world_sha256",
        }
        normalized_records: list[dict[str, Any]] = []
        logical_keys: list[str] = []
        seen: set[str] = set()
        for raw in records:
            if not isinstance(raw, Mapping) or set(raw) != expected_record_keys:
                raise AdaptiveSceneConditioningDatasetError(
                    "adaptive sample record schema mismatch"
                )
            record = dict(raw)
            logical_key = record["logical_key"]
            if (
                record["record_type"] != "sample"
                or not isinstance(logical_key, str)
                or not logical_key
                or logical_key in seen
            ):
                raise AdaptiveSceneConditioningDatasetError(
                    "adaptive sample logical key is invalid/duplicate"
                )
            seen.add(logical_key)
            logical_keys.append(logical_key)
            if record["run_contract_sha256"] != self.run_contract.sha256:
                raise AdaptiveSceneConditioningDatasetError(
                    f"sample run contract mismatch: {logical_key}"
                )
            if (
                record["target_mesh_containment_policy"]
                != self.run_contract.target_mesh_containment_policy
            ):
                raise AdaptiveSceneConditioningDatasetError(
                    f"sample target-mesh policy mismatch: {logical_key}"
                )
            if (
                record["latent_encoder_identity_sha256"]
                != self.run_contract.latent_encoder_identity_sha256
            ):
                raise AdaptiveSceneConditioningDatasetError(
                    f"sample latent-encoder identity mismatch: {logical_key}"
                )
            for name in (
                "source_metadata",
                "source_bundle",
                "conditioning_cache",
                "point_audit",
                "receipt",
                "x0",
                "x0_receipt",
            ):
                artifact = record[name]
                if not isinstance(artifact, Mapping) or set(artifact) != {
                    "path",
                    "sha256",
                }:
                    raise AdaptiveSceneConditioningDatasetError(
                        f"invalid {name} artifact: {logical_key}"
                    )
            for name in (
                "x0_array_sha256",
                "raw_artifact_set_sha256",
                "source_provenance_sha256",
                "points_to_world_sha256",
                "latent_encoder_identity_sha256",
                "local_to_world_sha256",
            ):
                digest = record[name]
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest)
                ):
                    raise AdaptiveSceneConditioningDatasetError(
                        f"invalid {name}: {logical_key}"
                    )
            normalized_records.append(record)
        if ordered_logical_key_sha256(logical_keys) != header[
            "ordered_logical_key_sha256"
        ]:
            raise AdaptiveSceneConditioningDatasetError(
                "ordered logical-key hash mismatch"
            )
        self.records = normalized_records
        self._validated_samples: set[str] = set()

    def __len__(self) -> int:
        return len(self.records)

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": self.RESUME_IDENTITY_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "run_contract_sha256": self.run_contract.sha256,
            "ordered_logical_key_sha256": self.header[
                "ordered_logical_key_sha256"
            ],
            "dataset_length": len(self),
            "prefetch_data": False,
        }

    def _artifact_path(self, artifact: Mapping[str, str]) -> Path:
        value = artifact["path"]
        if not isinstance(value, str) or not value:
            raise AdaptiveSceneConditioningDatasetError("artifact path is invalid")
        path = (self.root / value).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise AdaptiveSceneConditioningDatasetError(
                "artifact path escapes manifest root"
            ) from exc
        return path

    def _read_verified_artifact(
        self, artifact: Mapping[str, str], logical_key: str
    ) -> bytes:
        """Hash exactly the bytes that will be parsed on every access."""
        path = self._artifact_path(artifact)
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise AdaptiveSceneConditioningDatasetError(
                f"failed to read artifact: {logical_key}/{path.name}"
            ) from exc
        if hashlib.sha256(payload).hexdigest() != artifact["sha256"]:
            raise AdaptiveSceneConditioningDatasetError(
                f"artifact digest mismatch: {logical_key}/{path.name}"
            )
        return payload

    @staticmethod
    def _compare_arrays(
        actual: Mapping[str, np.ndarray],
        expected: Mapping[str, np.ndarray],
        *,
        label: str,
    ) -> None:
        if set(actual) != set(expected):
            raise AdaptiveSceneConditioningDatasetError(
                f"{label} array schema mismatch"
            )
        for name in expected:
            lhs = np.asarray(actual[name])
            rhs = np.asarray(expected[name])
            if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape or not np.array_equal(
                lhs, rhs
            ):
                raise AdaptiveSceneConditioningDatasetError(
                    f"{label} bitwise array mismatch: {name}"
                )

    def _load_sample(
        self, record: Mapping[str, Any]
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        logical_key = str(record["logical_key"])
        artifact_names = (
            "source_metadata",
            "source_bundle",
            "conditioning_cache",
            "point_audit",
            "receipt",
            "x0",
            "x0_receipt",
        )
        payloads = {
            name: self._read_verified_artifact(record[name], logical_key)
            for name in artifact_names
        }
        cache = _load_npz_bytes(
            payloads["conditioning_cache"], label=f"{logical_key}/conditioning"
        )
        x0_arrays = _load_npz_bytes(payloads["x0"], label=f"{logical_key}/x0")
        if set(x0_arrays) != {"x_0"}:
            raise AdaptiveSceneConditioningDatasetError("x0 cache schema mismatch")
        x0 = x0_arrays["x_0"]
        if x0.shape != (8, 16, 16, 16) or x0.dtype != np.float32:
            raise AdaptiveSceneConditioningDatasetError("x0 tensor contract mismatch")
        if _float32_array_sha256(x0) != record["x0_array_sha256"]:
            raise AdaptiveSceneConditioningDatasetError("x0 array hash mismatch")
        if logical_key not in self._validated_samples:
            self._audit_sample_once(record, payloads, cache, x0)
            self._validated_samples.add(logical_key)
        return cache, x0

    def _audit_sample_once(
        self,
        record: Mapping[str, Any],
        payloads: Mapping[str, bytes],
        cache: Mapping[str, np.ndarray],
        x0: np.ndarray,
    ) -> None:
        logical_key = str(record["logical_key"])
        source_metadata = _load_json_bytes(
            payloads["source_metadata"], label=f"{logical_key}/source_metadata"
        )
        source_arrays = _load_npz_bytes(
            payloads["source_bundle"], label=f"{logical_key}/source_bundle"
        )
        source = adaptive_scene_source_from_bundle(source_metadata, source_arrays)
        if (
            source_metadata["source_provenance_sha256"]
            != record["source_provenance_sha256"]
            or source.source_provenance["points_to_world_sha256"]
            != record["points_to_world_sha256"]
        ):
            raise AdaptiveSceneConditioningDatasetError(
                "raw/normalized source cryptographic join mismatch"
            )
        prepared = prepare_adaptive_scene_conditioning_request(
            AdaptiveSceneConditioningRequest(source, self.run_contract)
        )
        if prepared.logical_key != logical_key:
            raise AdaptiveSceneConditioningDatasetError(
                "source-derived logical key mismatch"
            )
        expected_cache = prepared.fixed_model_arrays()
        expected_cache["cache_schema_utf8"] = np.frombuffer(
            ADAPTIVE_SCENE_CACHE_SCHEMA.encode("utf-8"), dtype=np.uint8
        ).copy()
        self._compare_arrays(cache, expected_cache, label="conditioning cache")
        self._compare_arrays(
            _load_npz_bytes(
                payloads["point_audit"], label=f"{logical_key}/point_audit"
            ),
            prepared.variable_audit_arrays(),
            label="point audit",
        )
        receipt = _load_json_bytes(
            payloads["receipt"], label=f"{logical_key}/receipt"
        )
        if receipt != dict(prepared.receipt):
            raise AdaptiveSceneConditioningDatasetError("receipt replay mismatch")
        if (
            _float32_array_sha256(prepared.geometry.local_to_world.numpy())
            != record["local_to_world_sha256"]
        ):
            raise AdaptiveSceneConditioningDatasetError(
                "local_to_world/x0 geometry receipt mismatch"
            )
        if not np.isfinite(x0).all():
            raise AdaptiveSceneConditioningDatasetError("x0 is non-finite")
        x0_receipt = _load_json_bytes(
            payloads["x0_receipt"], label=f"{logical_key}/x0_receipt"
        )
        if (
            x0_receipt.get("logical_key") != logical_key
            or x0_receipt.get("x0_array_sha256") != record["x0_array_sha256"]
            or x0_receipt.get("local_to_world_sha256")
            != record["local_to_world_sha256"]
            or x0_receipt.get("latent_encoder_identity_sha256")
            != record["latent_encoder_identity_sha256"]
        ):
            raise AdaptiveSceneConditioningDatasetError("x0 receipt join mismatch")
        if (
            self.run_contract.manifest_publication_tier
            == DEVELOPMENT_MANIFEST_PUBLICATION_TIER
        ):
            if x0_receipt.get("runnable") is not False:
                raise AdaptiveSceneConditioningDatasetError(
                    "development x0 receipt was promoted to runnable"
                )
        elif (
            x0_receipt.get("sample_posterior") is not False
            or x0_receipt.get("latent_domain") != "raw"
            or x0_receipt.get("normalization") != "none"
        ):
            raise AdaptiveSceneConditioningDatasetError(
                "production x0 receipt contract mismatch"
            )

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        logical_key = str(record["logical_key"])
        cache, x0 = self._load_sample(record)
        return {
            "x_0": torch.from_numpy(x0.copy()),
            "cond": torch.from_numpy(cache["crop_rgb8"].copy())
            .permute(2, 0, 1)
            .float()
            .div_(255.0),
            "scene_cond": torch.from_numpy(cache["scene_rgb8"].copy())
            .permute(2, 0, 1)
            .float()
            .div_(255.0),
            "depth": torch.from_numpy(
                cache["conditioning_depth_planar_world"][None].copy()
            ),
            "scene_feature_queries_ndc": torch.from_numpy(
                cache["feature_queries_ndc"].copy()
            ),
            "scene_depth_queries_ndc": torch.from_numpy(
                cache["depth_queries_ndc"].copy()
            ),
            "scene_grid_camera_depth": torch.from_numpy(
                cache["grid_camera_depth"].copy()
            ),
            "scene_grid_ray_forward_cosine": torch.from_numpy(
                cache["grid_ray_forward_cosine"].copy()
            ),
            "scene_in_camera_mask": torch.from_numpy(
                cache["in_camera_mask"].copy()
            ),
            "scene_cell_size_camera_metric": torch.from_numpy(
                cache["cell_size_camera_metric"].copy()
            ),
            "scene_target_support_mask": torch.from_numpy(
                cache["target_support_mask"].copy()
            ),
            "scene_depth_estimator_valid_mask": torch.from_numpy(
                cache["target_visible_support"].copy()
            ),
            "scene_roi_center": torch.from_numpy(cache["roi_center_scene"].copy()),
            "scene_roi_side": torch.from_numpy(cache["roi_side_scene"].copy()),
            "scene_z_start_camera": torch.from_numpy(
                cache["z_start_camera"].copy()
            ),
            "scene_local_to_world": torch.from_numpy(
                cache["local_to_world"].copy()
            ),
            "scene_crop_box": torch.from_numpy(cache["crop_box_full"].copy()),
            "scene_a_crop": torch.from_numpy(
                cache["a_crop_full_to_output"].copy()
            ),
            "scene_k_crop_audit": torch.from_numpy(
                cache["k_crop_audit"].copy()
            ),
            "scene_roi_support_category_counts": torch.from_numpy(
                cache["support_category_counts"].copy()
            ),
            "scene_frustum_inside_ratios": torch.from_numpy(
                cache["frustum_inside_ratios"].copy()
            ),
            "scene_frustum_inside_counts": torch.from_numpy(
                cache["frustum_inside_counts"].copy()
            ),
            "scene_frustum_max_signed_lateral_violation_pixels": torch.from_numpy(
                cache["frustum_max_signed_lateral_violation_pixels"].copy()
            ),
            "scene_frustum_max_signed_violation_world": torch.from_numpy(
                cache["frustum_max_signed_violation_world"].copy()
            ),
            "scene_frustum_max_lateral_overhang_pixels": torch.from_numpy(
                cache["frustum_max_lateral_overhang_pixels"].copy()
            ),
            "scene_frustum_max_lateral_overhang_world": torch.from_numpy(
                cache["frustum_max_lateral_overhang_world"].copy()
            ),
            "_dataset_name": "adaptive-scene-conditioning",
            "_sha256": logical_key,
        }

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - Samples: {len(self):,}\n"
            f"  - Geometry: {self.run_contract.roi_algorithm}\n"
            f"  - Run contract: {self.run_contract.sha256}\n"
            f"  - Manifest: {self.manifest_sha256}"
        )


__all__ = [
    "AdaptiveSceneConditioningDataset",
    "AdaptiveSceneConditioningDatasetError",
]
