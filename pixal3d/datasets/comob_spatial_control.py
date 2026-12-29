"""Fail-closed COMOB dataset for Phase-2 spatial-control training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .sparse_structure_latent import SparseStructureLatentVisMixin
from ..utils.comob_spatial_control_contract import (
    SOURCE_MANIFEST_SCHEMA,
    TARGET_GT_SCHEMA,
    TRAINING_MANIFEST_SCHEMA,
    ComobContractError,
    load_canonical_json_object,
    load_sealed_jsonl,
    require_manifest_header,
    resolve_artifact_path,
    role_source_sha256_identity,
    sha256_file,
    validate_control_cache_arrays,
    validate_control_contract_identity,
    validate_control_cache_metadata,
    validate_target_cache_arrays,
    validate_target_cache_metadata,
    verify_sealed_file,
)


class ComobSpatialControlDataset(SparseStructureLatentVisMixin, Dataset):
    """Load one target object and its leave-one-out scene control per record.

    ``manifest_path`` is a sealed final training manifest. Both image regimes
    live in the same control cache; ``condition_image_mode`` only selects which
    tensor to return, so all four ablations share exact record order. Every
    selected non-target role contributes its complete mesh triangle shell and
    canonical xyz mean-normal field; target pixels/depth never define that shell.
    """

    RESUME_IDENTITY_VERSION = "comob-dataset-resume-v2"

    def __init__(
        self,
        manifest_path: str,
        *,
        condition_image_mode: str,
        expected_source_kind: str = "production",
        verify_cache_on_first_access: bool = True,
        enable_visualization: bool = False,
        pretrained_ss_dec: Optional[str] = None,
        ss_dec_path: Optional[str] = None,
        ss_dec_ckpt: Optional[str] = None,
        ss_dec_config_sha256: Optional[str] = None,
        ss_dec_checkpoint_sha256: Optional[str] = None,
    ) -> None:
        if condition_image_mode not in {"amodal", "occluded"}:
            raise ValueError(
                "condition_image_mode must be either 'amodal' or 'occluded'"
            )
        if expected_source_kind not in {"development", "production"}:
            raise ValueError(
                "expected_source_kind must be 'development' or 'production'"
            )
        if verify_cache_on_first_access is not True:
            raise ValueError(
                "COMOB cache verification is fail-closed and cannot be disabled"
            )
        if pretrained_ss_dec:
            raise ValueError(
                "COMOB visualization never accepts remote decoder aliases"
            )
        decoder_options = (
            ss_dec_path,
            ss_dec_ckpt,
            ss_dec_config_sha256,
            ss_dec_checkpoint_sha256,
        )
        self.visualization_identity: dict[str, Any] = {"enabled": False}
        if enable_visualization:
            if any(not value for value in decoder_options):
                raise ValueError(
                    "COMOB visualization requires local path/checkpoint plus "
                    "both expected SHA-256 digests"
                )
            assert ss_dec_path is not None
            assert ss_dec_ckpt is not None
            assert ss_dec_config_sha256 is not None
            assert ss_dec_checkpoint_sha256 is not None
            decoder_root = Path(ss_dec_path).resolve()
            decoder_config = decoder_root / "config.json"
            decoder_checkpoint = (
                decoder_root / "ckpts" / f"decoder_{ss_dec_ckpt}.pt"
            )
            for path in (decoder_config, decoder_checkpoint):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"required local visualization decoder file is missing: {path}"
                    )
            for path, expected in (
                (decoder_config, ss_dec_config_sha256),
                (decoder_checkpoint, ss_dec_checkpoint_sha256),
            ):
                if (
                    len(expected) != 64
                    or any(char not in "0123456789abcdef" for char in expected)
                    or sha256_file(path) != expected
                ):
                    raise ComobContractError(
                        f"local visualization decoder digest mismatch: {path}"
                    )
            ss_dec_path = str(decoder_root)
            self.visualization_identity = {
                "enabled": True,
                "config_sha256": ss_dec_config_sha256,
                "checkpoint_sha256": ss_dec_checkpoint_sha256,
            }
        elif any(value is not None for value in decoder_options):
            raise ValueError(
                "decoder options require enable_visualization=True"
            )
        self.enable_visualization = bool(enable_visualization)
        SparseStructureLatentVisMixin.__init__(
            self,
            pretrained_ss_dec="",
            ss_dec_path=ss_dec_path if self.enable_visualization else None,
            ss_dec_ckpt=ss_dec_ckpt if self.enable_visualization else None,
        )
        self.normalization = None
        self.value_range = (0, 1)
        self.condition_image_mode = condition_image_mode
        self.manifest_path = Path(manifest_path).resolve()
        self.final_manifest_sha256 = verify_sealed_file(self.manifest_path)
        records = load_sealed_jsonl(self.manifest_path)
        self.header = dict(
            require_manifest_header(records, TRAINING_MANIFEST_SCHEMA)
        )
        if self.header.get("source_kind") != expected_source_kind:
            raise ComobContractError(
                "final manifest source_kind mismatch: "
                f"{self.header.get('source_kind')!r} != {expected_source_kind!r}"
            )
        if self.header.get("latent_domain") != "raw":
            raise ComobContractError("COMOB x_0 cache must use raw latent domain")
        if self.header.get("normalization") != "none":
            raise ComobContractError("COMOB dataset must not normalize cached x_0")
        if self.header.get("image_modes") != ["amodal", "occluded"]:
            raise ComobContractError("final manifest does not own both image modes")
        expected_target_contract = {
            "target_gt_schema": TARGET_GT_SCHEMA,
            "dual_grid": {
                "grid_size": 1024,
                "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                "face_weight": 1.0,
                "boundary_weight": 0.2,
                "regularization_weight": 0.01,
                "offset_quantization": (
                    "clamp_0_1_times_255_uint8_truncate"
                ),
            },
            "sample_posterior": False,
            "latent_dtype": "float32",
            "latent_shape": [8, 16, 16, 16],
            "latent_domain": "raw",
            "normalization": "none",
        }
        for field, expected in expected_target_contract.items():
            if self.header.get(field) != expected:
                raise ComobContractError(
                    f"final manifest target {field} mismatch"
                )
        target_implementation = self.header.get("implementation")
        if not isinstance(target_implementation, Mapping) or not target_implementation:
            raise ComobContractError(
                "final manifest lacks target implementation identity"
            )
        self.target_implementation = dict(target_implementation)
        control_contract = self.header.get("control_contract")
        if not isinstance(control_contract, Mapping):
            raise ComobContractError(
                "final manifest lacks verified control_contract"
            )
        validate_control_contract_identity(
            control_contract,
            label="final control contract",
        )
        self.control_contract = dict(control_contract)

        source_path_value = self.header.get("source_manifest_path")
        if not isinstance(source_path_value, str):
            raise ComobContractError("final manifest lacks source_manifest_path")
        self.source_manifest_path = resolve_artifact_path(
            self.manifest_path, source_path_value
        )
        source_records = load_sealed_jsonl(self.source_manifest_path)
        source_header = require_manifest_header(
            source_records,
            SOURCE_MANIFEST_SCHEMA,
        )
        self.source_manifest_sha256 = verify_sealed_file(self.source_manifest_path)
        if self.source_manifest_sha256 != self.header.get(
            "source_manifest_sha256"
        ):
            raise ComobContractError("final/source manifest digest mismatch")
        if source_header.get("source_kind") != self.header.get("source_kind"):
            raise ComobContractError("final/source manifest kind mismatch")
        source_candidates = source_records[1:]
        if source_header.get("candidate_count") != len(source_candidates):
            raise ComobContractError("source manifest candidate_count mismatch")
        if any(
            record.get("record_type") != "candidate"
            or not isinstance(record.get("logical_key"), str)
            or not record["logical_key"]
            for record in source_candidates
        ):
            raise ComobContractError("source manifest contains invalid candidate")
        self.source_by_key = {
            str(record["logical_key"]): record for record in source_candidates
        }
        if len(self.source_by_key) != len(source_candidates):
            raise ComobContractError(
                "source manifest contains duplicate logical key"
            )

        self.records = [dict(record) for record in records[1:]]
        if self.header.get("sample_count") != len(self.records):
            raise ComobContractError("final manifest sample_count mismatch")
        if not self.records:
            raise ComobContractError("final manifest contains no training samples")
        keys = [record.get("logical_key") for record in self.records]
        if any(not isinstance(key, str) or not key for key in keys):
            raise ComobContractError("final manifest contains invalid logical key")
        if len(set(keys)) != len(keys):
            raise ComobContractError("final manifest contains duplicate logical key")
        for record in self.records:
            self._validate_record_structure(record)
        self._verified_paths: set[Path] = set()

    def _validate_record_structure(self, record: Mapping[str, Any]) -> None:
        if record.get("record_type") != "sample":
            raise ComobContractError("final manifest contains a non-sample record")
        if record.get("source_manifest_sha256") != self.source_manifest_sha256:
            raise ComobContractError(
                f"record source hash mismatch: {record.get('logical_key')}"
            )
        if record.get("source_kind") != self.header["source_kind"]:
            raise ComobContractError(
                f"record source kind mismatch: {record.get('logical_key')}"
            )
        logical_key = str(record.get("logical_key"))
        source = self.source_by_key.get(logical_key)
        if source is None:
            raise ComobContractError(
                f"final sample is absent from source manifest: {logical_key}"
            )
        for field in (
            "sample_key",
            "scene_id",
            "target_object_index",
            "target_role",
            "view_idx",
            "context_roles",
        ):
            if record.get(field) != source.get(field):
                raise ComobContractError(
                    f"final/source {field} mismatch: {logical_key}"
                )
        context_roles = record.get("context_roles")
        if (
            not isinstance(context_roles, list)
            or not context_roles
            or any(not isinstance(role, str) or not role for role in context_roles)
            or len(set(context_roles)) != len(context_roles)
        ):
            raise ComobContractError(
                f"sample has invalid context roles: {record.get('logical_key')}"
            )
        if record.get("target_role") in context_roles:
            raise ComobContractError(
                f"target leaked into context: {record.get('logical_key')}"
            )
        verified_control_identity = record.get("verified_control_identity")
        if not isinstance(verified_control_identity, Mapping):
            raise ComobContractError(
                f"sample lacks verified_control_identity: {logical_key}"
            )
        expected_role_sources = role_source_sha256_identity(source)
        if (
            verified_control_identity.get("role_source_sha256")
            != expected_role_sources
        ):
            raise ComobContractError(
                f"final/source control digest mismatch: {logical_key}"
            )
        mesh_geometry = verified_control_identity.get(
            "mesh_geometry_sha256"
        )
        if (
            not isinstance(mesh_geometry, Mapping)
            or set(mesh_geometry) != set(expected_role_sources)
            or any(
                not isinstance(digest, str)
                or len(digest) != 64
                or any(
                    char not in "0123456789abcdef" for char in digest
                )
                for digest in mesh_geometry.values()
            )
            or record.get("mesh_geometry_sha256") != mesh_geometry
        ):
            raise ComobContractError(
                f"final control geometry identity mismatch: {logical_key}"
            )
        for field in (
            "target_object_index",
            "view_idx",
            "union_occupied_cell_count",
            "union_normal_valid_cell_count",
        ):
            value = record.get(field)
            minimum = (
                1
                if field
                in {
                    "union_occupied_cell_count",
                    "union_normal_valid_cell_count",
                }
                else 0
            )
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise ComobContractError(
                    f"sample has invalid {field}: {record.get('logical_key')}"
                )
        if (
            record["union_normal_valid_cell_count"]
            > record["union_occupied_cell_count"]
        ):
            raise ComobContractError(
                "sample normal-valid count exceeds occupied count: "
                f"{record.get('logical_key')}"
            )
        for field in (
            "visibility_fraction",
            "camera_angle_x",
            "camera_distance",
            "mesh_scale",
        ):
            value = record.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ComobContractError(
                    f"sample has invalid {field}: {record.get('logical_key')}"
                )
            numeric = float(value)
            if not math.isfinite(numeric) or numeric <= 0:
                raise ComobContractError(
                    f"sample has invalid {field}: {record.get('logical_key')}"
                )
        if float(record["visibility_fraction"]) > 1:
            raise ComobContractError(
                f"visibility_fraction exceeds one: {record.get('logical_key')}"
            )
        for field in ("control_cache", "target_x0_cache"):
            artifact = record.get(field)
            if not isinstance(artifact, Mapping):
                raise ComobContractError(
                    f"sample lacks {field}: {record.get('logical_key')}"
                )
            for required in (
                "path",
                "sha256",
                "metadata_path",
                "metadata_sha256",
            ):
                if not isinstance(artifact.get(required), str):
                    raise ComobContractError(
                        f"sample {field} lacks {required}: "
                        f"{record.get('logical_key')}"
                    )
            key_field = "key" if field == "control_cache" else "cache_key"
            cache_key_value = artifact.get(key_field)
            if (
                not isinstance(cache_key_value, str)
                or len(cache_key_value) != 64
                or any(
                    char not in "0123456789abcdef" for char in cache_key_value
                )
            ):
                raise ComobContractError(
                    f"sample {field} has invalid {key_field}: "
                    f"{record.get('logical_key')}"
                )

    def __len__(self) -> int:
        return len(self.records)

    @property
    def resume_identity(self) -> dict[str, Any]:
        """Immutable dataset portion of the trainer sampler identity."""
        return {
            "version": self.RESUME_IDENTITY_VERSION,
            "source_manifest_sha256": self.source_manifest_sha256,
            "final_manifest_sha256": self.final_manifest_sha256,
            "dataset_length": len(self),
            "visualization": self.visualization_identity,
        }

    def _artifact_path(
        self,
        artifact: Mapping[str, Any],
        field: str,
    ) -> Path:
        return resolve_artifact_path(self.manifest_path, artifact[field])

    def _verify_artifact_once(
        self,
        artifact: Mapping[str, Any],
        logical_key: str,
        *,
        cache_kind: str,
        sample_record: Mapping[str, Any],
    ) -> tuple[Path, dict[str, Any]]:
        path = self._artifact_path(artifact, "path")
        metadata_path = self._artifact_path(artifact, "metadata_path")
        for candidate, digest_field in (
            (path, "sha256"),
            (metadata_path, "metadata_sha256"),
        ):
            if candidate not in self._verified_paths:
                actual = sha256_file(candidate)
                expected = artifact[digest_field]
                if actual != expected:
                    raise ComobContractError(
                        f"cache digest mismatch for {logical_key}: "
                        f"{candidate} ({actual} != {expected})"
                    )
                self._verified_paths.add(candidate)
        if metadata_path not in self._verified_paths:
            raise AssertionError("metadata digest was not verified")
        metadata = load_canonical_json_object(metadata_path)
        expected_key = artifact.get("key", artifact.get("cache_key"))
        if cache_kind == "control":
            verified_control_identity = sample_record[
                "verified_control_identity"
            ]
            source_candidate = self.source_by_key[logical_key]
            validate_control_cache_metadata(
                metadata,
                source_manifest_sha256=self.source_manifest_sha256,
                logical_key=logical_key,
                expected_cache_key=expected_key,
                sample_record=sample_record,
                expected_role_source_sha256=role_source_sha256_identity(
                    source_candidate
                ),
                expected_mesh_geometry_sha256=verified_control_identity[
                    "mesh_geometry_sha256"
                ],
                expected_control_contract=self.control_contract,
            )
        elif cache_kind == "target":
            validate_target_cache_metadata(
                metadata,
                source_manifest_sha256=self.source_manifest_sha256,
                logical_key=logical_key,
                expected_cache_key=expected_key,
                expected_implementation=self.target_implementation,
                sample_record=sample_record,
            )
        else:
            raise AssertionError(f"unknown cache kind: {cache_kind}")
        return path, metadata

    @staticmethod
    def _require_array(
        arrays: Mapping[str, np.ndarray],
        name: str,
        shape: tuple[int, ...],
        dtype: np.dtype,
        logical_key: str,
    ) -> np.ndarray:
        if name not in arrays:
            raise ComobContractError(f"cache lacks {name} for {logical_key}")
        value = np.asarray(arrays[name])
        if value.shape != shape or value.dtype != dtype:
            raise ComobContractError(
                f"{name} contract mismatch for {logical_key}: "
                f"{value.shape}/{value.dtype} != {shape}/{dtype}"
            )
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ComobContractError(f"{name} is non-finite for {logical_key}")
        return np.ascontiguousarray(value)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        logical_key = str(record["logical_key"])
        control_path, control_metadata = self._verify_artifact_once(
            record["control_cache"],
            logical_key,
            cache_kind="control",
            sample_record=record,
        )
        latent_path, latent_metadata = self._verify_artifact_once(
            record["target_x0_cache"],
            logical_key,
            cache_kind="target",
            sample_record=record,
        )
        try:
            with np.load(control_path, allow_pickle=False) as control:
                validate_control_cache_arrays(
                    control,
                    logical_key=logical_key,
                    expected_occupied_count=record[
                        "union_occupied_cell_count"
                    ],
                    expected_context_role_count=len(record["context_roles"]),
                    expected_normal_valid_count=record[
                        "union_normal_valid_cell_count"
                    ],
                )
                cond_name = f"cond_{self.condition_image_mode}"
                cond = self._require_array(
                    control, cond_name, (512, 512, 3), np.dtype(np.uint8), logical_key
                )
                depth = self._require_array(
                    control,
                    "visible_depth",
                    (512, 512),
                    np.dtype(np.float32),
                    logical_key,
                )
                occupied = self._require_array(
                    control,
                    "preoccupied_mask",
                    (16, 16, 16),
                    np.dtype(np.bool_),
                    logical_key,
                )
                occupied_normal = self._require_array(
                    control,
                    "preoccupied_surface_normal",
                    (16, 16, 16, 3),
                    np.dtype(np.float32),
                    logical_key,
                )
            with np.load(latent_path, allow_pickle=False) as latent:
                validate_target_cache_arrays(
                    latent,
                    latent_metadata,
                    logical_key=logical_key,
                )
                x_0 = self._require_array(
                    latent,
                    "z",
                    (8, 16, 16, 16),
                    np.dtype(np.float32),
                    logical_key,
                )
        except (OSError, ValueError, KeyError) as exc:
            raise ComobContractError(f"cache decode failed for {logical_key}") from exc

        cond_tensor = torch.from_numpy(cond).permute(2, 0, 1).float().div_(255.0)
        depth_tensor = torch.from_numpy(depth[None])
        occupied_tensor = torch.from_numpy(occupied)
        occupied_normal_tensor = torch.from_numpy(occupied_normal)
        x_0_tensor = torch.from_numpy(x_0)
        if not bool(occupied_tensor.any()):
            raise ComobContractError(f"preoccupied_mask is empty for {logical_key}")
        return {
            "x_0": x_0_tensor,
            "cond": cond_tensor,
            "depth": depth_tensor,
            "preoccupied_mask": occupied_tensor,
            "preoccupied_surface_normal": occupied_normal_tensor,
            "camera_angle_x": torch.tensor(
                float(record["camera_angle_x"]), dtype=torch.float32
            ),
            "camera_distance": torch.tensor(
                float(record["camera_distance"]), dtype=torch.float32
            ),
            "mesh_scale": torch.tensor(
                float(record["mesh_scale"]), dtype=torch.float32
            ),
            "view_idx": torch.tensor(int(record["view_idx"]), dtype=torch.int64),
            "_dataset_name": f"comob-{self.header['source_kind']}",
            "_sha256": logical_key,
        }

    def _loading_ss_dec(self) -> None:
        """Load only an explicitly enabled, pinned local visualization decoder."""
        if not self.enable_visualization:
            raise ComobContractError(
                "COMOB sample visualization is disabled; use spatial debug "
                "exports or configure a pinned local decoder"
            )
        super()._loading_ss_dec()

    def visualize_sample(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        if not self.enable_visualization:
            raise ComobContractError(
                "COMOB sample visualization is disabled in this run"
            )
        return super().visualize_sample(*args, **kwargs)

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - Samples: {len(self):,}\n"
            f"  - Image mode: {self.condition_image_mode}\n"
            f"  - Source kind: {self.header['source_kind']}\n"
            f"  - Final manifest: {self.final_manifest_sha256}"
        )
