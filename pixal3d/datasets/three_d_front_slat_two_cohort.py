"""Sealed 3D-FRONT Shape-SLat dataset with unequal complete/partial pools."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

import numpy as np
import torch

from ..inference.atomic_io import read_stable_regular_file
from ..modules.slat_surface_field import SurfaceFieldSpec
from ..utils.slat_occluded_amodal_contract import canonical_json_bytes
from ..utils.slat_two_cohort_contract import (
    CANONICAL_ENCODING,
    DATASET_IDENTITY_SCHEMA,
    JOIN_ROOT_SCHEMA,
    JOIN_ROW_SCHEMA,
    SLatTwoCohortContractError,
    TwoCohortSchedule,
    build_common_controlled_image_pair,
    ordered_key_lf_sha256,
    validate_join_row_record,
    validate_schedule_record,
)
from .three_d_front_slat_occluded_amodal import (
    ThreeDFrontSLatOccludedAmodalDataset,
    ThreeDFrontSLatOccludedAmodalDatasetError,
    _ActiveJoinIndexGuard,
    _pair_keys_are_strictly_utf8_sorted,
    _safe_source,
    _sha256_file,
    _validate_digest,
)


class ThreeDFrontSLatTwoCohortDatasetError(
    ThreeDFrontSLatOccludedAmodalDatasetError
):
    """Stable v2 error; invalid rows are never replaced at runtime."""


def _scan_v2_rows(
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
    tuple[bool, ...],
]:
    """Index canonical v2 NDJSON from one stable descriptor snapshot."""
    before_path = os.lstat(path)
    if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(before_path.st_mode):
        raise ThreeDFrontSLatTwoCohortDatasetError("v2 rows are not regular")
    descriptor = os.open(
        path,
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
    )
    offsets: list[tuple[int, int]] = []
    pair_keys: list[str] = []
    loads: list[int] = []
    row_digests: list[str] = []
    partial_membership: list[bool] = []
    digest = hashlib.sha256()
    cursor = 0
    try:
        before_fd = os.fstat(descriptor)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            for line in handle:
                if line == b"\n" or not line.endswith(b"\n"):
                    raise ThreeDFrontSLatTwoCohortDatasetError(
                        "v2 row is not one canonical line"
                    )
                digest.update(line)
                try:
                    row = json.loads(line.decode("utf-8"))
                    validate_join_row_record(row)
                except Exception as exc:
                    raise ThreeDFrontSLatTwoCohortDatasetError(
                        "v2 row ABI differs"
                    ) from exc
                if canonical_json_bytes(row) != line:
                    raise ThreeDFrontSLatTwoCohortDatasetError(
                        "v2 row canonical bytes differ"
                    )
                token_load = int(row["latent"]["coords_shape"][0])
                if token_load <= 0 or token_load > int(max_tokens):
                    raise ThreeDFrontSLatTwoCohortDatasetError(
                        "v2 latent token count exceeds policy"
                    )
                offsets.append((cursor, len(line)))
                pair_keys.append(str(row["pair_key"]))
                loads.append(token_load)
                row_digests.append(hashlib.sha256(line).hexdigest())
                partial_membership.append(bool(row["eligibility"]["partial_eligible"]))
                cursor += len(line)
        after_fd = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    after_path = os.lstat(path)

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (
            int(value.st_dev), int(value.st_ino), int(value.st_size),
            int(value.st_mtime_ns),
        )

    if not (
        identity(before_path)
        == identity(before_fd)
        == identity(after_fd)
        == identity(after_path)
    ):
        raise ThreeDFrontSLatTwoCohortDatasetError("v2 rows changed while indexing")
    if (
        cursor != int(expected_size_bytes)
        or digest.hexdigest() != _validate_digest(
            expected_sha256, label="v2 joined rows"
        )
    ):
        raise ThreeDFrontSLatTwoCohortDatasetError("v2 row bytes differ")
    return (
        tuple(offsets), tuple(pair_keys), tuple(loads), tuple(row_digests),
        tuple(partial_membership),
    )


class ThreeDFrontSLatTwoCohortDataset(
    ThreeDFrontSLatOccludedAmodalDataset
):

    def __init__(
        self,
        join_root: str,
        *,
        expected_join_identity_sha256: str,
        expected_audit_identity_sha256: str,
        expected_final_runtime_sha256: str,
        expected_semantic_topology_sha256: str,
        final_runtime_expectation_path: str,
        max_tokens: int = 32768,
        normalization: Mapping[str, Any],
        surface_field_control: Mapping[str, Any],
        generic_interaction_type_id: int = 0,
        launch_mode: str = "artifact_test",
        gpu0_probe_sequence: list[Mapping[str, Any]] | None = None,
        probe_override_algorithm: str | None = None,
    ) -> None:
        torch.utils.data.Dataset.__init__(self)
        if launch_mode not in {"artifact_test", "training", "gpu0_smoke"}:
            raise ThreeDFrontSLatTwoCohortDatasetError("unknown v2 launch mode")
        if int(generic_interaction_type_id) != 0:
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "3D-FRONT interaction type must remain generic 0"
            )
        self.launch_mode = launch_mode
        self.max_tokens = int(max_tokens)
        self.generic_interaction_type_id = 0
        self.join_root = Path(join_root).resolve(strict=True)
        manifest_snapshot = read_stable_regular_file(self.join_root / "manifest.json")
        try:
            root = json.loads(manifest_snapshot.payload.decode("utf-8"))
        except Exception as exc:
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "cannot parse v2 join manifest"
            ) from exc
        body = dict(root) if isinstance(root, dict) else {}
        identity = body.pop("identity_sha256", None)
        if (
            not isinstance(root, dict)
            or root.get("schema_version") != JOIN_ROOT_SCHEMA
            or root.get("row_schema_version") != JOIN_ROW_SCHEMA
            or root.get("status") != "complete"
            or root.get("canonical_encoding") != CANONICAL_ENCODING
            or canonical_json_bytes(root) != manifest_snapshot.payload
            or identity != hashlib.sha256(canonical_json_bytes(body)).hexdigest()
            or identity != expected_join_identity_sha256
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 join identity differs")
        self.join_manifest = root
        self.join_identity_sha256 = str(identity)
        self.audit_identity_sha256 = _validate_digest(
            expected_audit_identity_sha256, label="v2 audit identity"
        )
        complete_audit = root.get("complete_audit_file", {})
        if complete_audit.get("identity_sha256") != self.audit_identity_sha256:
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 audit binding differs")
        self.final_runtime_expectation_path = Path(
            final_runtime_expectation_path
        ).resolve(strict=True)
        if _sha256_file(self.final_runtime_expectation_path) != (
            expected_final_runtime_sha256
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 runtime bytes differ")
        self.final_runtime_sha256 = _validate_digest(
            expected_final_runtime_sha256, label="v2 final runtime"
        )
        self.semantic_topology_sha256 = _validate_digest(
            expected_semantic_topology_sha256, label="semantic topology"
        )

        roots = root.get("source_roots")
        expected_root_labels = {
            "join", "repository", "raw", "geometry", "latent", "surface",
            "base_index", "science_receipt_parent",
        }
        if not isinstance(roots, Mapping) or set(roots) != expected_root_labels:
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 source roots differ")
        self.source_roots = {}
        for label, row in roots.items():
            if not isinstance(row, Mapping) or set(row) != {
                "absolute_realpath", "st_dev"
            }:
                raise ThreeDFrontSLatTwoCohortDatasetError(
                    f"v2 source root schema differs: {label}"
                )
            path = Path(str(row["absolute_realpath"]))
            resolved = path.resolve(strict=True)
            if path != resolved or path.is_symlink() or not path.is_dir():
                raise ThreeDFrontSLatTwoCohortDatasetError(
                    f"v2 source root is not canonical: {label}"
                )
            if int(os.stat(path, follow_symlinks=False).st_dev) != int(row["st_dev"]):
                raise ThreeDFrontSLatTwoCohortDatasetError(
                    f"v2 source root device differs: {label}"
                )
            self.source_roots[label] = resolved
        if self.source_roots["join"] != self.join_root:
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 join root differs")

        rows_meta = root.get("rows_file", {})
        self.rows_path = _safe_source(
            self.join_root, str(rows_meta.get("relative_path", ""))
        )
        if rows_meta.get("sha256") != root.get("ordered_row_sha256"):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 row digests differ")
        (
            self._row_offsets,
            self.pair_keys,
            self.physical_loads,
            self._row_sha256,
            self.partial_membership,
        ) = _scan_v2_rows(
            self.rows_path,
            expected_size_bytes=int(rows_meta.get("size_bytes", -1)),
            expected_sha256=str(rows_meta.get("sha256", "")),
            max_tokens=self.max_tokens,
        )
        if (
            len(self.pair_keys) != int(root.get("row_count", -1))
            or not _pair_keys_are_strictly_utf8_sorted(self.pair_keys)
            or ordered_key_lf_sha256(self.pair_keys)
            != root.get("ordered_pair_key_lf_sha256")
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "v2 physical row count/order differs"
            )
        self.schedule = validate_schedule_record(
            root.get("schedule", {}),
            pair_keys=self.pair_keys,
            partial_membership=self.partial_membership,
            physical_loads=self.physical_loads,
        )
        pool_counts = root.get("pool_counts", {})
        if (
            int(pool_counts.get("complete", -1)) != len(self.pair_keys)
            or int(pool_counts.get("partial", -1)) != sum(self.partial_membership)
            or self.schedule.Nc != len(self.pair_keys)
            or self.schedule.Np != sum(self.partial_membership)
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 pool counts differ")

        artifacts = root.get("source_artifacts")
        expected_artifact_keys = {
            "complete_audit", "legacy_science_receipt", "base_manifest",
            "base_records", "latent_snapshot", "surface", "geometry",
        }
        if not isinstance(artifacts, Mapping) or set(artifacts) != expected_artifact_keys:
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 source artifacts differ")
        self._expected_row_source_artifacts = {
            "complete_audit": artifacts["complete_audit"]["sha256"],
            "legacy_science_receipt": artifacts["legacy_science_receipt"]["sha256"],
            "base_manifest": artifacts["base_manifest"]["sha256"],
            "base_records": artifacts["base_records"]["sha256"],
            "latent_snapshot": artifacts["latent_snapshot"]["sha256"],
            "surface_index": artifacts["surface"]["sha256"],
            "geometry_manifest": artifacts["geometry"]["sha256"],
        }
        self.mean = torch.tensor(normalization["mean"], dtype=torch.float32).reshape(
            1, 32
        )
        self.std = torch.tensor(normalization["std"], dtype=torch.float32).reshape(
            1, 32
        )
        if not bool(torch.isfinite(self.mean).all()) or not bool((self.std > 0).all()):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 normalization differs")
        self.surface_field_spec = SurfaceFieldSpec.from_value(
            surface_field_control, nominal_grid_resolution=64
        )
        surface_ref = artifacts["surface"]
        surface_path = _safe_source(
            self.source_roots[str(surface_ref["root_label"])],
            str(surface_ref["relative_path"]),
        )
        surface_index = json.loads(
            read_stable_regular_file(surface_path).payload.decode("utf-8")
        )
        self.surface_query_runtime_digest = surface_index[
            "query_runtime_identity_digest"
        ]
        self.surface_field_dataset_identity = {
            "schema_version": DATASET_IDENTITY_SCHEMA,
            "join_identity_sha256": self.join_identity_sha256,
            "audit_identity_sha256": self.audit_identity_sha256,
            "final_runtime_sha256": self.final_runtime_sha256,
            "semantic_topology_sha256": self.semantic_topology_sha256,
            "field_contract_digest": self.surface_field_spec.digest_hex,
            "model_nominal_grid_resolution": 64,
            "model_pe_mode": "rope",
            "dino_projection_grid_resolution": 64,
            "schedule_identity_sha256": self.schedule.identity_sha256,
        }
        self.gpu0_probe_sequence = tuple(
            dict(row) for row in (gpu0_probe_sequence or [])
        )
        self.probe_override_algorithm = probe_override_algorithm
        if launch_mode == "training" and (
            self.gpu0_probe_sequence or probe_override_algorithm is not None
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "production forbids GPU0 probe overrides"
            )
        self._last_debug_sample: dict[str, Any] | None = None
        self.surface_field_index = _ActiveJoinIndexGuard(self)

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
        return build_common_controlled_image_pair(
            scene_rgb,
            target_rgb,
            target_alpha,
            owner,
            target_instance_id=target_instance_id,
            declared_instance_ids=declared_instance_ids,
        )

    def __len__(self) -> int:
        return len(self.schedule)

    def physical_index_at(self, logical_index: int, epoch: int) -> int:
        return self.schedule.address_at(logical_index, epoch).physical_index

    def token_load_at(self, logical_index: int, epoch: int) -> int:
        return self.schedule.token_load_at(logical_index, epoch)

    def sample_key_at(self, logical_index: int, epoch: int) -> str:
        return self.schedule.make_sample_key(logical_index, epoch)

    def variant_at(self, logical_index: int) -> str:
        return self.schedule.variant_at(logical_index)

    def cohort_at(self, logical_index: int, epoch: int) -> str:
        address = self.schedule.address_at(logical_index, epoch)
        if address.variant == "partial":
            return "partial"
        return (
            "complete_shared"
            if self.partial_membership[address.physical_index]
            else "complete_only"
        )

    def __getitem__(self, token) -> dict[str, Any]:
        if (
            not isinstance(token, tuple)
            or len(token) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in token)
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "v2 indexing requires an explicit (epoch, logical_index) tuple"
            )
        return self.load_at(token[1], token[0])

    def load_at(self, logical_index: int, epoch: int) -> dict[str, Any]:
        address = self.schedule.address_at(logical_index, epoch)
        row = self._row(address.physical_index)
        if address.variant == "partial" and not row["eligibility"]["partial_eligible"]:
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "partial schedule selected a complete-only row"
            )
        try:
            sample = self._load_row(
                row,
                variant=address.variant,
                occurrence=address.occurrence,
            )
        except ThreeDFrontSLatOccludedAmodalDatasetError:
            raise
        except Exception as exc:
            raise ThreeDFrontSLatTwoCohortDatasetError(
                f"v2 joined sample failed without resampling: {row['pair_key']}"
            ) from exc
        expected_sample_key = self.sample_key_at(logical_index, epoch)
        if sample["sample_key"] != expected_sample_key:
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 sample key drifted")
        sample["cohort"] = self.cohort_at(logical_index, epoch)
        sample["logical_epoch"] = torch.tensor(epoch, dtype=torch.int64)
        sample["logical_index"] = torch.tensor(logical_index, dtype=torch.int64)
        sample["_dataset_name"] = "3dfront-slat-two-cohort-v2"
        sample["_sha256"] = hashlib.sha256(
            expected_sample_key.encode("utf-8")
        ).hexdigest()
        if self._last_debug_sample is not None:
            self._last_debug_sample["model_sample"] = sample
            self._last_debug_sample["logical_address"] = address
        return sample

    def _row(self, physical_index: int) -> dict[str, Any]:
        index = int(physical_index)
        if index < 0 or index >= len(self._row_offsets):
            raise IndexError(index)
        offset, length = self._row_offsets[index]
        before_path = os.lstat(self.rows_path)
        descriptor = os.open(
            self.rows_path,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            before_fd = os.fstat(descriptor)
            payload = os.pread(descriptor, length, offset)
            after_fd = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        after_path = os.lstat(self.rows_path)
        ident = lambda row: (
            int(row.st_dev), int(row.st_ino), int(row.st_size), int(row.st_mtime_ns)
        )
        if (
            stat.S_ISLNK(before_path.st_mode)
            or not stat.S_ISREG(before_path.st_mode)
            or ident(before_path) != ident(before_fd)
            or ident(before_fd) != ident(after_fd)
            or ident(after_fd) != ident(after_path)
            or len(payload) != length
            or hashlib.sha256(payload).hexdigest() != self._row_sha256[index]
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 row changed after indexing")
        try:
            row = json.loads(payload.decode("utf-8"))
            validate_join_row_record(row)
        except Exception as exc:
            raise ThreeDFrontSLatTwoCohortDatasetError("cannot reread v2 row") from exc
        if (
            canonical_json_bytes(row) != payload
            or row["pair_key"] != self.pair_keys[index]
            or row["source_artifact_sha256"] != self._expected_row_source_artifacts
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 row identity drifted")
        return row

    def _artifact_path(self, reference: Mapping[str, Any]) -> Path:
        root_label = str(reference.get("root_label", ""))
        if root_label not in self.source_roots:
            raise ThreeDFrontSLatTwoCohortDatasetError("artifact root label differs")
        return _safe_source(
            self.source_roots[root_label], str(reference.get("relative_path", ""))
        )

    def validate_join_closure(self) -> None:
        manifest = read_stable_regular_file(self.join_root / "manifest.json")
        if manifest.payload != canonical_json_bytes(self.join_manifest):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 manifest changed")
        rows = read_stable_regular_file(self.rows_path)
        rows_meta = self.join_manifest["rows_file"]
        if (
            rows.size_bytes != int(rows_meta["size_bytes"])
            or rows.sha256 != rows_meta["sha256"]
        ):
            raise ThreeDFrontSLatTwoCohortDatasetError("v2 rows changed")
        for label, reference in self.join_manifest["source_artifacts"].items():
            snapshot = read_stable_regular_file(self._artifact_path(reference))
            if (
                snapshot.size_bytes != int(reference["size_bytes"])
                or snapshot.sha256 != reference["sha256"]
                or snapshot.device != int(reference["st_dev"])
            ):
                raise ThreeDFrontSLatTwoCohortDatasetError(
                    f"v2 source artifact changed: {label}"
                )
        from ..utils.slat_two_cohort_runtime import (
            validate_final_runtime_expectation,
        )

        validate_final_runtime_expectation(
            self.final_runtime_expectation_path,
            expected_file_sha256=self.final_runtime_sha256,
            expected_join_identity_sha256=self.join_identity_sha256,
            expected_semantic_topology_sha256=self.semantic_topology_sha256,
        )

    def validate_before_model_construction(self) -> None:
        if self.launch_mode == "artifact_test":
            raise ThreeDFrontSLatTwoCohortDatasetError(
                "artifact-test v2 dataset cannot enter train.py"
            )
        from ..utils.slat_two_cohort_runtime import (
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


__all__ = [
    "ThreeDFrontSLatTwoCohortDataset",
    "ThreeDFrontSLatTwoCohortDatasetError",
]
