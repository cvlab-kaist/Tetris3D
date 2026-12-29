"""Fail-fast online-DINO dataset for occluded-image amodal SS training."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset

from ..inference.atomic_io import read_stable_regular_file
from ..utils.occluded_amodal_conditioning import (
    MIN_TARGET_VISIBLE_SUPPORT,
    OCCLUDED_AMODAL_CONTRACT_VERSION,
    build_occluded_dino_inputs,
    derive_pixel_roles,
    make_pair_key,
    occluded_amodal_contract_identity,
    patch_valid_fraction,
    sample_query_valid_weight,
    visible_square_crop_affine,
)


OCCLUDED_AMODAL_INDEX_SCHEMA = "occluded-amodal-training-index-v1"
OCCLUDED_AMODAL_RECORD_SCHEMA = "occluded-amodal-training-record-v1"
OCCLUDED_AMODAL_RESUME_IDENTITY = "occluded-amodal-resume-v1"
OCCLUDED_AMODAL_FILTERED_RESUME_IDENTITY = "occluded-amodal-resume-v2"
OCCLUDED_AMODAL_VISIBILITY_FILTER_SCHEMA = (
    "occluded-amodal-visible-fraction-filter-v1"
)
CONDITION_ARRAY_NAMES = (
    "depth_delta_cells",
    "depth_surface_valid_mask",
    "feature_queries_ndc",
    "full_to_crop",
    "in_camera_mask",
    "local_to_world",
    "preoccupied_mask",
    "preoccupied_normal_local",
    "sampled_surface_depth",
    "source_target_depth_pixel_count",
    "source_target_visible_pixel_count",
    "visible_crop_box_pixel_edges",
)
PRIMARY_ARTIFACT_KINDS = (
    "condition",
    "latent",
    "scene_instance",
    "scene_rgb",
)
PRIMARY_INVENTORY_ROW_KEYS = (
    "kind",
    "path",
    "root",
    "sha256",
    "size_bytes",
)
UPSTREAM_INVENTORY_ROW_KEYS = (
    "device",
    "inode",
    "mtime_ns",
    "path",
    "sha256",
    "size_bytes",
)


class OccludedAmodalSpatialControlDatasetError(RuntimeError):
    """Stable indexed failure; the loader never retries another sample."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise OccludedAmodalSpatialControlDatasetError(
            "artifact path must be a non-empty POSIX relative path"
        )
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(part in ("", ".", "..") for part in path.parts)
        or any(ord(character) < 32 for character in value)
    ):
        raise OccludedAmodalSpatialControlDatasetError(
            "artifact path is unsafe"
        )
    return value


def _read_json_bytes(payload: bytes, *, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalSpatialControlDatasetError(
            f"cannot decode JSON: {label}"
        ) from exc
    if not isinstance(value, Mapping):
        raise OccludedAmodalSpatialControlDatasetError(
            f"JSON root is not an object: {label}"
        )
    return value


def _canonical_json_line(value: Mapping[str, Any]) -> bytes:
    """Encode the byte-exact JSONL form used by the sealed index."""
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


class OccludedAmodalSpatialControlDataset(Dataset):
    """Return one exact visible-derived R16 pair with online masked DINO RGB."""

    requires_exact_unprefetched_resume = True

    def __init__(
        self,
        root: str | Path,
        *,
        expected_manifest_sha256: str,
        occlusion_null_capability: str = "masked_null_mix_v2",
        occlusion_feature_mode: str = "masked_null_mix",
        minimum_visible_fraction: float | None = None,
        visibility_filter_workers: int = 8,
        expected_visibility_filter_sha256: str | None = None,
        expected_filtered_length: int | None = None,
    ) -> None:
        super().__init__()
        if occlusion_null_capability != "masked_null_mix_v2":
            raise ValueError(
                "occluded-amodal dataset requires masked_null_mix_v2 capability"
            )
        if occlusion_feature_mode not in {"off", "masked_null_mix"}:
            raise ValueError(
                "occlusion_feature_mode must be off or masked_null_mix"
            )
        if not _is_sha256(expected_manifest_sha256):
            raise ValueError("expected_manifest_sha256 must be lowercase SHA-256")
        if isinstance(visibility_filter_workers, bool) or not isinstance(
            visibility_filter_workers, int
        ) or visibility_filter_workers <= 0:
            raise ValueError("visibility_filter_workers must be positive")
        if minimum_visible_fraction is None:
            if (
                expected_visibility_filter_sha256 is not None
                or expected_filtered_length is not None
            ):
                raise ValueError(
                    "visibility-filter expectations require an enabled filter"
                )
            minimum_visible_ratio = None
        else:
            if isinstance(minimum_visible_fraction, bool) or not isinstance(
                minimum_visible_fraction, (int, float)
            ):
                raise ValueError("minimum_visible_fraction must be numeric")
            minimum_visible_ratio = Fraction(str(minimum_visible_fraction))
            if not 0 < minimum_visible_ratio <= 1:
                raise ValueError("minimum_visible_fraction must be in (0, 1]")
            if (
                expected_visibility_filter_sha256 is not None
                and not _is_sha256(expected_visibility_filter_sha256)
            ):
                raise ValueError(
                    "expected_visibility_filter_sha256 must be lowercase SHA-256"
                )
            if expected_filtered_length is not None and (
                isinstance(expected_filtered_length, bool)
                or not isinstance(expected_filtered_length, int)
                or expected_filtered_length <= 0
            ):
                raise ValueError("expected_filtered_length must be positive")
        self.minimum_visible_ratio = minimum_visible_ratio
        self.visibility_filter_workers = visibility_filter_workers
        self._visibility_filter_identity: dict[str, Any] | None = None
        self._visibility_alpha_sha256_blob = b""
        raw_root = Path(root).expanduser()
        if raw_root.is_symlink() or not raw_root.is_dir():
            raise OccludedAmodalSpatialControlDatasetError(
                "training index root must be a real directory"
            )
        self.root = raw_root.resolve(strict=True)
        self.manifest_path = self.root / "manifest.json"
        manifest_snapshot = read_stable_regular_file(self.manifest_path)
        manifest_payload = manifest_snapshot.payload
        self.manifest_sha256 = manifest_snapshot.sha256
        if self.manifest_sha256 != expected_manifest_sha256:
            raise OccludedAmodalSpatialControlDatasetError(
                "caller-pinned manifest SHA mismatch"
            )
        header = _read_json_bytes(manifest_payload, label="manifest.json")
        expected_header_keys = {
            "schema_version",
            "complete",
            "payload_audit_complete",
            "split",
            "family",
            "contract_identity",
            "spatial_control",
            "dino_identity",
            "artifact_roots",
            "records_filename",
            "record_count",
            "records_sha256",
            "ordered_pair_key_sha256",
            "primary_source_inventory_filename",
            "primary_source_inventory_sha256",
            "primary_artifact_kinds",
            "upstream_source_root",
            "upstream_source_inventory_filename",
            "upstream_source_inventory_sha256",
            "geometry_contract",
            "latent_contract",
        }
        if set(header) != expected_header_keys:
            raise OccludedAmodalSpatialControlDatasetError(
                "training manifest field schema mismatch"
            )
        if (
            header["schema_version"] != OCCLUDED_AMODAL_INDEX_SCHEMA
            or header["complete"] is not True
            or header["payload_audit_complete"] is not True
            or header["split"] != "train"
            or header["family"] != OCCLUDED_AMODAL_CONTRACT_VERSION
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "training manifest is incomplete or foreign"
            )
        if dict(header["contract_identity"]) != occluded_amodal_contract_identity():
            raise OccludedAmodalSpatialControlDatasetError(
                "occluded-amodal implementation identity mismatch"
            )
        expected_spatial = {
            "occlusion_null_capability": occlusion_null_capability,
            "supported_feature_modes": ["masked_null_mix", "off"],
            "use_rayfill": True,
            "depth_feature_modes": ["embedding", "off"],
        }
        if header["spatial_control"] != expected_spatial:
            raise OccludedAmodalSpatialControlDatasetError(
                "dataset spatial-control capability mismatch"
            )
        dino_identity = header["dino_identity"]
        if (
            not isinstance(dino_identity, Mapping)
            or dino_identity.get("schema_version")
            != "occluded-amodal-local-dino-runtime-v2"
            or dino_identity.get("forward_order")
            != ["crop_512", "scene_1024"]
            or dino_identity.get("forward_count") != 2
            or dino_identity.get("input_abi") != "uint8-hwc-v1"
            or not isinstance(dino_identity.get("provider"), Mapping)
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "dataset DINO runtime identity mismatch"
            )
        geometry_contract = header["geometry_contract"]
        if geometry_contract != {
            "schema_version": "visible-derived-adaptive-r16-v1",
            "crop_margin_fraction_per_side": 0.1,
            "crop_output_size": 512,
            "scene_output_size": 1024,
            "roi_side_multiplier": 2.5,
            "min_roi_side_world": 0.05,
            "max_roi_side_world": 10.0,
            "z_start_quantile": 0.05,
            "visible_support_padding_cells": 0.5,
            "r16_boundary_algorithm": "r16-open-interior-v1",
            "r64_boundary_policy": "reject-0-or-63-no-clip-v1",
        }:
            raise OccludedAmodalSpatialControlDatasetError(
                "visible-derived geometry contract mismatch"
            )
        if header["latent_contract"] != {
            "dtype": "float32",
            "shape": [8, 16, 16, 16],
            "source_geometry": "same-visible-derived-r16-v1",
        }:
            raise OccludedAmodalSpatialControlDatasetError(
                "latent contract mismatch"
            )
        if tuple(header["primary_artifact_kinds"]) != PRIMARY_ARTIFACT_KINDS:
            raise OccludedAmodalSpatialControlDatasetError(
                "primary artifact kinds drifted or contain amodal alpha"
            )
        self.header = dict(header)
        self.occlusion_feature_mode = occlusion_feature_mode
        self.masked = occlusion_feature_mode == "masked_null_mix"
        self.artifact_roots = self._validate_artifact_roots(
            header["artifact_roots"]
        )

        inventory_name = _safe_relative(
            header["primary_source_inventory_filename"]
        )
        inventory_path = (self.root / inventory_name).resolve(strict=True)
        try:
            inventory_path.relative_to(self.root)
        except ValueError as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "primary source inventory escapes index root"
            ) from exc
        inventory_payload = read_stable_regular_file(inventory_path).payload
        if (
            not _is_sha256(header["primary_source_inventory_sha256"])
            or _sha256_bytes(inventory_payload)
            != header["primary_source_inventory_sha256"]
            or b"amodal" in inventory_payload.lower()
            or b"alpha" in inventory_payload.lower()
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "primary source inventory digest/alpha detachment failed"
            )
        self.primary_inventory = self._parse_primary_inventory(
            inventory_payload
        )

        upstream_root_raw = header["upstream_source_root"]
        if not isinstance(upstream_root_raw, str) or not upstream_root_raw:
            raise OccludedAmodalSpatialControlDatasetError(
                "upstream source root is invalid"
            )
        raw_upstream_root = Path(upstream_root_raw).expanduser()
        if raw_upstream_root.is_symlink():
            raise OccludedAmodalSpatialControlDatasetError(
                "upstream source root cannot be a symlink"
            )
        self.upstream_source_root = raw_upstream_root.resolve(strict=True)
        if not self.upstream_source_root.is_dir():
            raise OccludedAmodalSpatialControlDatasetError(
                "upstream source root is not a directory"
            )
        upstream_name = _safe_relative(
            header["upstream_source_inventory_filename"]
        )
        upstream_path = (self.root / upstream_name).resolve(strict=True)
        try:
            upstream_path.relative_to(self.root)
        except ValueError as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "upstream inventory escapes index root"
            ) from exc
        upstream_snapshot = read_stable_regular_file(upstream_path)
        if (
            not _is_sha256(header["upstream_source_inventory_sha256"])
            or upstream_snapshot.sha256
            != header["upstream_source_inventory_sha256"]
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "upstream source inventory digest mismatch"
            )
        self.upstream_source_inventory = self._parse_upstream_inventory(
            upstream_snapshot.payload
        )
        self._audit_upstream_source_payloads()

        records_name = _safe_relative(header["records_filename"])
        self.records_path = (self.root / records_name).resolve(strict=True)
        try:
            self.records_path.relative_to(self.root)
        except ValueError as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "records path escapes index root"
            ) from exc
        records_payload = read_stable_regular_file(self.records_path).payload
        if (
            not _is_sha256(header["records_sha256"])
            or _sha256_bytes(records_payload) != header["records_sha256"]
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "training records SHA mismatch"
            )
        self.records = self._parse_records(records_payload)
        if len(self.records) != header["record_count"] or not self.records:
            raise OccludedAmodalSpatialControlDatasetError(
                "training record count mismatch"
            )
        expected_inventory = {
            (
                str(kind),
                str(reference["root"]),
                str(reference["path"]),
                int(reference["size_bytes"]),
                str(reference["sha256"]),
            )
            for record in self.records
            for kind, reference in record["artifacts"].items()
        }
        if set(self.primary_inventory) != expected_inventory:
            raise OccludedAmodalSpatialControlDatasetError(
                "primary inventory/record artifact mutual join mismatch"
            )
        pair_digest = hashlib.sha256()
        for record in self.records:
            pair_digest.update(record["pair_key"].encode("utf-8"))
            pair_digest.update(b"\n")
        if pair_digest.hexdigest() != header["ordered_pair_key_sha256"]:
            raise OccludedAmodalSpatialControlDatasetError(
                "ordered pair-key digest mismatch"
            )
        if self.minimum_visible_ratio is not None:
            self._apply_visibility_filter(
                expected_sha256=expected_visibility_filter_sha256,
                expected_length=expected_filtered_length,
            )

    def _target_amodal_path(self, record: Mapping[str, Any]) -> Path:
        """Resolve the detached per-object RGBA used only for eligibility."""
        relative = _safe_relative(
            (
                f"{record['scene_id']}/objects/{record['object_id']}/"
                f"rgb_{int(record['view_index']):04d}.webp"
            )
        )
        root = self.artifact_roots["source"]
        cursor = root
        for part in PurePosixPath(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise OccludedAmodalSpatialControlDatasetError(
                    "target amodal path contains a symlink component"
                )
        path = (root / relative).resolve(strict=True)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "target amodal path escapes the source root"
            ) from exc
        if not path.is_file() or path.is_symlink():
            raise OccludedAmodalSpatialControlDatasetError(
                "target amodal image must be a regular non-symlink file"
            )
        return path

    def _evaluate_visibility(
        self,
        record: Mapping[str, Any],
        segmentation: np.ndarray,
    ) -> tuple[dict[str, Any], bytes | None]:
        """Return deterministic eligibility evidence without fallback sampling."""
        pair_key = str(record["pair_key"])
        base: dict[str, Any] = {
            "pair_key": pair_key,
            "alpha_sha256": None,
            "amodal_pixels": 0,
            "visible_pixels": 0,
            "visible_outside_amodal_pixels": 0,
            "status": "amodal_unavailable",
        }
        try:
            snapshot = read_stable_regular_file(
                self._target_amodal_path(record)
            )
        except (OSError, RuntimeError, OccludedAmodalSpatialControlDatasetError):
            return base, None
        base["alpha_sha256"] = snapshot.sha256
        try:
            with Image.open(io.BytesIO(snapshot.payload)) as image:
                if image.format != "WEBP" or image.mode != "RGBA":
                    base["status"] = "amodal_format_mismatch"
                    return base, None
                alpha = np.asarray(image, dtype=np.uint8)[..., 3].copy()
        except (OSError, ValueError):
            base["status"] = "amodal_decode_error"
            return base, None
        if alpha.shape != segmentation.shape:
            base["status"] = "amodal_lattice_mismatch"
            return base, None

        amodal = alpha > 0
        visible = segmentation == int(record["target_instance_id"])
        amodal_count = int(amodal.sum())
        visible_count = int(visible.sum())
        outside_count = int((visible & ~amodal).sum())
        base.update(
            {
                "amodal_pixels": amodal_count,
                "visible_pixels": visible_count,
                "visible_outside_amodal_pixels": outside_count,
            }
        )
        if amodal_count <= 0:
            base["status"] = "empty_amodal_mask"
            return base, None
        if visible_count < MIN_TARGET_VISIBLE_SUPPORT:
            base["status"] = "insufficient_visible_support"
            return base, None
        if outside_count:
            base["status"] = "instance_amodal_alignment_mismatch"
            return base, None
        assert self.minimum_visible_ratio is not None
        if (
            visible_count * self.minimum_visible_ratio.denominator
            < amodal_count * self.minimum_visible_ratio.numerator
        ):
            base["status"] = "below_minimum_visible_fraction"
            return base, None
        base["status"] = "eligible"
        return base, bytes.fromhex(snapshot.sha256)

    def _build_visibility_filter(self) -> dict[str, Any]:
        """Scan once on rank zero and return a compact broadcastable index."""
        grouped_records: dict[
            tuple[str, str, int, str],
            list[tuple[int, Mapping[str, Any]]],
        ] = {}
        for index, record in enumerate(self.records):
            artifact = record["artifacts"]["scene_instance"]
            key = (
                str(artifact["root"]),
                str(artifact["path"]),
                int(artifact["size_bytes"]),
                str(artifact["sha256"]),
            )
            grouped_records.setdefault(key, []).append((index, record))

        def evaluate_group(
            group: list[tuple[int, Mapping[str, Any]]],
        ) -> list[tuple[int, dict[str, Any], bytes | None]]:
            first_record = group[0][1]
            segmentation = self._decode_segmentation(
                self._read_artifact(
                    first_record["artifacts"]["scene_instance"],
                    label="scene_instance_visibility_filter",
                )
            )
            return [
                (
                    index,
                    *self._evaluate_visibility(record, segmentation),
                )
                for index, record in group
            ]

        audit_digest = hashlib.sha256()
        pair_digest = hashlib.sha256()
        reason_counts: Counter[str] = Counter()
        eligible_evidence_by_index: dict[int, tuple[bytes, str]] = {}
        alpha_digests = bytearray()
        with ThreadPoolExecutor(
            max_workers=self.visibility_filter_workers
        ) as executor:
            results = executor.map(
                evaluate_group, grouped_records.values()
            )
            for group_result in results:
                for index, row, alpha_digest in group_result:
                    audit_digest.update(_canonical_json_line(row))
                    reason_counts[str(row["status"])] += 1
                    if alpha_digest is not None:
                        eligible_evidence_by_index[index] = (
                            alpha_digest,
                            str(row["pair_key"]),
                        )
        eligible_indices = sorted(eligible_evidence_by_index)
        for index in eligible_indices:
            alpha_digest, pair_key = eligible_evidence_by_index[index]
            alpha_digests.extend(alpha_digest)
            pair_digest.update(pair_key.encode("utf-8") + b"\n")
        if not eligible_indices:
            raise OccludedAmodalSpatialControlDatasetError(
                "visibility filter removed every training record"
            )
        assert self.minimum_visible_ratio is not None
        identity = {
            "schema_version": OCCLUDED_AMODAL_VISIBILITY_FILTER_SCHEMA,
            "minimum_visible_fraction": (
                f"{self.minimum_visible_ratio.numerator}/"
                f"{self.minimum_visible_ratio.denominator}"
            ),
            "source_record_count": len(self.records),
            "filtered_record_count": len(eligible_indices),
            "status_counts": dict(sorted(reason_counts.items())),
            "ordered_eligible_pair_key_sha256": pair_digest.hexdigest(),
            "all_record_evidence_sha256": audit_digest.hexdigest(),
        }
        identity["identity_sha256"] = _sha256_bytes(
            _canonical_json_line(identity)
        )
        return {
            "ok": True,
            "eligible_indices": eligible_indices,
            "eligible_alpha_sha256_blob": bytes(alpha_digests),
            "identity": identity,
        }

    def _apply_visibility_filter(
        self,
        *,
        expected_sha256: str | None,
        expected_length: int | None,
    ) -> None:
        """Build one deterministic filter and share it across DDP ranks."""
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        message: list[dict[str, Any] | None] = [None]
        if rank == 0:
            try:
                message[0] = self._build_visibility_filter()
            except Exception as exc:
                message[0] = {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
        if distributed:
            dist.broadcast_object_list(message, src=0)
        result = message[0]
        if not isinstance(result, Mapping) or result.get("ok") is not True:
            detail = result if isinstance(result, Mapping) else {"error": result}
            raise OccludedAmodalSpatialControlDatasetError(
                f"visibility filter construction failed: {detail}"
            )
        indices = result["eligible_indices"]
        alpha_blob = result["eligible_alpha_sha256_blob"]
        identity = result["identity"]
        if (
            not isinstance(indices, list)
            or not indices
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(self.records)
                for index in indices
            )
            or indices != sorted(set(indices))
            or not isinstance(alpha_blob, bytes)
            or len(alpha_blob) != 32 * len(indices)
            or not isinstance(identity, Mapping)
            or identity.get("filtered_record_count") != len(indices)
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "visibility filter broadcast payload is invalid"
            )
        if expected_sha256 is not None and (
            identity.get("identity_sha256") != expected_sha256
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "visibility filter identity differs from materialized config"
            )
        if expected_length is not None and len(indices) != expected_length:
            raise OccludedAmodalSpatialControlDatasetError(
                "filtered dataset length differs from materialized config"
            )
        self.records = [self.records[index] for index in indices]
        self._visibility_alpha_sha256_blob = alpha_blob
        self._visibility_filter_identity = dict(identity)
        if rank == 0:
            print(
                "[OccludedAmodalVisibilityFilter] "
                f"retained={len(indices):,}/"
                f"{identity['source_record_count']:,} "
                f"minimum={identity['minimum_visible_fraction']} "
                f"identity={identity['identity_sha256']}"
            )

    def _parse_primary_inventory(
        self, payload: bytes
    ) -> tuple[tuple[str, str, str, int, str], ...]:
        """Validate canonical, sorted, unique artifact inventory rows."""
        if payload and not payload.endswith(b"\n"):
            raise OccludedAmodalSpatialControlDatasetError(
                "primary inventory JSONL is not newline terminated"
            )
        rows: list[tuple[str, str, str, int, str]] = []
        previous_sort_key = None
        for line_index, line in enumerate(payload.splitlines()):
            value = _read_json_bytes(
                line, label=f"primary-inventory:{line_index}"
            )
            if tuple(sorted(value)) != PRIMARY_INVENTORY_ROW_KEYS:
                raise OccludedAmodalSpatialControlDatasetError(
                    "primary inventory row field schema mismatch"
                )
            if _canonical_json_line(value) != line + b"\n":
                raise OccludedAmodalSpatialControlDatasetError(
                    "primary inventory row is not canonical JSON"
                )
            kind = value["kind"]
            root = value["root"]
            path = _safe_relative(value["path"])
            size = value["size_bytes"]
            digest = value["sha256"]
            if (
                kind not in PRIMARY_ARTIFACT_KINDS
                or root not in self.artifact_roots
                or isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
                or not _is_sha256(digest)
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "primary inventory row value is invalid"
                )
            row = (str(kind), str(root), path, int(size), str(digest))
            sort_key = (str(root).encode("utf-8"), path.encode("utf-8"), str(kind))
            if previous_sort_key is not None and sort_key <= previous_sort_key:
                raise OccludedAmodalSpatialControlDatasetError(
                    "primary inventory rows must be strictly sorted and unique"
                )
            previous_sort_key = sort_key
            rows.append(row)
        if not rows:
            raise OccludedAmodalSpatialControlDatasetError(
                "primary inventory is empty"
            )
        return tuple(rows)

    def _parse_upstream_inventory(
        self, payload: bytes
    ) -> tuple[tuple[str, int, str, int, int, int], ...]:
        """Validate the canonical alpha-free raw preprocessing inventory."""
        if not payload or not payload.endswith(b"\n"):
            raise OccludedAmodalSpatialControlDatasetError(
                "upstream inventory must be non-empty newline-terminated JSONL"
            )
        rows: list[tuple[str, int, str, int, int, int]] = []
        previous_path_bytes = None
        for line_index, line in enumerate(payload.splitlines()):
            value = _read_json_bytes(
                line, label=f"upstream-inventory:{line_index}"
            )
            if tuple(sorted(value)) != UPSTREAM_INVENTORY_ROW_KEYS:
                raise OccludedAmodalSpatialControlDatasetError(
                    "upstream inventory row field schema mismatch"
                )
            if _canonical_json_line(value) != line + b"\n":
                raise OccludedAmodalSpatialControlDatasetError(
                    "upstream inventory row is not canonical JSON"
                )
            relative = _safe_relative(value["path"])
            path_parts = PurePosixPath(relative).parts
            forbidden_object_rgb = (
                "objects" in path_parts
                and PurePosixPath(relative).name.startswith("rgb_")
            )
            lowered = relative.lower()
            if "alpha" in lowered or "amodal" in lowered or forbidden_object_rgb:
                raise OccludedAmodalSpatialControlDatasetError(
                    "upstream inventory is tainted by amodal alpha"
                )
            size = value["size_bytes"]
            digest = value["sha256"]
            device = value["device"]
            inode = value["inode"]
            mtime_ns = value["mtime_ns"]
            path_bytes = relative.encode("utf-8")
            if previous_path_bytes is not None and path_bytes <= previous_path_bytes:
                raise OccludedAmodalSpatialControlDatasetError(
                    "upstream inventory paths must be strictly sorted and unique"
                )
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
                or not _is_sha256(digest)
                or any(
                    isinstance(item, bool) or not isinstance(item, int) or item < 0
                    for item in (device, inode, mtime_ns)
                )
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "upstream inventory row value is invalid"
                )
            previous_path_bytes = path_bytes
            rows.append(
                (
                    relative,
                    int(size),
                    str(digest),
                    int(device),
                    int(inode),
                    int(mtime_ns),
                )
            )
        return tuple(rows)

    def _audit_upstream_source_payloads(self) -> None:
        """Re-hash all raw inputs once at dataset startup, before workers."""
        for (
            relative,
            size,
            digest,
            device,
            inode,
            mtime_ns,
        ) in self.upstream_source_inventory:
            path = (self.upstream_source_root / relative).resolve(strict=True)
            try:
                path.relative_to(self.upstream_source_root)
            except ValueError as exc:
                raise OccludedAmodalSpatialControlDatasetError(
                    "upstream artifact escapes its declared root"
                ) from exc
            snapshot = read_stable_regular_file(path)
            if (
                snapshot.size_bytes != size
                or snapshot.sha256 != digest
                or snapshot.device != device
                or snapshot.inode != inode
                or snapshot.mtime_ns != mtime_ns
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    f"upstream source content drift: {relative}"
                )

    def _validate_artifact_roots(self, value: object) -> dict[str, Path]:
        if not isinstance(value, Mapping) or set(value) != {
            "source",
            "geometry",
            "latent",
        }:
            raise OccludedAmodalSpatialControlDatasetError(
                "artifact_roots must define source/geometry/latent"
            )
        roots = {}
        for name, descriptor in value.items():
            if not isinstance(descriptor, Mapping) or set(descriptor) != {
                "mode",
                "path",
            }:
                raise OccludedAmodalSpatialControlDatasetError(
                    "artifact root descriptor schema is invalid"
                )
            mode = descriptor["mode"]
            raw_path = descriptor["path"]
            if not isinstance(raw_path, str) or not raw_path:
                raise OccludedAmodalSpatialControlDatasetError(
                    "artifact root path is invalid"
                )
            if mode == "absolute":
                unresolved = Path(raw_path).expanduser()
                if not unresolved.is_absolute():
                    raise OccludedAmodalSpatialControlDatasetError(
                        "absolute artifact root is not absolute"
                    )
            elif mode == "index_relative":
                if name == "source" or raw_path != f"../{name}":
                    raise OccludedAmodalSpatialControlDatasetError(
                        "index-relative root must be ../geometry or ../latent"
                    )
                unresolved = self.root / raw_path
            else:
                raise OccludedAmodalSpatialControlDatasetError(
                    "artifact root mode is unsupported"
                )
            if unresolved.is_symlink():
                raise OccludedAmodalSpatialControlDatasetError(
                    f"artifact root cannot be a symlink: {name}"
                )
            path = unresolved.resolve(strict=True)
            if not path.is_dir():
                raise OccludedAmodalSpatialControlDatasetError(
                    f"artifact root is not a directory: {name}"
                )
            roots[str(name)] = path
        return roots

    def _parse_records(self, payload: bytes) -> list[dict[str, Any]]:
        if payload and not payload.endswith(b"\n"):
            raise OccludedAmodalSpatialControlDatasetError(
                "records JSONL is not newline terminated"
            )
        records = []
        seen = set()
        for line_index, line in enumerate(payload.splitlines()):
            record = _read_json_bytes(line, label=f"records:{line_index}")
            expected_keys = {
                "schema_version",
                "pair_key",
                "scene_id",
                "object_id",
                "view_index",
                "target_instance_id",
                "instance_inventory",
                "void_ids",
                "artifacts",
            }
            if set(record) != expected_keys:
                raise OccludedAmodalSpatialControlDatasetError(
                    "training record field schema mismatch"
                )
            pair_key = record["pair_key"]
            scene_id = record["scene_id"]
            object_id = record["object_id"]
            view_index = record["view_index"]
            if (
                record["schema_version"] != OCCLUDED_AMODAL_RECORD_SCHEMA
                or not isinstance(pair_key, str)
                or not pair_key
                or pair_key in seen
                or pair_key != make_pair_key(scene_id, object_id, view_index)
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "training pair key is invalid or duplicate"
                )
            seen.add(pair_key)
            if not isinstance(view_index, int) or isinstance(
                view_index, bool
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "view_index must be integer"
                )
            inventory = record["instance_inventory"]
            void_ids = record["void_ids"]
            target = record["target_instance_id"]
            if (
                not isinstance(inventory, list)
                or not inventory
                or inventory != sorted(set(inventory))
                or any(not isinstance(value, int) or value <= 0 for value in inventory)
                or not isinstance(void_ids, list)
                or void_ids != sorted(set(void_ids))
                or any(not isinstance(value, int) or value <= 0 for value in void_ids)
                or set(inventory) & set(void_ids)
                or target not in inventory
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "instance inventory/void contract is invalid"
                )
            artifacts = record["artifacts"]
            if not isinstance(artifacts, Mapping) or set(artifacts) != set(
                PRIMARY_ARTIFACT_KINDS
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "record artifact set mismatch"
                )
            for kind, artifact in artifacts.items():
                if not isinstance(artifact, Mapping) or set(artifact) != {
                    "root",
                    "path",
                    "size_bytes",
                    "sha256",
                }:
                    raise OccludedAmodalSpatialControlDatasetError(
                        f"invalid artifact reference: {kind}"
                    )
                if artifact["root"] not in self.artifact_roots:
                    raise OccludedAmodalSpatialControlDatasetError(
                        f"unknown artifact root: {kind}"
                    )
                _safe_relative(artifact["path"])
                if (
                    isinstance(artifact["size_bytes"], bool)
                    or not isinstance(artifact["size_bytes"], int)
                    or artifact["size_bytes"] <= 0
                    or not _is_sha256(artifact["sha256"])
                ):
                    raise OccludedAmodalSpatialControlDatasetError(
                        f"invalid artifact size/SHA: {kind}"
                    )
                self._artifact_path(artifact)
            records.append(dict(record))
        return records

    def _artifact_path(self, artifact: Mapping[str, Any]) -> Path:
        root = self.artifact_roots[str(artifact["root"])]
        relative = _safe_relative(artifact["path"])
        cursor = root
        for part in PurePosixPath(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise OccludedAmodalSpatialControlDatasetError(
                    "artifact path contains a symlink component"
                )
        path = (root / relative).resolve(strict=True)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "artifact path escapes its declared root"
            ) from exc
        if not path.is_file() or path.is_symlink():
            raise OccludedAmodalSpatialControlDatasetError(
                "artifact must be a regular non-symlink file"
            )
        return path

    def _read_artifact(self, artifact: Mapping[str, Any], *, label: str) -> bytes:
        path = self._artifact_path(artifact)
        try:
            snapshot = read_stable_regular_file(path)
            payload = snapshot.payload
        except (OSError, RuntimeError) as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                f"cannot read artifact: {label}"
            ) from exc
        if (
            len(payload) != artifact["size_bytes"]
            or _sha256_bytes(payload) != artifact["sha256"]
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                f"artifact content drift: {label}"
            )
        return payload

    @staticmethod
    def _decode_rgb(payload: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(payload)) as image:
                if image.mode != "RGB":
                    image = image.convert("RGB")
                value = np.asarray(image, dtype=np.uint8).copy()
        except (OSError, ValueError) as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "cannot decode scene RGB"
            ) from exc
        if value.ndim != 3 or value.shape[2] != 3:
            raise OccludedAmodalSpatialControlDatasetError(
                "scene RGB shape mismatch"
            )
        return np.ascontiguousarray(value)

    @staticmethod
    def _decode_segmentation(payload: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(payload)) as image:
                value = np.asarray(image).copy()
        except (OSError, ValueError) as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "cannot decode instance segmentation"
            ) from exc
        if value.ndim != 2 or value.dtype.kind not in "iu":
            raise OccludedAmodalSpatialControlDatasetError(
                "instance segmentation must be integer [H,W]"
            )
        return np.ascontiguousarray(value)

    @staticmethod
    def _decode_npz(payload: bytes, *, expected: tuple[str, ...]) -> dict[str, np.ndarray]:
        try:
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                if tuple(sorted(archive.files)) != expected:
                    raise OccludedAmodalSpatialControlDatasetError(
                        "NPZ array schema mismatch"
                    )
                return {
                    name: np.array(archive[name], copy=True, order="C")
                    for name in archive.files
                }
        except (OSError, ValueError) as exc:
            raise OccludedAmodalSpatialControlDatasetError(
                "cannot decode NPZ artifact"
            ) from exc

    def __len__(self) -> int:
        return len(self.records)

    @property
    def resume_identity(self) -> dict[str, Any]:
        identity = {
            "version": (
                OCCLUDED_AMODAL_FILTERED_RESUME_IDENTITY
                if self._visibility_filter_identity is not None
                else OCCLUDED_AMODAL_RESUME_IDENTITY
            ),
            "manifest_sha256": self.manifest_sha256,
            "records_sha256": self.header["records_sha256"],
            "primary_source_inventory_sha256": self.header[
                "primary_source_inventory_sha256"
            ],
            "upstream_source_inventory_sha256": self.header[
                "upstream_source_inventory_sha256"
            ],
            "ordered_pair_key_sha256": self.header[
                "ordered_pair_key_sha256"
            ],
            "dataset_length": len(self),
            "occlusion_feature_mode": self.occlusion_feature_mode,
            "prefetch_data": False,
        }
        if self._visibility_filter_identity is not None:
            identity["visibility_filter"] = dict(
                self._visibility_filter_identity
            )
        return identity

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record = self.records[index]
        pair_key = str(record["pair_key"])
        try:
            expected_alpha_sha256 = None
            if self._visibility_filter_identity is not None:
                offset = index * 32
                expected_alpha_sha256 = self._visibility_alpha_sha256_blob[
                    offset : offset + 32
                ]
            return self._load_record(
                record,
                expected_alpha_sha256=expected_alpha_sha256,
            )
        except Exception as exc:
            if isinstance(exc, OccludedAmodalSpatialControlDatasetError) and str(
                exc
            ).startswith("index="):
                raise
            raise OccludedAmodalSpatialControlDatasetError(
                f"index={index} pair_key={pair_key}: {exc}"
            ) from exc

    def _load_record(
        self,
        record: Mapping[str, Any],
        *,
        expected_alpha_sha256: bytes | None = None,
    ) -> dict[str, Any]:
        artifacts = record["artifacts"]
        rgb = self._decode_rgb(
            self._read_artifact(artifacts["scene_rgb"], label="scene_rgb")
        )
        segmentation = self._decode_segmentation(
            self._read_artifact(
                artifacts["scene_instance"], label="scene_instance"
            )
        )
        if segmentation.shape != rgb.shape[:2]:
            raise OccludedAmodalSpatialControlDatasetError(
                "RGB/segmentation lattice mismatch"
            )
        if expected_alpha_sha256 is not None:
            row, current_alpha_sha256 = self._evaluate_visibility(
                record, segmentation
            )
            if (
                row["status"] != "eligible"
                or current_alpha_sha256 != expected_alpha_sha256
            ):
                raise OccludedAmodalSpatialControlDatasetError(
                    "target amodal eligibility changed after filter scan"
                )
        roles = derive_pixel_roles(
            segmentation,
            target_instance_id=int(record["target_instance_id"]),
            instance_inventory=record["instance_inventory"],
            void_ids=record["void_ids"],
            minimum_visible_support=MIN_TARGET_VISIBLE_SUPPORT,
        )
        crop_box, full_to_crop = visible_square_crop_affine(
            roles.target_visible
        )
        images = build_occluded_dino_inputs(
            rgb,
            segmentation,
            roles,
            target_instance_id=int(record["target_instance_id"]),
            full_to_crop=full_to_crop,
            masked=self.masked,
        )

        condition = self._decode_npz(
            self._read_artifact(artifacts["condition"], label="condition"),
            expected=CONDITION_ARRAY_NAMES,
        )
        if (
            condition["full_to_crop"].dtype != np.float64
            or condition["full_to_crop"].shape != (3, 3)
            or not np.array_equal(condition["full_to_crop"], full_to_crop)
            or condition["visible_crop_box_pixel_edges"].dtype != np.float64
            or condition["visible_crop_box_pixel_edges"].shape != (4,)
            or not np.array_equal(
                condition["visible_crop_box_pixel_edges"], crop_box
            )
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "visible-derived crop replay mismatch"
            )
        queries = condition["feature_queries_ndc"]
        in_camera_u8 = condition["in_camera_mask"]
        sampled_depth = condition["sampled_surface_depth"]
        depth_support_u8 = condition["depth_surface_valid_mask"]
        depth_delta = condition["depth_delta_cells"]
        local_to_world = condition["local_to_world"]
        source_visible_count = condition["source_target_visible_pixel_count"]
        source_depth_count = condition["source_target_depth_pixel_count"]
        if (
            queries.dtype != np.float32
            or queries.shape != (4096, 2)
            or not np.isfinite(queries).all()
            or in_camera_u8.dtype != np.uint8
            or in_camera_u8.shape != (4096,)
            or not np.isin(in_camera_u8, [0, 1]).all()
            or sampled_depth.dtype != np.float32
            or sampled_depth.shape != (4096,)
            or depth_support_u8.dtype != np.uint8
            or depth_support_u8.shape != (4096,)
            or not np.isin(depth_support_u8, [0, 1]).all()
            or depth_delta.dtype != np.float32
            or depth_delta.shape != (4096,)
            or not np.isfinite(depth_delta).all()
            or local_to_world.dtype != np.float64
            or local_to_world.shape != (4, 4)
            or not np.isfinite(local_to_world).all()
            or source_visible_count.dtype != np.int64
            or source_visible_count.shape != ()
            or int(source_visible_count) < MIN_TARGET_VISIBLE_SUPPORT
            or int(source_visible_count) != int(roles.target_visible.sum())
            or source_depth_count.dtype != np.int64
            or source_depth_count.shape != ()
            or int(source_depth_count) < MIN_TARGET_VISIBLE_SUPPORT
            or int(source_depth_count) > int(source_visible_count)
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "cached geometry/depth tensor contract mismatch"
            )
        in_camera = in_camera_u8.astype(np.bool_)
        depth_support = depth_support_u8.astype(np.bool_)
        if (
            not np.array_equal(depth_support, sampled_depth > 0)
            or not bool(depth_support.any())
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "insufficient_target_depth_support"
            )
        scene_patch_valid_ratio = patch_valid_fraction(
            images.scene.ignore_resample_support
        )
        image_valid_weight = sample_query_valid_weight(
            scene_patch_valid_ratio,
            queries,
            in_camera,
        )
        if not self.masked:
            if not np.array_equal(
                scene_patch_valid_ratio,
                np.ones_like(scene_patch_valid_ratio),
            ) or not np.array_equal(
                image_valid_weight,
                in_camera.astype(np.float32),
            ):
                raise RuntimeError("runtime-off soft-mix weights drifted")

        occupied_u8 = condition["preoccupied_mask"]
        normal = condition["preoccupied_normal_local"]
        if (
            occupied_u8.dtype != np.uint8
            or occupied_u8.shape != (4096,)
            or not np.isin(occupied_u8, [0, 1]).all()
            or normal.dtype != np.float32
            or normal.shape != (4096, 3)
            or not np.isfinite(normal).all()
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "preoccupied tensor contract mismatch"
            )
        occupied = occupied_u8.astype(np.bool_)
        if np.any(normal[~occupied] != 0) or np.any(
            np.linalg.norm(normal, axis=1) > 1.0001
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "preoccupied normal contract mismatch"
            )

        latent = self._decode_npz(
            self._read_artifact(artifacts["latent"], label="latent"),
            expected=("z",),
        )["z"]
        if (
            latent.dtype != np.float32
            or latent.shape != (8, 16, 16, 16)
            or not np.isfinite(latent).all()
        ):
            raise OccludedAmodalSpatialControlDatasetError(
                "SS latent tensor contract mismatch"
            )

        fractions = np.asarray(
            [
                images.crop.ignore_resample_support.mean(),
                images.scene.ignore_resample_support.mean(),
                scene_patch_valid_ratio.mean(),
                image_valid_weight[in_camera].mean() if in_camera.any() else 0.0,
            ],
            dtype=np.float32,
        )
        return {
            "x_0": torch.from_numpy(latent.copy()),
            "cond": torch.from_numpy(images.crop.rgb8.copy()),
            "scene_cond": torch.from_numpy(images.scene.rgb8.copy()),
            "scene_feature_queries_ndc": torch.from_numpy(queries.copy()),
            "scene_in_camera_mask": torch.from_numpy(in_camera.copy()),
            "cached_sampled_depth": torch.from_numpy(sampled_depth.copy()),
            "cached_depth_delta_cells": torch.from_numpy(depth_delta.copy()),
            "cached_depth_support_mask": torch.from_numpy(depth_support.copy()),
            "scene_patch_valid_ratio": torch.from_numpy(
                scene_patch_valid_ratio.copy()
            ),
            "preoccupied_mask": torch.from_numpy(
                occupied.reshape(16, 16, 16).copy()
            ),
            "preoccupied_surface_normal": torch.from_numpy(
                normal.reshape(16, 16, 16, 3).copy()
            ),
            "scene_local_to_world": torch.from_numpy(local_to_world.copy()),
            "occlusion_mixing_stats": torch.from_numpy(fractions),
            "occluded_amodal_input": torch.tensor(True),
            "pair_key": str(record["pair_key"]),
            "_dataset_name": "occluded-amodal-spatial-control",
            "_sha256": str(record["pair_key"]),
        }

    def __str__(self) -> str:
        visibility = (
            "off"
            if self._visibility_filter_identity is None
            else (
                self._visibility_filter_identity[
                    "minimum_visible_fraction"
                ]
                + " minimum visible"
            )
        )
        return (
            f"{self.__class__.__name__}\n"
            f"  - Samples: {len(self):,}\n"
            f"  - Mode: {self.occlusion_feature_mode}\n"
            f"  - Visibility filter: {visibility}\n"
            f"  - Manifest: {self.manifest_sha256}"
        )


__all__ = [
    "CONDITION_ARRAY_NAMES",
    "OCCLUDED_AMODAL_INDEX_SCHEMA",
    "OCCLUDED_AMODAL_RECORD_SCHEMA",
    "OCCLUDED_AMODAL_VISIBILITY_FILTER_SCHEMA",
    "OccludedAmodalSpatialControlDataset",
    "OccludedAmodalSpatialControlDatasetError",
    "PRIMARY_ARTIFACT_KINDS",
]
