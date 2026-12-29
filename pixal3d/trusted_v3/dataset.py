"""Trusted compact-index dataset with deterministic pair-local fallback."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import orjson
import torch

from ..datasets.three_d_front_slat_occluded_amodal import (
    ThreeDFrontSLatOccludedAmodalDataset,
)
from ..utils.slat_occluded_amodal_contract import split_pair_key
from ..utils.slat_two_cohort_contract import validate_schedule_record
from ..utils.data_utils import load_balanced_group_indices
from .contract import (
    BEHAVIOR,
    DOMAINS,
    TrustedV3ContractError,
    canonical_line,
    domain_digest,
    validate_artifact,
    validate_legacy_source_closure,
)
from .fallback import (
    FallbackResolver,
    PoolRow,
    RequestedSlot,
    resolved_identity,
)
from .inventory import DEFAULT_LATENT_SNAPSHOT
from .probe import FatalTrustedV3Error, RecoverableTrustedPairError
from .path_io import (
    ensure_real_directory,
    read_secure_regular_file,
    stat_secure_regular_file,
)
from .publication import artifact_ref
from .reference import (
    LegacyReferenceWrapper,
    NORMALIZATION_EXPECTATION_SHA256,
    NORMALIZATION_VALUE_SHA256,
    SURFACE_CONTROL,
    load_released_normalization,
)


class TrustedV3DatasetError(TrustedV3ContractError):
    """Fail-closed compact-index or runtime materialization error."""


_ATTEMPT_FATAL_TUPLES = frozenset(
    (str(row["reason_code"]), str(stage))
    for row in BEHAVIOR["fatal_partition_r5"]["attempt_level"]
    for stage in row["allowed_stages"]
)
_CONTROL_FATAL_TUPLES = frozenset(
    (
        str(row["phase"]),
        str(row["reason_code"]),
        str(row["stage"]),
    )
    for row in BEHAVIOR["fatal_partition_r5"]["control_level"]
)


def _canonical_json(path: Path) -> dict[str, Any]:
    raw = read_secure_regular_file(path).payload
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrustedV3DatasetError(f"cannot parse trusted JSON: {path}") from exc
    if not isinstance(value, dict) or canonical_line(value) != raw:
        raise TrustedV3DatasetError(f"trusted JSON is not canonical: {path}")
    return value


def _safe_path(root: Path, relative_path: str) -> Path:
    root = ensure_real_directory(root)
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise TrustedV3DatasetError("trusted row path is unsafe")
    candidate = root.joinpath(*relative.parts)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise TrustedV3DatasetError("trusted row path escaped source root") from exc
    stat_secure_regular_file(candidate)
    return candidate


def _declared_leaf(root: Path, relative_path: str) -> Path:
    """Return a confined leaf path without opening the retry-eligible leaf."""
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise TrustedV3DatasetError("trusted row leaf path is unsafe")
    root = ensure_real_directory(root)
    ensure_real_directory(root.joinpath(*relative.parts[:-1]))
    return root.joinpath(*relative.parts)


def _shared_container_manifest_path(
    *,
    root_name: str,
    payload_root: Path,
    manifest_path: str,
) -> Path:
    """Resolve a shared manifest without conflating it with its payload root."""
    if root_name == "latent":
        snapshot = Path(DEFAULT_LATENT_SNAPSHOT)
        if snapshot.name != str(manifest_path):
            raise TrustedV3DatasetError(
                "trusted latent sidecar manifest path differs"
            )
        return snapshot
    return payload_root / str(manifest_path)


def _scan_rows(
    path: Path,
    *,
    expected_size: int,
    expected_sha256: str,
    expected_count: int,
) -> tuple[tuple[dict[str, Any], ...], tuple[int, int, int, int, int]]:
    """Read the sealed row file once and retain its inode identity."""
    ensure_real_directory(path.parent)
    before_path = os.lstat(path)
    if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(before_path.st_mode):
        raise TrustedV3DatasetError("compact rows are not a regular file")
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    rows: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    cursor = 0
    try:
        before_fd = os.fstat(descriptor)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            for ordinal, raw in enumerate(handle):
                digest.update(raw)
                try:
                    row = orjson.loads(raw)
                except orjson.JSONDecodeError as exc:
                    raise TrustedV3DatasetError(
                        f"cannot parse compact row {ordinal}"
                    ) from exc
                if not isinstance(row, dict):
                    raise TrustedV3DatasetError("compact row is not an object")
                rows.append(row)
                cursor += len(raw)
        after_fd = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    after_path = os.lstat(path)
    identity = lambda value: (
        int(value.st_dev), int(value.st_ino), int(value.st_size), int(value.st_mtime_ns)
    )
    if not (
        identity(before_path)
        == identity(before_fd)
        == identity(after_fd)
        == identity(after_path)
    ):
        raise TrustedV3DatasetError("compact rows changed while indexing")
    if (
        cursor != int(expected_size)
        or digest.hexdigest() != expected_sha256
        or len(rows) != int(expected_count)
    ):
        raise TrustedV3DatasetError("compact rows file identity/count differs")
    file_identity = (
        int(before_fd.st_size),
        int(before_fd.st_dev),
        int(before_fd.st_ino),
        int(before_fd.st_mode),
        int(before_fd.st_mtime_ns),
    )
    return tuple(rows), file_identity


class _CompactIndexGuard:
    """Surface-field checkpoint hook that reopens immutable shared bytes."""

    def __init__(self, dataset: "TrustedV3Dataset") -> None:
        self.dataset = dataset

    def validate_current_bytes(self, *, include_sidecars: bool = True) -> None:
        self.dataset.validate_shared_closure(include_sidecars=include_sidecars)


class _SingleRowInventory:

    def __init__(
        self,
        row: Mapping[str, Any],
        *,
        roots: Mapping[str, Path],
        geometry_manifest: Path,
    ) -> None:
        key = str(row["pair_key"])
        scene_id, target_id, view_index = split_pair_key(key)
        latent_path = _declared_leaf(
            roots["latent"], row["latent_binding"]["relative_path"]
        )
        latent_manifest = latent_path.parent.parent / "manifest.json"
        latent_document = json.loads(
            read_secure_regular_file(latent_manifest).payload.decode("utf-8")
        )
        latent_pair = next(
            item for item in latent_document["pairs"] if item["pair_key"] == key
        )
        latent_binding = row["latent_binding"]
        if (
            int(latent_pair["token_count"]) != int(row["latent_token_load"])
            or int(latent_pair["latent_size_bytes"])
            != int(latent_binding["file"]["size_bytes"])
            or str(latent_pair["latent_sha256"])
            != str(latent_binding["file"]["sha256"])
        ):
            raise TrustedV3DatasetError("latent object manifest binding differs")
        geometry_object = _safe_path(
            roots["geometry"],
            row["geometry_binding"]["object_manifest_relative_path"],
        )
        condition_path = _declared_leaf(
            roots["geometry"], row["geometry_binding"]["condition_relative_path"]
        )
        geometry_snapshot = read_secure_regular_file(geometry_object)
        expected_object = row["geometry_binding"]["object_manifest_file"]
        if (
            geometry_snapshot.size_bytes != expected_object["size_bytes"]
            or geometry_snapshot.sha256 != expected_object["sha256"]
            or geometry_snapshot.device != expected_object["st_dev"]
        ):
            raise TrustedV3DatasetError("geometry object manifest changed")
        geometry_document = json.loads(geometry_snapshot.payload.decode("utf-8"))
        geometry_pair = geometry_document["pairs"][str(view_index)]
        if str(geometry_pair["condition_sha256"]) != str(
            row["geometry_binding"]["condition_file"]["sha256"]
        ):
            raise TrustedV3DatasetError("geometry condition binding differs")
        logical_key = {
            "dataset_name": "3dfront_slat_pilot_r2",
            "pipeline_stage_id": "shape_hr",
            "runtime_grid_resolution": 64,
            "scene_id": scene_id,
            "target_id": target_id,
            "view_idx": view_index,
        }
        if hashlib.sha256(canonical_line(logical_key)).hexdigest() != (
            row["surface_binding"]["logical_key_sha256"]
        ):
            raise TrustedV3DatasetError("surface logical key binding differs")

        self.raw_root = roots["raw"]
        self.latent_root = roots["latent"]
        self.geometry_root = roots["geometry"]
        self.surface_payload_root = roots["surface"]
        self.paths = SimpleNamespace(geometry_manifest=geometry_manifest)
        self.latent_rows = {
            key: {
                **latent_pair,
                "object_manifest_path": str(latent_manifest),
            }
        }
        self.scene_views = {
            (scene_id, view_index): {
                "camera_relative_path": row["scene_view_binding"]["camera_file"]["relative_path"],
                "camera_size": row["scene_view_binding"]["camera_file"]["size_bytes"],
                "camera_sha256": row["scene_view_binding"]["camera_file"]["sha256"],
                "camera_st_dev": row["scene_view_binding"]["camera_file"]["st_dev"],
                "scene_rgb_relative_path": row["scene_view_binding"]["scene_rgb_file"]["relative_path"],
                "scene_rgb_size": row["scene_view_binding"]["scene_rgb_file"]["size_bytes"],
                "scene_rgb_sha256": row["scene_view_binding"]["scene_rgb_file"]["sha256"],
                "scene_rgb_st_dev": row["scene_view_binding"]["scene_rgb_file"]["st_dev"],
                "instance_relative_path": row["scene_view_binding"]["owner_file"]["relative_path"],
                "instance_size": row["scene_view_binding"]["owner_file"]["size_bytes"],
                "instance_sha256": row["scene_view_binding"]["owner_file"]["sha256"],
                "instance_st_dev": row["scene_view_binding"]["owner_file"]["st_dev"],
                "declared_instance_ids_sha256": row["scene_view_binding"][
                    "declared_instance_ids_sha256"
                ],
            }
        }
        self.geometry_rows = {
            key: {
                "condition_path": str(condition_path),
                "object_manifest_path": str(geometry_object),
                "object_manifest_file": dict(expected_object),
                "instance_label": int(geometry_document["instance_label"]),
                "pair": dict(geometry_pair),
            }
        }
        self.surface_rows = {
            key: {
                "relative_scene_shard": row["surface_binding"]["scene_relative_path"],
                "scene_shard_sha256": row["surface_binding"]["file"]["sha256"],
                "pair_ordinal": row["surface_binding"]["pair_ordinal"],
                "logical_key": logical_key,
                "latent_coords_sha256": row["surface_binding"]["latent_coords_sha256"],
                "latent_payload_sha256": row["surface_binding"]["latent_payload_sha256"],
                "target_transform_sha256": row["surface_binding"]["target_transform_sha256"],
                "context_closure_sha256": row["surface_binding"]["context_closure_sha256"],
                "cache_payload_sha256": "0" * 64,
            }
        }
        self.surface_root = {
            "query_runtime_identity_digest": row["surface_binding"][
                "query_runtime_identity_digest"
            ]
        }
        self.partial_keys = frozenset({key} if row["partial_membership"] else ())
        self.containers = {
            "science": {"manifest_sha256": row["scene_view_binding"]["container"]["manifest_sha256"]},
            "latent": {"manifest_sha256": row["latent_binding"]["container"]["manifest_sha256"]},
            "surface": {"manifest_sha256": row["surface_binding"]["container"]["manifest_sha256"]},
            "geometry": {"manifest_sha256": row["geometry_binding"]["container"]["manifest_sha256"]},
        }
        self._row = dict(row)

    def _target_metadata(self, pair_key: str):
        if pair_key != self._row["pair_key"]:
            raise KeyError(pair_key)
        binding = self._row["target_binding"]
        return (
            int(self._row["target_instance_id"]),
            str(binding["target_rgba_relative_path"]),
            dict(binding["target_rgba_file"]),
        )


class CompactRowMaterializer:

    def __init__(
        self,
        *,
        roots: Mapping[str, Path],
        geometry_manifest: Path,
        normalization: Mapping[str, Any],
        portable_source_relocation: bool = False,
    ) -> None:
        self.roots = dict(roots)
        self.geometry_manifest = geometry_manifest
        self.normalization = dict(normalization)
        self.portable_source_relocation = bool(portable_source_relocation)

    def load(
        self, row: Mapping[str, Any], *, variant: str, occurrence: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        audit_variant = (
            "partial"
            if variant == "partial"
            else ("complete_shared" if row["partial_membership"] else "complete_only")
        )
        try:
            adapter = _SingleRowInventory(
                row, roots=self.roots, geometry_manifest=self.geometry_manifest
            )
            wrapper = LegacyReferenceWrapper(  # type: ignore[arg-type]
                adapter,
                normalization=self.normalization,
                portable_source_relocation=self.portable_source_relocation,
            )
        except FatalTrustedV3Error as exc:
            if (str(exc.reason_code), str(exc.stage)) == (
                "FATAL_SHARED_SOURCE",
                "shared_source",
            ):
                raise
            raise FatalTrustedV3Error(
                "shared manifest adapter failed",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc
        except Exception as exc:
            raise FatalTrustedV3Error(
                f"shared manifest adapter failed: {type(exc).__name__}",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc

        try:
            sample, debug = wrapper.load(
                row["pair_key"],
                audit_variant=audit_variant,
                occurrence=occurrence,
            )
        except RecoverableTrustedPairError:
            raise
        except FatalTrustedV3Error:
            raise
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            raise FatalTrustedV3Error(
                "resource failure in materializer",
                reason_code="FATAL_RESOURCE",
                stage="materializer",
            ) from exc
        except PermissionError as exc:
            raise FatalTrustedV3Error(
                "permission failure in materializer",
                reason_code="FATAL_PERMISSION_IO",
                stage="materializer",
            ) from exc
        except Exception as exc:
            raise FatalTrustedV3Error(
                f"unclassified materializer failure: {type(exc).__name__}"
            ) from exc
        if int(sample["variant_occurrence"].item()) != int(occurrence):
            raise FatalTrustedV3Error("legacy occurrence propagation differs")
        return sample, debug


class TrustedV3Dataset(torch.utils.data.Dataset):

    requires_exact_unprefetched_resume = True

    def __init__(
        self,
        index_root: str,
        *,
        source_roots: Mapping[str, str],
        normalization: Mapping[str, Any],
        surface_field_control: Mapping[str, Any],
        synthetic_invalid_pair_key: str | None = None,
        launch_profile: str = "artifact_test",
    ) -> None:
        if launch_profile not in {"artifact_test", "smoke", "production"}:
            raise TrustedV3DatasetError("unknown trusted-v3 launch profile")
        if launch_profile == "production" and synthetic_invalid_pair_key is not None:
            raise TrustedV3DatasetError("production forbids synthetic invalid rows")
        self.index_root = ensure_real_directory(index_root)
        self.manifest_path = self.index_root / "manifest.json"
        self.manifest = _canonical_json(self.manifest_path)
        validate_artifact("compact_root", self.manifest)
        self.roots = {}
        for name, value in source_roots.items():
            declared = Path(value)
            self.roots[name] = ensure_real_directory(declared)
        required_roots = {"raw", "latent", "surface", "geometry"}
        if set(self.roots) != required_roots:
            raise TrustedV3DatasetError("trusted-v3 source root labels differ")
        rows_ref = self.manifest["rows_file"]
        self.rows_path = self.index_root / rows_ref["relative_path"]
        log_startup = (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )
        if log_startup:
            print(
                "[TRUSTED-V3 STARTUP] Loading compact row index once "
                f"({int(rows_ref['row_count']):,} rows, "
                f"{int(rows_ref['size_bytes']) / (1024 ** 3):.1f} GiB)...",
                flush=True,
            )
        self._rows, self._rows_file_identity = _scan_rows(
            self.rows_path,
            expected_size=int(rows_ref["size_bytes"]),
            expected_sha256=str(rows_ref["sha256"]),
            expected_count=int(rows_ref["row_count"]),
        )
        if log_startup:
            print(
                "[TRUSTED-V3 STARTUP] Compact rows loaded; building cohort schedule...",
                flush=True,
            )
        self.pair_keys = tuple(str(row["pair_key"]) for row in self._rows)
        self.pair_to_ordinal = {
            key: ordinal for ordinal, key in enumerate(self.pair_keys)
        }
        self.partial_membership = tuple(
            bool(row["partial_membership"]) for row in self._rows
        )
        self.physical_loads = tuple(
            int(row["latent_token_load"]) for row in self._rows
        )
        self.schedule = validate_schedule_record(
            self.manifest["schedule"]["legacy_record"],
            pair_keys=self.pair_keys,
            partial_membership=self.partial_membership,
            physical_loads=self.physical_loads,
        )
        if self.manifest["schedule"]["legacy_identity_sha256"] != (
            self.schedule.identity_sha256
        ):
            raise TrustedV3DatasetError("trusted schedule identity differs")
        if log_startup:
            print("[TRUSTED-V3 STARTUP] Dataset index ready.", flush=True)
        self.geometry_manifest = self.roots["geometry"] / (
            self._rows[0]["geometry_binding"]["container"]["manifest_path"]
        )
        self.normalization = dict(normalization)
        self.surface_field_control = dict(surface_field_control)
        expected_normalization = load_released_normalization()
        if self.normalization != expected_normalization:
            raise TrustedV3DatasetError("normalization differs from frozen loader")
        if self.surface_field_control != SURFACE_CONTROL:
            raise TrustedV3DatasetError("surface-field control differs from frozen loader")
        self.synthetic_invalid_pair_key = synthetic_invalid_pair_key
        self.launch_profile = launch_profile
        if synthetic_invalid_pair_key is not None and synthetic_invalid_pair_key not in self.pair_keys:
            raise TrustedV3DatasetError("synthetic invalid key is not trusted")
        if launch_profile == "smoke" and synthetic_invalid_pair_key is None:
            raise TrustedV3DatasetError("smoke requires one trusted invalid key")
        complete_rows = [
            PoolRow(index, key, self.physical_loads[index])
            for index, key in enumerate(self.pair_keys)
        ]
        partial_rows = [
            row for row, partial in zip(complete_rows, self.partial_membership)
            if partial
        ]
        self.fallback_resolver = FallbackResolver(
            trusted_index_identity_sha256=self.manifest["identity_sha256"],
            complete_rows=complete_rows,
            partial_rows=partial_rows,
        )
        self.materializer = CompactRowMaterializer(
            roots=self.roots,
            geometry_manifest=self.geometry_manifest,
            normalization=self.normalization,
        )
        selection_ref = self.manifest["selection_audit"]
        audit_path = self.index_root / selection_ref["relative_path"]
        observed_selection_ref = artifact_ref(
            audit_path,
            relative_path=str(selection_ref["relative_path"]),
            row_count=int(selection_ref["row_count"]),
            context="compact_selection_audit",
        )
        if observed_selection_ref != selection_ref:
            raise TrustedV3DatasetError(
                "selection audit artifact reference differs"
            )
        audit = _canonical_json(audit_path)
        validate_artifact("audit_root", audit)
        if (
            audit["schedule"] != self.manifest["schedule"]
            or audit["state_counts"] != self.manifest["state_counts"]
            or audit["state_set_digests"]
            != self.manifest["state_set_digests"]
            or int(audit["universe"]["candidate_count"])
            != int(self.manifest["row_count"])
            + int(audit["state_counts"]["sampled_rejected"])
        ):
            raise TrustedV3DatasetError(
                "compact index and sampled-audit semantic binding differs"
            )
        self.fallback_rate_caps = tuple(dict(row) for row in audit["fallback_rate_caps"])
        self.surface_field_dataset_identity = {
            "schema_version": "pixal3d_slat_trusted_dataset_identity_v3",
            "trusted_index_identity_sha256": self.manifest["identity_sha256"],
            "audit_identity_sha256": audit["identity_sha256"],
            "schedule_identity_sha256": self.manifest["schedule"]["identity_sha256"],
            "fallback_policy_identity_sha256": self.manifest["fallback_policy"]["policy_identity_sha256"],
            "normalization_expectation_sha256": NORMALIZATION_EXPECTATION_SHA256,
            "normalization_value_sha256": NORMALIZATION_VALUE_SHA256,
            "field_contract_digest": self._surface_digest(),
            "model_nominal_grid_resolution": 64,
            "model_pe_mode": "rope",
            "dino_projection_grid_resolution": 64,
        }
        self.surface_field_index = _CompactIndexGuard(self)
        self.trusted_v3_smoke_probe_sequence = (
            self._build_smoke_probe_sequence()
            if self.launch_profile == "smoke"
            else ()
        )

    def _build_smoke_probe_sequence(self) -> tuple[dict[str, Any], ...]:
        required = ("partial", "complete_shared", "complete_only")
        selected: dict[str, int] = {}
        forced = None
        for logical_index in range(len(self.schedule)):
            request = self.request_at(logical_index, 0)
            cohort = self.cohort_at(logical_index, 0)
            if (
                cohort in required
                and cohort not in selected
                and request.pair_key != self.synthetic_invalid_pair_key
            ):
                selected[cohort] = logical_index
            if request.pair_key == self.synthetic_invalid_pair_key:
                forced = logical_index
            if len(selected) == len(required) and forced is not None:
                break
        if len(selected) != len(required) or forced is None:
            raise TrustedV3DatasetError("cannot construct four-step smoke sequence")
        logical_order = [selected[name] for name in required] + [forced]
        if len(set(logical_order)) != 4:
            raise TrustedV3DatasetError("smoke logical sequence is not distinct")
        categories = (*required, "forced_recoverable_invalid")
        return tuple(
            {
                "step": step,
                "epoch": 0,
                "logical_index": logical_index,
                "pair_key": self.request_at(logical_index, 0).pair_key,
                "sample_key": self.sample_key_at(logical_index, 0),
                "variant": self.variant_at(logical_index),
                "cohort": self.cohort_at(logical_index, 0),
                "selection_category": category,
            }
            for step, (logical_index, category) in enumerate(
                zip(logical_order, categories), start=1
            )
        )

    def _surface_digest(self) -> str:
        from ..modules.slat_surface_field import SurfaceFieldSpec

        return SurfaceFieldSpec.from_value(
            self.surface_field_control, nominal_grid_resolution=64
        ).digest_hex

    def __len__(self) -> int:
        return len(self.schedule)

    def token_load_at(self, logical_index: int, epoch: int) -> int:
        return self.schedule.token_load_at(logical_index, epoch)

    def sample_key_at(self, logical_index: int, epoch: int) -> str:
        address = self.schedule.address_at(logical_index, epoch)
        request = self._request(address, logical_index)
        return request.requested_sample_key

    def request_at(self, logical_index: int, epoch: int) -> RequestedSlot:
        """Expose the immutable requested slot for trainer fetch-timeout evidence."""
        address = self.schedule.address_at(logical_index, epoch)
        return self._request(address, logical_index)

    def _validate_attempt_rows(
        self,
        request: RequestedSlot,
        attempts: list[Mapping[str, Any]],
    ) -> None:
        original_ordinal = self.pair_to_ordinal[request.pair_key]
        original = PoolRow(
            original_ordinal,
            request.pair_key,
            self.physical_loads[original_ordinal],
        )
        expected = (original,)
        if len(attempts) > 1:
            expected = (
                original,
                *self.fallback_resolver.traversal(request),
            )
        for retry, attempt in enumerate(attempts):
            if retry >= len(expected):
                raise TrustedV3DatasetError("fallback attempt exceeds traversal")
            row = expected[retry]
            if (
                int(attempt["retry_ordinal"]) != retry
                or int(attempt["physical_ordinal"]) != row.physical_ordinal
                or str(attempt["attempt_pair_key"]) != row.pair_key
                or int(attempt["token_load"]) != row.token_load
                or row.token_load > request.token_load
            ):
                raise TrustedV3DatasetError(
                    "fallback attempt is outside the trusted eligible traversal"
                )
            if request.cohort == "partial" and not self.partial_membership[
                row.physical_ordinal
            ]:
                raise TrustedV3DatasetError("partial fallback left its cohort")

    def validate_resolution(self, resolution: Mapping[str, Any]) -> None:
        """Reconstruct one runtime resolution against the trusted index."""
        request = resolution.get("request")
        if not isinstance(request, RequestedSlot):
            raise TrustedV3DatasetError("resolution request type differs")
        expected = self.request_at(
            request.global_logical_index, request.epoch
        )
        if request != expected:
            raise TrustedV3DatasetError("resolution request differs from schedule")
        self._validate_attempt_rows(request, list(resolution.get("attempts", [])))

    def validate_event(self, event: Mapping[str, Any]) -> None:
        """Reconstruct a persisted event before accepting resume state."""
        request = self.request_at(
            int(event["global_logical_index"]), int(event["epoch"])
        )
        if any(
            event[name] != expected
            for name, expected in (
                ("request_digest", request.request_digest),
                ("requested_pair_key", request.pair_key),
                ("requested_sample_key", request.requested_sample_key),
                ("cohort", request.cohort),
                ("variant", request.variant),
                ("requested_token_load", request.token_load),
            )
        ):
            raise TrustedV3DatasetError("persisted event request differs")
        self._validate_attempt_rows(request, list(event["attempts"]))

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

    def resume_identity(self) -> dict[str, Any]:
        return dict(self.surface_field_dataset_identity)

    def _request(self, address, logical_index: int) -> RequestedSlot:
        return RequestedSlot(
            epoch=int(address.epoch),
            global_logical_index=int(logical_index),
            pair_key=self.pair_keys[address.physical_index],
            cohort=address.variant,
            variant=address.variant,
            occurrence=int(address.occurrence),
            token_load=self.physical_loads[address.physical_index],
        )

    def __getitem__(self, token):
        if (
            not isinstance(token, tuple)
            or len(token) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in token)
        ):
            raise TrustedV3DatasetError("trusted indexing requires (epoch, logical_index)")
        return self.load_at(token[1], token[0])

    def load_at(self, logical_index: int, epoch: int) -> dict[str, Any]:
        address = self.schedule.address_at(logical_index, epoch)
        request = self._request(address, logical_index)
        original = PoolRow(
            int(address.physical_index), request.pair_key, request.token_load
        )

        def candidates():
            """Yield the requested row before doing any fallback-pool work."""
            yield original
            yield from self.fallback_resolver.traversal(request)

        attempts: list[dict[str, Any]] = []
        for retry_ordinal, candidate in enumerate(candidates()):
            try:
                if (
                    retry_ordinal == 0
                    and self.synthetic_invalid_pair_key == candidate.pair_key
                ):
                    raise RecoverableTrustedPairError(
                        "ROW_LOCAL_PREDICATE_INVALID_STABLE",
                        "latent_pair_identity",
                        ({}, {}),
                    )
                sample, _ = self.materializer.load(
                    self._rows[candidate.physical_ordinal],
                    variant=request.variant,
                    occurrence=request.occurrence,
                )
            except RecoverableTrustedPairError as exc:
                attempts.append(
                    self.fallback_resolver.attempt(
                        request,
                        candidate,
                        retry_ordinal=retry_ordinal,
                        outcome="recoverable_failed",
                        reason_code=exc.reason_code,
                        stage=exc.stage,
                    )
                )
                continue
            except FatalTrustedV3Error as exc:
                fatal_tuple = (str(exc.reason_code), str(exc.stage))
                shared_control = (
                    "preflight",
                    str(exc.reason_code),
                    str(exc.stage),
                )
                if shared_control in _CONTROL_FATAL_TUPLES:
                    return {
                        "_trusted_v3_control": {
                            "request": request,
                            "phase": "preflight",
                            "reason_code": str(exc.reason_code),
                            "stage": str(exc.stage),
                            "exception_class": type(exc).__name__,
                        }
                    }
                if fatal_tuple not in _ATTEMPT_FATAL_TUPLES:
                    raise TrustedV3DatasetError(
                        "fatal materializer tuple is outside the closed ABI"
                    ) from exc
                attempts.append(
                    self.fallback_resolver.attempt(
                        request,
                        candidate,
                        retry_ordinal=retry_ordinal,
                        outcome="fatal_failed",
                        reason_code=exc.reason_code,
                        stage=exc.stage,
                    )
                )
                return self._fatal_envelope(request, attempts, "fatal-direct")
            attempts.append(
                self.fallback_resolver.attempt(
                    request,
                    candidate,
                    retry_ordinal=retry_ordinal,
                    outcome="resolved",
                )
            )
            resolved_digest = resolved_identity(
                request.request_digest, attempts[-1]["attempt_sha256"]
            )
            sample.update(
                {
                    "pair_key": candidate.pair_key,
                    "sample_key": "v3s-" + resolved_digest,
                    "requested_pair_key": request.pair_key,
                    "requested_sample_key": request.requested_sample_key,
                    "cohort": (
                        "partial"
                        if request.variant == "partial"
                        else (
                            "complete_shared"
                            if bool(
                                self._rows[candidate.physical_ordinal][
                                    "partial_membership"
                                ]
                            )
                            else "complete_only"
                        )
                    ),
                    "logical_epoch": torch.tensor(epoch, dtype=torch.int64),
                    "logical_index": torch.tensor(logical_index, dtype=torch.int64),
                    "_dataset_name": "3dfront-slat-trusted-v3",
                    "_sha256": domain_digest(
                        "data_identity", bytes.fromhex(resolved_digest)
                    ),
                    "_trusted_v3_resolution": {
                        "request": request,
                        "attempts": attempts,
                        "terminal_outcome": (
                            "requested-resolved"
                            if retry_ordinal == 0
                            else "fallback-resolved"
                        ),
                        "resolved_pair_key": candidate.pair_key,
                        "resolved_sample_key": "v3s-" + resolved_digest,
                        "resolved_token_load": candidate.token_load,
                    },
                }
            )
            return sample
        return self._fatal_envelope(request, attempts, "fatal-exhausted")

    @staticmethod
    def _fatal_envelope(
        request: RequestedSlot,
        attempts: list[dict[str, Any]],
        outcome: str,
    ) -> dict[str, Any]:
        return {
            "_trusted_v3_fatal": True,
            "_trusted_v3_resolution": {
                "request": request,
                "attempts": attempts,
                "terminal_outcome": outcome,
                "resolved_pair_key": None,
                "resolved_sample_key": None,
                "resolved_token_load": None,
            },
        }

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        if not batch:
            raise TrustedV3DatasetError("cannot collate an empty trusted batch")

        def request_for(row: Mapping[str, Any]) -> RequestedSlot:
            resolution = row.get("_trusted_v3_resolution")
            if isinstance(resolution, Mapping):
                request = resolution.get("request")
            else:
                control = row.get("_trusted_v3_control")
                request = (
                    control.get("request")
                    if isinstance(control, Mapping)
                    else None
                )
            if not isinstance(request, RequestedSlot):
                raise TrustedV3DatasetError(
                    "trusted sample lacks its immutable requested slot"
                )
            return request

        loads = [int(request_for(row).token_load) for row in batch]
        groups = (
            [list(range(len(batch)))]
            if split_size is None
            else load_balanced_group_indices(loads, split_size)
        )
        packed = []
        for group in groups:
            samples = [batch[index] for index in group]
            resolutions = [
                sample["_trusted_v3_resolution"]
                for sample in samples
                if isinstance(sample.get("_trusted_v3_resolution"), Mapping)
            ]
            controls = [
                dict(sample["_trusted_v3_control"])
                for sample in samples
                if isinstance(sample.get("_trusted_v3_control"), Mapping)
            ]
            if controls or any(sample.get("_trusted_v3_fatal") for sample in samples):
                packed.append({
                    "_trusted_v3_fatal_batch": True,
                    "_trusted_v3_resolutions": resolutions,
                    "_trusted_v3_controls": controls,
                })
                continue
            microbatch = ThreeDFrontSLatOccludedAmodalDataset.collate_fn(
                samples, split_size=None
            )
            microbatch["_trusted_v3_resolutions"] = microbatch.pop(
                "_trusted_v3_resolution"
            )
            packed.append(microbatch)
        return packed[0] if split_size is None else packed

    def validate_shared_closure(self, *, include_sidecars: bool = True) -> None:
        manifest = _canonical_json(self.manifest_path)
        if manifest != self.manifest:
            raise TrustedV3DatasetError("compact manifest changed")
        rows = stat_secure_regular_file(self.rows_path)
        reference = self.manifest["rows_file"]
        rows_identity = (
            int(rows.size_bytes),
            int(rows.device),
            int(rows.inode),
            int(rows.mode),
            int(rows.mtime_ns),
        )
        if (
            rows.size_bytes != reference["size_bytes"]
            or rows_identity != self._rows_file_identity
        ):
            raise TrustedV3DatasetError("compact rows changed")
        for row_name, root_name in (
            ("latent_binding", "latent"),
            ("surface_binding", "surface"),
            ("geometry_binding", "geometry"),
        ):
            container = self._rows[0][row_name]["container"]
            path = _shared_container_manifest_path(
                root_name=root_name,
                payload_root=self.roots[root_name],
                manifest_path=str(container["manifest_path"]),
            )
            snapshot = read_secure_regular_file(path)
            if snapshot.size_bytes != container["manifest_size_bytes"] or (
                snapshot.sha256 != container["manifest_sha256"]
            ):
                raise TrustedV3DatasetError(f"shared {root_name} manifest changed")
            if root_name == "latent":
                try:
                    declared_root = Path(
                        json.loads(snapshot.payload.decode("utf-8"))[
                            "source_latent_root"
                        ]
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise TrustedV3DatasetError(
                        "shared latent sidecar root cannot decode"
                    ) from exc
                if declared_root != self.roots["latent"]:
                    raise TrustedV3DatasetError(
                        "shared latent sidecar payload root differs"
                    )
        if load_released_normalization() != self.normalization:
            raise TrustedV3DatasetError("shared normalization changed")
        validate_legacy_source_closure()

    def validate_before_model_construction(self) -> None:
        """Close shared bytes and GPU ownership before allocating the model."""
        self.validate_shared_closure(include_sidecars=True)
        if self.launch_profile == "artifact_test":
            return
        from .launch import validate_and_publish_post_init

        validate_and_publish_post_init(
            profile=self.launch_profile,
            index_identity_sha256=self.manifest["identity_sha256"],
        )


__all__ = [
    "CompactRowMaterializer",
    "TrustedV3Dataset",
    "TrustedV3DatasetError",
]
