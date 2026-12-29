"""Full-source audit and atomic join for Shape-SLat two-cohort v2."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np

from ..datasets.fixed_grid_complete_partial import _validate_receipt_object
from ..datasets.fixed_grid_occluded_amodal import (
    _decode_amodal_rgba,
    _decode_instance,
    _decode_rgb,
)
from ..modules.slat_surface_field import SurfaceFieldSpec
from ..modules.slat_surface_field.bounded_cache import materialize_bounded_surface_field
from ..datasets.slat_surface_field_bounded_sidecar import (
    BoundedPairLogicalKey,
    load_bounded_pair_from_loaded_scene,
    load_bounded_scene_arrays_for_join,
)
from .slat_3dfront_training import project_sparse_coords_original_camera
from .slat_occluded_amodal_contract import square_crop_affine
from ..inference.atomic_io import read_stable_regular_file
from .slat_occluded_amodal_contract import array_payload_sha256, split_pair_key
from .slat_occluded_amodal_join import (
    SLatOccludedAmodalJoinError,
    _file_identity,
    _decode_npz,
    _latent_payload_identities,
    _load_geometry_inventory,
    _load_latent_inventory,
    _load_receipt_bound_base_index,
    _load_surface_inventory,
    build_slat_occluded_amodal_join,
)
from .slat_two_cohort_audit import (
    AuditRunFatal,
    SOURCE_REFERENCE_KEYS,
    SLatTwoCohortAuditError,
    camera_decode_observed,
    canonical_entry_preimage,
    empty_source_references,
    file_identity_observed,
    file_reference,
    geometry_entry_preimage,
    indexed_entry_ref,
    pair_contract_observed,
    raster_decode_observed,
    rejection_evidence,
    root_reference,
)
from .slat_two_cohort_contract import (
    AUDIT_ACCEPTED_SCHEMA,
    AUDIT_REJECTED_SCHEMA,
    AUDIT_ROOT_SCHEMA,
    CANONICAL_ENCODING,
    JOIN_ROOT_SCHEMA,
    JOIN_ROW_SCHEMA,
    TwoCohortSchedule,
    canonical_json_bytes,
    ordered_key_lf_sha256,
    partial_status,
    physical_load_sha256,
    pool_order_score,
    validate_join_root_record,
    validate_join_row_record,
)


PUBLICATION_PROTOCOL = (
    "same-fs-fsync-audit-and-rows-root-last-renameat2-noreplace-parent-fsync-v2"
)
REJECTION_REASONS = (
    "invalid_scene_view",
    "undeclared_owner_label",
    "invalid_pair",
    "empty_amodal",
    "visible_outside_amodal",
)
PARTIAL_STATUSES = (
    "insufficient_visible",
    "below_minimum_visible_fraction",
    "no_strict_occlusion",
    "insufficient_known_occluder_pixels",
    "below_known_occluder_fraction",
    "partial_eligible",
)
REPRESENTATIVE_CATEGORIES = (
    "zero_visible_complete_only",
    "lowest_nonzero_visible_complete_only",
    "below_10pct_complete_only",
    "shared_complete_partial",
)


class SLatTwoCohortJoinError(SLatOccludedAmodalJoinError):
    """V2 audit/join publication error."""


def _classify_stage_exception(exc: Exception, *, stage: str) -> None:
    """Return only for a deterministic contract/decode failure.

    Races and I/O ambiguity may be wrapped by an inherited validator, so walk
    the complete cause/context chain before deciding that a candidate can be
    rejected.  Unknown exception classes abort the whole invocation.
    """
    cursor: BaseException | None = exc
    seen: set[int] = set()
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        if isinstance(cursor, OSError):
            raise AuditRunFatal(f"{stage}: wrapped OS failure") from exc
        cursor = cursor.__cause__ or cursor.__context__
    if not isinstance(
        exc,
        (
            SLatOccludedAmodalJoinError,
            SLatTwoCohortAuditError,
            ValueError,
            KeyError,
            TypeError,
        ),
    ):
        raise AuditRunFatal(f"{stage}: unclassified {type(exc).__name__}") from exc


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    snapshot = read_stable_regular_file(path)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatTwoCohortJoinError(f"cannot parse JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SLatTwoCohortJoinError(f"JSON root is not an object: {path}")
    return value, snapshot.payload


def _relative(path: Path, root: Path) -> str:
    try:
        relative = path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise SLatTwoCohortJoinError("source escaped declared root") from exc
    text = PurePosixPath(relative).as_posix()
    if not text or any(part in {"", ".", ".."} for part in PurePosixPath(text).parts):
        raise SLatTwoCohortJoinError("source path is not canonical relative POSIX")
    return text


def _artifact_reference(label: str, path: Path, root: Path) -> dict[str, Any]:
    return file_reference(
        root_label=label,
        root=root,
        relative_path=_relative(path, root),
    )


def _base_entry_index(
    records_path: Path,
    container_file: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Index exact physical line bytes, including the reader-consumed LF."""
    result: dict[str, list[dict[str, Any]]] = {}
    with records_path.open("rb") as handle:
        for ordinal, payload in enumerate(handle):
            if payload == b"\n" or not payload.endswith(b"\n"):
                raise SLatTwoCohortJoinError("base records contain an invalid line")
            try:
                row = json.loads(payload.decode("utf-8"))
            except Exception as exc:
                raise SLatTwoCohortJoinError("base record JSON differs") from exc
            key = str(row.get("pair_key", ""))
            result.setdefault(key, []).append(
                indexed_entry_ref(
                    container_file=container_file,
                    payload_preimage=payload,
                    ordinal=ordinal,
                )
            )
    return result


def _legacy_rows(receipt: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for raw in receipt["raw_source_evidence"]["science_eligible_pairs"]:
        row = dict(raw)
        key = str(row["pair_key"])
        if key in result:
            raise SLatTwoCohortJoinError("legacy science pair is duplicated")
        result[key] = row
    return result


def _scene_view_rows(receipt: Mapping[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in receipt["raw_source_evidence"]["scene_views"]:
        row = dict(raw)
        key = (str(row["scene_id"]), int(row["view_index"]))
        if key in result:
            raise SLatTwoCohortJoinError("scene-view evidence is duplicated")
        result[key] = row
    return result


def _expected_reference_from_receipt(
    *, root_label: str, relative_path: str, size_bytes: int,
    sha256: str, root: Path,
) -> dict[str, Any]:
    return {
        "root_label": root_label,
        "relative_path": relative_path,
        "size_bytes": int(size_bytes),
        "sha256": str(sha256),
        "st_dev": int(os.stat(root, follow_symlinks=False).st_dev),
    }


def _file_payload(path: Path) -> bytes:
    return read_stable_regular_file(path).payload


class _Distribution:
    """Exact integer distribution accumulator; no image tensors are retained."""

    EDGES = (0, 1, 100, 500, 1000, 2500, 5000, 7500, 9000, 9900, 10000, 10001)
    QUANTILES = {
        "q0": (0, 1), "q01": (1, 100), "q05": (5, 100),
        "q25": (25, 100), "q50": (50, 100), "q75": (75, 100),
        "q95": (95, 100), "q99": (99, 100), "q100": (1, 1),
    }

    def __init__(self) -> None:
        self.pair_count = 0
        self.scenes: set[str] = set()
        self.objects: set[tuple[str, str]] = set()
        self.views: set[tuple[str, int]] = set()
        self.basis_points: list[int] = []
        self.scene_pixels = 0
        self.object_pixels = 0
        self.abs_count = 0
        self.abs_sum = 0
        self.abs_hist = [0] * 256

    def add(
        self, *, scene_id: str, target_id: str, view_index: int,
        visible: np.ndarray, revealed: np.ndarray,
        scene_rgb: np.ndarray, target_rgb: np.ndarray,
        visible_pixels: int, amodal_pixels: int,
    ) -> None:
        self.pair_count += 1
        self.scenes.add(scene_id)
        self.objects.add((scene_id, target_id))
        self.views.add((scene_id, view_index))
        self.basis_points.append((10000 * visible_pixels) // amodal_pixels)
        self.scene_pixels += visible_pixels
        self.object_pixels += int(np.count_nonzero(revealed))
        if visible_pixels:
            difference = np.abs(
                scene_rgb[visible].astype(np.int16)
                - target_rgb[visible].astype(np.int16)
            ).astype(np.uint8)
            histogram = np.bincount(difference.reshape(-1), minlength=256)
            self.abs_count += int(difference.size)
            self.abs_sum += int(difference.astype(np.uint64).sum())
            self.abs_hist = [
                current + int(delta)
                for current, delta in zip(self.abs_hist, histogram.tolist())
            ]

    def record(self) -> dict[str, Any]:
        ordered = sorted(self.basis_points)
        histogram = [0] * (len(self.EDGES) - 1)
        for value in ordered:
            for index, (lower, upper) in enumerate(zip(self.EDGES, self.EDGES[1:])):
                if lower <= value < upper:
                    histogram[index] += 1
                    break
        quantiles: dict[str, int | None] = {}
        for name, (numerator, denominator) in self.QUANTILES.items():
            if not ordered:
                quantiles[name] = None
            elif numerator == 0:
                quantiles[name] = ordered[0]
            else:
                index = math.ceil(numerator * len(ordered) / denominator) - 1
                quantiles[name] = ordered[index]
        denominator = self.scene_pixels + self.object_pixels
        return {
            "pair_count": self.pair_count,
            "scene_count": len(self.scenes),
            "scene_object_count": len(self.objects),
            "scene_view_count": len(self.views),
            "visibility_basis_point_histogram": {
                "edges": list(self.EDGES), "counts": histogram,
            },
            "visibility_basis_point_quantiles": quantiles,
            "scene_render_pixels": self.scene_pixels,
            "object_render_pixels": self.object_pixels,
            "render_source_ratio": {
                "scene_numerator": self.scene_pixels if denominator else 0,
                "object_numerator": self.object_pixels if denominator else 0,
                "denominator": denominator,
            },
            "visible_rgb_absdiff": {
                "channel_value_count": self.abs_count,
                "sum_abs": self.abs_sum,
                "histogram_256": self.abs_hist,
            },
        }

    def add_summary(self, summary: Mapping[str, Any]) -> None:
        self.pair_count += 1
        scene_id = str(summary["scene_id"])
        target_id = str(summary["target_id"])
        view_index = int(summary["view_index"])
        self.scenes.add(scene_id)
        self.objects.add((scene_id, target_id))
        self.views.add((scene_id, view_index))
        visible = int(summary["visible_pixels"])
        amodal = int(summary["amodal_pixels"])
        revealed = int(summary["revealed_pixels"])
        self.basis_points.append((10000 * visible) // amodal)
        self.scene_pixels += visible
        self.object_pixels += revealed
        self.abs_count += int(summary["abs_count"])
        self.abs_sum += int(summary["abs_sum"])
        self.abs_hist = [
            current + int(delta)
            for current, delta in zip(self.abs_hist, summary["abs_hist"])
        ]


def _representative(
    category: str, row: Mapping[str, Any], *, variant: str,
) -> dict[str, Any]:
    return {
        "category": category,
        "pair_key": row["pair_key"],
        "base_index": int(row["base_index"]),
        "partial_status": row["partial_status"],
        "visible_pixels": int(row["visible_pixels"]),
        "amodal_pixels": int(row["amodal_pixels"]),
        "known_occluder_pixels": int(row["known_occluder_pixels"]),
        "pool_order_score_hex": pool_order_score(
            str(row["pair_key"]), variant=variant
        ).hex(),
    }


def _reference_sort(row: Mapping[str, Any]) -> tuple[bytes, bytes, int]:
    container = row["container_file"]
    return (
        str(container["root_label"]).encode("utf-8"),
        str(container["relative_path"]).encode("utf-8"),
        int(row["ordinal"]),
    )


def _inventory_entry(
    *, contract_name: str, pair_key: str, row: Mapping[str, Any],
    roots: Mapping[str, Path], surface_entry_ref: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Construct the exact indexed-entry reference used in rejection evidence."""
    if contract_name == "surface":
        return [dict(surface_entry_ref)]
    if contract_name == "latent":
        object_path = Path(row["object_manifest_path"])
        document, _ = _read_json(object_path)
        matches = [
            (ordinal, value)
            for ordinal, value in enumerate(document.get("pairs", []))
            if isinstance(value, Mapping) and value.get("pair_key") == pair_key
        ]
        container = _artifact_reference("latent", object_path, roots["latent"])
        return [
            indexed_entry_ref(
                container_file=container,
                payload_preimage=canonical_entry_preimage(value),
                ordinal=ordinal,
            )
            for ordinal, value in matches
        ]
    if contract_name == "geometry":
        object_path = Path(row["object_manifest_path"])
        document, _ = _read_json(object_path)
        _, _, view_index = split_pair_key(pair_key)
        view_key = str(view_index)
        pair = document.get("pairs", {}).get(view_key)
        if not isinstance(pair, Mapping):
            return []
        container = _artifact_reference("geometry", object_path, roots["geometry"])
        return [indexed_entry_ref(
            container_file=container,
            payload_preimage=geometry_entry_preimage(pair, view_key),
            ordinal=view_index,
        )]
    raise SLatTwoCohortJoinError("unknown inventory contract")


def _first_failure_row(
    *, pair_key: str, base_index: int, predicate: str,
    source_references: Mapping[str, Any], value: Mapping[str, Any],
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    evidence, evidence_sha = rejection_evidence(
        pair_key=pair_key,
        base_index=base_index,
        failed_predicate_code=predicate,
        source_references=source_references,
        value=value,
    )
    row = {
        "schema_version": AUDIT_REJECTED_SCHEMA,
        "pair_key": pair_key,
        "base_index": base_index,
        "reason": evidence["reason"],
        "evidence_sha256": evidence_sha,
    }
    return row, evidence_sha, evidence


def _indexed_match_value(
    pair_key: str, entries: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    ordered = sorted((dict(value) for value in entries), key=_reference_sort)
    return {
        "pair_key": pair_key,
        "match_count": len(ordered),
        "matching_entries": ordered,
    }


def _transform_value(
    *, local_to_world: np.ndarray, geometry_local_to_world: np.ndarray,
    full_to_crop: np.ndarray, geometry_full_to_crop: np.ndarray,
    feature_queries_ndc: np.ndarray, camera_depth: np.ndarray,
    front_mask: np.ndarray, in_crop_mask: np.ndarray,
) -> dict[str, Any]:
    finite = bool(
        np.isfinite(feature_queries_ndc).all()
        and np.isfinite(camera_depth).all()
    )
    equal = bool(
        local_to_world.dtype == geometry_local_to_world.dtype
        and local_to_world.shape == geometry_local_to_world.shape
        and local_to_world.tobytes() == geometry_local_to_world.tobytes()
        and full_to_crop.dtype == geometry_full_to_crop.dtype
        and full_to_crop.shape == geometry_full_to_crop.shape
        and full_to_crop.tobytes() == geometry_full_to_crop.tobytes()
    )
    return {
        "local_to_world_latent_sha256": array_payload_sha256(local_to_world),
        "local_to_world_geometry_sha256": array_payload_sha256(
            geometry_local_to_world
        ),
        "full_to_crop_recomputed_sha256": array_payload_sha256(full_to_crop),
        "full_to_crop_geometry_sha256": array_payload_sha256(
            geometry_full_to_crop
        ),
        "feature_queries_ndc_sha256": array_payload_sha256(
            feature_queries_ndc
        ),
        "front_mask_sha256": array_payload_sha256(front_mask),
        "in_crop_mask_sha256": array_payload_sha256(in_crop_mask),
        "projection_shape": list(feature_queries_ndc.shape),
        "all_finite": finite,
        "transforms_equal": equal,
    }


def _logical_exposure(
    schedule: TwoCohortSchedule, partial_membership: Sequence[bool]
) -> dict[str, Any]:
    complete_occurrences = Counter()
    partial_occurrences = Counter()
    complete_shared = 0
    complete_only = 0
    for logical_index in range(len(schedule)):
        address = schedule.address_at(logical_index, 0)
        if address.variant == "complete":
            complete_occurrences[address.physical_index] += 1
            if partial_membership[address.physical_index]:
                complete_shared += 1
            else:
                complete_only += 1
        else:
            partial_occurrences[address.physical_index] += 1
    complete_hist = Counter(complete_occurrences.values())
    partial_hist = Counter(partial_occurrences.values())
    return {
        "epoch": 0,
        "complete_slots": schedule.Sc,
        "partial_slots": schedule.Sp,
        "qc": schedule.Sc // schedule.Nc,
        "rc": schedule.Sc % schedule.Nc,
        "qp": schedule.Sp // schedule.Np,
        "rp": schedule.Sp % schedule.Np,
        "complete_shared_pair_count": schedule.Np,
        "complete_only_pair_count": schedule.Nc - schedule.Np,
        "complete_shared_total_draws": complete_shared,
        "complete_only_total_draws": complete_only,
        "partial_total_draws": schedule.Sp,
        "complete_occurrence_histogram": {
            str(key): value for key, value in sorted(complete_hist.items()) if value
        },
        "partial_occurrence_histogram": {
            str(key): value for key, value in sorted(partial_hist.items()) if value
        },
        "policy": "intentional-30pct-complete-70pct-occluded-amodal-v1",
    }


def _ordered_rejection_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json_bytes(dict(row)))
    return digest.hexdigest()


def build_slat_two_cohort_join(
    *,
    repository_root: str | Path,
    raw_root: str | Path,
    base_index_root: str | Path,
    science_receipt: str | Path,
    latent_snapshot_manifest: str | Path,
    surface_index: str | Path,
    geometry_manifest: str | Path,
    component_expectation: str | Path,
    active_behavior_contract: str | Path,
    approved_plan: str | Path,
    planning_freeze_receipt_sha256: str,
    builder_source_closure_sha256: str,
    output_root: str | Path,
    workers: int = 8,
) -> dict[str, Any]:
    """Audit all surface candidates, then atomically publish v2 rows/root."""
    if int(workers) <= 0:
        raise SLatTwoCohortJoinError("workers must be positive")
    latent_snapshot_document, _ = _read_json(Path(latent_snapshot_manifest))
    latent_payload_root = Path(
        latent_snapshot_document["source_latent_root"]
    ).resolve(strict=True)
    latent_contract_root = Path(
        os.path.commonpath(
            [
                str(Path(latent_snapshot_manifest).resolve(strict=True)),
                str(latent_payload_root),
            ]
        )
    ).resolve(strict=True)
    roots = {
        "repository": Path(repository_root).resolve(strict=True),
        "raw": Path(raw_root).resolve(strict=True),
        "base_index": Path(base_index_root).resolve(strict=True),
        "science_receipt_parent": Path(science_receipt).parent.resolve(strict=True),
        "latent": latent_contract_root,
        "surface": Path(surface_index).parent.resolve(strict=True),
        "geometry": Path(geometry_manifest).parent.resolve(strict=True),
    }
    source_root_records = {
        label: root_reference(path) for label, path in roots.items()
    }
    source_artifacts = {
        "base_manifest": _artifact_reference(
            "base_index", roots["base_index"] / "manifest.json", roots["base_index"]
        ),
        "base_records": _artifact_reference(
            "base_index", roots["base_index"] / "records.jsonl", roots["base_index"]
        ),
        "latent_snapshot": _artifact_reference(
            "latent", Path(latent_snapshot_manifest), roots["latent"]
        ),
        "surface_index": _artifact_reference(
            "surface", Path(surface_index), roots["surface"]
        ),
        "geometry_manifest": _artifact_reference(
            "geometry", Path(geometry_manifest), roots["geometry"]
        ),
        "legacy_science_receipt": _artifact_reference(
            "science_receipt_parent", Path(science_receipt),
            roots["science_receipt_parent"],
        ),
        "active_behavior_contract": _artifact_reference(
            "repository", Path(active_behavior_contract), roots["repository"]
        ),
        "approved_plan": _artifact_reference(
            "repository", Path(approved_plan), roots["repository"]
        ),
    }
    expected_source_keys = {
        "base_manifest", "base_records", "latent_snapshot", "surface_index",
        "geometry_manifest", "legacy_science_receipt",
        "active_behavior_contract", "approved_plan",
    }
    if set(source_artifacts) != expected_source_keys:
        raise AssertionError("audit source artifact inventory drifted")

    receipt, _ = _read_json(Path(science_receipt))
    base_manifest, base_records, _ = _load_receipt_bound_base_index(
        roots["base_index"], receipt
    )
    _validate_receipt_object(receipt, records=base_records)
    if Path(base_manifest["dataset_root"]).resolve(strict=True) != roots["raw"]:
        raise SLatTwoCohortJoinError("raw root differs from sealed base index")
    loaded_latent_payload_root, latent_rows, _ = _load_latent_inventory(
        Path(latent_snapshot_manifest)
    )
    if loaded_latent_payload_root != latent_payload_root:
        raise SLatTwoCohortJoinError("latent payload root changed")
    surface_root, surface_rows = _load_surface_inventory(Path(surface_index))
    geometry_root, geometry_rows = _load_geometry_inventory(Path(geometry_manifest))
    if geometry_root != roots["geometry"]:
        raise SLatTwoCohortJoinError("geometry root differs")
    geometry_document, _ = _read_json(Path(geometry_manifest))
    geometry_array_names = set(geometry_document["pair_array_names"])
    scene_views = _scene_view_rows(receipt)
    legacy = _legacy_rows(receipt)
    base_by_key: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, row in enumerate(base_records):
        base_by_key.setdefault(str(row["pair_key"]), []).append((index, row))
    base_entry_refs = _base_entry_index(
        roots["base_index"] / "records.jsonl",
        source_artifacts["base_records"],
    )
    surface_entries = list(surface_root["entries"])
    candidate_keys = [str(row["pair_key"]) for row in surface_entries]
    if len(candidate_keys) != 278_416 or len(set(candidate_keys)) != len(candidate_keys):
        raise SLatTwoCohortJoinError("surface candidate count/uniqueness differs")
    candidate_keys = sorted(candidate_keys, key=lambda value: value.encode("utf-8"))
    if ordered_key_lf_sha256(candidate_keys) != (
        "c2ceb473421061232a6ef63156c25be043396a41b40c92a15600df635f89617b"
    ):
        raise SLatTwoCohortJoinError("surface candidate key digest differs")
    surface_ordinal = {
        str(row["pair_key"]): ordinal for ordinal, row in enumerate(surface_entries)
    }
    surface_entry_refs = {
        key: indexed_entry_ref(
            container_file=source_artifacts["surface_index"],
            payload_preimage=canonical_entry_preimage(surface_entries[ordinal]),
            ordinal=ordinal,
        )
        for key, ordinal in surface_ordinal.items()
    }

    cache_lock = threading.Lock()

    @functools.lru_cache(maxsize=max(8, int(workers) * 2))
    def scene_cache(scene_id: str, view_index: int):
        evidence = scene_views[(scene_id, view_index)]
        camera_ref = _expected_reference_from_receipt(
            root_label="raw", relative_path=evidence["camera_relative_path"],
            size_bytes=evidence["camera_size"], sha256=evidence["camera_sha256"],
            root=roots["raw"],
        )
        rgb_ref = _expected_reference_from_receipt(
            root_label="raw", relative_path=evidence["scene_rgb_relative_path"],
            size_bytes=evidence["scene_rgb_size"], sha256=evidence["scene_rgb_sha256"],
            root=roots["raw"],
        )
        owner_ref = _expected_reference_from_receipt(
            root_label="raw", relative_path=evidence["instance_relative_path"],
            size_bytes=evidence["instance_size"], sha256=evidence["instance_sha256"],
            root=roots["raw"],
        )
        camera_observed, camera_identity_ok = file_identity_observed(
            camera_ref, roots=roots
        )
        if not camera_identity_ok:
            return ("camera_reference_identity", camera_observed, camera_ref, None)
        camera_payload = _file_payload(roots["raw"] / camera_ref["relative_path"])
        camera_decoded = camera_decode_observed(camera_payload, view_index)
        if not camera_decoded["contract_pass"]:
            return ("camera_decode_schema", camera_decoded, camera_ref, None)
        rgb_observed, rgb_identity_ok = file_identity_observed(rgb_ref, roots=roots)
        if not rgb_identity_ok:
            return ("scene_rgb_reference_identity", rgb_observed, camera_ref, (rgb_ref,))
        rgb_payload = _file_payload(roots["raw"] / rgb_ref["relative_path"])
        rgb_decoded = raster_decode_observed(rgb_payload, kind="scene_rgb")
        if not rgb_decoded["contract_pass"]:
            return ("scene_rgb_decode_schema", rgb_decoded, camera_ref, (rgb_ref,))
        owner_observed, owner_identity_ok = file_identity_observed(owner_ref, roots=roots)
        if not owner_identity_ok:
            return (
                "scene_owner_reference_identity", owner_observed, camera_ref,
                (rgb_ref, owner_ref),
            )
        owner_payload = _file_payload(roots["raw"] / owner_ref["relative_path"])
        owner_decoded = raster_decode_observed(owner_payload, kind="owner")
        if not owner_decoded["contract_pass"]:
            return (
                "scene_owner_decode_schema", owner_decoded, camera_ref,
                (rgb_ref, owner_ref),
            )
        scene_rgb = _decode_rgb(rgb_payload)
        owner = _decode_instance(owner_payload)
        if scene_rgb.shape[:2] != owner.shape:
            value = {
                "scene_shape": list(scene_rgb.shape),
                "owner_shape": list(owner.shape),
            }
            return ("raster_alignment", value, camera_ref, (rgb_ref, owner_ref))
        declared = tuple(str(value) for value in camera_decoded["declared_object_ids"])
        declared_ids = list(range(1, len(declared) + 1))
        unique = sorted(int(value) for value in np.unique(owner))
        undeclared = sorted(set(unique) - ({0} | set(declared_ids)))
        if undeclared:
            value = {
                "owner_unique_labels": unique,
                "declared_instance_ids": declared_ids,
                "undeclared_labels": undeclared,
            }
            return ("owner_label_declared", value, camera_ref, (rgb_ref, owner_ref))
        document = json.loads(camera_payload.decode("utf-8"))
        intrinsics = np.ascontiguousarray(document["intrinsics_K"], dtype=np.float64)
        cam2world = np.ascontiguousarray(
            document["views"][view_index]["cam2world"], dtype=np.float64
        )
        return {
            "camera_ref": camera_ref,
            "rgb_ref": rgb_ref,
            "owner_ref": owner_ref,
            "scene_rgb": scene_rgb,
            "owner": owner,
            "declared": declared,
            "intrinsics": intrinsics,
            "cam2world": cam2world,
        }

    @functools.lru_cache(maxsize=max(8, int(workers) * 2))
    def surface_scene(path_text: str, sha256: str):
        return load_bounded_scene_arrays_for_join(
            scene_path=path_text, scene_sha256=sha256
        )

    surface_spec = SurfaceFieldSpec.from_value({
        "tau_cells": 4.0, "use_distance": True, "use_direction": True,
        "use_normal": True, "use_projected_distance": False,
        "normal_orientation": "raw_winding",
        "allowed_runtime_grid_resolutions": [64],
        "allow_runtime_grid_override": False,
    }, nominal_grid_resolution=64)

    initial_refs = empty_source_references()
    initial_refs["base_manifest"] = source_artifacts["base_manifest"]
    initial_refs["latent_snapshot"] = source_artifacts["latent_snapshot"]
    initial_refs["geometry_manifest"] = source_artifacts["geometry_manifest"]

    def reject(
        key: str, base_index: int, predicate: str,
        refs: Mapping[str, Any], value: Mapping[str, Any],
    ) -> dict[str, Any]:
        row, digest, evidence = _first_failure_row(
            pair_key=key, base_index=base_index, predicate=predicate,
            source_references=refs, value=value,
        )
        return {"accepted": False, "row": row, "digest": digest, "evidence": evidence}

    def audit_candidate(key: str) -> dict[str, Any]:
        scene_id, target_id, view_index = split_pair_key(key)
        refs: dict[str, Any] = dict(initial_refs)
        surface_ref = surface_entry_refs[key]
        refs["surface_entry"] = surface_ref
        base_matches = base_by_key.get(key, [])
        base_refs = base_entry_refs.get(key, [])
        base_index = int(base_matches[0][0]) if base_matches else 0
        if len(base_matches) == 1 and len(base_refs) == 1:
            refs["base_record"] = base_refs[0]
        common = scene_cache(scene_id, view_index)
        if not isinstance(common, dict):
            predicate, value, camera_ref, rest = common
            if predicate != "camera_reference_identity":
                refs["scene_camera"] = camera_ref
            if rest:
                if predicate not in {"scene_rgb_reference_identity"}:
                    refs["scene_rgb"] = rest[0]
                if len(rest) > 1 and predicate != "scene_owner_reference_identity":
                    refs["scene_owner"] = rest[1]
            return reject(key, base_index, predicate, refs, value)
        refs["scene_camera"] = common["camera_ref"]
        refs["scene_rgb"] = common["rgb_ref"]
        refs["scene_owner"] = common["owner_ref"]

        if len(base_matches) != 1 or len(base_refs) != 1:
            return reject(
                key, base_index, "base_pair_identity", refs,
                _indexed_match_value(key, base_refs),
            )
        record = base_matches[0][1]

        latent = latent_rows.get(key)
        latent_entries = (
            _inventory_entry(
                contract_name="latent", pair_key=key, row=latent,
                roots=roots, surface_entry_ref=surface_ref,
            ) if latent is not None else []
        )
        latent_ok = latent is not None and len(latent_entries) == 1
        coords = feats = local_to_world = None
        latent_identity = None
        if latent_ok:
            try:
                latent_path = (
                    Path(latent["object_manifest_path"]).parent
                    / str(latent["latent_path"])
                ).resolve(strict=True)
                latent_ref = _artifact_reference("latent", latent_path, roots["latent"])
                refs["latent"] = latent_ref
                arrays, latent_identity = _decode_npz(
                    latent_path, {"coords", "feats"},
                    expected_identity={
                        "size_bytes": latent_ref["size_bytes"],
                        "sha256": latent_ref["sha256"],
                        "st_dev": latent_ref["st_dev"],
                    },
                )
                coords, feats = arrays["coords"], arrays["feats"]
                payloads = _latent_payload_identities(coords, feats)
                latent_ok = bool(
                    coords.dtype == np.int32 and coords.ndim == 2
                    and coords.shape[1] == 3 and feats.dtype == np.float32
                    and feats.shape == (coords.shape[0], 32)
                    and int(coords.shape[0]) == int(latent["token_count"])
                    and payloads["manifest_coords_raw_sha256"]
                    == latent["coords_payload_sha256"]
                    and payloads["manifest_payload_raw_sha256"]
                    == latent["coords_feats_payload_sha256"]
                )
                local_to_world = np.ascontiguousarray(
                    latent["local_to_world"], dtype=np.float64
                )
            except Exception as exc:
                _classify_stage_exception(exc, stage="latent_pair_identity")
                latent_ok = False
        latent_value = pair_contract_observed(
            contract_name="latent", predicate_code="latent_pair_identity",
            pair_key=key, source_references=refs,
            inventory_entries=latent_entries, contract_pass=latent_ok,
        )
        if not latent_ok:
            return reject(key, base_index, "latent_pair_identity", refs, latent_value)
        assert coords is not None and feats is not None and local_to_world is not None
        payloads = _latent_payload_identities(coords, feats)

        surface = surface_rows.get(key)
        surface_entries_for_key = [surface_ref] if surface is not None else []
        surface_ok = surface is not None
        if surface_ok:
            try:
                shard_path = (roots["surface"] / surface["relative_scene_shard"]).resolve(strict=True)
                shard_ref = _artifact_reference("surface", shard_path, roots["surface"])
                refs["surface_shard"] = shard_ref
                if shard_ref["sha256"] != surface["scene_shard_sha256"]:
                    raise SLatTwoCohortJoinError("surface shard SHA differs")
                arrays, metadata = surface_scene(str(shard_path), shard_ref["sha256"])
                cache, _, _ = load_bounded_pair_from_loaded_scene(
                    arrays=arrays, metadata=metadata,
                    pair_ordinal=int(surface["pair_ordinal"]),
                    expected_logical_key=BoundedPairLogicalKey.from_mapping(
                        surface["logical_key"]
                    ),
                    expected_pair_key=key,
                    expected_query_runtime_identity_digest=surface_root[
                        "query_runtime_identity_digest"
                    ],
                    expected_latent_file_identity={
                        "path": str(latent_path),
                        "size_bytes": latent_identity["size_bytes"],
                        "sha256": latent_identity["sha256"],
                        "st_dev": latent_identity["st_dev"],
                    },
                    expected_latent_coords_sha256=surface["latent_coords_sha256"],
                    expected_latent_payload_sha256=surface["latent_payload_sha256"],
                    expected_target_transform_sha256=surface["target_transform_sha256"],
                    expected_context_closure_sha256=surface["context_closure_sha256"],
                )
                features = materialize_bounded_surface_field(
                    coords=coords, cache=cache, spec=surface_spec
                )
                surface_ok = bool(
                    features.shape == (coords.shape[0], 10)
                    and surface["latent_coords_sha256"]
                    == payloads["contract_coords_sha256"]
                    and surface["latent_payload_sha256"]
                    == payloads["contract_payload_sha256"]
                )
            except Exception as exc:
                _classify_stage_exception(exc, stage="surface_pair_identity")
                surface_ok = False
        surface_value = pair_contract_observed(
            contract_name="surface", predicate_code="surface_pair_identity",
            pair_key=key, source_references=refs,
            inventory_entries=surface_entries_for_key, contract_pass=surface_ok,
        )
        if not surface_ok:
            return reject(key, base_index, "surface_pair_identity", refs, surface_value)

        geometry = geometry_rows.get(key)
        geometry_entries = (
            _inventory_entry(
                contract_name="geometry", pair_key=key, row=geometry,
                roots=roots, surface_entry_ref=surface_ref,
            ) if geometry is not None else []
        )
        geometry_ok = geometry is not None and len(geometry_entries) == 1
        geometry_arrays = None
        if geometry_ok:
            try:
                object_path = Path(geometry["object_manifest_path"])
                condition_path = Path(geometry["condition_path"])
                object_ref = _artifact_reference("geometry", object_path, roots["geometry"])
                condition_ref = _artifact_reference("geometry", condition_path, roots["geometry"])
                refs["object_manifest"] = object_ref
                refs["geometry_condition"] = condition_ref
                geometry_arrays, _ = _decode_npz(
                    condition_path, geometry_array_names,
                    expected_identity={
                        "size_bytes": condition_ref["size_bytes"],
                        "sha256": condition_ref["sha256"],
                        "st_dev": condition_ref["st_dev"],
                    },
                )
                pair = geometry["pair"]
                geometry_ok = bool(
                    condition_ref["sha256"] == record["condition_sha256"]
                    and condition_ref["sha256"] == pair["condition_sha256"]
                    and condition_ref["size_bytes"] == int(pair["condition_size_bytes"])
                    and object_ref["sha256"] == geometry["object_manifest_file"]["sha256"]
                )
            except Exception as exc:
                _classify_stage_exception(exc, stage="geometry_pair_identity")
                geometry_ok = False
        geometry_value = pair_contract_observed(
            contract_name="geometry", predicate_code="geometry_pair_identity",
            pair_key=key, source_references=refs,
            inventory_entries=geometry_entries, contract_pass=geometry_ok,
        )
        if not geometry_ok:
            return reject(key, base_index, "geometry_pair_identity", refs, geometry_value)
        assert geometry is not None and geometry_arrays is not None

        declared = common["declared"]
        target_count = declared.count(target_id)
        expected_instance = declared.index(target_id) + 1 if target_count == 1 else None
        claimed_instance = expected_instance
        target_value = {
            "target_id": target_id,
            "declared_target_count": target_count,
            "target_instance_id": claimed_instance,
            "expected_target_instance_id": expected_instance,
        }
        if target_count != 1 or expected_instance is None or expected_instance <= 0:
            return reject(key, base_index, "target_inventory_identity", refs, target_value)

        target_relative = PurePosixPath(
            scene_id, "objects", target_id, f"rgb_{view_index:04d}.webp"
        ).as_posix()
        target_path = roots["raw"] / target_relative
        try:
            target_ref = _artifact_reference("raw", target_path, roots["raw"])
            target_observed, target_ok = file_identity_observed(target_ref, roots=roots)
        except Exception as exc:
            _classify_stage_exception(exc, stage="target_rgba_reference_identity")
            target_ref = {
                "root_label": "raw", "relative_path": target_relative,
                "size_bytes": 0, "sha256": "0" * 64,
                "st_dev": int(os.stat(roots["raw"]).st_dev),
            }
            target_observed, target_ok = file_identity_observed(target_ref, roots=roots)
        if not target_ok:
            return reject(
                key, base_index, "target_rgba_reference_identity", refs,
                target_observed,
            )
        refs["target_rgba"] = target_ref
        target_payload = _file_payload(target_path)
        target_decoded = raster_decode_observed(target_payload, kind="target_rgba")
        if not target_decoded["contract_pass"]:
            return reject(
                key, base_index, "target_rgba_decode_schema", refs, target_decoded
            )
        target_rgb, target_alpha, amodal = _decode_amodal_rgba(target_payload)
        if target_rgb.shape != common["scene_rgb"].shape or amodal.shape != common["owner"].shape:
            target_decoded = dict(target_decoded)
            target_decoded["subfailure_code"] = "shape_mismatch"
            target_decoded["contract_pass"] = False
            return reject(
                key, base_index, "target_rgba_decode_schema", refs, target_decoded
            )
        _, full_to_crop = square_crop_affine(amodal)
        projection = project_sparse_coords_original_camera(
            coords,
            local_to_world=local_to_world,
            cam2world=common["cam2world"],
            intrinsics=common["intrinsics"],
            full_to_crop=full_to_crop,
            grid_resolution=64,
            crop_size=512,
        )
        finite = np.isfinite(projection["feature_queries_ndc"]).all(axis=1) & np.isfinite(
            projection["camera_depth"]
        )
        front = np.ascontiguousarray(
            finite & (projection["camera_depth"] > np.float32(0.0)), dtype=np.uint8
        )
        in_crop = np.ascontiguousarray(projection["in_crop_mask"], dtype=np.uint8)
        transform = _transform_value(
            local_to_world=local_to_world,
            geometry_local_to_world=np.ascontiguousarray(
                geometry_arrays["local_to_world"], dtype=np.float64
            ),
            full_to_crop=full_to_crop,
            geometry_full_to_crop=np.ascontiguousarray(
                geometry_arrays["full_to_crop"], dtype=np.float64
            ),
            feature_queries_ndc=np.ascontiguousarray(
                projection["feature_queries_ndc"], dtype=np.float32
            ),
            camera_depth=np.ascontiguousarray(
                projection["camera_depth"], dtype=np.float32
            ),
            front_mask=front,
            in_crop_mask=in_crop,
        )
        if not transform["all_finite"] or not transform["transforms_equal"]:
            return reject(
                key, base_index, "sealed_transform_projection", refs, transform
            )

        visible = np.ascontiguousarray(common["owner"] == expected_instance)
        amodal_pixels = int(np.count_nonzero(amodal))
        visible_pixels = int(np.count_nonzero(visible))
        known = np.ascontiguousarray(
            amodal
            & (common["owner"] > 0)
            & (common["owner"] != expected_instance)
        )
        known_pixels = int(np.count_nonzero(known))
        if amodal_pixels == 0:
            return reject(
                key, base_index, "amodal_nonempty", refs,
                {"amodal_pixels": 0},
            )
        outside = int(np.count_nonzero(visible & ~amodal))
        if outside:
            return reject(
                key, base_index, "visible_inside_amodal", refs,
                {"visible_outside_amodal_pixels": outside},
            )
        status = partial_status(
            visible_pixels=visible_pixels,
            amodal_pixels=amodal_pixels,
            known_occluder_pixels=known_pixels,
        )
        legacy_row = legacy.get(key)
        legacy_sha = (
            hashlib.sha256(canonical_json_bytes(legacy_row)).hexdigest()
            if legacy_row is not None else None
        )
        accepted = {
            "schema_version": AUDIT_ACCEPTED_SCHEMA,
            "pair_key": key,
            "base_index": base_index,
            "scene_id": scene_id,
            "target_id": target_id,
            "view_index": view_index,
            "target_instance_id": expected_instance,
            "full_rgba_relative_path": target_relative,
            "full_rgba_file": {
                "size_bytes": target_ref["size_bytes"],
                "sha256": target_ref["sha256"],
                "st_dev": target_ref["st_dev"],
                "decoded_shape": [*target_rgb.shape[:2], 4],
                "decoded_dtype": "uint8",
                "decoded_payload_sha256": array_payload_sha256(
                    np.ascontiguousarray(
                        np.concatenate(
                            [target_rgb, target_alpha[..., None]], axis=-1
                        )
                    )
                ),
            },
            "object_manifest_relative_path": _relative(
                Path(geometry["object_manifest_path"]), roots["geometry"]
            ),
            "object_manifest_file": {
                key_name: refs["object_manifest"][key_name]
                for key_name in ("size_bytes", "sha256", "st_dev")
            },
            "visible_pixels": visible_pixels,
            "amodal_pixels": amodal_pixels,
            "known_occluder_pixels": known_pixels,
            "partial_status": status,
            "partial_eligible": status == "partial_eligible",
            "legacy_science_row_sha256": legacy_sha,
        }
        accepted_sha = hashlib.sha256(canonical_json_bytes(accepted)).hexdigest()
        difference = np.abs(
            common["scene_rgb"][visible].astype(np.int16)
            - target_rgb[visible].astype(np.int16)
        ).astype(np.uint8)
        histogram = np.bincount(difference.reshape(-1), minlength=256)
        summary = {
            "scene_id": scene_id, "target_id": target_id,
            "view_index": view_index, "visible_pixels": visible_pixels,
            "amodal_pixels": amodal_pixels,
            "revealed_pixels": int(np.count_nonzero(amodal & ~visible)),
            "abs_count": int(difference.size),
            "abs_sum": int(difference.astype(np.uint64).sum()),
            "abs_hist": histogram.tolist(),
        }
        compatibility = {
            "base_index": base_index,
            "target_instance_id": expected_instance,
            "full_rgba_relative_path": target_relative,
            "full_rgba_size": target_ref["size_bytes"],
            "full_rgba_sha256": target_ref["sha256"],
            "object_manifest_relative_path": accepted["object_manifest_relative_path"],
            "object_manifest_size": refs["object_manifest"]["size_bytes"],
            "object_manifest_sha256": refs["object_manifest"]["sha256"],
            "visible_pixels": visible_pixels,
            "amodal_pixels": amodal_pixels,
            "known_occluder_pixels": known_pixels,
            "_audit_row_sha256": accepted_sha,
            "_legacy_science_row_sha256": legacy_sha,
            "_partial_status": status,
            "_partial_eligible": status == "partial_eligible",
            "_token_load": int(coords.shape[0]),
            "_latent_relative_path": _relative(latent_path, roots["latent"]),
        }
        return {
            "accepted": True, "row": accepted,
            "compatibility": compatibility, "summary": summary,
        }

    accepted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    rejection_map: dict[str, dict[str, Any]] = {}
    compatibility: dict[str, dict[str, Any]] = {}
    distributions = {
        "all_complete": _Distribution(),
        "shared_partial": _Distribution(),
        "complete_only": _Distribution(),
    }
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for ordinal, result in enumerate(
            pool.map(audit_candidate, candidate_keys, chunksize=1), start=1
        ):
            if result["accepted"]:
                row = result["row"]
                accepted_rows.append(row)
                compatibility[row["pair_key"]] = result["compatibility"]
                distributions["all_complete"].add_summary(result["summary"])
                group = "shared_partial" if row["partial_eligible"] else "complete_only"
                distributions[group].add_summary(result["summary"])
            else:
                row = result["row"]
                rejected_rows.append(row)
                digest = result["digest"]
                if digest in rejection_map:
                    raise SLatTwoCohortJoinError("rejection evidence digest reused")
                rejection_map[digest] = result["evidence"]
            if ordinal == 1 or ordinal % 1000 == 0 or ordinal == len(candidate_keys):
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = ordinal / elapsed
                eta = (len(candidate_keys) - ordinal) / max(rate, 1e-9)
                print(
                    "[SLAT TWO-COHORT AUDIT] "
                    f"{ordinal:,}/{len(candidate_keys):,} "
                    f"({rate:.2f} pair/s, ETA {eta / 60:.1f} min)",
                    flush=True,
                )

    accepted_rows.sort(key=lambda row: str(row["pair_key"]).encode("utf-8"))
    rejected_rows.sort(
        key=lambda row: (
            str(row["reason"]).encode("utf-8"),
            str(row["pair_key"]).encode("utf-8"),
        )
    )
    accepted_keys = [str(row["pair_key"]) for row in accepted_rows]
    partial_membership = [bool(row["partial_eligible"]) for row in accepted_rows]
    partial_keys = [
        key for key, member in zip(accepted_keys, partial_membership) if member
    ]
    legacy_intersection = sorted(
        set(legacy) & set(accepted_keys), key=lambda value: value.encode("utf-8")
    )
    if partial_keys != legacy_intersection:
        raise SLatTwoCohortJoinError(
            "recomputed partial membership differs from legacy science intersection"
        )
    loads = [int(compatibility[key]["_token_load"]) for key in accepted_keys]
    schedule = TwoCohortSchedule(accepted_keys, partial_membership, loads)

    partial_counts = Counter(row["partial_status"] for row in accepted_rows)
    rejection_counts = Counter(row["reason"] for row in rejected_rows)
    complete_only = [row for row in accepted_rows if not row["partial_eligible"]]
    shared = [row for row in accepted_rows if row["partial_eligible"]]
    zero = [row for row in complete_only if int(row["visible_pixels"]) == 0]
    positive = [row for row in complete_only if int(row["visible_pixels"]) > 0]
    below = [
        row for row in complete_only
        if 0 < int(row["visible_pixels"])
        and 10 * int(row["visible_pixels"]) < int(row["amodal_pixels"])
    ]
    complete_order_key = lambda row: (
        pool_order_score(str(row["pair_key"]), variant="complete"),
        str(row["pair_key"]).encode("utf-8"),
    )
    partial_order_key = lambda row: (
        pool_order_score(str(row["pair_key"]), variant="partial"),
        str(row["pair_key"]).encode("utf-8"),
    )
    lowest_positive = []
    if positive:
        minimum_visible = min(int(row["visible_pixels"]) for row in positive)
        lowest_positive = [
            row for row in positive if int(row["visible_pixels"]) == minimum_visible
        ]
    lowest_selected = min(lowest_positive, key=complete_order_key) if lowest_positive else None
    below_candidates = [
        row for row in below
        if lowest_selected is None or row["pair_key"] != lowest_selected["pair_key"]
    ] or below
    representatives = {
        "zero_visible_complete_only": (
            _representative(
                "zero_visible_complete_only", min(zero, key=complete_order_key),
                variant="complete",
            ) if zero else None
        ),
        "lowest_nonzero_visible_complete_only": (
            _representative(
                "lowest_nonzero_visible_complete_only", lowest_selected,
                variant="complete",
            ) if lowest_selected is not None else None
        ),
        "below_10pct_complete_only": (
            _representative(
                "below_10pct_complete_only",
                min(below_candidates, key=complete_order_key), variant="complete",
            ) if below_candidates else None
        ),
        "shared_complete_partial": (
            _representative(
                "shared_complete_partial", min(shared, key=partial_order_key),
                variant="partial",
            ) if shared else None
        ),
    }
    if all(
        representatives[name] is None
        for name in (
            "zero_visible_complete_only", "below_10pct_complete_only",
            "lowest_nonzero_visible_complete_only",
        )
    ):
        raise SLatTwoCohortJoinError("no complete-only GPU0 representative exists")
    representative_counts = {
        "zero_visible_complete_only": len(zero),
        "lowest_nonzero_visible_complete_only": len(lowest_positive),
        "below_10pct_complete_only": len(below),
        "shared_complete_partial": len(shared),
    }
    audit_body = {
        "schema_version": AUDIT_ROOT_SCHEMA,
        "canonical_encoding": CANONICAL_ENCODING,
        "status": "complete",
        "candidate_count": len(candidate_keys),
        "ordered_candidate_key_lf_sha256": ordered_key_lf_sha256(candidate_keys),
        "accepted_complete_count": len(accepted_keys),
        "ordered_complete_key_lf_sha256": ordered_key_lf_sha256(accepted_keys),
        "rejected_count": len(rejected_rows),
        "ordered_rejection_row_sha256": _ordered_rejection_digest(rejected_rows),
        "rejection_reason_counts": {
            key: int(rejection_counts[key]) for key in REJECTION_REASONS
        },
        "partial_status_counts": {
            key: int(partial_counts[key]) for key in PARTIAL_STATUSES
        },
        "partial_count": len(partial_keys),
        "ordered_partial_key_lf_sha256": ordered_key_lf_sha256(partial_keys),
        "source_roots": source_root_records,
        "source_artifacts": source_artifacts,
        "accepted_rows": accepted_rows,
        "rejected_rows": rejected_rows,
        "rejection_evidence": {
            key: rejection_map[key] for key in sorted(rejection_map)
        },
        "distributions": {
            "all_complete": distributions["all_complete"].record(),
            "shared_partial": distributions["shared_partial"].record(),
            "complete_only": distributions["complete_only"].record(),
            "logical_exposure": _logical_exposure(schedule, partial_membership),
        },
        "representative_candidate_counts": representative_counts,
        "representatives": representatives,
    }
    audit = {
        **audit_body,
        "identity_sha256": hashlib.sha256(canonical_json_bytes(audit_body)).hexdigest(),
    }
    audit_payload = canonical_json_bytes(audit)

    row_artifact_digests = {
        "complete_audit": hashlib.sha256(audit_payload).hexdigest(),
        "legacy_science_receipt": source_artifacts["legacy_science_receipt"]["sha256"],
        "base_manifest": source_artifacts["base_manifest"]["sha256"],
        "base_records": source_artifacts["base_records"]["sha256"],
        "latent_snapshot": source_artifacts["latent_snapshot"]["sha256"],
        "surface_index": source_artifacts["surface_index"]["sha256"],
        "geometry_manifest": source_artifacts["geometry_manifest"]["sha256"],
    }

    def row_transform(row: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(row)
        result["schema_version"] = JOIN_ROW_SCHEMA
        result["latent"] = {
            **dict(result["latent"]),
            "relative_path": evidence["_latent_relative_path"],
        }
        result["eligibility"] = {
            "base_index": int(evidence["base_index"]),
            "complete_eligible": True,
            "partial_eligible": bool(evidence["_partial_eligible"]),
            "common_status": "complete_eligible",
            "partial_status": evidence["_partial_status"],
            "visible_pixels": int(evidence["visible_pixels"]),
            "amodal_pixels": int(evidence["amodal_pixels"]),
            "known_occluder_pixels": int(evidence["known_occluder_pixels"]),
            "audit_row_sha256": evidence["_audit_row_sha256"],
            "legacy_science_row_sha256": evidence["_legacy_science_row_sha256"],
        }
        result["source_artifact_sha256"] = dict(row_artifact_digests)
        return result

    output = Path(output_root)
    prospective_join_root = {
        "absolute_realpath": str(output.parent.resolve(strict=True) / output.name),
        "st_dev": int(os.stat(output.parent, follow_symlinks=False).st_dev),
    }
    join_source_roots = {
        "join": prospective_join_root,
        **source_root_records,
    }
    join_source_artifacts = {
        "complete_audit": {
            "root_label": "join",
            "relative_path": "complete_source_audit.json",
            "size_bytes": len(audit_payload),
            "sha256": hashlib.sha256(audit_payload).hexdigest(),
            "st_dev": prospective_join_root["st_dev"],
        },
        "legacy_science_receipt": source_artifacts["legacy_science_receipt"],
        "base_manifest": source_artifacts["base_manifest"],
        "base_records": source_artifacts["base_records"],
        "latent_snapshot": source_artifacts["latent_snapshot"],
        "surface": source_artifacts["surface_index"],
        "geometry": source_artifacts["geometry_manifest"],
    }

    def root_factory(**kwargs) -> dict[str, Any]:
        rows_identity = kwargs["rows_identity"]
        root_body = {
            "schema_version": JOIN_ROOT_SCHEMA,
            "status": "complete",
            "canonical_encoding": CANONICAL_ENCODING,
            "row_schema_version": JOIN_ROW_SCHEMA,
            "rows_file": {
                "relative_path": "rows.ndjson",
                "size_bytes": rows_identity["size_bytes"],
                "sha256": rows_identity["sha256"],
            },
            "row_count": len(accepted_keys),
            "ordered_row_sha256": rows_identity["sha256"],
            "ordered_pair_key_lf_sha256": ordered_key_lf_sha256(accepted_keys),
            "counts": {
                "pairs": len(accepted_keys),
                "scenes": len(kwargs["scenes"]),
                "scene_objects": len(kwargs["objects"]),
                "scene_views": len(kwargs["views"]),
            },
            "source_roots": join_source_roots,
            "source_artifacts": join_source_artifacts,
            "active_behavior_contract_sha256": source_artifacts[
                "active_behavior_contract"
            ]["sha256"],
            "planning_freeze_receipt_sha256": planning_freeze_receipt_sha256,
            "runtime_component_expectation_sha256": kwargs[
                "component_identity"
            ]["sha256"],
            "join_builder_source_closure_sha256": builder_source_closure_sha256,
            "publication_protocol": PUBLICATION_PROTOCOL,
            "complete_audit_file": {
                "relative_path": "complete_source_audit.json",
                "size_bytes": len(audit_payload),
                "sha256": hashlib.sha256(audit_payload).hexdigest(),
                "st_dev": prospective_join_root["st_dev"],
                "identity_sha256": audit["identity_sha256"],
            },
            "pool_counts": {
                "candidate": len(candidate_keys),
                "rejected": len(rejected_rows),
                "complete": len(accepted_keys),
                "partial": len(partial_keys),
            },
            "ordered_complete_key_lf_sha256": ordered_key_lf_sha256(accepted_keys),
            "ordered_partial_key_lf_sha256": ordered_key_lf_sha256(partial_keys),
            "partial_membership_raw_sha256": hashlib.sha256(
                bytes(1 if value else 0 for value in partial_membership)
            ).hexdigest(),
            "ordered_physical_token_load_u64be_sha256": physical_load_sha256(loads),
            "schedule": schedule.record,
        }
        root = {
            **root_body,
            "identity_sha256": hashlib.sha256(canonical_json_bytes(root_body)).hexdigest(),
        }
        validate_join_root_record(
            root, pair_keys=accepted_keys,
            partial_membership=partial_membership, physical_loads=loads,
        )
        return root

    if shutil.disk_usage(output.parent).free < 20 * 1024 ** 3:
        raise SLatTwoCohortJoinError("less than 20 GiB free before v2 publication")
    replayed: set[tuple[str, str, str]] = set()
    references: list[Mapping[str, Any]] = list(source_artifacts.values())
    failed_file_observations: dict[
        tuple[str, str], tuple[Mapping[str, Any], Mapping[str, Any]]
    ] = {}
    for evidence in rejection_map.values():
        for reference in evidence["source_references"].values():
            if not isinstance(reference, Mapping):
                continue
            if "container_file" in reference:
                reference = reference["container_file"]
            if "root_label" not in reference:
                continue
            if set(reference) != {
                "root_label", "relative_path", "size_bytes", "sha256", "st_dev"
            }:
                continue
            references.append(reference)
        observed = evidence["observed"]
        if observed["value_schema"] == "file_identity_observed_v1":
            value = observed["value"]
            expected_file = value["expected_file"]
            observed_state = value["observed_file_state"]
            failed_key = (
                str(expected_file["root_label"]),
                str(expected_file["relative_path"]),
            )
            previous = failed_file_observations.get(failed_key)
            current = (dict(expected_file), dict(observed_state))
            if previous is not None and previous != current:
                raise SLatTwoCohortJoinError(
                    "one failed file has inconsistent candidate evidence"
                )
            failed_file_observations[failed_key] = current
    for reference in references:
        identity = (
            str(reference["root_label"]), str(reference["relative_path"]),
            str(reference["sha256"]),
        )
        if identity in replayed:
            continue
        replayed.add(identity)
        _, passed = file_identity_observed(reference, roots=roots)
        if not passed:
            raise SLatTwoCohortJoinError("audit source changed before publication")
    for expected_file, expected_state in failed_file_observations.values():
        replayed_value, _ = file_identity_observed(expected_file, roots=roots)
        if replayed_value["observed_file_state"] != expected_state:
            raise SLatTwoCohortJoinError(
                "failed audit file state changed before publication"
            )
    result = build_slat_occluded_amodal_join(
        base_index_root=roots["base_index"],
        eligibility_receipt=science_receipt,
        latent_snapshot_manifest=latent_snapshot_manifest,
        surface_index=surface_index,
        geometry_manifest=geometry_manifest,
        component_expectation=component_expectation,
        behavior_contract_sha256=source_artifacts["active_behavior_contract"]["sha256"],
        planning_freeze_receipt_sha256=planning_freeze_receipt_sha256,
        builder_source_closure_sha256=builder_source_closure_sha256,
        output_root=output,
        workers=workers,
        _two_cohort={
            "eligible": compatibility,
            "expected_count": len(accepted_keys),
            "expected_key_lf_sha256": ordered_key_lf_sha256(accepted_keys),
            "row_transform": row_transform,
            "row_validator": validate_join_row_record,
            "audit_payload": audit_payload,
            "audit_identity_sha256": audit["identity_sha256"],
            "root_factory": root_factory,
        },
    )
    if root_reference(output) != prospective_join_root:
        raise SLatTwoCohortJoinError("committed join root identity differs")
    audit_snapshot = read_stable_regular_file(output / "complete_source_audit.json")
    if audit_snapshot.payload != audit_payload:
        raise SLatTwoCohortJoinError("committed audit bytes differ")
    if shutil.disk_usage(output.parent).free < 20 * 1024 ** 3:
        raise SLatTwoCohortJoinError("less than 20 GiB free after v2 publication")
    return result


__all__ = ["SLatTwoCohortJoinError", "build_slat_two_cohort_join"]
