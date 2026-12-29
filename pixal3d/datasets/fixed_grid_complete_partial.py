"""Weighted complete/partial appearance dataset on a sealed O1 R16 grid."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
from pathlib import Path
from pathlib import PurePosixPath
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from ..inference.atomic_io import read_stable_regular_file
from ..utils.fixed_grid_complete_partial import (
    ALL_RECORD_ROW_SCHEMA,
    CONDITION_LATENT_ROW_SCHEMA,
    DATASET_NAME,
    DROPPED_ROW_SCHEMA,
    FILTER_IDENTITY_SCHEMA,
    INPUT_MIX_CONTRACT_SHA256,
    LOGICAL_ROW_SCHEMA,
    OCCLUDER_IDS_ROW_SCHEMA,
    RAW_EVIDENCE_SCHEMA,
    RECEIPT_SCHEMA,
    RESUME_SCHEMA,
    SAMPLER_EPOCH_CONTRACT_SHA256,
    SCENE_VIEW_ROW_SCHEMA,
    SCIENCE_PAIR_ROW_SCHEMA,
    SELECTED_INDEX_ROW_SCHEMA,
    SELECTED_KEY_ROW_SCHEMA,
    STATUS_KEYS,
    alignment_score,
    alignment_sort_key,
    build_consumption_receipt,
    canonical_json_line,
    canonical_sha256,
    composite_complete_rgb,
    input_mix_contract,
    logical_variant,
    logical_variant_occurrence,
    ordered_rows_sha256,
    sample_key,
    sampler_epoch_contract,
    science_gate_status,
)
from ..utils.fixed_grid_occluded_amodal import (
    augmentation_contract,
    conditioning_contract,
    sha256_canonical_json,
    static_mask_augmentation,
)
from ..utils.occluded_amodal_conditioning import (
    PixelRoles,
    build_occluded_dino_inputs,
    visible_square_crop_affine,
)
from .fixed_grid_occluded_amodal import (
    FIXED_GRID_TOKEN_COUNT,
    FixedGridOccludedAmodalDataset,
    FixedGridOccludedAmodalDatasetError,
    _artifact_roots,
    _camera_contract,
    _condition_latent_closure,
    _decode_amodal_rgba,
    _decode_instance,
    _decode_rgb,
    _file_reference,
    _is_sha256,
    _pair_paths,
    _read_base_index,
    _read_json,
    _scene_paths,
    _sha256_bytes,
    _strict_int,
    publish_filter_receipt,
)


RECEIPT_KEYS = {
    "schema_version",
    "base_manifest_sha256",
    "base_records_sha256",
    "base_record_count",
    "science_eligible_pair_count",
    "alignment_drop_pair_count",
    "selected_pair_count",
    "epoch_pair_slot_count",
    "logical_sample_count",
    "selected_base_indices",
    "alignment_dropped_pairs",
    "ordered_science_eligible_pair_sha256",
    "ordered_alignment_drop_sha256",
    "ordered_selected_base_index_sha256",
    "ordered_selected_pair_key_sha256",
    "ordered_logical_sample_key_sha256",
    "filter_identity_sha256",
    "status_counts",
    "raw_source_evidence",
    "raw_source_closure_sha256",
    "condition_latent_closure_sha256",
    "online_dino_runtime_identity_sha256",
    "conditioning_contract_sha256",
    "augmentation_contract_sha256",
    "input_mix_contract",
    "input_mix_contract_sha256",
    "sampler_epoch_contract",
    "sampler_epoch_contract_sha256",
    "receipt_identity_sha256",
}
RAW_EVIDENCE_KEYS = {
    "schema_version",
    "scene_views",
    "science_eligible_pairs",
    "all_record_evidence_sha256",
}
SCENE_VIEW_KEYS = {
    "schema_version",
    "scene_id",
    "view_index",
    "camera_relative_path",
    "camera_size",
    "camera_sha256",
    "scene_rgb_relative_path",
    "scene_rgb_size",
    "scene_rgb_sha256",
    "instance_relative_path",
    "instance_size",
    "instance_sha256",
}
SCIENCE_PAIR_KEYS = {
    "schema_version",
    "base_index",
    "pair_key",
    "full_rgba_relative_path",
    "full_rgba_size",
    "full_rgba_sha256",
    "object_manifest_relative_path",
    "object_manifest_size",
    "object_manifest_sha256",
    "target_instance_id",
    "visible_pixels",
    "amodal_pixels",
    "amodal_minus_visible_pixels",
    "known_occluder_pixels",
    "known_occluder_id_count",
    "known_occluder_ids_sha256",
    "alignment_score_hex",
}
DROPPED_KEYS = {
    "schema_version",
    "base_index",
    "pair_key",
    "alignment_score_hex",
}

_RECEIPT_SHA_KEYS = {
    "base_manifest_sha256",
    "base_records_sha256",
    "ordered_science_eligible_pair_sha256",
    "ordered_alignment_drop_sha256",
    "ordered_selected_base_index_sha256",
    "ordered_selected_pair_key_sha256",
    "ordered_logical_sample_key_sha256",
    "filter_identity_sha256",
    "raw_source_closure_sha256",
    "condition_latent_closure_sha256",
    "online_dino_runtime_identity_sha256",
    "conditioning_contract_sha256",
    "augmentation_contract_sha256",
    "input_mix_contract_sha256",
    "sampler_epoch_contract_sha256",
    "receipt_identity_sha256",
}


class FixedGridCompletePartialDatasetError(FixedGridOccludedAmodalDatasetError):
    """Stable receipt/source failure for the paired v2 dataset."""


def _canonical_relative_posix_path(value: object) -> bool:
    """Accept only one unambiguous, root-relative POSIX spelling."""
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and path.as_posix() == value
        and all(part not in {"", ".", ".."} for part in path.parts)
    )


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError as exc:
        raise FixedGridCompletePartialDatasetError(
            "source evidence path escaped its artifact root"
        ) from exc


def _empty_status_counts() -> dict[str, int]:
    return {key: 0 for key in STATUS_KEYS}


def _all_record_row(
    *,
    base_index: int,
    pair_key: str,
    status: str,
    visible_pixels: int = 0,
    amodal_pixels: int = 0,
    visible_outside_amodal_pixels: int = 0,
    known_occluder_pixels: int = 0,
) -> dict[str, Any]:
    return {
        "schema_version": ALL_RECORD_ROW_SCHEMA,
        "base_index": base_index,
        "pair_key": pair_key,
        "status": status,
        "visible_pixels": visible_pixels,
        "amodal_pixels": amodal_pixels,
        "visible_outside_amodal_pixels": visible_outside_amodal_pixels,
        "amodal_minus_visible_pixels": max(
            0, amodal_pixels - visible_pixels
        ),
        "known_occluder_pixels": known_occluder_pixels,
    }


def _evaluate_group(
    group: Sequence[tuple[int, Mapping[str, Any]]],
    *,
    raw_root: Path,
    geometry_root: Path,
    latent_root: Path,
) -> tuple[
    dict[str, Any] | None,
    list[tuple[dict[str, Any], dict[str, Any] | None]],
]:
    """Evaluate one scene/view once, then each target against true owners."""
    _, first = group[0]
    try:
        paths = _scene_paths(first, raw_root)
        camera_payload, camera_ref = _file_reference(paths["camera"])
        rgb_payload, rgb_ref = _file_reference(paths["rgb"])
        instance_payload, instance_ref = _file_reference(paths["instance"])
        _, objects = _camera_contract(camera_payload)
        _decode_rgb(rgb_payload)
        segmentation = _decode_instance(instance_payload)
        unique = set(int(value) for value in np.unique(segmentation))
        declared = set(range(len(objects) + 1))
        if not unique.issubset(declared):
            raise FixedGridCompletePartialDatasetError(
                "instance raster contains undeclared labels"
            )
    except Exception:
        return None, [
            (
                _all_record_row(
                    base_index=base_index,
                    pair_key=str(record["pair_key"]),
                    status="invalid_scene_view",
                ),
                None,
            )
            for base_index, record in group
        ]

    scene_row = {
        "schema_version": SCENE_VIEW_ROW_SCHEMA,
        "scene_id": str(first["scene_id"]),
        "view_index": int(first["view_index"]),
        "camera_relative_path": _relative(paths["camera"], raw_root),
        "camera_size": camera_ref["size_bytes"],
        "camera_sha256": camera_ref["sha256"],
        "scene_rgb_relative_path": _relative(paths["rgb"], raw_root),
        "scene_rgb_size": rgb_ref["size_bytes"],
        "scene_rgb_sha256": rgb_ref["sha256"],
        "instance_relative_path": _relative(paths["instance"], raw_root),
        "instance_size": instance_ref["size_bytes"],
        "instance_sha256": instance_ref["sha256"],
    }
    results = []
    for base_index, record in group:
        pair_key_value = str(record["pair_key"])
        all_row = _all_record_row(
            base_index=base_index,
            pair_key=pair_key_value,
            status="invalid_pair",
        )
        science_row = None
        try:
            score = alignment_score(pair_key_value)
            pair_paths = _pair_paths(
                record, raw_root, geometry_root, latent_root
            )
            if record["object_id"] not in objects:
                raise FixedGridCompletePartialDatasetError(
                    "target absent from camera inventory"
                )
            target = objects.index(record["object_id"]) + 1
            object_payload, object_ref = _file_reference(
                pair_paths["object_manifest"]
            )
            object_document = _read_json(
                object_payload, label="geometry object manifest"
            )
            pair_metadata = object_document.get("pairs", {}).get(
                str(record["view_index"])
            )
            if (
                object_document.get("object_id") != record["object_id"]
                or object_document.get("instance_label") != target
                or not isinstance(pair_metadata, Mapping)
                or pair_metadata.get("condition_sha256")
                != record["condition_sha256"]
                or pair_paths["condition"].stat().st_size
                != pair_metadata.get("condition_size_bytes")
                or pair_paths["latent"].stat().st_size
                != record["latent_size_bytes"]
            ):
                raise FixedGridCompletePartialDatasetError(
                    "camera/object/condition/latent join mismatch"
                )
            rgba_payload, rgba_ref = _file_reference(pair_paths["alpha"])
            _, _, amodal = _decode_amodal_rgba(rgba_payload)
            visible = segmentation == target
            outside = visible & ~amodal
            known_non_target = (segmentation > 0) & (
                segmentation != target
            )
            occluder = amodal & known_non_target
            visible_count = int(visible.sum())
            amodal_count = int(amodal.sum())
            outside_count = int(outside.sum())
            occluder_count = int(occluder.sum())
            status = science_gate_status(
                amodal_pixels=amodal_count,
                visible_pixels=visible_count,
                visible_outside_amodal_pixels=outside_count,
                known_occluder_pixels=occluder_count,
            )
            all_row = _all_record_row(
                base_index=base_index,
                pair_key=pair_key_value,
                status=status,
                visible_pixels=visible_count,
                amodal_pixels=amodal_count,
                visible_outside_amodal_pixels=outside_count,
                known_occluder_pixels=occluder_count,
            )
            if status == "selected":
                occluder_ids = sorted(
                    int(value) for value in np.unique(segmentation[occluder])
                )
                occluder_ids_row = {
                    "schema_version": OCCLUDER_IDS_ROW_SCHEMA,
                    "instance_ids": occluder_ids,
                }
                science_row = {
                    "schema_version": SCIENCE_PAIR_ROW_SCHEMA,
                    "base_index": base_index,
                    "pair_key": pair_key_value,
                    "full_rgba_relative_path": _relative(
                        pair_paths["alpha"], raw_root
                    ),
                    "full_rgba_size": rgba_ref["size_bytes"],
                    "full_rgba_sha256": rgba_ref["sha256"],
                    "object_manifest_relative_path": _relative(
                        pair_paths["object_manifest"], geometry_root
                    ),
                    "object_manifest_size": object_ref["size_bytes"],
                    "object_manifest_sha256": object_ref["sha256"],
                    "target_instance_id": target,
                    "visible_pixels": visible_count,
                    "amodal_pixels": amodal_count,
                    "amodal_minus_visible_pixels": (
                        amodal_count - visible_count
                    ),
                    "known_occluder_pixels": occluder_count,
                    "known_occluder_id_count": len(occluder_ids),
                    "known_occluder_ids_sha256": canonical_sha256(
                        occluder_ids_row
                    ),
                    "alignment_score_hex": score.hex(),
                }
        except Exception:
            all_row = _all_record_row(
                base_index=base_index,
                pair_key=pair_key_value,
                status="invalid_pair",
            )
            science_row = None
        results.append((all_row, science_row))
    return scene_row, results


def _condition_latent_rows_sha256(
    records: Sequence[Mapping[str, Any]],
) -> str:
    rows = [
        {
            "schema_version": CONDITION_LATENT_ROW_SCHEMA,
            "base_index": index,
            "condition_sha256": record["condition_sha256"],
            "latent_sha256": record["latent_sha256"],
            "latent_size_bytes": int(record["latent_size_bytes"]),
        }
        for index, record in enumerate(records)
    ]
    return ordered_rows_sha256(rows)


def _selected_rows(
    selected_indices: Sequence[int],
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    index_rows = []
    key_rows = []
    logical_rows = []
    for position, base_index in enumerate(selected_indices):
        pair_key_value = str(records[base_index]["pair_key"])
        index_rows.append(
            {
                "schema_version": SELECTED_INDEX_ROW_SCHEMA,
                "selected_position": position,
                "base_index": base_index,
            }
        )
        key_rows.append(
            {
                "schema_version": SELECTED_KEY_ROW_SCHEMA,
                "selected_position": position,
                "base_index": base_index,
                "pair_key": pair_key_value,
            }
        )
        for variant_offset, variant in enumerate(("complete", "partial")):
            logical_index = 2 * position + variant_offset
            logical_rows.append(
                {
                    "schema_version": LOGICAL_ROW_SCHEMA,
                    "logical_index": logical_index,
                    "base_index": base_index,
                    "pair_key": pair_key_value,
                    "variant": variant,
                    "sample_key": sample_key(pair_key_value, variant),
                }
            )
    return index_rows, key_rows, logical_rows


def build_complete_partial_receipt(
    index_root: str | Path,
    *,
    expected_manifest_sha256: str,
    online_dino_runtime_identity: Mapping[str, object],
    augmentation: Mapping[str, object],
    workers: int = 32,
    maximum_records: int | None = None,
    audit_sink: Callable[[Mapping[str, Any]], None] | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Scan all raw owners/RGBA and build the immutable paired v2 receipt."""
    worker_count = _strict_int(workers, "workers", minimum=1)
    if not _is_sha256(expected_manifest_sha256):
        raise ValueError("expected_manifest_sha256 must be SHA-256")
    disabled = augmentation_contract(
        enabled=False,
        probability_numerator=0,
        probability_denominator=1,
        launch_seed=augmentation.get("launch_seed"),
    )
    if dict(augmentation) != disabled:
        raise FixedGridCompletePartialDatasetError(
            "production paired receipt requires augmentation off"
        )
    runtime_identity = dict(online_dino_runtime_identity)
    root = Path(index_root).expanduser().resolve(strict=True)
    manifest, records, records_sha = _read_base_index(
        root, expected_manifest_sha256=expected_manifest_sha256
    )
    if maximum_records is not None:
        records = records[
            : _strict_int(maximum_records, "maximum_records", minimum=1)
        ]
    raw_root, geometry_root, latent_root = _artifact_roots(manifest)
    groups: dict[tuple[str, int], list[tuple[int, Mapping[str, Any]]]] = {}
    for base_index, record in enumerate(records):
        groups.setdefault(
            (str(record["scene_id"]), int(record["view_index"])), []
        ).append((base_index, record))

    all_rows: list[dict[str, Any] | None] = [None] * len(records)
    science_by_index: dict[int, dict[str, Any]] = {}
    scene_rows = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = executor.map(
            lambda group: _evaluate_group(
                group,
                raw_root=raw_root,
                geometry_root=geometry_root,
                latent_root=latent_root,
            ),
            groups.values(),
        )
        with tqdm(
            total=len(records),
            desc="Preflight receipt scan",
            unit="record",
            dynamic_ncols=True,
            mininterval=1.0,
            disable=not show_progress,
        ) as progress:
            for scene_row, pair_results in results:
                if scene_row is not None:
                    scene_rows.append(scene_row)
                for all_row, science_row in pair_results:
                    base_index = int(all_row["base_index"])
                    all_rows[base_index] = all_row
                    if science_row is not None:
                        science_by_index[base_index] = science_row
                progress.update(len(pair_results))
    if any(row is None for row in all_rows):
        raise RuntimeError("paired preflight did not visit every base record")
    science_rows = [science_by_index[key] for key in sorted(science_by_index)]
    q_count = len(science_rows)
    if q_count < 8:
        raise FixedGridCompletePartialDatasetError(
            "science-eligible pair count is below alignment modulus 8"
        )
    drop_count = q_count % 8
    ranked = sorted(
        science_rows,
        key=lambda row: alignment_sort_key(
            pair_key=row["pair_key"], base_index=row["base_index"]
        ),
        reverse=True,
    )
    dropped_science = ranked[:drop_count]
    dropped_indices = {int(row["base_index"]) for row in dropped_science}
    selected_indices = sorted(set(science_by_index) - dropped_indices)
    p_count = len(selected_indices)
    if p_count == 0 or p_count % 8:
        raise FixedGridCompletePartialDatasetError(
            "pair alignment produced an invalid selected count"
        )
    for base_index in science_by_index:
        assert all_rows[base_index] is not None
        all_rows[base_index]["status"] = (
            "alignment_drop" if base_index in dropped_indices else "selected"
        )
    status_counts = _empty_status_counts()
    for row in all_rows:
        assert row is not None
        status_counts[str(row["status"])] += 1
    if sum(status_counts.values()) != len(records):
        raise RuntimeError("status counts do not close over base records")

    drop_rows = [
        {
            "schema_version": DROPPED_ROW_SCHEMA,
            "base_index": row["base_index"],
            "pair_key": row["pair_key"],
            "alignment_score_hex": row["alignment_score_hex"],
        }
        for row in dropped_science
    ]
    index_rows, key_rows, logical_rows = _selected_rows(
        selected_indices, records
    )
    scene_rows.sort(
        key=lambda row: (row["scene_id"].encode("utf-8"), row["view_index"])
    )
    all_record_digest = ordered_rows_sha256(
        [row for row in all_rows if row is not None]
    )
    raw_evidence = {
        "schema_version": RAW_EVIDENCE_SCHEMA,
        "scene_views": scene_rows,
        "science_eligible_pairs": science_rows,
        "all_record_evidence_sha256": all_record_digest,
    }
    raw_closure = canonical_sha256(raw_evidence)
    condition_latent_closure = _condition_latent_rows_sha256(records)
    digests = {
        "ordered_science_eligible_pair_sha256": ordered_rows_sha256(
            science_rows
        ),
        "ordered_alignment_drop_sha256": ordered_rows_sha256(drop_rows),
        "ordered_selected_base_index_sha256": ordered_rows_sha256(index_rows),
        "ordered_selected_pair_key_sha256": ordered_rows_sha256(key_rows),
        "ordered_logical_sample_key_sha256": ordered_rows_sha256(logical_rows),
    }
    filter_identity = {
        "schema_version": FILTER_IDENTITY_SCHEMA,
        "base_manifest_sha256": expected_manifest_sha256,
        "base_records_sha256": records_sha,
        "base_record_count": len(records),
        "science_eligible_pair_count": q_count,
        "alignment_drop_pair_count": drop_count,
        "selected_pair_count": p_count,
        "epoch_pair_slot_count": p_count,
        "logical_sample_count": 2 * p_count,
        "status_counts": status_counts,
        **digests,
        "all_record_evidence_sha256": all_record_digest,
        "raw_source_closure_sha256": raw_closure,
        "condition_latent_closure_sha256": condition_latent_closure,
        "input_mix_contract_sha256": INPUT_MIX_CONTRACT_SHA256,
        "sampler_epoch_contract_sha256": SAMPLER_EPOCH_CONTRACT_SHA256,
    }
    unsigned = {
        "schema_version": RECEIPT_SCHEMA,
        "base_manifest_sha256": expected_manifest_sha256,
        "base_records_sha256": records_sha,
        "base_record_count": len(records),
        "science_eligible_pair_count": q_count,
        "alignment_drop_pair_count": drop_count,
        "selected_pair_count": p_count,
        "epoch_pair_slot_count": p_count,
        "logical_sample_count": 2 * p_count,
        "selected_base_indices": selected_indices,
        "alignment_dropped_pairs": drop_rows,
        **digests,
        "filter_identity_sha256": canonical_sha256(filter_identity),
        "status_counts": status_counts,
        "raw_source_evidence": raw_evidence,
        "raw_source_closure_sha256": raw_closure,
        "condition_latent_closure_sha256": condition_latent_closure,
        "online_dino_runtime_identity_sha256": canonical_sha256(
            runtime_identity
        ),
        "conditioning_contract_sha256": sha256_canonical_json(
            conditioning_contract()
        ),
        "augmentation_contract_sha256": sha256_canonical_json(disabled),
        "input_mix_contract": input_mix_contract(),
        "input_mix_contract_sha256": INPUT_MIX_CONTRACT_SHA256,
        "sampler_epoch_contract": sampler_epoch_contract(),
        "sampler_epoch_contract_sha256": SAMPLER_EPOCH_CONTRACT_SHA256,
    }
    receipt = dict(unsigned)
    receipt["receipt_identity_sha256"] = canonical_sha256(unsigned)
    _validate_receipt_object(receipt, records=records)
    if audit_sink is not None:
        category_pattern = re.compile(
            r"^(?P<category>.+)_[0-9a-fA-F]{8}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{12}_[0-9]+$"
        )

        def category_for(record: Mapping[str, Any]) -> str:
            object_id = str(record["object_id"])
            match = category_pattern.match(object_id)
            return match.group("category") if match else "__unparsed__"

        categories: dict[str, dict[str, int]] = {}
        room_counts: dict[str, dict[str, int]] = {}
        view_counts: dict[str, dict[str, int]] = {}
        occlusion_fraction_histogram = {
            "[0.00,0.01)": 0,
            "[0.01,0.05)": 0,
            "[0.05,0.10)": 0,
            "[0.10,0.25)": 0,
            "[0.25,0.50)": 0,
            "[0.50,1.00]": 0,
        }
        for base_index, raw_row in enumerate(all_rows):
            assert raw_row is not None
            status = str(raw_row["status"])
            record = records[base_index]
            for bucket, key in (
                (categories, category_for(record)),
                (room_counts, str(record["scene_id"])),
                (
                    view_counts,
                    f"{record['scene_id']}#view{int(record['view_index']):04d}",
                ),
            ):
                counter = bucket.setdefault(
                    key, {name: 0 for name in STATUS_KEYS}
                )
                counter[status] += 1
            amodal_count = int(raw_row["amodal_pixels"])
            if amodal_count > 0:
                fraction = int(raw_row["known_occluder_pixels"]) / amodal_count
                if fraction < 0.01:
                    label = "[0.00,0.01)"
                elif fraction < 0.05:
                    label = "[0.01,0.05)"
                elif fraction < 0.10:
                    label = "[0.05,0.10)"
                elif fraction < 0.25:
                    label = "[0.10,0.25)"
                elif fraction < 0.50:
                    label = "[0.25,0.50)"
                else:
                    label = "[0.50,1.00]"
                occlusion_fraction_histogram[label] += 1
        audit_sink(
            {
                "schema_version": (
                    "fixed-grid-complete-partial-preflight-audit-v1"
                ),
                "base_record_count": len(records),
                "science_eligible_pair_count": q_count,
                "alignment_drop_pair_count": drop_count,
                "selected_pair_count": p_count,
                "logical_sample_count": 2 * p_count,
                "status_counts": status_counts,
                "category_status_counts": dict(sorted(categories.items())),
                "room_status_counts": dict(sorted(room_counts.items())),
                "scene_view_status_counts": dict(sorted(view_counts.items())),
                "known_occluder_fraction_histogram": (
                    occlusion_fraction_histogram
                ),
                "alignment_dropped_pairs": drop_rows,
            }
        )
    return receipt


def _filter_identity_from_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    raw = receipt["raw_source_evidence"]
    return {
        "schema_version": FILTER_IDENTITY_SCHEMA,
        "base_manifest_sha256": receipt["base_manifest_sha256"],
        "base_records_sha256": receipt["base_records_sha256"],
        "base_record_count": receipt["base_record_count"],
        "science_eligible_pair_count": receipt[
            "science_eligible_pair_count"
        ],
        "alignment_drop_pair_count": receipt["alignment_drop_pair_count"],
        "selected_pair_count": receipt["selected_pair_count"],
        "epoch_pair_slot_count": receipt["epoch_pair_slot_count"],
        "logical_sample_count": receipt["logical_sample_count"],
        "status_counts": receipt["status_counts"],
        "ordered_science_eligible_pair_sha256": receipt[
            "ordered_science_eligible_pair_sha256"
        ],
        "ordered_alignment_drop_sha256": receipt[
            "ordered_alignment_drop_sha256"
        ],
        "ordered_selected_base_index_sha256": receipt[
            "ordered_selected_base_index_sha256"
        ],
        "ordered_selected_pair_key_sha256": receipt[
            "ordered_selected_pair_key_sha256"
        ],
        "ordered_logical_sample_key_sha256": receipt[
            "ordered_logical_sample_key_sha256"
        ],
        "all_record_evidence_sha256": raw["all_record_evidence_sha256"],
        "raw_source_closure_sha256": receipt["raw_source_closure_sha256"],
        "condition_latent_closure_sha256": receipt[
            "condition_latent_closure_sha256"
        ],
        "input_mix_contract_sha256": receipt["input_mix_contract_sha256"],
        "sampler_epoch_contract_sha256": receipt[
            "sampler_epoch_contract_sha256"
        ],
    }


def _validate_receipt_object(
    receipt: Mapping[str, Any],
    *,
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Reconstruct every selection/digest field independently from receipt."""
    if not isinstance(receipt, Mapping) or set(receipt) != RECEIPT_KEYS:
        raise FixedGridCompletePartialDatasetError(
            "paired receipt exact-key mismatch"
        )
    if any(not _is_sha256(receipt[key]) for key in _RECEIPT_SHA_KEYS):
        raise FixedGridCompletePartialDatasetError(
            "paired receipt contains a malformed SHA-256 field"
        )
    unsigned = dict(receipt)
    identity = unsigned.pop("receipt_identity_sha256")
    if (
        receipt["schema_version"] != RECEIPT_SCHEMA
        or canonical_sha256(unsigned) != identity
        or receipt["input_mix_contract"] != input_mix_contract()
        or receipt["input_mix_contract_sha256"]
        != INPUT_MIX_CONTRACT_SHA256
        or receipt["sampler_epoch_contract"] != sampler_epoch_contract()
        or receipt["sampler_epoch_contract_sha256"]
        != SAMPLER_EPOCH_CONTRACT_SHA256
    ):
        raise FixedGridCompletePartialDatasetError(
            "paired receipt identity/constant mismatch"
        )
    base_count = _strict_int(
        receipt["base_record_count"], "base_record_count", minimum=1
    )
    q_count = _strict_int(
        receipt["science_eligible_pair_count"],
        "science_eligible_pair_count",
        minimum=8,
    )
    drop_count = _strict_int(
        receipt["alignment_drop_pair_count"], "alignment_drop_pair_count"
    )
    p_count = _strict_int(
        receipt["selected_pair_count"], "selected_pair_count", minimum=1
    )
    if (
        base_count != len(records)
        or drop_count != q_count % 8
        or p_count != q_count - drop_count
        or p_count % 8
        or receipt["epoch_pair_slot_count"] != p_count
        or receipt["logical_sample_count"] != 2 * p_count
    ):
        raise FixedGridCompletePartialDatasetError(
            "paired receipt count/alignment mismatch"
        )
    statuses = receipt["status_counts"]
    if (
        not isinstance(statuses, dict)
        or tuple(sorted(statuses)) != tuple(sorted(STATUS_KEYS))
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in statuses.values()
        )
        or sum(statuses.values()) != base_count
        or statuses["selected"] != p_count
        or statuses["alignment_drop"] != drop_count
    ):
        raise FixedGridCompletePartialDatasetError(
            "paired receipt status schema mismatch"
        )
    raw = receipt["raw_source_evidence"]
    if (
        not isinstance(raw, Mapping)
        or set(raw) != RAW_EVIDENCE_KEYS
        or raw["schema_version"] != RAW_EVIDENCE_SCHEMA
        or canonical_sha256(raw) != receipt["raw_source_closure_sha256"]
    ):
        raise FixedGridCompletePartialDatasetError(
            "paired raw evidence closure mismatch"
        )
    if not _is_sha256(raw["all_record_evidence_sha256"]):
        raise FixedGridCompletePartialDatasetError(
            "all-record evidence SHA-256 is malformed"
        )

    scene_rows = raw["scene_views"]
    if not isinstance(scene_rows, list) or not scene_rows:
        raise FixedGridCompletePartialDatasetError(
            "scene-view evidence must be a nonempty list"
        )
    scene_order = []
    scene_keys = set()
    for row in scene_rows:
        if not isinstance(row, dict) or set(row) != SCENE_VIEW_KEYS:
            raise FixedGridCompletePartialDatasetError(
                "scene-view row exact-key mismatch"
            )
        scene_id = row["scene_id"]
        try:
            scene_id_bytes = scene_id.encode("utf-8", errors="strict")
        except (AttributeError, UnicodeEncodeError) as exc:
            raise FixedGridCompletePartialDatasetError(
                "scene-view scene_id is not UTF-8 text"
            ) from exc
        view_index = _strict_int(row["view_index"], "view_index")
        if (
            row["schema_version"] != SCENE_VIEW_ROW_SCHEMA
            or not scene_id_bytes
            or any(
                not _canonical_relative_posix_path(row[key])
                for key in (
                    "camera_relative_path",
                    "scene_rgb_relative_path",
                    "instance_relative_path",
                )
            )
            or any(
                _strict_int(row[key], key, minimum=1) < 1
                for key in (
                    "camera_size",
                    "scene_rgb_size",
                    "instance_size",
                )
            )
            or any(
                not _is_sha256(row[key])
                for key in (
                    "camera_sha256",
                    "scene_rgb_sha256",
                    "instance_sha256",
                )
            )
        ):
            raise FixedGridCompletePartialDatasetError(
                "scene-view row semantic mismatch"
            )
        key = (scene_id, view_index)
        if key in scene_keys:
            raise FixedGridCompletePartialDatasetError(
                "duplicate scene-view evidence row"
            )
        scene_keys.add(key)
        scene_order.append((scene_id_bytes, view_index))
    if scene_order != sorted(scene_order):
        raise FixedGridCompletePartialDatasetError(
            "scene-view evidence order mismatch"
        )

    science_rows = raw["science_eligible_pairs"]
    if not isinstance(science_rows, list) or len(science_rows) != q_count:
        raise FixedGridCompletePartialDatasetError(
            "science evidence count mismatch"
        )
    science_indices = []
    for row in science_rows:
        if not isinstance(row, dict) or set(row) != SCIENCE_PAIR_KEYS:
            raise FixedGridCompletePartialDatasetError(
                "science row exact-key mismatch"
            )
        base_index = _strict_int(row["base_index"], "base_index")
        if base_index >= base_count:
            raise FixedGridCompletePartialDatasetError(
                "science row base index outside records"
            )
        pair_key_value = str(records[base_index]["pair_key"])
        target_instance_id = _strict_int(
            row["target_instance_id"], "target_instance_id", minimum=1
        )
        visible_pixels = _strict_int(
            row["visible_pixels"], "visible_pixels"
        )
        amodal_pixels = _strict_int(
            row["amodal_pixels"], "amodal_pixels"
        )
        amodal_minus_visible = _strict_int(
            row["amodal_minus_visible_pixels"],
            "amodal_minus_visible_pixels",
        )
        known_occluder_pixels = _strict_int(
            row["known_occluder_pixels"], "known_occluder_pixels"
        )
        known_occluder_id_count = _strict_int(
            row["known_occluder_id_count"],
            "known_occluder_id_count",
            minimum=1,
        )
        record_scene_key = (
            str(records[base_index]["scene_id"]),
            _strict_int(records[base_index]["view_index"], "view_index"),
        )
        if (
            row["schema_version"] != SCIENCE_PAIR_ROW_SCHEMA
            or row["pair_key"] != pair_key_value
            or record_scene_key not in scene_keys
            or row["alignment_score_hex"]
            != alignment_score(pair_key_value).hex()
            or science_gate_status(
                amodal_pixels=amodal_pixels,
                visible_pixels=visible_pixels,
                visible_outside_amodal_pixels=0,
                known_occluder_pixels=known_occluder_pixels,
            )
            != "selected"
            or amodal_minus_visible != amodal_pixels - visible_pixels
            or target_instance_id < 1
            or known_occluder_id_count < 1
            or not _canonical_relative_posix_path(
                row["full_rgba_relative_path"]
            )
            or not _canonical_relative_posix_path(
                row["object_manifest_relative_path"]
            )
            or _strict_int(
                row["full_rgba_size"], "full_rgba_size", minimum=1
            )
            < 1
            or _strict_int(
                row["object_manifest_size"],
                "object_manifest_size",
                minimum=1,
            )
            < 1
            or not _is_sha256(row["full_rgba_sha256"])
            or not _is_sha256(row["object_manifest_sha256"])
            or not _is_sha256(row["known_occluder_ids_sha256"])
        ):
            raise FixedGridCompletePartialDatasetError(
                "science row semantic mismatch"
            )
        science_indices.append(base_index)
    if science_indices != sorted(set(science_indices)):
        raise FixedGridCompletePartialDatasetError(
            "science row order/uniqueness mismatch"
        )
    ranked = sorted(
        science_rows,
        key=lambda row: alignment_sort_key(
            pair_key=row["pair_key"], base_index=row["base_index"]
        ),
        reverse=True,
    )
    expected_drops = [
        {
            "schema_version": DROPPED_ROW_SCHEMA,
            "base_index": row["base_index"],
            "pair_key": row["pair_key"],
            "alignment_score_hex": row["alignment_score_hex"],
        }
        for row in ranked[:drop_count]
    ]
    if receipt["alignment_dropped_pairs"] != expected_drops:
        raise FixedGridCompletePartialDatasetError(
            "alignment largest-score membership mismatch"
        )
    dropped = {row["base_index"] for row in expected_drops}
    selected = sorted(set(science_indices) - dropped)
    if receipt["selected_base_indices"] != selected:
        raise FixedGridCompletePartialDatasetError(
            "selected base-index partition mismatch"
        )
    index_rows, key_rows, logical_rows = _selected_rows(selected, records)
    expected_digests = {
        "ordered_science_eligible_pair_sha256": ordered_rows_sha256(
            science_rows
        ),
        "ordered_alignment_drop_sha256": ordered_rows_sha256(expected_drops),
        "ordered_selected_base_index_sha256": ordered_rows_sha256(index_rows),
        "ordered_selected_pair_key_sha256": ordered_rows_sha256(key_rows),
        "ordered_logical_sample_key_sha256": ordered_rows_sha256(logical_rows),
    }
    if any(receipt[key] != value for key, value in expected_digests.items()):
        raise FixedGridCompletePartialDatasetError(
            "paired ordered digest mismatch"
        )
    if (
        receipt["condition_latent_closure_sha256"]
        != _condition_latent_rows_sha256(records)
        or receipt["filter_identity_sha256"]
        != canonical_sha256(_filter_identity_from_receipt(receipt))
    ):
        raise FixedGridCompletePartialDatasetError(
            "paired closure/filter identity mismatch"
        )


def _revalidate_source_group(
    group: Sequence[tuple[int, Mapping[str, Any]]],
    *,
    raw_root: Path,
    geometry_root: Path,
    latent_root: Path,
) -> tuple[
    dict[str, Any] | None,
    list[tuple[dict[str, Any], dict[str, Any] | None]],
]:
    """Independently reconstruct raw evidence without calling the builder."""
    _, first = group[0]
    try:
        paths = _scene_paths(first, raw_root)
        camera_payload, camera_ref = _file_reference(paths["camera"])
        rgb_payload, rgb_ref = _file_reference(paths["rgb"])
        owner_payload, owner_ref = _file_reference(paths["instance"])
        _, objects = _camera_contract(camera_payload)
        _decode_rgb(rgb_payload)
        owner = _decode_instance(owner_payload)
        labels = set(int(value) for value in np.unique(owner))
        if not labels.issubset(set(range(len(objects) + 1))):
            raise FixedGridCompletePartialDatasetError(
                "owner raster contains an undeclared label"
            )
    except Exception:
        return None, [
            (
                _all_record_row(
                    base_index=base_index,
                    pair_key=str(record["pair_key"]),
                    status="invalid_scene_view",
                ),
                None,
            )
            for base_index, record in group
        ]

    scene_row = {
        "schema_version": SCENE_VIEW_ROW_SCHEMA,
        "scene_id": str(first["scene_id"]),
        "view_index": int(first["view_index"]),
        "camera_relative_path": _relative(paths["camera"], raw_root),
        "camera_size": camera_ref["size_bytes"],
        "camera_sha256": camera_ref["sha256"],
        "scene_rgb_relative_path": _relative(paths["rgb"], raw_root),
        "scene_rgb_size": rgb_ref["size_bytes"],
        "scene_rgb_sha256": rgb_ref["sha256"],
        "instance_relative_path": _relative(paths["instance"], raw_root),
        "instance_size": owner_ref["size_bytes"],
        "instance_sha256": owner_ref["sha256"],
    }
    result = []
    for base_index, record in group:
        pair_key_value = str(record["pair_key"])
        all_row = _all_record_row(
            base_index=base_index,
            pair_key=pair_key_value,
            status="invalid_pair",
        )
        science_row = None
        try:
            pair_paths = _pair_paths(
                record, raw_root, geometry_root, latent_root
            )
            if record["object_id"] not in objects:
                raise FixedGridCompletePartialDatasetError(
                    "target is absent from camera inventory"
                )
            target = objects.index(record["object_id"]) + 1
            object_payload, object_ref = _file_reference(
                pair_paths["object_manifest"]
            )
            object_document = _read_json(
                object_payload, label="revalidation object manifest"
            )
            pair_metadata = object_document.get("pairs", {}).get(
                str(record["view_index"])
            )
            if (
                object_document.get("object_id") != record["object_id"]
                or object_document.get("instance_label") != target
                or not isinstance(pair_metadata, Mapping)
                or pair_metadata.get("condition_sha256")
                != record["condition_sha256"]
                or pair_paths["condition"].stat().st_size
                != pair_metadata.get("condition_size_bytes")
                or pair_paths["latent"].stat().st_size
                != record["latent_size_bytes"]
            ):
                raise FixedGridCompletePartialDatasetError(
                    "revalidation pair join mismatch"
                )
            rgba_payload, rgba_ref = _file_reference(pair_paths["alpha"])
            _, _, amodal = _decode_amodal_rgba(rgba_payload)
            visible = owner == target
            outside = visible & ~amodal
            occluder = amodal & (owner > 0) & (owner != target)
            visible_count = int(visible.sum())
            amodal_count = int(amodal.sum())
            outside_count = int(outside.sum())
            occluder_count = int(occluder.sum())
            status = science_gate_status(
                amodal_pixels=amodal_count,
                visible_pixels=visible_count,
                visible_outside_amodal_pixels=outside_count,
                known_occluder_pixels=occluder_count,
            )
            all_row = _all_record_row(
                base_index=base_index,
                pair_key=pair_key_value,
                status=status,
                visible_pixels=visible_count,
                amodal_pixels=amodal_count,
                visible_outside_amodal_pixels=outside_count,
                known_occluder_pixels=occluder_count,
            )
            if status == "selected":
                instance_ids = sorted(
                    int(value) for value in np.unique(owner[occluder])
                )
                science_row = {
                    "schema_version": SCIENCE_PAIR_ROW_SCHEMA,
                    "base_index": base_index,
                    "pair_key": pair_key_value,
                    "full_rgba_relative_path": _relative(
                        pair_paths["alpha"], raw_root
                    ),
                    "full_rgba_size": rgba_ref["size_bytes"],
                    "full_rgba_sha256": rgba_ref["sha256"],
                    "object_manifest_relative_path": _relative(
                        pair_paths["object_manifest"], geometry_root
                    ),
                    "object_manifest_size": object_ref["size_bytes"],
                    "object_manifest_sha256": object_ref["sha256"],
                    "target_instance_id": target,
                    "visible_pixels": visible_count,
                    "amodal_pixels": amodal_count,
                    "amodal_minus_visible_pixels": (
                        amodal_count - visible_count
                    ),
                    "known_occluder_pixels": occluder_count,
                    "known_occluder_id_count": len(instance_ids),
                    "known_occluder_ids_sha256": canonical_sha256(
                        {
                            "schema_version": OCCLUDER_IDS_ROW_SCHEMA,
                            "instance_ids": instance_ids,
                        }
                    ),
                    "alignment_score_hex": alignment_score(
                        pair_key_value
                    ).hex(),
                }
        except Exception:
            all_row = _all_record_row(
                base_index=base_index,
                pair_key=pair_key_value,
                status="invalid_pair",
            )
            science_row = None
        result.append((all_row, science_row))
    return scene_row, result


def verify_complete_partial_receipt_sources(
    index_root: str | Path,
    receipt: Mapping[str, Any],
    *,
    expected_manifest_sha256: str,
    workers: int = 32,
    show_progress: bool = False,
) -> dict[str, int]:
    """Reopen every pinned raw input and compare independent evidence.

    This is a pre-CUDA/pre-W&B launch gate.  It rejects a receipt even if an
    attacker or buggy producer recomputes every enclosing self-hash after
    changing an all-record status, occluder pixel count/ID, or row order.
    """
    worker_count = _strict_int(workers, "workers", minimum=1)
    root = Path(index_root).expanduser().resolve(strict=True)
    manifest, all_records, records_sha = _read_base_index(
        root, expected_manifest_sha256=expected_manifest_sha256
    )
    base_count = _strict_int(
        receipt.get("base_record_count"), "base_record_count", minimum=1
    )
    if base_count > len(all_records):
        raise FixedGridCompletePartialDatasetError(
            "receipt source revalidation exceeds base index"
        )
    records = all_records[:base_count]
    if receipt.get("base_records_sha256") != records_sha:
        raise FixedGridCompletePartialDatasetError(
            "receipt records closure differs during source revalidation"
        )
    _validate_receipt_object(receipt, records=records)
    raw_root, geometry_root, latent_root = _artifact_roots(manifest)
    groups: dict[tuple[str, int], list[tuple[int, Mapping[str, Any]]]] = {}
    for base_index, record in enumerate(records):
        groups.setdefault(
            (str(record["scene_id"]), int(record["view_index"])), []
        ).append((base_index, record))

    all_rows: list[dict[str, Any] | None] = [None] * base_count
    science_by_index: dict[int, dict[str, Any]] = {}
    scene_rows = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = executor.map(
            lambda group: _revalidate_source_group(
                group,
                raw_root=raw_root,
                geometry_root=geometry_root,
                latent_root=latent_root,
            ),
            groups.values(),
        )
        with tqdm(
            total=base_count,
            desc="Preflight source revalidation",
            unit="record",
            dynamic_ncols=True,
            mininterval=1.0,
            disable=not show_progress,
        ) as progress:
            for scene_row, pair_rows in results:
                if scene_row is not None:
                    scene_rows.append(scene_row)
                for all_row, science_row in pair_rows:
                    base_index = int(all_row["base_index"])
                    all_rows[base_index] = all_row
                    if science_row is not None:
                        science_by_index[base_index] = science_row
                progress.update(len(pair_rows))
    if any(row is None for row in all_rows):
        raise RuntimeError("source revalidation did not visit every record")
    science_rows = [science_by_index[index] for index in sorted(science_by_index)]
    q_count = len(science_rows)
    drop_count = q_count % 8
    dropped_science = sorted(
        science_rows,
        key=lambda row: alignment_sort_key(
            pair_key=row["pair_key"], base_index=row["base_index"]
        ),
        reverse=True,
    )[:drop_count]
    dropped_indices = {int(row["base_index"]) for row in dropped_science}
    selected_indices = sorted(set(science_by_index) - dropped_indices)
    for base_index in science_by_index:
        assert all_rows[base_index] is not None
        all_rows[base_index]["status"] = (
            "alignment_drop"
            if base_index in dropped_indices
            else "selected"
        )
    status_counts = _empty_status_counts()
    for row in all_rows:
        assert row is not None
        status_counts[str(row["status"])] += 1
    scene_rows.sort(
        key=lambda row: (row["scene_id"].encode("utf-8"), row["view_index"])
    )
    drop_rows = [
        {
            "schema_version": DROPPED_ROW_SCHEMA,
            "base_index": row["base_index"],
            "pair_key": row["pair_key"],
            "alignment_score_hex": row["alignment_score_hex"],
        }
        for row in dropped_science
    ]
    index_rows, key_rows, logical_rows = _selected_rows(
        selected_indices, records
    )
    expected = {
        "science_eligible_pair_count": q_count,
        "alignment_drop_pair_count": drop_count,
        "selected_pair_count": len(selected_indices),
        "logical_sample_count": 2 * len(selected_indices),
        "selected_base_indices": selected_indices,
        "alignment_dropped_pairs": drop_rows,
        "status_counts": status_counts,
        "ordered_science_eligible_pair_sha256": ordered_rows_sha256(
            science_rows
        ),
        "ordered_alignment_drop_sha256": ordered_rows_sha256(drop_rows),
        "ordered_selected_base_index_sha256": ordered_rows_sha256(index_rows),
        "ordered_selected_pair_key_sha256": ordered_rows_sha256(key_rows),
        "ordered_logical_sample_key_sha256": ordered_rows_sha256(logical_rows),
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise FixedGridCompletePartialDatasetError(
            "receipt differs from independently revalidated source evidence"
        )
    raw = receipt["raw_source_evidence"]
    if (
        raw["scene_views"] != scene_rows
        or raw["science_eligible_pairs"] != science_rows
        or raw["all_record_evidence_sha256"]
        != ordered_rows_sha256([row for row in all_rows if row is not None])
    ):
        raise FixedGridCompletePartialDatasetError(
            "raw/occluder evidence differs from pinned source bytes"
        )
    return {
        "base_record_count": base_count,
        "science_eligible_pair_count": q_count,
        "alignment_drop_pair_count": drop_count,
        "selected_pair_count": len(selected_indices),
        "logical_sample_count": 2 * len(selected_indices),
    }


def validate_complete_partial_receipt(
    payload: bytes,
    *,
    records: Sequence[Mapping[str, Any]],
    expected_file_sha256: str,
    expected_identity_sha256: str,
    expected_filter_identity_sha256: str,
    expected_logical_length: int,
    expected_manifest_sha256: str,
    expected_augmentation_sha256: str,
    expected_conditioning_sha256: str,
    expected_dino_sha256: str,
) -> dict[str, Any]:
    if _sha256_bytes(payload) != expected_file_sha256:
        raise FixedGridCompletePartialDatasetError("paired receipt file SHA drift")
    receipt = _read_json(payload, label="paired fixed-grid receipt")
    _validate_receipt_object(receipt, records=records)
    if (
        receipt["receipt_identity_sha256"] != expected_identity_sha256
        or receipt["filter_identity_sha256"]
        != expected_filter_identity_sha256
        or receipt["logical_sample_count"] != expected_logical_length
        or receipt["base_manifest_sha256"] != expected_manifest_sha256
        or receipt["augmentation_contract_sha256"]
        != expected_augmentation_sha256
        or receipt["conditioning_contract_sha256"]
        != expected_conditioning_sha256
        or receipt["online_dino_runtime_identity_sha256"]
        != expected_dino_sha256
    ):
        raise FixedGridCompletePartialDatasetError(
            "paired receipt pinned identity mismatch"
        )
    return receipt


class FixedGridCompletePartialDataset(FixedGridOccludedAmodalDataset):
    """Expose each selected physical pair as complete then partial appearance."""

    dataset_name = DATASET_NAME

    def __init__(
        self,
        root: str | Path,
        *,
        expected_manifest_sha256: str,
        online_dino_runtime_identity: Mapping[str, object],
        augmentation_enabled: bool,
        augmentation_probability_numerator: int,
        augmentation_probability_denominator: int,
        augmentation_launch_seed: int,
        verify_pair_sha256: bool = True,
        receipt_path: str | Path | None = None,
        expected_receipt_sha256: str | None = None,
        expected_receipt_identity_sha256: str | None = None,
        expected_filter_identity_sha256: str | None = None,
        expected_logical_length: int | None = None,
        skip_preflight: bool = False,
        on_the_fly_max_attempts: int = 128,
        complete_variant_weight: int = 1,
        partial_variant_weight: int = 1,
        artifact_root_overrides: Mapping[str, str | Path] | None = None,
    ) -> None:
        Dataset.__init__(self)
        self.root = Path(root).expanduser().resolve(strict=True)
        self._artifact_root_overrides = self._validate_artifact_root_overrides(
            artifact_root_overrides
        )
        if not isinstance(skip_preflight, bool):
            raise TypeError("skip_preflight must be bool")
        self.skip_preflight = skip_preflight
        self.complete_variant_weight = _strict_int(
            complete_variant_weight, "complete_variant_weight", minimum=1
        )
        self.partial_variant_weight = _strict_int(
            partial_variant_weight, "partial_variant_weight", minimum=0
        )
        if self.partial_variant_weight == 0 and not self.skip_preflight:
            raise ValueError(
                "complete-only mode requires skip_preflight=true"
            )
        self.variant_period = (
            self.complete_variant_weight + self.partial_variant_weight
        )
        if not _is_sha256(expected_manifest_sha256):
            raise ValueError("expected_manifest_sha256 must be SHA-256")
        if (
            isinstance(on_the_fly_max_attempts, bool)
            or not isinstance(on_the_fly_max_attempts, int)
            or on_the_fly_max_attempts <= 0
        ):
            raise ValueError("on_the_fly_max_attempts must be positive")
        self.on_the_fly_max_attempts = on_the_fly_max_attempts
        self.augmentation = augmentation_contract(
            enabled=augmentation_enabled,
            probability_numerator=augmentation_probability_numerator,
            probability_denominator=augmentation_probability_denominator,
            launch_seed=augmentation_launch_seed,
        )
        if self.augmentation["augmentation_enabled"]:
            raise ValueError("production complete/partial augmentation must be off")
        self.augmentation_sha256 = sha256_canonical_json(self.augmentation)
        self.conditioning_identity = conditioning_contract()
        self.conditioning_sha256 = sha256_canonical_json(
            self.conditioning_identity
        )
        self.online_dino_runtime_identity = dict(online_dino_runtime_identity)
        self.online_dino_sha256 = canonical_sha256(
            self.online_dino_runtime_identity
        )
        if verify_pair_sha256 is not True:
            raise ValueError("paired training requires SHA verification")
        self.verify_pair_sha256 = True
        if self.skip_preflight:
            self.receipt_path = None
            self._expected = {"manifest": expected_manifest_sha256}
            state = self._load_lazy_local_state()
            for key, value in state.items():
                setattr(self, key, value)
            self.header = {
                "dino_identity": dict(self.online_dino_runtime_identity),
                "fixed_grid_complete_partial_mode": "lazy-no-preflight-v1",
            }
        else:
            if receipt_path is None or not all(
                _is_sha256(value)
                for value in (
                    expected_receipt_sha256,
                    expected_receipt_identity_sha256,
                    expected_filter_identity_sha256,
                )
            ):
                raise ValueError(
                    "receipt path and paired SHA identities are required"
                )
            logical_length = _strict_int(
                expected_logical_length,
                "expected_logical_length",
                minimum=16,
            )
            if logical_length % 16:
                raise ValueError("paired logical length must be divisible by 16")
            self.receipt_path = Path(receipt_path).expanduser().resolve(
                strict=True
            )
            self._expected = {
                "manifest": expected_manifest_sha256,
                "receipt_file": expected_receipt_sha256,
                "receipt_identity": expected_receipt_identity_sha256,
                "filter_identity": expected_filter_identity_sha256,
                "length": logical_length,
            }
            self._initialize_collectively()
            self.header = {
                "dino_identity": dict(self.online_dino_runtime_identity),
                "fixed_grid_complete_partial_receipt_identity_sha256": (
                    self._expected["receipt_identity"]
                ),
            }
        self._reader_process_id = None
        self._record_handle = None

    @staticmethod
    def _validate_artifact_root_overrides(
        value: Mapping[str, str | Path] | None,
    ) -> dict[str, Path] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {
            "raw",
            "geometry",
            "latent",
        }:
            raise ValueError(
                "artifact_root_overrides must contain raw/geometry/latent"
            )
        result: dict[str, Path] = {}
        for name, raw_path in value.items():
            path = Path(raw_path).expanduser()
            if path.is_symlink():
                raise ValueError(f"portable artifact root cannot be symlink: {name}")
            resolved = path.resolve(strict=True)
            if not resolved.is_dir():
                raise ValueError(f"portable artifact root is not a directory: {name}")
            result[str(name)] = resolved
        return result

    def _resolved_artifact_roots(
        self, manifest: Mapping[str, Any]
    ) -> tuple[Path, Path, Path]:
        if self._artifact_root_overrides is None:
            return _artifact_roots(manifest)
        roots = self._artifact_root_overrides
        return roots["raw"], roots["geometry"], roots["latent"]

    def _load_lazy_local_state(self) -> dict[str, Any]:
        """Load only the sealed base index; eligibility stays on the fly."""
        manifest, base_records, records_sha = _read_base_index(
            self.root,
            expected_manifest_sha256=self._expected["manifest"],
        )
        pair_count = len(base_records) - (len(base_records) % 8)
        if pair_count < 8:
            raise FixedGridCompletePartialDatasetError(
                "lazy base index has fewer than eight aligned records"
            )
        logical_records = tuple(
            record
            for record in base_records[:pair_count]
            for _offset in range(self.variant_period)
        )
        raw_root, geometry_root, latent_root = self._resolved_artifact_roots(
            manifest
        )
        return {
            "receipt": None,
            "manifest": manifest,
            "records_sha256": records_sha,
            "base_records": tuple(base_records),
            "records": logical_records,
            "base_indices": [
                slot
                for slot in range(pair_count)
                for _offset in range(self.variant_period)
            ],
            "scene_evidence": {},
            "pair_evidence": (),
            "alpha_blob": bytearray(32 * len(logical_records)),
            "raw_root": raw_root,
            "geometry_root": geometry_root,
            "latent_root": latent_root,
            "pair_count": pair_count,
            "_lazy_slot_cache": {},
        }

    def __getstate__(self):
        state = super().__getstate__()
        if state.get("skip_preflight"):
            state["_lazy_slot_cache"] = {}
        return state

    def _lazy_candidate_index(self, slot: int, attempt: int) -> int:
        if attempt == 0:
            return slot % len(self.base_records)
        digest = hashlib.sha256(
            (
                "fixed-grid-complete-partial-lazy-v1|"
                f"{slot}|{attempt}"
            ).encode("ascii")
        ).digest()
        return int.from_bytes(digest[:8], "big") % len(self.base_records)

    def _resolve_lazy_slot(
        self, slot: int
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        cached = self._lazy_slot_cache.get(slot)
        if cached is not None:
            candidate_index, scene_row, evidence, alpha_digest = cached
        else:
            visited = set()
            resolved = None
            for attempt in range(self.on_the_fly_max_attempts):
                candidate_index = self._lazy_candidate_index(slot, attempt)
                if candidate_index in visited:
                    continue
                visited.add(candidate_index)
                record = self.base_records[candidate_index]
                scene_row_raw, rows = _evaluate_group(
                    ((candidate_index, record),),
                    raw_root=self.raw_root,
                    geometry_root=self.geometry_root,
                    latent_root=self.latent_root,
                )
                all_row, science_row = rows[0]
                if scene_row_raw is None or science_row is None:
                    continue
                if all_row["status"] != "selected":
                    continue
                scene_row = {
                    "scene_id": scene_row_raw["scene_id"],
                    "view_index": scene_row_raw["view_index"],
                    "camera_size_bytes": scene_row_raw["camera_size"],
                    "camera_sha256": scene_row_raw["camera_sha256"],
                    "rgb_size_bytes": scene_row_raw["scene_rgb_size"],
                    "rgb_sha256": scene_row_raw["scene_rgb_sha256"],
                    "instance_size_bytes": scene_row_raw["instance_size"],
                    "instance_sha256": scene_row_raw["instance_sha256"],
                }
                evidence = {
                    "base_index": candidate_index,
                    "alpha_size_bytes": science_row["full_rgba_size"],
                    "object_manifest_size_bytes": science_row[
                        "object_manifest_size"
                    ],
                    "object_manifest_sha256": science_row[
                        "object_manifest_sha256"
                    ],
                    "target_instance_id": science_row["target_instance_id"],
                    "visible_pixels": science_row["visible_pixels"],
                    "amodal_pixels": science_row["amodal_pixels"],
                }
                alpha_digest = bytes.fromhex(
                    science_row["full_rgba_sha256"]
                )
                resolved = (
                    candidate_index,
                    scene_row,
                    evidence,
                    alpha_digest,
                )
                break
            if resolved is None:
                raise FixedGridCompletePartialDatasetError(
                    "lazy eligibility search exhausted "
                    f"{self.on_the_fly_max_attempts} attempts for slot={slot}"
                )
            candidate_index, scene_row, evidence, alpha_digest = resolved
            self._lazy_slot_cache[slot] = resolved

        record = self.base_records[candidate_index]
        scene_key = (str(record["scene_id"]), int(record["view_index"]))
        self.scene_evidence[scene_key] = scene_row
        first_logical_index = self.variant_period * slot
        for logical_index in range(
            first_logical_index,
            first_logical_index + self.variant_period,
        ):
            start = 32 * logical_index
            self.alpha_blob[start : start + 32] = alpha_digest
            self.base_indices[logical_index] = candidate_index
        return record, evidence

    def _record(self, index: int) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not self.skip_preflight:
            return super()._record(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._resolve_lazy_slot(index // self.variant_period)

    def _load_local_state(self) -> dict[str, Any]:
        manifest, records, records_sha = _read_base_index(
            self.root,
            expected_manifest_sha256=self._expected["manifest"],
        )
        snapshot = read_stable_regular_file(self.receipt_path)
        preliminary = _read_json(
            snapshot.payload, label="paired fixed-grid receipt"
        )
        receipt_base_count = _strict_int(
            preliminary.get("base_record_count"),
            "base_record_count",
            minimum=1,
        )
        if receipt_base_count > len(records):
            raise FixedGridCompletePartialDatasetError(
                "paired receipt base count exceeds index"
            )
        receipt_records = records[:receipt_base_count]
        receipt = validate_complete_partial_receipt(
            snapshot.payload,
            records=receipt_records,
            expected_file_sha256=self._expected["receipt_file"],
            expected_identity_sha256=self._expected["receipt_identity"],
            expected_filter_identity_sha256=self._expected["filter_identity"],
            expected_logical_length=self._expected["length"],
            expected_manifest_sha256=self._expected["manifest"],
            expected_augmentation_sha256=self.augmentation_sha256,
            expected_conditioning_sha256=self.conditioning_sha256,
            expected_dino_sha256=self.online_dino_sha256,
        )
        base_count = receipt["base_record_count"]
        if receipt["base_records_sha256"] != records_sha or base_count != len(
            receipt_records
        ):
            raise FixedGridCompletePartialDatasetError(
                "paired receipt/base records mismatch"
            )
        raw_root, geometry_root, latent_root = self._resolved_artifact_roots(
            manifest
        )
        selected = tuple(receipt["selected_base_indices"])
        science_map = {
            row["base_index"]: row
            for row in receipt["raw_source_evidence"][
                "science_eligible_pairs"
            ]
        }
        logical_records = []
        logical_indices = []
        logical_evidence = []
        alpha_parts = []
        for base_index in selected:
            row = science_map[base_index]
            internal = {
                "base_index": base_index,
                "alpha_size_bytes": row["full_rgba_size"],
                "object_manifest_size_bytes": row["object_manifest_size"],
                "object_manifest_sha256": row["object_manifest_sha256"],
                "target_instance_id": row["target_instance_id"],
                "visible_pixels": row["visible_pixels"],
                "amodal_pixels": row["amodal_pixels"],
            }
            for _offset in range(self.variant_period):
                logical_records.append(receipt_records[base_index])
                logical_indices.append(base_index)
                logical_evidence.append(copy.deepcopy(internal))
                alpha_parts.append(row["full_rgba_sha256"])
        scene_evidence = {}
        for row in receipt["raw_source_evidence"]["scene_views"]:
            key = (str(row["scene_id"]), int(row["view_index"]))
            scene_evidence[key] = {
                "scene_id": row["scene_id"],
                "view_index": row["view_index"],
                "camera_size_bytes": row["camera_size"],
                "camera_sha256": row["camera_sha256"],
                "rgb_size_bytes": row["scene_rgb_size"],
                "rgb_sha256": row["scene_rgb_sha256"],
                "instance_size_bytes": row["instance_size"],
                "instance_sha256": row["instance_sha256"],
            }
        return {
            "receipt": receipt,
            "manifest": manifest,
            "records": tuple(logical_records),
            "base_indices": tuple(logical_indices),
            "scene_evidence": scene_evidence,
            "pair_evidence": tuple(logical_evidence),
            "alpha_blob": bytes.fromhex("".join(alpha_parts)),
            "raw_root": raw_root,
            "geometry_root": geometry_root,
            "latent_root": latent_root,
            "pair_count": receipt["selected_pair_count"],
        }

    @property
    def resume_identity(self) -> dict[str, Any]:
        if self.skip_preflight:
            return {
                "version": "fixed-grid-complete-partial-lazy-resume-v1",
                "base_manifest_sha256": self._expected["manifest"],
                "base_records_sha256": self.records_sha256,
                "selection_algorithm": "sha256-slot-retry-v1",
                "on_the_fly_max_attempts": self.on_the_fly_max_attempts,
                "pair_count": self.pair_count,
                "dataset_length": len(self),
                "complete_variant_weight": self.complete_variant_weight,
                "partial_variant_weight": self.partial_variant_weight,
                "online_dino_runtime_identity_sha256": self.online_dino_sha256,
                "conditioning_contract_sha256": self.conditioning_sha256,
                "augmentation_contract_sha256": self.augmentation_sha256,
                "prefetch_data": False,
                "exact_resume_policy": "unprefetched-lazy-paired-v1",
            }
        return {
            "version": RESUME_SCHEMA,
            "base_manifest_sha256": self._expected["manifest"],
            "base_records_sha256": self.receipt["base_records_sha256"],
            "receipt_file_sha256": self._expected["receipt_file"],
            "receipt_identity_sha256": self._expected["receipt_identity"],
            "filter_identity_sha256": self._expected["filter_identity"],
            "ordered_selected_pair_key_sha256": self.receipt[
                "ordered_selected_pair_key_sha256"
            ],
            "ordered_logical_sample_key_sha256": self.receipt[
                "ordered_logical_sample_key_sha256"
            ],
            "raw_source_closure_sha256": self.receipt[
                "raw_source_closure_sha256"
            ],
            "condition_latent_closure_sha256": self.receipt[
                "condition_latent_closure_sha256"
            ],
            "online_dino_runtime_identity_sha256": self.online_dino_sha256,
            "conditioning_contract_sha256": self.conditioning_sha256,
            "augmentation_contract_sha256": self.augmentation_sha256,
            "input_mix_contract_sha256": INPUT_MIX_CONTRACT_SHA256,
            "sampler_epoch_contract_sha256": SAMPLER_EPOCH_CONTRACT_SHA256,
            "pair_count": self.pair_count,
            "dataset_length": len(self),
            "complete_variant_weight": self.complete_variant_weight,
            "partial_variant_weight": self.partial_variant_weight,
            "prefetch_data": False,
            "exact_resume_policy": "unprefetched-paired-variant-v1",
        }

    def variant_at(self, logical_index: int) -> str:
        if not 0 <= logical_index < len(self):
            raise IndexError(logical_index)
        complete_weight = getattr(self, "complete_variant_weight", 1)
        partial_weight = getattr(self, "partial_variant_weight", 1)
        return logical_variant(
            logical_index,
            complete_weight,
            partial_weight,
        )

    def sample_key_at(self, logical_index: int) -> str:
        if not 0 <= logical_index < len(self):
            raise IndexError(logical_index)
        record = self.records[logical_index]
        complete_weight = getattr(self, "complete_variant_weight", 1)
        partial_weight = getattr(self, "partial_variant_weight", 1)
        return sample_key(
            str(record["pair_key"]),
            self.variant_at(logical_index),
            logical_variant_occurrence(
                logical_index,
                complete_weight,
                partial_weight,
            ),
        )

    def build_consumption_receipt(
        self, *, sampler_epoch: int, idx_per_rank: int
    ) -> dict[str, Any]:
        return build_consumption_receipt(
            dataset_length=len(self),
            pair_count=self.pair_count,
            sample_key_at=self.sample_key_at,
            variant_at=self.variant_at,
            sampler_epoch=sampler_epoch,
            idx_per_rank=idx_per_rank,
        )

    def _model_pair_key(
        self,
        *,
        index: int,
        record: Mapping[str, Any],
        variant: str,
    ) -> str:
        del record, variant
        return self.sample_key_at(index)

    def _build_variant_images(
        self,
        *,
        index: int,
        record: Mapping[str, Any],
        scene_rgb8: np.ndarray,
        target_rgb8: np.ndarray,
        target_alpha8: np.ndarray,
        amodal_mask: np.ndarray,
        segmentation: np.ndarray,
        target_instance_id: int,
        physical_roles: PixelRoles,
    ):
        variant = self.variant_at(index)
        if variant == "complete":
            source_rgb8 = composite_complete_rgb(
                scene_rgb8, target_rgb8, target_alpha8
            )
            complete_roles = PixelRoles(
                target_visible=np.ascontiguousarray(amodal_mask),
                background=np.ascontiguousarray(
                    physical_roles.background & ~amodal_mask
                ),
                ignore=np.ascontiguousarray(
                    physical_roles.ignore & ~amodal_mask
                ),
                unknown_labels=physical_roles.unknown_labels,
                unknown_pixel_count=physical_roles.unknown_pixel_count,
            )
            roles = complete_roles
        else:
            source_rgb8 = scene_rgb8
            roles = physical_roles
        augmentation = static_mask_augmentation(
            roles,
            amodal_mask,
            pair_key=str(record["pair_key"]),
            contract=self.augmentation,
        )
        if augmentation.applied or bool(augmentation.mask_a.any()):
            raise RuntimeError("production paired augmentation must stay empty")
        _, full_to_crop = visible_square_crop_affine(
            augmentation.roles.target_visible
        )
        images = build_occluded_dino_inputs(
            source_rgb8,
            segmentation,
            augmentation.roles,
            target_instance_id=target_instance_id,
            full_to_crop=full_to_crop,
            masked=True,
            effective_role_audit=True,
        )
        return augmentation, images, variant, source_rgb8

    def _load_pair(self, index, record, pair_evidence, *, include_debug=False):
        sample = super()._load_pair(
            index, record, pair_evidence, include_debug=include_debug
        )
        variant = self.variant_at(index)
        sample["complete_partial_variant"] = variant
        sample["complete_partial_is_complete"] = np.bool_(
            variant == "complete"
        )
        return sample

    def __str__(self) -> str:
        if self.skip_preflight:
            return (
                f"{self.__class__.__name__}\n"
                f"  - Physical slots: {self.pair_count:,}\n"
                f"  - Logical samples: {len(self):,} "
                f"(complete:partial={self.complete_variant_weight}:"
                f"{self.partial_variant_weight})\n"
                f"  - Grid: fixed O1 R16\n"
                f"  - Eligibility: lazy on-the-fly (NO PREFLIGHT)"
            )
        return (
            f"{self.__class__.__name__}\n"
            f"  - Physical pairs: {self.pair_count:,}\n"
            f"  - Logical samples: {len(self):,} "
            f"(complete:partial={self.complete_variant_weight}:"
            f"{self.partial_variant_weight})\n"
            f"  - Grid: fixed O1 R16\n"
            f"  - Receipt: {self._expected['receipt_identity']}"
        )


__all__ = [
    "FixedGridCompletePartialDataset",
    "FixedGridCompletePartialDatasetError",
    "build_complete_partial_receipt",
    "validate_complete_partial_receipt",
    "verify_complete_partial_receipt_sources",
]
