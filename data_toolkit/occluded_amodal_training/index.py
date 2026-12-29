"""Crash-safe sealing of an occluded-amodal training artifact index."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

from pixal3d.datasets.occluded_amodal_spatial_control import (
    OCCLUDED_AMODAL_INDEX_SCHEMA,
    OCCLUDED_AMODAL_RECORD_SCHEMA,
    PRIMARY_ARTIFACT_KINDS,
    OccludedAmodalSpatialControlDataset,
)
from pixal3d.inference.atomic_io import (
    fsync_directory,
    read_stable_regular_file,
    rename_noreplace,
)
from pixal3d.inference.dino_features import (
    occluded_amodal_local_dino_runtime_identity,
)
from pixal3d.utils.occluded_amodal_conditioning import (
    OCCLUDED_AMODAL_CONTRACT_VERSION,
    make_pair_key,
    occluded_amodal_contract_identity,
)
from pixal3d.utils.storage_guard import ensure_min_free_space

from .materialize import CONSUMED_SOURCE_ROW_KEYS


class OccludedAmodalIndexError(RuntimeError):
    """Stable failure while constructing the immutable training index."""


_CANDIDATE_KEYS = {
    "condition_artifact",
    "consumed_source_inventory",
    "instance_inventory",
    "latent_artifact",
    "object_id",
    "scene_id",
    "scene_instance_path",
    "scene_rgb_path",
    "target_instance_id",
    "view_index",
    "void_ids",
}
_CANDIDATE_ARTIFACT_KEYS = {"path", "sha256", "size_bytes"}
_INDEX_FILENAMES = (
    "manifest.json",
    "primary_source_inventory_v1.jsonl",
    "records.jsonl",
    "upstream_source_inventory_v1.jsonl",
)


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_line(value: Mapping[str, Any]) -> bytes:
    return _canonical_json(value) + b"\n"


def _safe_relative(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise OccludedAmodalIndexError("artifact path is not safe POSIX relative")
    path = Path(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise OccludedAmodalIndexError("artifact path is not safe POSIX relative")
    if any(ord(character) < 32 for character in value):
        raise OccludedAmodalIndexError("artifact path contains a control character")
    return value


def _artifact_reference(
    root: Path,
    declared: Mapping[str, Any],
    root_name: str,
) -> dict[str, Any]:
    if not isinstance(declared, Mapping) or set(declared) != _CANDIDATE_ARTIFACT_KEYS:
        raise OccludedAmodalIndexError("candidate artifact identity is invalid")
    relative = _safe_relative(declared["path"])
    unresolved = root / relative
    cursor = root
    for part in Path(relative).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise OccludedAmodalIndexError(
                "artifact path contains a symlink component"
            )
    path = unresolved.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise OccludedAmodalIndexError("artifact escapes its declared root") from exc
    snapshot = read_stable_regular_file(path)
    if (
        isinstance(declared["size_bytes"], bool)
        or not isinstance(declared["size_bytes"], int)
        or declared["size_bytes"] <= 0
        or declared["size_bytes"] != snapshot.size_bytes
        or declared["sha256"] != snapshot.sha256
    ):
        raise OccludedAmodalIndexError(
            f"candidate {root_name} artifact identity drift"
        )
    return {
        "root": root_name,
        "path": relative,
        "size_bytes": snapshot.size_bytes,
        "sha256": snapshot.sha256,
    }


def _load_candidates(path: Path) -> list[Mapping[str, Any]]:
    snapshot = read_stable_regular_file(path)
    if not snapshot.payload.endswith(b"\n"):
        raise OccludedAmodalIndexError("candidate JSONL must be newline terminated")
    result = []
    for line_index, line in enumerate(snapshot.payload.splitlines()):
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OccludedAmodalIndexError(
                f"cannot decode candidate line {line_index}"
            ) from exc
        if not isinstance(value, Mapping) or set(value) != _CANDIDATE_KEYS:
            raise OccludedAmodalIndexError("candidate row schema mismatch")
        if _canonical_line(value) != line + b"\n":
            raise OccludedAmodalIndexError("candidate row is not canonical JSON")
        result.append(value)
    if not result:
        raise OccludedAmodalIndexError("candidate population is empty")
    return result


def _write_fsync(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda value: len(value.parts),
        reverse=True,
    )
    for path in [*directories, root]:
        fsync_directory(path)


def _invoke_failure_hook(
    failure_injector: Callable[[str], None] | None,
    boundary: str,
) -> None:
    """Expose deterministic CPU-only commit boundaries for fault tests."""
    if failure_injector is not None:
        failure_injector(boundary)


def _stable_exact_index_root(
    root: Path,
    expected: Mapping[str, bytes],
    *,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Validate a final/staging index as one exact, path-stable directory."""
    try:
        root_stat_before = os.lstat(root)
    except OSError as exc:
        raise OccludedAmodalIndexError(
            "index root is missing during exact validation"
        ) from exc
    if stat.S_ISLNK(root_stat_before.st_mode) or not stat.S_ISDIR(
        root_stat_before.st_mode
    ):
        raise OccludedAmodalIndexError(
            "index root must be a non-symlink directory"
        )
    entries_before = sorted(path.name for path in root.iterdir())
    if entries_before != sorted(_INDEX_FILENAMES) or set(expected) != set(
        _INDEX_FILENAMES
    ):
        raise OccludedAmodalIndexError(
            "index root entry set is not exact"
        )
    snapshots = {}
    for name in _INDEX_FILENAMES:
        snapshot = read_stable_regular_file(root / name)
        if snapshot.payload != expected[name]:
            raise OccludedAmodalIndexError(
                f"index payload identity mismatch: {name}"
            )
        snapshots[name] = snapshot

    dataset = OccludedAmodalSpatialControlDataset(
        root,
        expected_manifest_sha256=manifest_sha256,
        occlusion_feature_mode="masked_null_mix",
    )
    for dataset_index in range(len(dataset)):
        dataset[dataset_index]

    for name in _INDEX_FILENAMES:
        after = read_stable_regular_file(root / name)
        before = snapshots[name]
        if (
            after.device,
            after.inode,
            after.mtime_ns,
            after.size_bytes,
            after.sha256,
        ) != (
            before.device,
            before.inode,
            before.mtime_ns,
            before.size_bytes,
            before.sha256,
        ):
            raise OccludedAmodalIndexError(
                f"index file changed during exhaustive replay: {name}"
            )
    entries_after = sorted(path.name for path in root.iterdir())
    root_stat_after = os.lstat(root)
    if entries_after != entries_before:
        raise OccludedAmodalIndexError(
            "index root entry set changed during exhaustive replay"
        )
    if (
        root_stat_before.st_dev,
        root_stat_before.st_ino,
        root_stat_before.st_mode,
        root_stat_before.st_nlink,
        root_stat_before.st_mtime_ns,
        root_stat_before.st_ctime_ns,
    ) != (
        root_stat_after.st_dev,
        root_stat_after.st_ino,
        root_stat_after.st_mode,
        root_stat_after.st_nlink,
        root_stat_after.st_mtime_ns,
        root_stat_after.st_ctime_ns,
    ):
        raise OccludedAmodalIndexError(
            "index root changed during exhaustive replay"
        )
    return {
        "root_device": int(root_stat_after.st_dev),
        "root_inode": int(root_stat_after.st_ino),
        "files": {
            name: {
                "device": snapshots[name].device,
                "inode": snapshots[name].inode,
                "mtime_ns": snapshots[name].mtime_ns,
                "size_bytes": snapshots[name].size_bytes,
                "sha256": snapshots[name].sha256,
            }
            for name in _INDEX_FILENAMES
        },
    }


def seal_occluded_amodal_training_index(
    *,
    candidates_jsonl: str | Path,
    source_root: str | Path,
    geometry_root: str | Path,
    latent_root: str | Path,
    upstream_source_root: str | Path,
    destination: str | Path,
    min_free_space_gib: float = 20.0,
    failure_injector: Callable[[str], None] | None = None,
    resume_staging: bool = False,
    published_artifact_roots: Mapping[str, Mapping[str, str]] | None = None,
) -> Path:
    """Seal records and exhaustively replay every payload before publication."""
    if not isinstance(resume_staging, bool):
        raise TypeError("resume_staging must be a bool")
    if resume_staging:
        raise OccludedAmodalIndexError(
            "staging resume is unsupported without an exact owner receipt"
        )
    raw_roots = {
        "source": Path(source_root).expanduser(),
        "geometry": Path(geometry_root).expanduser(),
        "latent": Path(latent_root).expanduser(),
    }
    if any(path.is_symlink() for path in raw_roots.values()):
        raise OccludedAmodalIndexError("artifact roots cannot be symlinks")
    roots = {
        name: path.resolve(strict=True) for name, path in raw_roots.items()
    }
    if any(not path.is_dir() for path in roots.values()):
        raise OccludedAmodalIndexError("all artifact roots must be directories")
    raw_upstream_root = Path(upstream_source_root).expanduser()
    if raw_upstream_root.is_symlink():
        raise OccludedAmodalIndexError("upstream source root cannot be a symlink")
    upstream_root = raw_upstream_root.resolve(strict=True)
    if not upstream_root.is_dir():
        raise OccludedAmodalIndexError(
            "upstream source root must be a directory"
        )
    output = Path(os.path.abspath(Path(destination).expanduser()))
    raw_parent = output.parent
    raw_parent.mkdir(parents=True, exist_ok=True)
    if raw_parent.is_symlink():
        raise OccludedAmodalIndexError(
            "index destination parent cannot be a symlink"
        )
    parent = raw_parent.resolve(strict=True)
    output = parent / output.name
    if published_artifact_roots is None:
        root_descriptors = {
            name: {"mode": "absolute", "path": str(path)}
            for name, path in roots.items()
        }
    else:
        root_descriptors = {
            str(name): dict(value)
            for name, value in published_artifact_roots.items()
        }
        if set(root_descriptors) != set(roots):
            raise OccludedAmodalIndexError(
                "published artifact root names must be exact"
            )
        for name, descriptor in root_descriptors.items():
            if set(descriptor) != {"mode", "path"}:
                raise OccludedAmodalIndexError(
                    "published artifact root descriptor schema mismatch"
                )
            mode = descriptor["mode"]
            path_value = descriptor["path"]
            if not isinstance(path_value, str) or not path_value:
                raise OccludedAmodalIndexError(
                    "published artifact root path is invalid"
                )
            if mode == "absolute":
                if not Path(path_value).is_absolute():
                    raise OccludedAmodalIndexError(
                        "absolute artifact root descriptor is not absolute"
                    )
            elif mode == "index_relative":
                expected = f"../{name}"
                if path_value != expected or name == "source":
                    raise OccludedAmodalIndexError(
                        "index-relative roots are limited to ../geometry or ../latent"
                    )
                resolved = (output / path_value).resolve(strict=False)
                if resolved != roots[name]:
                    raise OccludedAmodalIndexError(
                        f"published relative root does not join actual {name} root"
                    )
            else:
                raise OccludedAmodalIndexError(
                    "artifact root mode must be absolute or index_relative"
                )
    ensure_min_free_space(output, min_free_space_gib=min_free_space_gib)
    candidates = _load_candidates(Path(candidates_jsonl).expanduser().resolve(strict=True))

    records = []
    seen_keys = set()
    upstream_inventory_by_path: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        scene_id = candidate["scene_id"]
        object_id = candidate["object_id"]
        view_index = candidate["view_index"]
        pair_key = make_pair_key(scene_id, object_id, view_index)
        if pair_key in seen_keys:
            raise OccludedAmodalIndexError("duplicate pair key")
        seen_keys.add(pair_key)
        upstream_rows = candidate["consumed_source_inventory"]
        if (
            not isinstance(upstream_rows, list)
            or not upstream_rows
            or any(not isinstance(value, Mapping) for value in upstream_rows)
        ):
            raise OccludedAmodalIndexError(
                "consumed_source_inventory must be a non-empty row list"
            )
        consumed_paths = [value.get("path") for value in upstream_rows]
        if any(not isinstance(value, str) for value in consumed_paths):
            raise OccludedAmodalIndexError("consumed source path is invalid")
        sorted_paths = sorted(
            set(consumed_paths), key=lambda value: value.encode("utf-8")
        )
        if consumed_paths != sorted_paths:
            raise OccludedAmodalIndexError(
                "consumed source rows must be sorted and unique"
            )
        pair_consumed_by_path: dict[str, dict[str, Any]] = {}
        for declared_row in upstream_rows:
            if tuple(sorted(declared_row)) != CONSUMED_SOURCE_ROW_KEYS:
                raise OccludedAmodalIndexError(
                    "consumed source row field schema mismatch"
                )
            raw_relative = declared_row["path"]
            relative = _safe_relative(raw_relative)
            path_parts = Path(relative).parts
            forbidden_object_rgb = (
                "objects" in path_parts and Path(relative).name.startswith("rgb_")
            )
            lowered = relative.lower()
            if "alpha" in lowered or "amodal" in lowered or forbidden_object_rgb:
                raise OccludedAmodalIndexError(
                    "upstream source inventory is tainted by amodal alpha"
                )
            source = (upstream_root / relative).resolve(strict=True)
            try:
                source.relative_to(upstream_root)
            except ValueError as exc:
                raise OccludedAmodalIndexError(
                    "upstream source artifact escapes its root"
                ) from exc
            snapshot = read_stable_regular_file(source)
            row = {
                "device": snapshot.device,
                "inode": snapshot.inode,
                "mtime_ns": snapshot.mtime_ns,
                "path": relative,
                "size_bytes": snapshot.size_bytes,
                "sha256": snapshot.sha256,
            }
            if dict(declared_row) != row:
                raise OccludedAmodalIndexError(
                    "consumed source changed after pair derivation"
                )
            pair_consumed_by_path[relative] = row
            previous = upstream_inventory_by_path.setdefault(relative, row)
            if previous != row:
                raise OccludedAmodalIndexError(
                    "shared upstream source identity drift"
                )
        def source_artifact_identity(raw_relative: object) -> dict[str, Any]:
            relative = _safe_relative(raw_relative)
            source_path = (roots["source"] / relative).resolve(strict=True)
            try:
                consumed_relative = source_path.relative_to(
                    upstream_root
                ).as_posix()
            except ValueError as exc:
                raise OccludedAmodalIndexError(
                    "source artifact escapes upstream root"
                ) from exc
            consumed = pair_consumed_by_path.get(consumed_relative)
            if consumed is None:
                raise OccludedAmodalIndexError(
                    "source artifact is absent from consumed source inventory"
                )
            return {
                "path": relative,
                "size_bytes": consumed["size_bytes"],
                "sha256": consumed["sha256"],
            }

        artifacts = {
            "condition": _artifact_reference(
                roots["geometry"], candidate["condition_artifact"], "geometry"
            ),
            "latent": _artifact_reference(
                roots["latent"], candidate["latent_artifact"], "latent"
            ),
            "scene_instance": _artifact_reference(
                roots["source"],
                source_artifact_identity(candidate["scene_instance_path"]),
                "source",
            ),
            "scene_rgb": _artifact_reference(
                roots["source"],
                source_artifact_identity(candidate["scene_rgb_path"]),
                "source",
            ),
        }
        for kind in ("scene_instance", "scene_rgb"):
            reference = artifacts[kind]
            source_path = (roots["source"] / reference["path"]).resolve(strict=True)
            consumed_relative = source_path.relative_to(upstream_root).as_posix()
            consumed = pair_consumed_by_path.get(consumed_relative)
            if consumed is None or (
                consumed["size_bytes"] != reference["size_bytes"]
                or consumed["sha256"] != reference["sha256"]
            ):
                raise OccludedAmodalIndexError(
                    f"{kind} is not bound to the consumed source snapshot"
                )
        records.append(
            {
                "schema_version": OCCLUDED_AMODAL_RECORD_SCHEMA,
                "pair_key": pair_key,
                "scene_id": scene_id,
                "object_id": object_id,
                "view_index": view_index,
                "target_instance_id": candidate["target_instance_id"],
                "instance_inventory": candidate["instance_inventory"],
                "void_ids": candidate["void_ids"],
                "artifacts": artifacts,
            }
        )
    records.sort(key=lambda value: value["pair_key"].encode("utf-8"))
    records_payload = b"".join(_canonical_line(value) for value in records)
    pair_digest = hashlib.sha256()
    for record in records:
        pair_digest.update(record["pair_key"].encode("utf-8"))
        pair_digest.update(b"\n")

    inventory_by_identity = {}
    for record in records:
        for kind, reference in record["artifacts"].items():
            row = {"kind": kind, **reference}
            identity = (
                reference["root"],
                reference["path"],
                kind,
            )
            previous = inventory_by_identity.setdefault(identity, row)
            if previous != row:
                raise OccludedAmodalIndexError("shared artifact identity drift")
    inventory = sorted(
        inventory_by_identity.values(),
        key=lambda value: (
            value["root"].encode("utf-8"),
            value["path"].encode("utf-8"),
            value["kind"],
        ),
    )
    inventory_payload = b"".join(_canonical_line(value) for value in inventory)
    if b"alpha" in inventory_payload.lower() or b"amodal" in inventory_payload.lower():
        raise OccludedAmodalIndexError(
            "primary inventory is tainted by an alpha/amodal path"
        )
    upstream_inventory = sorted(
        upstream_inventory_by_path.values(),
        key=lambda value: value["path"].encode("utf-8"),
    )
    upstream_inventory_payload = b"".join(
        _canonical_line(value) for value in upstream_inventory
    )

    manifest = {
        "schema_version": OCCLUDED_AMODAL_INDEX_SCHEMA,
        "complete": True,
        "payload_audit_complete": True,
        "split": "train",
        "family": OCCLUDED_AMODAL_CONTRACT_VERSION,
        "contract_identity": occluded_amodal_contract_identity(),
        "spatial_control": {
            "occlusion_null_capability": "masked_null_mix_v2",
            "supported_feature_modes": ["masked_null_mix", "off"],
            "use_rayfill": True,
            "depth_feature_modes": ["embedding", "off"],
        },
        "dino_identity": occluded_amodal_local_dino_runtime_identity(),
        "artifact_roots": root_descriptors,
        "records_filename": "records.jsonl",
        "record_count": len(records),
        "records_sha256": hashlib.sha256(records_payload).hexdigest(),
        "ordered_pair_key_sha256": pair_digest.hexdigest(),
        "primary_source_inventory_filename": (
            "primary_source_inventory_v1.jsonl"
        ),
        "primary_source_inventory_sha256": hashlib.sha256(
            inventory_payload
        ).hexdigest(),
        "primary_artifact_kinds": list(PRIMARY_ARTIFACT_KINDS),
        "upstream_source_root": str(upstream_root),
        "upstream_source_inventory_filename": (
            "upstream_source_inventory_v1.jsonl"
        ),
        "upstream_source_inventory_sha256": hashlib.sha256(
            upstream_inventory_payload
        ).hexdigest(),
        "geometry_contract": {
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
        },
        "latent_contract": {
            "dtype": "float32",
            "shape": [8, 16, 16, 16],
            "source_geometry": "same-visible-derived-r16-v1",
        },
    }
    manifest_payload = _canonical_json(manifest) + b"\n"
    expected_payloads = {
        "records.jsonl": records_payload,
        "primary_source_inventory_v1.jsonl": inventory_payload,
        "upstream_source_inventory_v1.jsonl": upstream_inventory_payload,
        "manifest.json": manifest_payload,
    }
    estimated_bytes = (
        len(records_payload)
        + len(inventory_payload)
        + len(upstream_inventory_payload)
        + len(manifest_payload)
    )
    ensure_min_free_space(
        output,
        estimated_write_bytes=estimated_bytes,
        min_free_space_gib=min_free_space_gib,
    )
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.stage-", dir=parent))
    try:
        _invoke_failure_hook(failure_injector, "stage_created")
        if stage.stat().st_dev != parent.stat().st_dev:
            raise OccludedAmodalIndexError("staging and destination devices differ")
        _write_fsync(stage / "records.jsonl", records_payload)
        _invoke_failure_hook(failure_injector, "records_fsynced")
        _write_fsync(
            stage / "primary_source_inventory_v1.jsonl", inventory_payload
        )
        _invoke_failure_hook(failure_injector, "primary_inventory_fsynced")
        _write_fsync(
            stage / "upstream_source_inventory_v1.jsonl",
            upstream_inventory_payload,
        )
        _invoke_failure_hook(failure_injector, "upstream_inventory_fsynced")
        _write_fsync(stage / "manifest.json", manifest_payload)
        _invoke_failure_hook(failure_injector, "manifest_fsynced")

        manifest_sha = hashlib.sha256(manifest_payload).hexdigest()
        stage_identity = _stable_exact_index_root(
            stage,
            expected_payloads,
            manifest_sha256=manifest_sha,
        )
        _invoke_failure_hook(failure_injector, "stage_replayed")
        ensure_min_free_space(
            output,
            estimated_write_bytes=estimated_bytes,
            min_free_space_gib=min_free_space_gib,
        )
        _fsync_tree(stage)
        _invoke_failure_hook(failure_injector, "tree_fsynced")
        _invoke_failure_hook(failure_injector, "before_rename")
        try:
            rename_noreplace(stage, output)
        except FileExistsError:
            try:
                _stable_exact_index_root(
                    output,
                    expected_payloads,
                    manifest_sha256=manifest_sha,
                )
            except BaseException as exc:
                raise OccludedAmodalIndexError(
                    "destination exists with another identity"
                ) from exc
            shutil.rmtree(stage)
            _invoke_failure_hook(failure_injector, "existing_final_reused")
            return output
        _invoke_failure_hook(failure_injector, "after_rename")
        fsync_directory(parent)
        _invoke_failure_hook(failure_injector, "parent_fsynced")
        final_identity = _stable_exact_index_root(
            output,
            expected_payloads,
            manifest_sha256=manifest_sha,
        )
        if final_identity != stage_identity:
            raise OccludedAmodalIndexError(
                "published index inode/digest identity changed across rename"
            )
        _invoke_failure_hook(failure_injector, "final_reopened")
        return output
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


__all__ = [
    "OccludedAmodalIndexError",
    "seal_occluded_amodal_training_index",
]
