"""Whole-root crash-safe publication for occluded-amodal training data."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any, Callable, Mapping

from pixal3d.inference.atomic_io import (
    fsync_directory,
    read_stable_regular_file,
    rename_noreplace,
)
from pixal3d.utils.storage_guard import ensure_min_free_space

from .materialize import (
    CONSUMED_SOURCE_ROW_KEYS,
    consumed_source_inventory_sha256,
)


PRIMARY_COMPLETION_SCHEMA = "occluded-amodal-primary-root-completion-v1"
PRIMARY_COMPLETION_FILENAME = "primary_completion.json"
PRIMARY_TOP_LEVEL_ENTRIES = (
    "candidates.jsonl",
    "geometry",
    "index",
    "latent",
    "preflight_receipt.json",
    "primary_completion.json",
    "primary_disposition.json",
    "runtime_identity.json",
    "run_identity.json",
    "source_identity.json",
)


class OccludedAmodalPrimaryPublicationError(RuntimeError):
    """Stable failure for an incomplete or colliding primary root."""


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _invoke(hook: Callable[[str], None] | None, boundary: str) -> None:
    if hook is not None:
        hook(boundary)


def _fsync_tree(root: Path) -> None:
    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix().encode("utf-8"),
    )
    for path in files:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for directory in [*directories, root]:
        fsync_directory(directory)


def _payload_inventory(root: Path) -> list[dict[str, Any]]:
    for path in root.rglob("*"):
        if path.is_symlink():
            raise OccludedAmodalPrimaryPublicationError(
                "primary root contains a symlink"
            )
    rows = []
    for path in sorted(
        (
            value
            for value in root.rglob("*")
            if value.is_file() and value.name != PRIMARY_COMPLETION_FILENAME
        ),
        key=lambda value: value.relative_to(root).as_posix().encode("utf-8"),
    ):
        relative = path.relative_to(root).as_posix()
        cursor = root
        for part in Path(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise OccludedAmodalPrimaryPublicationError(
                    "primary root contains a symlink"
                )
        snapshot = read_stable_regular_file(path)
        rows.append(
            {
                "path": relative,
                "size_bytes": snapshot.size_bytes,
                "sha256": snapshot.sha256,
            }
        )
    return rows


def _directory_inventory(root: Path) -> list[str]:
    for path in root.rglob("*"):
        if path.is_symlink():
            raise OccludedAmodalPrimaryPublicationError(
                "primary root contains a symlink"
            )
    directories = []
    for path in sorted(
        (value for value in root.rglob("*") if value.is_dir()),
        key=lambda value: value.relative_to(root).as_posix().encode("utf-8"),
    ):
        relative = path.relative_to(root).as_posix()
        cursor = root
        for part in Path(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise OccludedAmodalPrimaryPublicationError(
                    "primary root contains a symlink directory"
                )
        directories.append(relative)
    return directories


def _directory_state(root: Path) -> list[dict[str, Any]]:
    """Capture directory metadata so transient add/remove races are visible."""
    result = []
    paths = [root, *(value for value in root.rglob("*") if value.is_dir())]
    for path in sorted(
        paths,
        key=lambda value: (
            b"" if value == root else value.relative_to(root).as_posix().encode(
                "utf-8"
            )
        ),
    ):
        if path.is_symlink():
            raise OccludedAmodalPrimaryPublicationError(
                "primary root contains a symlink directory"
            )
        metadata = os.lstat(path)
        result.append(
            {
                "path": "." if path == root else path.relative_to(root).as_posix(),
                "device": int(metadata.st_dev),
                "inode": int(metadata.st_ino),
                "mode": int(metadata.st_mode),
                "nlink": int(metadata.st_nlink),
                "mtime_ns": int(metadata.st_mtime_ns),
                "ctime_ns": int(metadata.st_ctime_ns),
            }
        )
    return result


def _inventory_aggregate(rows: list[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(_canonical_json(dict(row)))
    return digest.hexdigest()


def _identity_self_sha256(value: Mapping[str, Any]) -> str | None:
    """Recompute an identity object's declared hash without its hash field."""
    declared = value.get("identity_sha256")
    if not isinstance(declared, str):
        return None
    payload = dict(value)
    payload.pop("identity_sha256", None)
    actual = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return actual if actual == declared else None


def _validate_disposition_source_inventories(
    root: Path,
) -> dict[str, dict[str, Any]]:
    """Reopen accepted and rejected raw sources sealed by dispositions."""
    try:
        disposition = json.loads(
            read_stable_regular_file(
                root / "primary_disposition.json"
            ).payload.decode("utf-8")
        )
        run_identity = json.loads(
            read_stable_regular_file(
                root / "run_identity.json"
            ).payload.decode("utf-8")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalPrimaryPublicationError(
            "primary disposition/run identity cannot be decoded"
        ) from exc
    rows = disposition.get("rows") if isinstance(disposition, Mapping) else None
    if (
        disposition.get("schema_version")
        != "occluded-amodal-primary-disposition-v1"
        or not isinstance(rows, list)
        or any(not isinstance(row, Mapping) for row in rows)
        or disposition.get("requested") != len(rows)
        or disposition.get("accepted")
        != sum(row.get("status") == "accepted" for row in rows)
        or disposition.get("rejected")
        != sum(row.get("status") == "rejected" for row in rows)
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "primary disposition count/schema mismatch"
        )
    dataset_value = run_identity.get("dataset_root")
    upstream_value = run_identity.get("upstream_source_root")
    if not isinstance(dataset_value, str) or not isinstance(upstream_value, str):
        raise OccludedAmodalPrimaryPublicationError(
            "run identity source roots are invalid"
        )
    dataset_root = Path(dataset_value).resolve(strict=True)
    upstream_root = Path(upstream_value).resolve(strict=True)
    try:
        dataset_root.relative_to(upstream_root)
    except ValueError as exc:
        raise OccludedAmodalPrimaryPublicationError(
            "dataset root escapes declared upstream source root"
        ) from exc
    reopened: dict[str, dict[str, Any]] = {}
    seen_pairs = set()
    for row in rows:
        if not isinstance(row, Mapping) or row.get("status") not in {
            "accepted",
            "rejected",
        }:
            raise OccludedAmodalPrimaryPublicationError(
                "primary disposition row schema mismatch"
            )
        pair_key = row.get("pair_key")
        if not isinstance(pair_key, str) or not pair_key or pair_key in seen_pairs:
            raise OccludedAmodalPrimaryPublicationError(
                "primary disposition pair key is invalid or duplicated"
            )
        seen_pairs.add(pair_key)
        source = row.get("receipt") if row["status"] == "accepted" else row
        inventory = source.get("consumed_source_inventory")
        declared_sha = source.get("consumed_source_inventory_sha256")
        if (
            not isinstance(inventory, list)
            or not inventory
            or consumed_source_inventory_sha256(inventory) != declared_sha
        ):
            raise OccludedAmodalPrimaryPublicationError(
                "disposition source inventory identity mismatch"
            )
        for declared in inventory:
            if (
                not isinstance(declared, Mapping)
                or tuple(sorted(declared)) != CONSUMED_SOURCE_ROW_KEYS
            ):
                raise OccludedAmodalPrimaryPublicationError(
                    "disposition source row schema mismatch"
                )
            relative = declared["path"]
            if (
                not isinstance(relative, str)
                or not relative
                or Path(relative).is_absolute()
                or any(part in {"", ".", ".."} for part in Path(relative).parts)
                or "\\" in relative
            ):
                raise OccludedAmodalPrimaryPublicationError(
                    "disposition source path is unsafe"
                )
            cursor = upstream_root
            for part in Path(relative).parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    raise OccludedAmodalPrimaryPublicationError(
                        "disposition source path contains a symlink"
                    )
            path = (upstream_root / relative).resolve(strict=True)
            try:
                path.relative_to(upstream_root)
            except ValueError as exc:
                raise OccludedAmodalPrimaryPublicationError(
                    "disposition source escapes upstream root"
                ) from exc
            snapshot = read_stable_regular_file(path)
            actual = {
                "device": snapshot.device,
                "inode": snapshot.inode,
                "mtime_ns": snapshot.mtime_ns,
                "path": relative,
                "sha256": snapshot.sha256,
                "size_bytes": snapshot.size_bytes,
            }
            if dict(declared) != actual:
                raise OccludedAmodalPrimaryPublicationError(
                    "disposition source changed after pair decision"
                )
            previous = reopened.setdefault(relative, actual)
            if previous != actual:
                raise OccludedAmodalPrimaryPublicationError(
                    "shared disposition source identity differs"
                )
    return reopened


def write_primary_completion_manifest(
    stage: str | Path,
    *,
    run_identity_sha256: str,
    preflight_receipt_sha256: str,
    source_code_aggregate_sha256: str,
    runtime_identity_sha256: str,
) -> dict[str, Any]:
    """Write the completion manifest last inside a unique owned stage."""
    root = Path(stage)
    completion = root / PRIMARY_COMPLETION_FILENAME
    if completion.exists() or completion.is_symlink():
        raise OccludedAmodalPrimaryPublicationError(
            "primary completion already exists in staging"
        )
    rows = _payload_inventory(root)
    directories = _directory_inventory(root)
    manifest = {
        "schema_version": PRIMARY_COMPLETION_SCHEMA,
        "complete": True,
        "publication_policy": "whole-root-manifest-last-noreplace-v1",
        "run_identity_sha256": run_identity_sha256,
        "preflight_receipt_sha256": preflight_receipt_sha256,
        "source_code_aggregate_sha256": source_code_aggregate_sha256,
        "runtime_identity_sha256": runtime_identity_sha256,
        "payload_file_count": len(rows),
        "payload_directory_count": len(directories),
        "payload_inventory_aggregate_sha256": _inventory_aggregate(rows),
        "payload_inventory": rows,
        "payload_directories": directories,
    }
    payload = _canonical_json(manifest)
    with completion.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return manifest


def validate_primary_root(
    root: str | Path,
    *,
    expected_run_identity_sha256: str | None = None,
) -> dict[str, Any]:
    """Stable-reopen an exact final root and every payload in its manifest."""
    path = Path(root)
    try:
        root_before = os.lstat(path)
    except OSError as exc:
        raise OccludedAmodalPrimaryPublicationError(
            "primary root is missing"
        ) from exc
    if stat.S_ISLNK(root_before.st_mode) or not stat.S_ISDIR(root_before.st_mode):
        raise OccludedAmodalPrimaryPublicationError(
            "primary root must be a non-symlink directory"
        )
    top_level = sorted(value.name for value in path.iterdir())
    if top_level != sorted(PRIMARY_TOP_LEVEL_ENTRIES):
        raise OccludedAmodalPrimaryPublicationError(
            "primary root top-level entry set is not exact"
        )
    completion_snapshot = read_stable_regular_file(
        path / PRIMARY_COMPLETION_FILENAME
    )
    try:
        manifest = json.loads(completion_snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalPrimaryPublicationError(
            "primary completion cannot be decoded"
        ) from exc
    if (
        not isinstance(manifest, Mapping)
        or _canonical_json(manifest) != completion_snapshot.payload
        or manifest.get("schema_version") != PRIMARY_COMPLETION_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("publication_policy")
        != "whole-root-manifest-last-noreplace-v1"
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "primary completion schema is invalid"
        )
    if (
        expected_run_identity_sha256 is not None
        and manifest.get("run_identity_sha256")
        != expected_run_identity_sha256
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "existing primary root belongs to another run identity"
        )
    rows = manifest.get("payload_inventory")
    directories = manifest.get("payload_directories")
    if not isinstance(rows, list) or any(
        not isinstance(row, Mapping)
        or set(row) != {"path", "size_bytes", "sha256"}
        for row in rows
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "primary payload inventory schema is invalid"
        )
    if not isinstance(directories, list) or any(
        not isinstance(relative, str) or not relative
        for relative in directories
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "primary directory inventory schema is invalid"
        )
    actual = _payload_inventory(path)
    actual_directories = _directory_inventory(path)
    directory_state_before = _directory_state(path)
    if (
        actual != rows
        or actual_directories != directories
        or len(actual) != manifest.get("payload_file_count")
        or len(actual_directories) != manifest.get("payload_directory_count")
        or _inventory_aggregate(actual)
        != manifest.get("payload_inventory_aggregate_sha256")
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "primary root payload inventory drifted"
        )
    joins = {
        "run_identity_sha256": "run_identity.json",
        "preflight_receipt_sha256": "preflight_receipt.json",
    }
    by_path = {row["path"]: row for row in actual}
    for manifest_field, relative in joins.items():
        row = by_path.get(relative)
        if row is None or row["sha256"] != manifest.get(manifest_field):
            raise OccludedAmodalPrimaryPublicationError(
                f"primary completion join failed: {manifest_field}"
            )
    try:
        source_identity = json.loads(
            (path / "source_identity.json").read_text(encoding="utf-8")
        )
        runtime_identity = json.loads(
            (path / "runtime_identity.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OccludedAmodalPrimaryPublicationError(
            "source/runtime identity cannot be decoded"
        ) from exc
    if (
        not isinstance(source_identity, Mapping)
        or _identity_self_sha256(source_identity) is None
        or source_identity.get("aggregate_sha256")
        != manifest.get("source_code_aggregate_sha256")
        or not isinstance(runtime_identity, Mapping)
        or _identity_self_sha256(runtime_identity) is None
        or runtime_identity.get("identity_sha256")
        != manifest.get("runtime_identity_sha256")
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "source/runtime completion join failed"
        )

    disposition_sources_before = _validate_disposition_source_inventories(path)

    from pixal3d.datasets.occluded_amodal_spatial_control import (
        OccludedAmodalSpatialControlDataset,
    )

    index_manifest = read_stable_regular_file(path / "index/manifest.json")
    dataset = OccludedAmodalSpatialControlDataset(
        path / "index",
        expected_manifest_sha256=index_manifest.sha256,
        occlusion_feature_mode="masked_null_mix",
    )
    for dataset_index in range(len(dataset)):
        dataset[dataset_index]
    top_level_after = sorted(value.name for value in path.iterdir())
    actual_after = _payload_inventory(path)
    actual_directories_after = _directory_inventory(path)
    disposition_sources_after = _validate_disposition_source_inventories(path)
    directory_state_after = _directory_state(path)
    root_after = os.lstat(path)
    if (
        top_level_after != top_level
        or actual_after != actual
        or actual_directories_after != actual_directories
        or disposition_sources_after != disposition_sources_before
        or directory_state_after != directory_state_before
        or (
            root_before.st_dev,
            root_before.st_ino,
            root_before.st_mode,
            root_before.st_nlink,
            root_before.st_mtime_ns,
            root_before.st_ctime_ns,
        )
        != (
            root_after.st_dev,
            root_after.st_ino,
            root_after.st_mode,
            root_after.st_nlink,
            root_after.st_mtime_ns,
            root_after.st_ctime_ns,
        )
    ):
        raise OccludedAmodalPrimaryPublicationError(
            "primary root changed during validation"
        )
    return dict(manifest)


def commit_primary_stage(
    stage: str | Path,
    destination: str | Path,
    *,
    expected_run_identity_sha256: str,
    min_free_space_gib: float = 20.0,
    failure_injector: Callable[[str], None] | None = None,
) -> tuple[Path, str]:
    """Fsync, no-replace rename, parent-fsync, and reopen one whole root."""
    source = Path(stage)
    output = Path(os.path.abspath(Path(destination).expanduser()))
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink() or source.is_symlink():
        raise OccludedAmodalPrimaryPublicationError(
            "primary stage/parent cannot be symlinks"
        )
    parent = parent.resolve(strict=True)
    output = parent / output.name
    source = source.resolve(strict=True)
    if source.parent != parent or source.stat().st_dev != parent.stat().st_dev:
        raise OccludedAmodalPrimaryPublicationError(
            "primary stage must be unique and on the destination filesystem"
        )
    stage_identity = validate_primary_root(
        source,
        expected_run_identity_sha256=expected_run_identity_sha256,
    )
    _invoke(failure_injector, "primary_stage_validated")
    ensure_min_free_space(output, min_free_space_gib=min_free_space_gib)
    _fsync_tree(source)
    _invoke(failure_injector, "primary_tree_fsynced")
    _invoke(failure_injector, "primary_before_rename")
    try:
        rename_noreplace(source, output)
    except FileExistsError:
        existing = validate_primary_root(
            output,
            expected_run_identity_sha256=expected_run_identity_sha256,
        )
        if existing != stage_identity:
            raise OccludedAmodalPrimaryPublicationError(
                "primary destination exists with another identity"
            )
        shutil.rmtree(source)
        return output, "existing-final-reused"
    _invoke(failure_injector, "primary_after_rename")
    fsync_directory(parent)
    _invoke(failure_injector, "primary_parent_fsynced")
    final_identity = validate_primary_root(
        output,
        expected_run_identity_sha256=expected_run_identity_sha256,
    )
    if final_identity != stage_identity:
        raise OccludedAmodalPrimaryPublicationError(
            "primary identity changed across atomic rename"
        )
    _invoke(failure_injector, "primary_final_reopened")
    return output, "published"


__all__ = [
    "OccludedAmodalPrimaryPublicationError",
    "PRIMARY_COMPLETION_FILENAME",
    "PRIMARY_COMPLETION_SCHEMA",
    "PRIMARY_TOP_LEVEL_ENTRIES",
    "commit_primary_stage",
    "validate_primary_root",
    "write_primary_completion_manifest",
]
