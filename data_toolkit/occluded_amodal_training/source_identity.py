"""Immutable Python-source snapshot and runtime identity for materialization."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

from pixal3d.inference.atomic_io import (
    fsync_directory,
    read_stable_regular_file,
    rename_noreplace,
)


SOURCE_IDENTITY_SCHEMA = "occluded-amodal-python-source-set-v1"
RUNTIME_IDENTITY_SCHEMA = "occluded-amodal-materializer-runtime-v1"
SNAPSHOT_ENV_ROOT = "PIXAL3D_OCCLUDED_SNAPSHOT_ROOT"
SNAPSHOT_ENV_AGGREGATE = "PIXAL3D_OCCLUDED_SOURCE_AGGREGATE"

_ALLOWED_SOURCE_DIRECTORIES = ("pixal3d", "data_toolkit")
_ALLOWED_ROOT_FILES = (
    "scripts/bootstrap_occluded_amodal_materialization.py",
    "scripts/materialize_occluded_amodal_3dfront.py",
    "train.py",
    "scripts/export_occluded_amodal_r16_sanity.py",
    "scripts/materialize_occluded_amodal_training_config.py",
    "scripts/run_occluded_amodal_ss_inference_gpu0.py",
    "scripts/smoke_occluded_amodal_training_gpu0.py",
    "scripts/validate_occluded_amodal_dino_gpu0.py",
)


class OccludedAmodalSourceIdentityError(RuntimeError):
    """Stable source snapshot/runtime identity failure."""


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


def _allowed_python_paths(repository_root: Path) -> tuple[Path, ...]:
    paths = set()
    for relative in _ALLOWED_SOURCE_DIRECTORIES:
        directory = repository_root / relative
        if directory.is_symlink() or not directory.is_dir():
            raise OccludedAmodalSourceIdentityError(
                f"source allowlist directory is invalid: {relative}"
            )
        paths.update(directory.rglob("*.py"))
    for relative in _ALLOWED_ROOT_FILES:
        paths.add(repository_root / relative)
    result = []
    for path in sorted(
        paths,
        key=lambda value: value.relative_to(repository_root).as_posix().encode(
            "utf-8"
        ),
    ):
        relative = path.relative_to(repository_root)
        cursor = repository_root
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise OccludedAmodalSourceIdentityError(
                    f"source allowlist contains a symlink: {relative.as_posix()}"
                )
        if not path.is_file():
            raise OccludedAmodalSourceIdentityError(
                f"source allowlist file is missing: {relative.as_posix()}"
            )
        result.append(path)
    return tuple(result)


def compute_occluded_amodal_source_identity(
    repository_root: str | Path,
) -> dict[str, Any]:
    """Stable-read the allowlisted Python closure and compute its aggregate."""
    raw_root = Path(repository_root).expanduser()
    if raw_root.is_symlink() or not raw_root.is_dir():
        raise OccludedAmodalSourceIdentityError(
            "repository/source snapshot root must be a real directory"
        )
    root = raw_root.resolve(strict=True)
    rows = []
    aggregate = hashlib.sha256()
    for path in _allowed_python_paths(root):
        snapshot = read_stable_regular_file(path, allow_empty=True)
        row = {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
        }
        rows.append(row)
        aggregate.update(_canonical_json(row))
    value = {
        "schema_version": SOURCE_IDENTITY_SCHEMA,
        "allowlist": {
            "directories": list(_ALLOWED_SOURCE_DIRECTORIES),
            "root_files": list(_ALLOWED_ROOT_FILES),
            "suffix": ".py",
        },
        "file_count": len(rows),
        "aggregate_sha256": aggregate.hexdigest(),
        "files": rows,
    }
    value["identity_sha256"] = hashlib.sha256(_canonical_json(value)).hexdigest()
    return value


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def current_occluded_amodal_runtime_identity() -> dict[str, Any]:
    """Capture packages and CUDA/backend state used by the coordinator."""
    import numpy
    import torch

    value = {
        "schema_version": RUNTIME_IDENTITY_SCHEMA,
        "python": {
            "version": sys.version,
            "implementation": sys.implementation.name,
            "executable": str(Path(sys.executable).resolve(strict=True)),
        },
        "packages": {
            "numpy": str(numpy.__version__),
            "torch": str(torch.__version__),
            "transformers": _package_version("transformers"),
            "safetensors": _package_version("safetensors"),
            "pillow": _package_version("Pillow"),
        },
        "cuda": {
            "torch_compiled_cuda": str(torch.version.cuda),
            "available": bool(torch.cuda.is_available()),
            "visible_device_count": int(torch.cuda.device_count()),
            "cudnn_version": (
                int(torch.backends.cudnn.version())
                if torch.backends.cudnn.is_available()
                else None
            ),
        },
        "attention_backend": os.environ.get("ATTN_BACKEND", ""),
        "sparse_attention_backend": os.environ.get(
            "SPARSE_ATTN_BACKEND", ""
        ),
        "sparse_conv_backend": os.environ.get("SPARSE_CONV_BACKEND", ""),
    }
    value["identity_sha256"] = hashlib.sha256(_canonical_json(value)).hexdigest()
    return value


def create_occluded_amodal_source_snapshot(
    repository_root: str | Path,
    snapshot_parent: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Copy/fsync/read-only-publish the exact allowlisted Python source tree."""
    repository = Path(repository_root).expanduser().resolve(strict=True)
    identity = compute_occluded_amodal_source_identity(repository)
    parent = Path(snapshot_parent).expanduser()
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise OccludedAmodalSourceIdentityError(
            "source snapshot parent cannot be a symlink"
        )
    parent = parent.resolve(strict=True)
    destination = parent / identity["aggregate_sha256"]
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_dir():
            raise OccludedAmodalSourceIdentityError(
                "source snapshot destination collision"
            )
        existing = compute_occluded_amodal_source_identity(destination)
        manifest = read_stable_regular_file(
            destination / "source_snapshot_manifest.json"
        ).payload
        if existing != identity or manifest != _canonical_json(identity):
            raise OccludedAmodalSourceIdentityError(
                "existing source snapshot has another identity"
            )
        return destination, identity

    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.stage-", dir=parent)
    )
    try:
        for row in identity["files"]:
            source = repository / row["path"]
            target = stage / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            snapshot = read_stable_regular_file(source, allow_empty=True)
            if (
                snapshot.size_bytes != row["size_bytes"]
                or snapshot.sha256 != row["sha256"]
            ):
                raise OccludedAmodalSourceIdentityError(
                    f"source changed while snapshotting: {row['path']}"
                )
            with target.open("xb") as handle:
                handle.write(snapshot.payload)
                handle.flush()
                os.fsync(handle.fileno())
        manifest_path = stage / "source_snapshot_manifest.json"
        with manifest_path.open("xb") as handle:
            handle.write(_canonical_json(identity))
            handle.flush()
            os.fsync(handle.fileno())
        directories = sorted(
            (path for path in stage.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for directory in [*directories, stage]:
            fsync_directory(directory)
        rename_noreplace(stage, destination)
        fsync_directory(parent)
        if compute_occluded_amodal_source_identity(destination) != identity:
            raise OccludedAmodalSourceIdentityError(
                "published source snapshot failed reopen validation"
            )
        for path in destination.rglob("*"):
            if path.is_file():
                path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        for directory in sorted(
            (path for path in destination.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        ):
            directory.chmod(
                stat.S_IRUSR
                | stat.S_IXUSR
                | stat.S_IRGRP
                | stat.S_IXGRP
                | stat.S_IROTH
                | stat.S_IXOTH
            )
        destination.chmod(
            stat.S_IRUSR
            | stat.S_IXUSR
            | stat.S_IRGRP
            | stat.S_IXGRP
            | stat.S_IROTH
            | stat.S_IXOTH
        )
        return destination, identity
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def verify_running_from_occluded_amodal_snapshot(
    repository_root: str | Path,
) -> dict[str, Any]:
    """Fail if coordinator imports/executes anything outside its sealed root."""
    expected_root = os.environ.get(SNAPSHOT_ENV_ROOT)
    expected_aggregate = os.environ.get(SNAPSHOT_ENV_AGGREGATE)
    if not expected_root or not expected_aggregate:
        raise OccludedAmodalSourceIdentityError(
            "materializer must be launched through the source snapshot bootstrap"
        )
    root = Path(repository_root).resolve(strict=True)
    if root != Path(expected_root).resolve(strict=True):
        raise OccludedAmodalSourceIdentityError(
            "coordinator repository root differs from snapshot root"
        )
    identity = compute_occluded_amodal_source_identity(root)
    if identity["aggregate_sha256"] != expected_aggregate:
        raise OccludedAmodalSourceIdentityError(
            "executed source aggregate differs from bootstrap token"
        )
    module_names = (
        "data_toolkit.occluded_amodal_training.materialize",
        "data_toolkit.occluded_amodal_training.index",
        "data_toolkit.occluded_amodal_training.preflight",
        "data_toolkit.occluded_amodal_training.publication",
        "data_toolkit.occluded_amodal_training.source_identity",
        "pixal3d.datasets.occluded_amodal_spatial_control",
        "pixal3d.utils.occluded_amodal_conditioning",
        "pixal3d.utils.occluded_amodal_geometry",
    )
    for module_name in module_names:
        module = sys.modules.get(module_name)
        module_file = getattr(module, "__file__", None)
        if not module_file:
            raise OccludedAmodalSourceIdentityError(
                f"required executed module is not imported: {module_name}"
            )
        try:
            Path(module_file).resolve(strict=True).relative_to(root)
        except ValueError as exc:
            raise OccludedAmodalSourceIdentityError(
                f"stale live-repository import detected: {module_name}"
            ) from exc
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    expected_main = root / "scripts/materialize_occluded_amodal_3dfront.py"
    if not main_file or Path(main_file).resolve(strict=True) != expected_main:
        raise OccludedAmodalSourceIdentityError(
            "coordinator entry point was not executed from the sealed snapshot"
        )
    return identity


def validate_worker_identity_token(
    token: Mapping[str, Any],
    *,
    expected_source_aggregate: str,
    expected_runtime_identity: str,
) -> None:
    """Shared merge gate for current/future spawn-worker task receipts."""
    expected_keys = {
        "schema_version",
        "source_aggregate_sha256",
        "runtime_identity_sha256",
        "task_id",
    }
    if (
        not isinstance(token, Mapping)
        or set(token) != expected_keys
        or token.get("schema_version")
        != "occluded-amodal-worker-identity-token-v1"
        or token.get("source_aggregate_sha256") != expected_source_aggregate
        or token.get("runtime_identity_sha256") != expected_runtime_identity
        or not isinstance(token.get("task_id"), str)
        or not token.get("task_id")
    ):
        raise OccludedAmodalSourceIdentityError(
            "worker result identity differs from coordinator"
        )


__all__ = [
    "OccludedAmodalSourceIdentityError",
    "RUNTIME_IDENTITY_SCHEMA",
    "SNAPSHOT_ENV_AGGREGATE",
    "SNAPSHOT_ENV_ROOT",
    "SOURCE_IDENTITY_SCHEMA",
    "compute_occluded_amodal_source_identity",
    "create_occluded_amodal_source_snapshot",
    "current_occluded_amodal_runtime_identity",
    "validate_worker_identity_token",
    "verify_running_from_occluded_amodal_snapshot",
]
