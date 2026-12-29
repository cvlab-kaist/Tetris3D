"""Atomic trusted-v3 artifact references and root-last publication."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import time
from typing import Any, BinaryIO

from ..inference.atomic_io import fsync_directory, rename_noreplace
from .contract import (
    BEHAVIOR,
    REPOSITORY_ROOT,
    TrustedV3ContractError,
    artifact_ref_identity,
    require_free_space,
)
from .path_io import ensure_real_directory, read_secure_regular_file


ARTIFACT_CONTEXT = BEHAVIOR["artifact_ref_identity_r5"]["context_codes"]


def artifact_ref(
    path: str | Path,
    *,
    relative_path: str,
    row_count: int,
    context: str,
) -> dict[str, Any]:
    target = Path(path)
    snapshot = read_secure_regular_file(target, allow_empty=True)
    if context not in ARTIFACT_CONTEXT:
        raise TrustedV3ContractError(f"unknown artifact-ref context: {context}")
    value = {
        "relative_path": relative_path,
        "size_bytes": int(snapshot.size_bytes),
        "sha256": snapshot.sha256,
        "row_count": int(row_count),
    }
    value["identity_sha256"] = artifact_ref_identity(value, context=context)
    return value


def source_closure_refs() -> dict[str, dict[str, Any]]:
    task = REPOSITORY_ROOT / (
        "datasets/legacy-slat-spec"
    )
    v1_root = Path(
        "datasets/3d-front/slat_occluded_amodal_join_v1"
    )
    paths = {
        "conditionwise_source_manifest": (
            task / "105_CONDITIONWISE_CFG_SOURCE_MANIFEST_R6.json",
            "datasets/legacy-slat-spec/"
            "105_CONDITIONWISE_CFG_SOURCE_MANIFEST_R6.json",
            0,
            "source_closure_conditionwise_source_manifest",
        ),
        "legacy_source_closure": (
            task / "106_TRUSTED_V3_LEGACY_SOURCE_CLOSURE_R3.json",
            "datasets/legacy-slat-spec/"
            "106_TRUSTED_V3_LEGACY_SOURCE_CLOSURE_R3.json",
            204,
            "source_closure_legacy_source_closure",
        ),
        "artifact_schema": (
            task / "120_TRUSTED_V3_ARTIFACT_SCHEMA_R6.json",
            "datasets/legacy-slat-spec/"
            "120_TRUSTED_V3_ARTIFACT_SCHEMA_R6.json",
            30,
            "source_closure_artifact_schema",
        ),
        "behavior": (
            task / "121_TRUSTED_SAMPLE_AUDIT_FALLBACK_BEHAVIOR_R6.json",
            "datasets/legacy-slat-spec/"
            "121_TRUSTED_SAMPLE_AUDIT_FALLBACK_BEHAVIOR_R6.json",
            0,
            "source_closure_behavior",
        ),
        "v1_join_manifest": (
            v1_root / "manifest.json",
            "slat_occluded_amodal_join_v1/manifest.json",
            1,
            "source_closure_v1_join_manifest",
        ),
        "v1_join_rows": (
            v1_root / "rows.ndjson",
            "slat_occluded_amodal_join_v1/rows.ndjson",
            120_624,
            "source_closure_v1_join_rows",
        ),
    }
    return {
        name: artifact_ref(
            path,
            relative_path=relative,
            row_count=count,
            context=context,
        )
        for name, (path, relative, count, context) in paths.items()
    }


class AtomicPublication:
    """Create one same-filesystem staging directory and commit it once."""

    def __init__(self, destination: str | Path) -> None:
        requested = Path(destination)
        if not requested.is_absolute():
            raise TrustedV3ContractError("publication destination must be absolute")
        parent = ensure_real_directory(requested.parent)
        self.destination = parent / requested.name
        if self.destination.exists() or self.destination.is_symlink():
            raise TrustedV3ContractError("publication destination already exists")
        require_free_space(self.destination)
        run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        self.staging = self.destination.parent / (
            f"{self.destination.name}.staging.{run_id}"
        )
        self.staging.mkdir(parents=False, exist_ok=False)
        self._committed = False

    def path(self, relative_path: str) -> Path:
        relative = PurePosixPath(relative_path)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise TrustedV3ContractError("publication relative path is unsafe")
        candidate = self.staging.joinpath(*relative.parts)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        ensure_real_directory(candidate.parent)
        return candidate

    def open_binary(self, relative_path: str) -> BinaryIO:
        require_free_space(self.staging)
        return self.path(relative_path).open("xb")

    @staticmethod
    def seal_file(handle: BinaryIO) -> None:
        handle.flush()
        os.fsync(handle.fileno())

    def commit(self) -> Path:
        require_free_space(self.staging)
        for directory, _, _ in os.walk(self.staging, topdown=False):
            fsync_directory(directory)
        rename_noreplace(self.staging, self.destination)
        fsync_directory(self.destination.parent)
        self._committed = True
        ensure_real_directory(self.destination)
        return self.destination

    def __enter__(self) -> "AtomicPublication":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc is not None and self.staging.exists():
            marker = self.staging / "INTERRUPTED.txt"
            if not marker.exists():
                marker.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")


__all__ = [
    "ARTIFACT_CONTEXT",
    "AtomicPublication",
    "artifact_ref",
    "source_closure_refs",
]
