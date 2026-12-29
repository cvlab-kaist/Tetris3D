"""Root-confined paths, content-addressed keys, and collision-safe cache writes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.storage_guard import StorageReservationManager

from .contracts import (
    ObjectLevelPreprocessError,
    canonical_metadata_identity,
    require_sha256,
    sha256_bytes,
)


_CONTENT_CACHE_RESERVATIONS = StorageReservationManager()


def scene_view_locator_hash(
    *,
    dataset_id: str,
    scene_id: str,
    view_id: str,
    schema_version: str,
) -> str:
    """Return the canonical logical locator for one scene/view."""
    fields = {
        "dataset_id": dataset_id,
        "scene_id": scene_id,
        "view_id": view_id,
        "schema_version": schema_version,
    }
    if any(not isinstance(value, str) or not value for value in fields.values()):
        raise ObjectLevelPreprocessError("scene locator fields must be non-empty")
    return canonical_metadata_identity(fields)


def logical_key_hash(
    *,
    dataset_id: str,
    scene_id: str,
    view_id: str,
    target_id: str | int,
    schema_version: str,
) -> str:
    """Return the canonical object work-item locator."""
    if isinstance(target_id, bool) or not isinstance(target_id, (str, int)):
        raise ObjectLevelPreprocessError("target_id must be string or integer")
    return canonical_metadata_identity(
        {
            "dataset_id": dataset_id,
            "scene_id": scene_id,
            "view_id": view_id,
            "target_id": target_id,
            "schema_version": schema_version,
        }
    )


def scene_cache_key(
    *,
    raw_rgb_sha256: str,
    processed_rgb_sha256: str,
    camera_view_sha256: str,
    canvas_policy: Mapping[str, Any],
    dino_identity: Mapping[str, Any],
    tensor_spec: Mapping[str, Any],
    schema_version: str,
) -> str:
    """Bind scene pixels, camera/canvas, DINO, and tensor convention to a key."""
    for label, value in (
        ("raw RGB", raw_rgb_sha256),
        ("processed RGB", processed_rgb_sha256),
        ("camera/view", camera_view_sha256),
    ):
        require_sha256(value, label=label)
    identity = {
        "raw_rgb_sha256": raw_rgb_sha256,
        "processed_rgb_sha256": processed_rgb_sha256,
        "camera_view_sha256": camera_view_sha256,
        "canvas_policy": dict(canvas_policy),
        "dino_identity": dict(dino_identity),
        "tensor_spec": dict(tensor_spec),
        "schema_version": schema_version,
    }
    return canonical_metadata_identity(identity)


def _reject_symlink_components(path: Path, *, stop_at: Path | None = None) -> None:
    current = path
    components: list[Path] = []
    while True:
        components.append(current)
        if current == current.parent or (stop_at is not None and current == stop_at):
            break
        current = current.parent
    for component in reversed(components):
        if component.exists() and component.is_symlink():
            raise ObjectLevelPreprocessError(
                f"symlink path component is forbidden: {component}"
            )


def root_confined_path(root: str | Path, relative: str) -> Path:
    """Resolve a relative locator while rejecting traversal and symlinks."""
    if not isinstance(relative, str) or not relative:
        raise ObjectLevelPreprocessError("relative path must be non-empty")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ObjectLevelPreprocessError("path must be normalized and root-relative")
    root_path = Path(root).expanduser()
    _reject_symlink_components(root_path)
    root_resolved = root_path.resolve()
    candidate = root_resolved.joinpath(*pure.parts)
    _reject_symlink_components(candidate, stop_at=root_resolved)
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ObjectLevelPreprocessError("path escapes its artifact root") from exc
    return resolved


def read_verified_snapshot(
    root: str | Path,
    *,
    relative: str,
    expected_sha256: str,
) -> bytes:
    """Hash and return the same byte snapshot that downstream code must decode."""
    require_sha256(expected_sha256, label="expected artifact")
    path = root_confined_path(root, relative)
    if not path.is_file() or path.is_symlink():
        raise ObjectLevelPreprocessError("artifact is missing or is not a regular file")
    payload = path.read_bytes()
    if sha256_bytes(payload) != expected_sha256:
        raise ObjectLevelPreprocessError("artifact byte digest mismatch")
    return payload


def publish_content_addressed_bytes(
    root: str | Path,
    *,
    key_sha256: str,
    payload: bytes,
    suffix: str = ".bin",
    reservation_manager: StorageReservationManager | None = None,
    min_free_space_gib: float = 20.0,
) -> Path:
    """Create one immutable cache entry; identical races are idempotent."""
    require_sha256(key_sha256, label="cache key")
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
        raise ObjectLevelPreprocessError("cache suffix must be one filename suffix")
    root_path = Path(root).expanduser()
    _reject_symlink_components(root_path)
    destination = root_path / f"{key_sha256}{suffix}"
    manager = reservation_manager or _CONTENT_CACHE_RESERVATIONS
    reservation = manager.reserve(
        destination,
        max(len(payload), 1),
        min_free_space_gib=min_free_space_gib,
    )
    temporary: Path | None = None
    try:
        root_path.mkdir(parents=True, exist_ok=True)
        if root_path.is_symlink():
            raise ObjectLevelPreprocessError("cache root symlink is forbidden")
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_file():
                raise ObjectLevelPreprocessError("cache target is not a regular file")
            if destination.read_bytes() != payload:
                raise ObjectLevelPreprocessError(
                    "same cache key resolved to different bytes; old bytes preserved"
                )
            return destination
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{key_sha256}.",
            suffix=".stage",
            dir=root_path,
        )
        temporary = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != payload:
                raise ObjectLevelPreprocessError(
                    "concurrent cache key collision; existing bytes preserved"
                )
        return destination
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        reservation.release()


def estimate_payload_bytes(payloads: Mapping[str, bytes]) -> int:
    """Conservatively estimate a small transaction from already-built bytes."""
    if any(not isinstance(value, bytes) for value in payloads.values()):
        raise TypeError("all estimated payloads must be bytes")
    return max(sum(len(value) for value in payloads.values()) + 1024 ** 2, 1)
