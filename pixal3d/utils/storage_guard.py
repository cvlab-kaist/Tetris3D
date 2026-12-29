"""Shared free-space guards and reserved background-write coordination."""

from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import torch
import torch.distributed as dist


MIN_FREE_SPACE_GIB = 20.0
MIN_FREE_SPACE_BYTES = int(MIN_FREE_SPACE_GIB * 1024 ** 3)


class SpatialControlStorageError(RuntimeError):
    """Raised before a write that would cross the configured free-space floor."""


def _existing_ancestor(path: os.PathLike[str] | str) -> Path:
    candidate = Path(path).expanduser().resolve()
    existing = candidate
    while not existing.exists() and existing.parent != existing:
        existing = existing.parent
    return existing


def _filesystem_key(path: Path) -> tuple[str, int | str]:
    """Return a stable key shared by paths on the same mounted filesystem."""
    try:
        return ("device", int(path.stat().st_dev))
    except OSError:
        return ("path", str(path))


def estimate_tensor_tree_bytes(value: Any) -> int:
    """Conservatively total tensor payloads in a nested checkpoint structure."""
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, Mapping):
        return sum(estimate_tensor_tree_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(estimate_tensor_tree_bytes(item) for item in value)
    return 0


def ensure_min_free_space(
    path: os.PathLike[str] | str,
    *,
    estimated_write_bytes: int = 0,
    reserved_write_bytes: int = 0,
    min_free_space_gib: float = MIN_FREE_SPACE_GIB,
    disk_usage_provider: Callable[[str], Any] = shutil.disk_usage,
) -> None:
    """Fail before a write whose estimate plus reservations reaches the floor."""
    if estimated_write_bytes < 0 or reserved_write_bytes < 0:
        raise ValueError("estimated/reserved write bytes must be non-negative")
    if min_free_space_gib < MIN_FREE_SPACE_GIB:
        raise ValueError("min_free_space_gib cannot be below 20 GiB")
    existing = _existing_ancestor(path)
    floor = max(MIN_FREE_SPACE_BYTES, int(min_free_space_gib * 1024 ** 3))
    available = int(disk_usage_provider(str(existing)).free)
    protected_bytes = int(estimated_write_bytes) + int(reserved_write_bytes)
    if available <= floor or available - protected_bytes <= floor:
        raise SpatialControlStorageError(
            "Artifact write stopped: available bytes "
            f"({available}) minus protected bytes ({protected_bytes}) would cross "
            f"the {floor}-byte free-space floor"
        )


@dataclass
class StorageReservation:
    """One idempotently releasable filesystem reservation."""

    _manager: "StorageReservationManager"
    filesystem_key: tuple[str, int | str]
    reserved_bytes: int
    _released: bool = False

    def release(self) -> None:
        if self._released:
            return
        self._manager._release(self.filesystem_key, self.reserved_bytes)
        self._released = True


class StorageReservationManager:
    """Account for bytes promised to writes not yet reflected by disk usage."""

    def __init__(
        self,
        *,
        disk_usage_provider: Callable[[str], Any] = shutil.disk_usage,
        filesystem_key_provider: Callable[[Path], tuple[str, int | str]] = _filesystem_key,
    ) -> None:
        self._disk_usage_provider = disk_usage_provider
        self._filesystem_key_provider = filesystem_key_provider
        self._reserved: dict[tuple[str, int | str], int] = {}
        self._lock = threading.Lock()

    def reserve(
        self,
        path: os.PathLike[str] | str,
        estimated_write_bytes: int,
        *,
        min_free_space_gib: float = MIN_FREE_SPACE_GIB,
    ) -> StorageReservation:
        if estimated_write_bytes < 0:
            raise ValueError("estimated_write_bytes must be non-negative")
        existing = _existing_ancestor(path)
        key = self._filesystem_key_provider(existing)
        with self._lock:
            already_reserved = self._reserved.get(key, 0)
            ensure_min_free_space(
                path,
                estimated_write_bytes=estimated_write_bytes,
                reserved_write_bytes=already_reserved,
                min_free_space_gib=min_free_space_gib,
                disk_usage_provider=self._disk_usage_provider,
            )
            self._reserved[key] = already_reserved + int(estimated_write_bytes)
        return StorageReservation(self, key, int(estimated_write_bytes))

    def reserved_bytes(self, path: os.PathLike[str] | str) -> int:
        existing = _existing_ancestor(path)
        key = self._filesystem_key_provider(existing)
        with self._lock:
            return self._reserved.get(key, 0)

    def _release(self, key: tuple[str, int | str], reserved_bytes: int) -> None:
        with self._lock:
            remaining = self._reserved.get(key, 0) - int(reserved_bytes)
            if remaining > 0:
                self._reserved[key] = remaining
            else:
                self._reserved.pop(key, None)


_HUGGINGFACE_CACHE_RESERVATIONS = StorageReservationManager()


@dataclass(frozen=True)
class BackgroundWriteStatus:
    active_writes: int
    error: Optional[str]


class BackgroundWriteCoordinator:
    """Run reserved transactions and retain asynchronous failures for polling."""

    def __init__(
        self,
        reservation_manager: Optional[StorageReservationManager] = None,
    ) -> None:
        self.reservations = reservation_manager or StorageReservationManager()
        self._threads: list[threading.Thread] = []
        self._errors: list[str] = []
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()

    def submit(
        self,
        *,
        target_path: os.PathLike[str] | str,
        estimated_write_bytes: int,
        writer: Callable[[], None],
        non_blocking: bool,
        min_free_space_gib: float = MIN_FREE_SPACE_GIB,
    ) -> None:
        status = self.poll()
        if status.error is not None:
            raise RuntimeError(status.error)
        reservation = self.reservations.reserve(
            target_path,
            estimated_write_bytes,
            min_free_space_gib=min_free_space_gib,
        )
        if not non_blocking:
            try:
                with self._write_lock:
                    writer()
            finally:
                reservation.release()
            return

        def run_reserved_writer() -> None:
            try:
                with self._write_lock:
                    writer()
            except Exception as exc:
                message = f"{type(exc).__name__}: {str(exc)[:1000]}"
                with self._lock:
                    self._errors.append(message)
            finally:
                reservation.release()

        thread = threading.Thread(
            target=run_reserved_writer,
            name="pixal3d-checkpoint-transaction",
        )
        with self._lock:
            self._threads.append(thread)
        thread.start()

    def poll(self, *, wait: bool = False) -> BackgroundWriteStatus:
        with self._lock:
            threads = list(self._threads)
        if wait:
            for thread in threads:
                thread.join()
        with self._lock:
            self._threads = [thread for thread in self._threads if thread.is_alive()]
            return BackgroundWriteStatus(
                active_writes=len(self._threads),
                error=self._errors[0] if self._errors else None,
            )


def _serialized_error(exc: BaseException) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "message": str(exc)[:1000],
    }


def _raise_synchronized_error(error: Mapping[str, str], context: str) -> None:
    message = f"{context} failed on rank 0: {error['type']}: {error['message']}"
    if error["type"] == SpatialControlStorageError.__name__:
        raise SpatialControlStorageError(message)
    raise RuntimeError(message)


def run_rank_zero_call(
    operation: Callable[[], Any],
    *,
    context: str,
) -> Any:
    """Run on rank 0 and broadcast its result or sanitized failure to all ranks."""
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if not distributed:
        return operation()

    result = None
    error = None
    if dist.get_rank() == 0:
        try:
            result = operation()
        except Exception as exc:
            error = _serialized_error(exc)
    payload = [{"result": result, "error": error}]
    dist.broadcast_object_list(payload, src=0)
    synchronized = payload[0]
    if synchronized["error"] is not None:
        _raise_synchronized_error(synchronized["error"], context)
    return synchronized["result"]


def resolve_huggingface_cache_dir(
    explicit_cache_dir: Optional[os.PathLike[str] | str] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve the cache path that will be passed explicitly to from_pretrained."""
    if explicit_cache_dir is not None:
        return Path(explicit_cache_dir).expanduser().resolve()
    values = os.environ if environ is None else environ
    if values.get("HF_HUB_CACHE"):
        return Path(values["HF_HUB_CACHE"]).expanduser().resolve()
    if values.get("TRANSFORMERS_CACHE"):
        return Path(values["TRANSFORMERS_CACHE"]).expanduser().resolve()
    if values.get("HF_HOME"):
        return (Path(values["HF_HOME"]).expanduser() / "hub").resolve()
    cache_home = values.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    return (Path(cache_home).expanduser() / "huggingface" / "hub").resolve()


def guard_huggingface_cache(
    explicit_cache_dir: Optional[os.PathLike[str] | str] = None,
    *,
    disk_usage_provider: Callable[[str], Any] = shutil.disk_usage,
) -> Path:
    """Check and return the exact cache filesystem used for model downloads."""
    cache_dir = resolve_huggingface_cache_dir(explicit_cache_dir)
    ensure_min_free_space(cache_dir, disk_usage_provider=disk_usage_provider)
    return cache_dir


@dataclass(frozen=True)
class HuggingFaceDownloadPlan:
    """Conservative bytes still missing from one Hugging Face repository."""

    cache_dir: Path
    resolved_revision: str
    missing_files: tuple[str, ...]
    payload_bytes: int
    reservation_bytes: int


def plan_huggingface_download(
    repo_id: str,
    cache_dir: os.PathLike[str] | str,
    *,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    token: Any = None,
    hub_api: Any = None,
    cache_lookup: Optional[Callable[..., Any]] = None,
) -> HuggingFaceDownloadPlan:
    """Enumerate remotely-sized files that are absent from the local cache.

    The whole repository is considered for ordinary model loads.  A diffusers
    ``subfolder`` load is limited to that subtree, which avoids reserving an
    unrelated pipeline (for example the full FLUX transformer for its VAE).
    """
    from huggingface_hub import HfApi, try_to_load_from_cache

    resolved_cache = resolve_huggingface_cache_dir(cache_dir)
    api = hub_api or HfApi()
    lookup = cache_lookup or try_to_load_from_cache
    info = api.model_info(
        repo_id,
        revision=revision,
        files_metadata=True,
        token=token,
    )
    resolved_revision = str(getattr(info, "sha", None) or revision or "main")
    prefix = None
    if subfolder is not None:
        normalized_subfolder = str(subfolder).strip("/")
        if not normalized_subfolder:
            raise ValueError("Hugging Face subfolder cannot be empty")
        prefix = normalized_subfolder + "/"

    selected = []
    for sibling in tuple(getattr(info, "siblings", ()) or ()):
        filename = getattr(sibling, "rfilename", None)
        if not isinstance(filename, str):
            continue
        if prefix is None or filename.startswith(prefix):
            selected.append((filename, getattr(sibling, "size", None)))
    if not selected:
        raise RuntimeError(
            f"No sized repository files were returned for {repo_id!r}"
            + (f" subfolder {subfolder!r}" if subfolder is not None else "")
        )

    missing_files = []
    payload_bytes = 0
    for filename, size in selected:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise RuntimeError(
                f"Reliable size metadata is unavailable for {repo_id}/{filename}"
            )
        cached = lookup(
            repo_id,
            filename,
            cache_dir=resolved_cache,
            revision=resolved_revision,
        )
        if not isinstance(cached, (str, os.PathLike)):
            missing_files.append(filename)
            payload_bytes += int(size)

    reservation_margin = (
        max(payload_bytes // 100, len(missing_files) * 1024 ** 2)
        if missing_files
        else 0
    )
    return HuggingFaceDownloadPlan(
        cache_dir=resolved_cache,
        resolved_revision=resolved_revision,
        missing_files=tuple(missing_files),
        payload_bytes=payload_bytes,
        reservation_bytes=payload_bytes + reservation_margin,
    )


def load_huggingface_pretrained(
    loader: Callable[..., Any],
    repo_id: str,
    *,
    cache_dir: Optional[os.PathLike[str] | str] = None,
    subfolder: Optional[str] = None,
    reservation_manager: Optional[StorageReservationManager] = None,
    hub_api: Any = None,
    cache_lookup: Optional[Callable[..., Any]] = None,
    disk_usage_provider: Callable[[str], Any] = shutil.disk_usage,
    **loader_kwargs: Any,
) -> Any:
    """Load pretrained weights without starting an unreserved cache write.

    Online loading is allowed only after every missing file has a reliable size
    and the aggregate is reserved.  If metadata cannot be obtained (for
    example while offline or for a gated repository), only a fully populated
    local cache is accepted via ``local_files_only=True``.
    """
    resolved_cache = guard_huggingface_cache(
        cache_dir,
        disk_usage_provider=disk_usage_provider,
    )
    call_kwargs = dict(loader_kwargs)
    if subfolder is not None:
        call_kwargs["subfolder"] = subfolder
    explicit_local_only = bool(call_kwargs.pop("local_files_only", False))
    call_kwargs["cache_dir"] = str(resolved_cache)

    if explicit_local_only:
        result = loader(repo_id, local_files_only=True, **call_kwargs)
        guard_huggingface_cache(
            resolved_cache,
            disk_usage_provider=disk_usage_provider,
        )
        return result

    try:
        plan = plan_huggingface_download(
            repo_id,
            resolved_cache,
            subfolder=subfolder,
            revision=call_kwargs.get("revision"),
            token=call_kwargs.get("token"),
            hub_api=hub_api,
            cache_lookup=cache_lookup,
        )
    except Exception as metadata_error:
        try:
            result = loader(repo_id, local_files_only=True, **call_kwargs)
        except Exception as local_error:
            raise SpatialControlStorageError(
                "Hugging Face download refused before writing: reliable file-size "
                f"metadata for {repo_id!r} was unavailable and the local cache "
                "was incomplete "
                f"(metadata={type(metadata_error).__name__}: "
                f"{str(metadata_error)[:300]}; local={type(local_error).__name__}: "
                f"{str(local_error)[:300]})"
            ) from metadata_error
        guard_huggingface_cache(
            resolved_cache,
            disk_usage_provider=disk_usage_provider,
        )
        return result

    call_kwargs["revision"] = plan.resolved_revision

    if not plan.missing_files:
        result = loader(repo_id, local_files_only=True, **call_kwargs)
        guard_huggingface_cache(
            resolved_cache,
            disk_usage_provider=disk_usage_provider,
        )
        return result

    manager = reservation_manager or _HUGGINGFACE_CACHE_RESERVATIONS
    reservation = manager.reserve(
        plan.cache_dir,
        plan.reservation_bytes,
    )
    try:
        result = loader(repo_id, **call_kwargs)
        guard_huggingface_cache(
            resolved_cache,
            disk_usage_provider=disk_usage_provider,
        )
        return result
    finally:
        reservation.release()
