"""Small stdlib-only primitives for immutable artifact publication.

This module deliberately has no NumPy, Torch, model, or pipeline dependency so
checkpoint/receipt trust gates can use it before any accelerator-facing import.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path


class AtomicPublicationError(RuntimeError):
    """Raised when the host cannot provide an atomic no-replace publication."""


class StableFileReadError(RuntimeError):
    """Raised when one immutable regular-file snapshot cannot be obtained."""


ATOMIC_FILE_MODE_ENV = "PIXAL3D_ATOMIC_FILE_MODE"


def configured_atomic_file_mode(default: int) -> int:
    """Return an optional process-wide data-file mode for shared runs."""

    value = os.environ.get(ATOMIC_FILE_MODE_ENV)
    if value is None:
        return default
    if re.fullmatch(r"0?[0-7]{3}", value) is None:
        raise AtomicPublicationError(
            f"{ATOMIC_FILE_MODE_ENV} must be an octal file mode"
        )
    mode = int(value, 8)
    if (mode & 0o111) or (mode & 0o600) != 0o600 or (mode & 0o007):
        raise AtomicPublicationError(
            f"{ATOMIC_FILE_MODE_ENV} must keep owner read/write, deny other, "
            "and contain no execute bits"
        )
    return mode


@dataclass(frozen=True)
class StableFileSnapshot:
    """Bytes and identity taken from the same, path-stable file descriptor."""

    payload: bytes
    size_bytes: int
    sha256: str
    device: int
    inode: int
    mtime_ns: int


def read_stable_regular_file(
    path: str | Path,
    *,
    allow_empty: bool = False,
) -> StableFileSnapshot:
    """Read exact bytes while rejecting symlinks and path/inode replacement."""
    source = Path(path)
    try:
        path_before = os.lstat(source)
    except OSError as exc:
        raise StableFileReadError(f"cannot stat input artifact: {source}") from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise StableFileReadError(f"input artifact is not a regular file: {source}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise StableFileReadError(f"cannot open input artifact: {source}") from exc
    try:
        descriptor_before = os.fstat(descriptor)
        if not stat.S_ISREG(descriptor_before.st_mode):
            raise StableFileReadError(
                f"input artifact descriptor is not regular: {source}"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        descriptor_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        path_after = os.lstat(source)
    except OSError as exc:
        raise StableFileReadError(
            f"input artifact disappeared while being read: {source}"
        ) from exc

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (
            int(value.st_dev),
            int(value.st_ino),
            int(value.st_size),
            int(value.st_mtime_ns),
        )

    expected = identity(descriptor_before)
    if (
        identity(path_before) != expected
        or identity(descriptor_after) != expected
        or identity(path_after) != expected
    ):
        raise StableFileReadError(
            f"input artifact changed or was replaced while being read: {source}"
        )
    payload = b"".join(chunks)
    if len(payload) != descriptor_before.st_size:
        raise StableFileReadError(f"input artifact read was incomplete: {source}")
    if not payload and not allow_empty:
        raise StableFileReadError(f"input artifact is empty: {source}")
    return StableFileSnapshot(
        payload=payload,
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        device=int(descriptor_before.st_dev),
        inode=int(descriptor_before.st_ino),
        mtime_ns=int(descriptor_before.st_mtime_ns),
    )


def fsync_directory(path: str | Path) -> None:
    """Durably flush directory-entry updates for ``path``."""
    directory = Path(path)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def rename_noreplace(source: str | Path, destination: str | Path) -> None:
    """Atomically rename ``source`` while refusing to replace ``destination``.

    Pixal3D runs on Linux, where ``renameat2(RENAME_NOREPLACE)`` gives the
    collision semantics needed by checkpoint and evidence writers.  Some
    Lustre deployments reject that flag with ``EINVAL`` even on Linux.  For a
    regular file on those filesystems, publishing an already-fsynced staging
    inode with ``link(2)`` provides the same atomic no-replace boundary; the
    staging name is then unlinked.  Directory publication still requires
    ``renameat2`` because hard links cannot represent directories.
    """
    source_path = Path(source)
    destination_path = Path(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise AtomicPublicationError(
            "atomic no-replace rename is unavailable on this host"
        )
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source_path),
        -100,
        os.fsencode(destination_path),
        1,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise FileExistsError(
            error_number,
            "refusing to replace an existing path",
            str(destination_path),
        )
    unsupported_flag_errors = {
        errno.EINVAL,
        errno.ENOSYS,
        getattr(errno, "ENOTSUP", errno.EINVAL),
        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
    }
    if error_number in unsupported_flag_errors:
        source_stat = os.lstat(source_path)
        if not stat.S_ISREG(source_stat.st_mode):
            raise AtomicPublicationError(
                "RENAME_NOREPLACE is unsupported and the hard-link fallback "
                "is valid only for regular files"
            )
        try:
            os.link(
                source_path,
                destination_path,
                follow_symlinks=False,
            )
        except FileExistsError as exc:
            raise FileExistsError(
                errno.EEXIST,
                "refusing to replace an existing path",
                str(destination_path),
            ) from exc
        destination_stat = os.lstat(destination_path)
        if (
            destination_stat.st_dev != source_stat.st_dev
            or destination_stat.st_ino != source_stat.st_ino
            or not stat.S_ISREG(destination_stat.st_mode)
        ):
            raise AtomicPublicationError(
                "hard-link publication did not preserve the staging inode"
            )
        os.unlink(source_path)
        return
    raise OSError(error_number, os.strerror(error_number), str(destination_path))


def atomic_write_bytes_noreplace(
    destination: str | Path,
    payload: bytes,
    *,
    mode: int = 0o600,
) -> Path:
    """Write/fsync/publish bytes without a check-then-replace race.

    The temporary inode has a process-specific name and is the only inode this
    function removes on failure.  A foreign destination is never modified.
    """
    output = Path(destination)
    parent_existed = output.parent.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        fsync_directory(output.parent)
        if output.parent.parent != output.parent:
            fsync_directory(output.parent.parent)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{id(payload)}.tmp")
    flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    publication_mode = configured_atomic_file_mode(mode)
    descriptor: int | None = os.open(temporary, flags, publication_mode)
    try:
        assert descriptor is not None
        if ATOMIC_FILE_MODE_ENV in os.environ:
            os.fchmod(descriptor, publication_mode)
        temporary_stat = os.fstat(descriptor)
        parent_stat = os.stat(output.parent, follow_symlinks=False)
        if temporary_stat.st_dev != parent_stat.st_dev:
            raise AtomicPublicationError(
                "temporary and destination parent are on different devices"
            )
        handle = os.fdopen(descriptor, "wb", closefd=True)
        descriptor = None
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        rename_noreplace(temporary, output)
        fsync_directory(output.parent)
        return output
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise


__all__ = [
    "ATOMIC_FILE_MODE_ENV",
    "AtomicPublicationError",
    "StableFileReadError",
    "StableFileSnapshot",
    "atomic_write_bytes_noreplace",
    "configured_atomic_file_mode",
    "fsync_directory",
    "read_stable_regular_file",
    "rename_noreplace",
]
