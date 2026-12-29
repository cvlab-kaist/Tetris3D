"""Descriptor-relative path and immutable-file primitives for trusted-v3.

These helpers are additive because the legacy readers are source-sealed.  A
trusted path is walked from ``/`` with ``O_NOFOLLOW`` at every component; no
``Path.resolve()`` call is allowed to erase evidence of a symlink.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path
import stat


class TrustedPathError(RuntimeError):
    """Raised when a path is unsafe, unstable, or not the declared type."""


@dataclass(frozen=True)
class SecureStat:
    size_bytes: int
    device: int
    inode: int
    mode: int
    mtime_ns: int


@dataclass(frozen=True)
class SecureFileSnapshot(SecureStat):
    payload: bytes
    sha256: str


_DIRECTORY_FLAGS = (
    os.O_RDONLY
    | os.O_DIRECTORY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_RENAME_NOREPLACE = 1


def _identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_nlink),
    )


def _object_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    """Return fields that must not change while file contents are written."""
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
    )


def _absolute_parts(path: str | Path) -> tuple[str, ...]:
    value = Path(path)
    if not value.is_absolute() or any(part in {"", ".", ".."} for part in value.parts[1:]):
        raise TrustedPathError(f"trusted path is not canonical absolute: {value}")
    return tuple(value.parts[1:])


def open_directory_no_symlinks(path: str | Path) -> int:
    """Open a directory after walking every absolute component without links."""
    parts = _absolute_parts(path)
    descriptor = os.open("/", _DIRECTORY_FLAGS)
    try:
        for component in parts:
            path_stat = os.stat(
                component, dir_fd=descriptor, follow_symlinks=False
            )
            if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISDIR(path_stat.st_mode):
                raise TrustedPathError(
                    f"trusted directory component is not a real directory: {component}"
                )
            child = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
            descriptor_stat = os.fstat(child)
            if _identity(path_stat) != _identity(descriptor_stat):
                os.close(child)
                raise TrustedPathError(
                    f"trusted directory component changed while opening: {component}"
                )
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def ensure_real_directory(path: str | Path) -> Path:
    descriptor = open_directory_no_symlinks(path)
    try:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise TrustedPathError(f"trusted root is not a directory: {path}")
    finally:
        os.close(descriptor)
    return Path(path)


def _leaf_name(value: str) -> str:
    """Validate one descriptor-relative filename component."""
    if (
        not isinstance(value, str)
        or value in {"", ".", ".."}
        or "/" in value
        or "\x00" in value
    ):
        raise TrustedPathError(f"trusted leaf name is unsafe: {value!r}")
    return value


def ensure_real_subdirectory(
    root: str | Path,
    *components: str,
    mode: int = 0o700,
) -> Path:
    """Create/open descendants relative to one sealed directory descriptor."""
    root_path = ensure_real_directory(root)
    descriptor = open_directory_no_symlinks(root_path)
    current = root_path
    try:
        for raw_component in components:
            component = _leaf_name(raw_component)
            created = False
            try:
                os.mkdir(component, mode=mode, dir_fd=descriptor)
                created = True
            except FileExistsError:
                pass
            path_stat = os.stat(
                component, dir_fd=descriptor, follow_symlinks=False
            )
            if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISDIR(
                path_stat.st_mode
            ):
                raise TrustedPathError(
                    "trusted subdirectory component is not a real directory: "
                    f"{component}"
                )
            child = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
            descriptor_stat = os.fstat(child)
            if _identity(path_stat) != _identity(descriptor_stat):
                os.close(child)
                raise TrustedPathError(
                    "trusted subdirectory changed while opening: "
                    f"{component}"
                )
            if created:
                os.fsync(descriptor)
            os.close(descriptor)
            descriptor = child
            current = current / component
        return current
    finally:
        os.close(descriptor)


def _renameat2_noreplace(
    source_fd: int,
    source_name: str,
    destination_fd: int,
    destination_name: str,
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise TrustedPathError("renameat2(RENAME_NOREPLACE) is unavailable")
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        source_fd,
        os.fsencode(_leaf_name(source_name)),
        destination_fd,
        os.fsencode(_leaf_name(destination_name)),
        _RENAME_NOREPLACE,
    )
    if result == 0:
        return
    number = ctypes.get_errno()
    if number == errno.EEXIST:
        raise FileExistsError(
            number,
            "refusing to replace an existing trusted leaf",
            destination_name,
        )
    raise OSError(number, os.strerror(number), destination_name)


def atomic_write_bytes_noreplace_secure(
    destination: str | Path,
    payload: bytes,
    *,
    mode: int = 0o600,
) -> Path:
    """Publish bytes relative to a no-follow parent descriptor.

    The temporary file, final rename, destination verification, and parent
    fsync all use the same open directory.  A replaced/symlinked parent can
    therefore never redirect a trusted ledger or receipt write.
    """
    output = Path(destination)
    name = _leaf_name(output.name)
    parent = ensure_real_directory(output.parent)
    parent_fd = open_directory_no_symlinks(parent)
    temporary = f".{name}.{os.getpid()}.{id(payload)}.tmp"
    descriptor: int | None = None
    try:
        descriptor = os.open(
            temporary,
            os.O_CREAT
            | os.O_EXCL
            | os.O_WRONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            mode,
            dir_fd=parent_fd,
        )
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrustedPathError("trusted temporary leaf is not regular")
        view = memoryview(payload)
        written = 0
        while written < len(view):
            chunk_size = os.write(descriptor, view[written:])
            if chunk_size <= 0:
                raise TrustedPathError("trusted temporary write made no progress")
            written += chunk_size
        os.fsync(descriptor)
        after = os.fstat(descriptor)
        if (
            _object_identity(before) != _object_identity(after)
            or int(after.st_size) != len(payload)
            or written != len(payload)
        ):
            raise TrustedPathError("trusted temporary leaf changed while writing")
        _renameat2_noreplace(parent_fd, temporary, parent_fd, name)
        published = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if _identity(after) != _identity(published):
            raise TrustedPathError("trusted published leaf identity differs")
        os.fsync(parent_fd)
        return parent / name
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def secure_rename_regular_noreplace(
    source: str | Path,
    destination: str | Path,
) -> Path:
    """Move one authenticated regular leaf without following either parent."""
    source_path = Path(source)
    destination_path = Path(destination)
    source_name = _leaf_name(source_path.name)
    destination_name = _leaf_name(destination_path.name)
    source_parent = ensure_real_directory(source_path.parent)
    destination_parent = ensure_real_directory(destination_path.parent)
    source_parent_fd = open_directory_no_symlinks(source_parent)
    destination_parent_fd = open_directory_no_symlinks(destination_parent)
    source_fd: int | None = None
    try:
        before = os.stat(
            source_name, dir_fd=source_parent_fd, follow_symlinks=False
        )
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise TrustedPathError("trusted rename source is not regular")
        source_fd = os.open(source_name, _FILE_FLAGS, dir_fd=source_parent_fd)
        descriptor_stat = os.fstat(source_fd)
        if _identity(before) != _identity(descriptor_stat):
            raise TrustedPathError("trusted rename source changed before move")
        _renameat2_noreplace(
            source_parent_fd,
            source_name,
            destination_parent_fd,
            destination_name,
        )
        published = os.stat(
            destination_name,
            dir_fd=destination_parent_fd,
            follow_symlinks=False,
        )
        if _identity(descriptor_stat) != _identity(published):
            raise TrustedPathError("trusted rename destination identity differs")
        try:
            os.stat(source_name, dir_fd=source_parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise TrustedPathError("trusted rename source still exists")
        os.fsync(source_parent_fd)
        if destination_parent_fd != source_parent_fd:
            os.fsync(destination_parent_fd)
        return destination_parent / destination_name
    finally:
        if source_fd is not None:
            os.close(source_fd)
        os.close(destination_parent_fd)
        os.close(source_parent_fd)


def _open_stable_leaf(path: str | Path) -> tuple[int, int, os.stat_result, os.stat_result]:
    value = Path(path)
    parts = _absolute_parts(value)
    if not parts:
        raise TrustedPathError("filesystem root is not a regular leaf")
    parent_fd = open_directory_no_symlinks(value.parent)
    try:
        parent_before = os.fstat(parent_fd)
        path_before = os.stat(parts[-1], dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
            raise TrustedPathError(f"trusted leaf is not a real regular file: {value}")
        leaf_fd = os.open(parts[-1], _FILE_FLAGS, dir_fd=parent_fd)
        descriptor_before = os.fstat(leaf_fd)
        if _identity(path_before) != _identity(descriptor_before):
            os.close(leaf_fd)
            raise TrustedPathError(f"trusted leaf changed while opening: {value}")
        return parent_fd, leaf_fd, parent_before, descriptor_before
    except BaseException:
        os.close(parent_fd)
        raise


def stat_secure_regular_file(path: str | Path) -> SecureStat:
    """Authenticate a regular inode without reading its payload."""
    parent_fd, leaf_fd, parent_before, descriptor_before = _open_stable_leaf(path)
    try:
        descriptor_after = os.fstat(leaf_fd)
        leaf_after = os.stat(
            Path(path).name, dir_fd=parent_fd, follow_symlinks=False
        )
        parent_after = os.fstat(parent_fd)
        if not (
            _identity(parent_before) == _identity(parent_after)
            and _identity(descriptor_before)
            == _identity(descriptor_after)
            == _identity(leaf_after)
        ):
            raise TrustedPathError(f"trusted leaf changed while statting: {path}")
        return SecureStat(
            size_bytes=int(descriptor_before.st_size),
            device=int(descriptor_before.st_dev),
            inode=int(descriptor_before.st_ino),
            mode=int(descriptor_before.st_mode),
            mtime_ns=int(descriptor_before.st_mtime_ns),
        )
    finally:
        os.close(leaf_fd)
        os.close(parent_fd)


def read_secure_regular_file(
    path: str | Path,
    *,
    allow_empty: bool = False,
) -> SecureFileSnapshot:
    """Read exact bytes and close parent/path/descriptor replacement races."""
    parent_fd, leaf_fd, parent_before, descriptor_before = _open_stable_leaf(path)
    chunks: list[bytes] = []
    digest = hashlib.sha256()
    size = 0
    try:
        while True:
            chunk = os.read(leaf_fd, 8 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            digest.update(chunk)
            size += len(chunk)
        descriptor_after = os.fstat(leaf_fd)
        leaf_after = os.stat(
            Path(path).name, dir_fd=parent_fd, follow_symlinks=False
        )
        parent_after = os.fstat(parent_fd)
        if not (
            _identity(parent_before) == _identity(parent_after)
            and _identity(descriptor_before)
            == _identity(descriptor_after)
            == _identity(leaf_after)
            and size == int(descriptor_before.st_size)
        ):
            raise TrustedPathError(f"trusted leaf changed while reading: {path}")
    finally:
        os.close(leaf_fd)
        os.close(parent_fd)
    payload = b"".join(chunks)
    if not payload and not allow_empty:
        raise TrustedPathError(f"trusted leaf is empty: {path}")
    return SecureFileSnapshot(
        payload=payload,
        sha256=digest.hexdigest(),
        size_bytes=size,
        device=int(descriptor_before.st_dev),
        inode=int(descriptor_before.st_ino),
        mode=int(descriptor_before.st_mode),
        mtime_ns=int(descriptor_before.st_mtime_ns),
    )


__all__ = [
    "SecureFileSnapshot",
    "SecureStat",
    "TrustedPathError",
    "atomic_write_bytes_noreplace_secure",
    "ensure_real_directory",
    "ensure_real_subdirectory",
    "open_directory_no_symlinks",
    "read_secure_regular_file",
    "secure_rename_regular_noreplace",
    "stat_secure_regular_file",
]
