"""Descriptor-relative, no-follow filesystem primitives for C1.

All limits are charged before dispatch so failed calls consume the same budget
as successful calls.  Final readable objects use a nonblocking open before the
same-FD type check, preventing FIFO/socket substitution from blocking before
validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fcntl
import hashlib
import os
from pathlib import Path
import stat
import time
from typing import Iterable, Iterator

from comob_v2.catalog.models import DEFAULT_CAPS, ProbeCaps
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, U64

LEGACY_ROOT_BYTES = os.fsencode(os.environ.get("COMOB_FORBIDDEN_LEGACY_ROOT", "/legacy/comob"))
_RSS_FD: int | None = None
_RSS_PID: int | None = None

PROBE_COUNTER_KEYS = (
    "closed_set_iterator_calls",
    "closed_set_name_bytes",
    "configured_open_calls",
    "immediate_entries",
    "immediate_name_bytes",
    "iterator_calls",
    "live_fds",
    "open_calls",
    "payload_bytes_read",
    "peak_fds",
    "peak_rss",
    "read_calls",
    "stat_calls",
)


def _rss_bytes() -> int:
    """Return current Linux RSS without inherited pre-exec high-water state.

    ``ru_maxrss`` can retain a launcher's pre-``execve`` high-water mark on
    Linux, so it is not a sound absolute cap for a freshly exec'd probe.  The
    locked platform exposes current resident pages through procfs; the probe
    samples that value at every bounded operation and retains its own peak.
    """

    global _RSS_FD, _RSS_PID
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    try:
        current_pid = os.getpid()
        if _RSS_FD is not None and _RSS_PID != current_pid:
            # A forked process must never read the parent's already-resolved
            # /proc/self file.  Closing this inherited descriptor changes only
            # the child's descriptor table.
            os.close(_RSS_FD)
            _RSS_FD = None
            _RSS_PID = None
        if _RSS_FD is None:
            _RSS_FD = os.open(b"/proc/self/statm", flags)
            _RSS_PID = current_pid
        data = os.pread(_RSS_FD, 257, 0)
        if len(data) > 256:
            raise ContractError("procfs RSS record exceeds its byte cap")
        fields = data.split()
        if len(fields) < 2 or not fields[1].isdigit():
            raise ContractError("procfs RSS record is malformed")
        return int(fields[1]) * int(os.sysconf("SC_PAGE_SIZE"))
    except OSError as exc:
        raise ContractError("cannot sample current probe RSS") from exc


@dataclass(slots=True)
class ProbeCounters:
    caps: ProbeCaps = DEFAULT_CAPS
    reserved_external_fds: int = 0
    started_at: float = field(default_factory=time.monotonic)
    baseline_rss: int = field(default_factory=_rss_bytes)
    peak_rss: int = 0
    open_calls: int = 0
    stat_calls: int = 0
    iterator_calls: int = 0
    read_calls: int = 0
    live_fds: int = 0
    peak_fds: int = 1
    immediate_entries: int = 0
    immediate_name_bytes: int = 0
    configured_open_calls: int = 0
    payload_bytes_read: int = 0
    closed_set_iterator_calls: int = 0
    closed_set_name_bytes: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.reserved_external_fds, bool)
            or not isinstance(self.reserved_external_fds, int)
            or self.reserved_external_fds < 0
        ):
            raise ContractError("reserved external FD count must be a nonnegative integer")
        self.peak_fds = max(self.peak_fds, 1 + self.reserved_external_fds)
        if self.peak_fds > self.caps.live_fds:
            raise ContractError("source_probe_live_fd_cap")
        if self.peak_rss == 0:
            self.peak_rss = self.baseline_rss

    def record(self) -> dict[str, int]:
        return {
            "closed_set_iterator_calls": self.closed_set_iterator_calls,
            "closed_set_name_bytes": self.closed_set_name_bytes,
            "configured_open_calls": self.configured_open_calls,
            "immediate_entries": self.immediate_entries,
            "immediate_name_bytes": self.immediate_name_bytes,
            "iterator_calls": self.iterator_calls,
            "live_fds": self.live_fds,
            "open_calls": self.open_calls,
            "payload_bytes_read": self.payload_bytes_read,
            "peak_fds": self.peak_fds,
            "peak_rss": self.peak_rss,
            "read_calls": self.read_calls,
            "stat_calls": self.stat_calls,
        }

    def check_resources(self) -> None:
        elapsed = time.monotonic() - self.started_at
        if elapsed > self.caps.deadline_seconds:
            raise ContractError("source_probe_deadline_exceeded")
        rss = _rss_bytes()
        self.peak_rss = max(self.peak_rss, rss)
        if self.peak_rss > self.caps.absolute_peak_rss or max(0, rss - self.baseline_rss) > self.caps.rss_increase:
            raise ContractError("source_probe_rss_exceeded")

    def charge_open(self, *, configured: bool = False) -> None:
        self.open_calls += 1
        if configured:
            self.configured_open_calls += 1
        if self.open_calls > self.caps.open_calls:
            raise ContractError("source_probe_open_call_cap")
        self.check_resources()

    def charge_stat(self) -> None:
        self.stat_calls += 1
        if self.stat_calls > self.caps.stat_calls:
            raise ContractError("source_probe_stat_call_cap")
        self.check_resources()

    def charge_iterator(self) -> None:
        self.iterator_calls += 1
        if self.iterator_calls > self.caps.iterator_calls:
            raise ContractError("source_probe_iterator_call_cap")
        self.check_resources()

    def charge_read(self) -> None:
        self.read_calls += 1
        if self.read_calls > self.caps.read_calls:
            raise ContractError("source_probe_read_call_cap")
        self.check_resources()

    def fd_opened(self) -> None:
        self.live_fds += 1
        # One process-wide read-only procfs telemetry FD is reserved.
        actual_live_fds = self.live_fds + 1 + self.reserved_external_fds
        self.peak_fds = max(self.peak_fds, actual_live_fds)
        if actual_live_fds > self.caps.live_fds:
            self.live_fds -= 1
            raise ContractError("source_probe_live_fd_cap")

    def fd_closed(self) -> None:
        if self.live_fds <= 0:
            raise IntegrityError("source probe FD accounting underflow")
        self.live_fds -= 1

    def charge_entry(self, name: bytes) -> None:
        self.immediate_entries += 1
        self.immediate_name_bytes += len(name)
        if self.immediate_entries > self.caps.immediate_entries:
            raise ContractError("source_probe_immediate_entry_cap")
        if len(name) > self.caps.one_name_bytes:
            raise ContractError("source_probe_one_name_byte_cap")
        if self.immediate_name_bytes > self.caps.aggregate_name_bytes:
            raise ContractError("source_probe_aggregate_name_byte_cap")
        self.check_resources()

    def charge_closed_set_iterator(self) -> None:
        """Charge one bounded output-state iterator attempt.

        The semantic 8,193-call cap belongs exclusively to the immediate
        3D-FRONT inventory.  Publication closed sets have their own local
        max-plus-one bound, but still expose every iterator attempt and sample
        the shared RSS/deadline authority.
        """

        self.closed_set_iterator_calls += 1
        self.check_resources()

    def charge_closed_set_name(self, name: bytes) -> None:
        self.closed_set_name_bytes += len(name)
        if len(name) > self.caps.component_bytes:
            raise ContractError("publication child name exceeds component byte cap")
        self.check_resources()


def validate_probe_counter_record(
    observed: object,
    caps: ProbeCaps = DEFAULT_CAPS,
    *,
    successful_child: bool,
    expected_configured_open_calls: int | None = None,
    expected_configured_object_count: int | None = None,
) -> dict[str, int]:
    """Validate the closed counter record returned by a probe child."""

    if not isinstance(observed, dict) or set(observed) != set(PROBE_COUNTER_KEYS):
        raise IntegrityError("probe child returned a non-closed counter record")
    result: dict[str, int] = {}
    for name in PROBE_COUNTER_KEYS:
        value = observed[name]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= (1 << 64) - 1:
            raise IntegrityError(f"probe child returned an invalid counter: {name}")
        result[name] = value
    if result["configured_open_calls"] > result["open_calls"]:
        raise IntegrityError("configured-open count exceeds total open count")
    if result["open_calls"] > caps.open_calls:
        raise ContractError("source_probe_open_call_cap")
    if result["stat_calls"] > caps.stat_calls:
        raise ContractError("source_probe_stat_call_cap")
    if result["iterator_calls"] > caps.iterator_calls:
        raise ContractError("source_probe_iterator_call_cap")
    if result["read_calls"] > caps.read_calls:
        raise ContractError("source_probe_read_call_cap")
    if result["peak_fds"] > caps.live_fds:
        raise ContractError("source_probe_live_fd_cap")
    if result["peak_rss"] > caps.absolute_peak_rss:
        raise ContractError("source_probe_rss_exceeded")
    if result["immediate_entries"] > caps.immediate_entries:
        raise ContractError("source_probe_immediate_entry_cap")
    if result["immediate_name_bytes"] > caps.aggregate_name_bytes:
        raise ContractError("source_probe_aggregate_name_byte_cap")
    if successful_child:
        if result["live_fds"] != 0:
            raise IntegrityError("successful probe child leaked a tracked FD")
        if result["payload_bytes_read"] != 0:
            raise IntegrityError("zero-locator probe reported payload bytes")
        if result["closed_set_iterator_calls"] != 0 or result["closed_set_name_bytes"] != 0:
            raise IntegrityError("probe child unexpectedly performed publication enumeration")
        if result["iterator_calls"] != result["immediate_entries"] + 1:
            raise IntegrityError("successful immediate inventory counter arithmetic is impossible")
        if result["configured_open_calls"] < 4:
            raise IntegrityError("successful probe child opened fewer than the four required configured objects")
        if (expected_configured_open_calls is None) != (
            expected_configured_object_count is None
        ):
            raise IntegrityError("successful probe counter expectation is incomplete")
        if expected_configured_open_calls is None:
            configured_objects = result["open_calls"] - result["configured_open_calls"]
            post_open_stats = (
                result["stat_calls"]
                - result["configured_open_calls"]
                - result["immediate_entries"]
            )
            if not 4 <= configured_objects <= 68 or configured_objects != post_open_stats + 2:
                raise IntegrityError("successful probe child open/stat arithmetic is impossible")
        else:
            if (
                isinstance(expected_configured_open_calls, bool)
                or not isinstance(expected_configured_open_calls, int)
                or expected_configured_open_calls < 4
                or isinstance(expected_configured_object_count, bool)
                or not isinstance(expected_configured_object_count, int)
                or not 4 <= expected_configured_object_count <= 68
            ):
                raise IntegrityError("successful probe counter expectation is invalid")
            expected_open_calls = (
                expected_configured_open_calls + expected_configured_object_count
            )
            expected_stat_calls = (
                expected_configured_open_calls
                + result["immediate_entries"]
                + expected_configured_object_count
                - 2
            )
            if result["configured_open_calls"] != expected_configured_open_calls:
                raise IntegrityError("successful probe configured-open count differs from admitted paths")
            if result["open_calls"] != expected_open_calls or result["stat_calls"] != expected_stat_calls:
                raise IntegrityError("successful probe child open/stat counts differ from admitted paths")
        if result["peak_fds"] < 6 or result["peak_rss"] < 1 or result["read_calls"] < 1:
            raise IntegrityError("successful probe child resource peaks are impossible")
    return result


def _required_flag(name: str) -> int:
    value = getattr(os, name, None)
    if not isinstance(value, int) or value == 0:
        raise ContractError(f"required filesystem flag is unavailable: {name}")
    return value


def parse_absolute_path(
    value: str | bytes | os.PathLike[str],
    caps: ProbeCaps = DEFAULT_CAPS,
    *,
    forbid_legacy: bool = True,
) -> tuple[bytes, ...]:
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, (str, os.PathLike)):
        try:
            raw = os.fspath(value).encode("utf-8", "strict")
        except (AttributeError, UnicodeError) as exc:
            raise ContractError("absolute path is not strict UTF-8") from exc
    else:
        raise ContractError("absolute path must be text or bytes")
    if len(raw) > caps.absolute_path_bytes:
        raise ContractError("absolute path exceeds byte cap")
    try:
        raw.decode("utf-8", "strict")
    except UnicodeError as exc:
        raise ContractError("absolute path is not strict UTF-8") from exc
    if b"\x00" in raw or b"\\" in raw:
        raise ContractError("absolute path contains NUL or backslash")
    if not raw.startswith(b"/") or raw == b"/" or raw.endswith(b"/") or raw.startswith(b"//"):
        raise ContractError("path must be a non-root canonical absolute POSIX path")
    parts = tuple(raw[1:].split(b"/"))
    if len(parts) > caps.path_components:
        raise ContractError("absolute path component cap exceeded")
    if any(not part or part in {b".", b".."} for part in parts):
        raise ContractError("absolute path contains empty/dot/parent component")
    if any(len(part) > caps.component_bytes for part in parts):
        raise ContractError("absolute path component byte cap exceeded")
    if forbid_legacy and (raw == LEGACY_ROOT_BYTES or raw.startswith(LEGACY_ROOT_BYTES + b"/")):
        raise ContractError("legacy COMOB path access is forbidden")
    return parts


def configured_counter_shape(
    paths: Iterable[str | bytes | os.PathLike[str]],
    caps: ProbeCaps = DEFAULT_CAPS,
) -> tuple[int, int]:
    """Return the exact configured-open count and object count for paths.

    Every absolute object walk opens one unconfigured ``/`` descriptor and one
    configured descriptor per path component.  The caller supplies the closed
    ordered control/root/manifest path set admitted for this probe.
    """

    rows = tuple(paths)
    if not 4 <= len(rows) <= 68:
        raise ContractError("configured probe object count is outside its closed range")
    configured_opens = sum(len(parse_absolute_path(path, caps)) for path in rows)
    if configured_opens > caps.open_calls:
        raise ContractError("configured probe paths exceed the open-call cap")
    return configured_opens, len(rows)


def parse_relative_components(value: str | bytes, caps: ProbeCaps = DEFAULT_CAPS) -> tuple[bytes, ...]:
    if isinstance(value, str):
        raw = value.encode("utf-8", "strict")
    elif isinstance(value, bytes):
        raw = value
    else:
        raise ContractError("relative locator must be text or bytes")
    if not raw or raw.startswith(b"/") or raw.endswith(b"/") or len(raw) > caps.absolute_path_bytes:
        raise ContractError("relative locator has invalid framing")
    try:
        raw.decode("utf-8", "strict")
    except UnicodeError as exc:
        raise ContractError("relative locator is not strict UTF-8") from exc
    if b"\x00" in raw or b"\\" in raw:
        raise ContractError("relative locator contains NUL or backslash")
    parts = tuple(raw.split(b"/"))
    if len(parts) > caps.path_components or any(not part or part in {b".", b".."} for part in parts):
        raise ContractError("relative locator contains unsafe components")
    if any(len(part) > caps.component_bytes for part in parts):
        raise ContractError("relative locator component byte cap exceeded")
    return parts


def _close(fd: int, counters: ProbeCounters) -> None:
    try:
        os.close(fd)
    finally:
        counters.fd_closed()


def _open(component: bytes, flags: int, counters: ProbeCounters, *, dir_fd: int | None, configured: bool) -> int:
    counters.charge_open(configured=configured)
    try:
        fd = os.open(component, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise ContractError(f"confined open failed: {exc.errno}") from exc
    try:
        counters.fd_opened()
    except Exception:
        os.close(fd)
        raise
    return fd


def _fstat(fd: int, counters: ProbeCounters) -> os.stat_result:
    counters.charge_stat()
    try:
        return os.fstat(fd)
    except OSError as exc:
        raise ContractError(f"confined fstat failed: {exc.errno}") from exc


def _directory_flags() -> int:
    return os.O_RDONLY | _required_flag("O_DIRECTORY") | _required_flag("O_NOFOLLOW") | _required_flag("O_CLOEXEC")


def _regular_flags() -> int:
    return os.O_RDONLY | _required_flag("O_NONBLOCK") | _required_flag("O_NOFOLLOW") | _required_flag("O_CLOEXEC")


def _same_stat(left: os.stat_result, right: os.stat_result) -> bool:
    # Unlinking or renaming another directory entry for an already-open inode
    # may change ctime without changing the bytes reachable through this FD.
    # Content integrity remains bound by size, mtime, and the expected SHA-256.
    return (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_size,
        left.st_mtime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_size,
        right.st_mtime_ns,
    )


def require_regular_stat(info: os.stat_result, *, byte_cap: int) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise ContractError("confined final object is not a regular file")
    if info.st_size < 0 or info.st_size > byte_cap:
        raise ContractError("confined regular file exceeds byte cap")


@dataclass(slots=True)
class DirectoryHandle:
    fd: int
    info: os.stat_result
    counters: ProbeCounters
    configured: bool = False
    _closed: bool = False

    def close(self) -> None:
        if not self._closed:
            _close(self.fd, self.counters)
            self._closed = True

    def __enter__(self) -> "DirectoryHandle":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(slots=True)
class RegularHandle:
    fd: int
    before: os.stat_result
    counters: ProbeCounters
    configured: bool = False
    _closed: bool = False

    def read_all(
        self,
        *,
        byte_cap: int,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
        count_as_payload: bool = False,
        charge_manifest_reads: bool = True,
    ) -> tuple[bytes, str]:
        require_regular_stat(self.before, byte_cap=byte_cap)
        if expected_size is not None and self.before.st_size != expected_size:
            raise IntegrityError("regular-file size differs from authority")
        remaining = self.before.st_size
        chunks: list[bytes] = []
        digest = hashlib.sha256()
        while remaining:
            if charge_manifest_reads:
                self.counters.charge_read()
            else:
                self.counters.check_resources()
            try:
                chunk = os.read(self.fd, min(remaining, self.counters.caps.read_chunk))
            except OSError as exc:
                raise ContractError(f"confined read failed: {exc.errno}") from exc
            if not chunk:
                raise IntegrityError("regular file ended before its admitted size")
            chunks.append(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
            if count_as_payload:
                self.counters.payload_bytes_read += len(chunk)
            self.counters.check_resources()
        if charge_manifest_reads:
            self.counters.charge_read()
        else:
            self.counters.check_resources()
        if os.read(self.fd, 1):
            raise IntegrityError("regular file grew during bounded read")
        after = _fstat(self.fd, self.counters)
        if not _same_stat(self.before, after):
            raise IntegrityError("regular file changed during read")
        actual = digest.hexdigest()
        if expected_sha256 is not None and actual != expected_sha256:
            raise IntegrityError("regular-file SHA-256 differs from authority")
        return b"".join(chunks), actual

    def close(self) -> None:
        if not self._closed:
            _close(self.fd, self.counters)
            self._closed = True

    def __enter__(self) -> "RegularHandle":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _walk_parent(parts: tuple[bytes, ...], counters: ProbeCounters, *, configured: bool) -> tuple[int, bytes]:
    flags = _directory_flags()
    current = _open(b"/", flags, counters, dir_fd=None, configured=False)
    try:
        for component in parts[:-1]:
            next_fd = _open(component, flags, counters, dir_fd=current, configured=configured)
            try:
                info = _fstat(next_fd, counters)
                if not stat.S_ISDIR(info.st_mode):
                    raise ContractError("confined intermediate object is not a directory")
            except Exception:
                _close(next_fd, counters)
                raise
            _close(current, counters)
            current = next_fd
        return current, parts[-1]
    except Exception:
        _close(current, counters)
        raise


def open_absolute_directory(
    path: str | bytes | os.PathLike[str],
    counters: ProbeCounters,
    *,
    configured: bool = False,
) -> DirectoryHandle:
    parts = parse_absolute_path(path, counters.caps)
    parent, leaf = _walk_parent(parts, counters, configured=configured)
    try:
        fd = _open(leaf, _directory_flags(), counters, dir_fd=parent, configured=configured)
    finally:
        _close(parent, counters)
    try:
        info = _fstat(fd, counters)
        if not stat.S_ISDIR(info.st_mode):
            raise ContractError("confined root is not a directory")
    except Exception:
        _close(fd, counters)
        raise
    return DirectoryHandle(fd=fd, info=info, counters=counters, configured=configured)


def open_absolute_regular(
    path: str | bytes | os.PathLike[str],
    counters: ProbeCounters,
    *,
    byte_cap: int,
    configured: bool = False,
) -> RegularHandle:
    parts = parse_absolute_path(path, counters.caps)
    parent, leaf = _walk_parent(parts, counters, configured=configured)
    try:
        fd = _open(leaf, _regular_flags(), counters, dir_fd=parent, configured=configured)
    finally:
        _close(parent, counters)
    try:
        info = _fstat(fd, counters)
        require_regular_stat(info, byte_cap=byte_cap)
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~_required_flag("O_NONBLOCK"))
        return RegularHandle(fd=fd, before=info, counters=counters, configured=configured)
    except Exception:
        _close(fd, counters)
        raise


def open_regular_at(
    root_fd: int,
    relative: str | bytes,
    counters: ProbeCounters,
    *,
    byte_cap: int,
    configured: bool = False,
) -> RegularHandle:
    parts = parse_relative_components(relative, counters.caps)
    counters.charge_open(configured=configured)
    try:
        current = os.dup(root_fd)
    except OSError as exc:
        raise ContractError(f"confined dup failed: {exc.errno}") from exc
    try:
        counters.fd_opened()
    except Exception:
        os.close(current)
        raise
    try:
        for component in parts[:-1]:
            next_fd = _open(component, _directory_flags(), counters, dir_fd=current, configured=configured)
            try:
                info = _fstat(next_fd, counters)
                if not stat.S_ISDIR(info.st_mode):
                    raise ContractError("relative intermediate is not a directory")
            except Exception:
                _close(next_fd, counters)
                raise
            _close(current, counters)
            current = next_fd
        fd = _open(parts[-1], _regular_flags(), counters, dir_fd=current, configured=configured)
    finally:
        _close(current, counters)
    try:
        info = _fstat(fd, counters)
        require_regular_stat(info, byte_cap=byte_cap)
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~_required_flag("O_NONBLOCK"))
        return RegularHandle(fd=fd, before=info, counters=counters, configured=configured)
    except Exception:
        _close(fd, counters)
        raise


def open_directory_at(
    root_fd: int,
    relative: str | bytes,
    counters: ProbeCounters,
    *,
    configured: bool = False,
) -> DirectoryHandle:
    parts = parse_relative_components(relative, counters.caps)
    counters.charge_open(configured=configured)
    try:
        current = os.dup(root_fd)
    except OSError as exc:
        raise ContractError(f"confined dup failed: {exc.errno}") from exc
    try:
        counters.fd_opened()
    except Exception:
        os.close(current)
        raise
    try:
        for component in parts:
            next_fd = _open(component, _directory_flags(), counters, dir_fd=current, configured=configured)
            try:
                info = _fstat(next_fd, counters)
                if not stat.S_ISDIR(info.st_mode):
                    raise ContractError("relative object is not a directory")
            except Exception:
                _close(next_fd, counters)
                raise
            _close(current, counters)
            current = next_fd
        return DirectoryHandle(fd=current, info=info, counters=counters, configured=configured)
    except Exception:
        _close(current, counters)
        raise


@dataclass(frozen=True, slots=True)
class ImmediateInventory:
    entries: int
    name_bytes: int
    names_hash: str
    type_counts: dict[str, int]


def _classify_mode(mode: int) -> str:
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISREG(mode):
        return "regular"
    if stat.S_ISLNK(mode):
        return "symlink"
    return "other"


def scan_immediate(handle: DirectoryHandle) -> ImmediateInventory:
    counters = handle.counters
    rows: list[tuple[bytes, int]] = []
    # CPython duplicates an integer directory FD for scandir.  Reserve and
    # charge that owned descriptor before asking the runtime to create it.
    counters.fd_opened()
    try:
        iterator = os.scandir(handle.fd)
    except Exception:
        counters.fd_closed()
        raise
    try:
        while True:
            counters.charge_iterator()
            try:
                entry = next(iterator)
            except StopIteration:
                break
            name = os.fsencode(entry.name)
            try:
                name.decode("utf-8", "strict")
            except UnicodeError as exc:
                raise ContractError("directory entry name is not strict UTF-8") from exc
            if not name or name in {b".", b".."} or b"\x00" in name or b"/" in name:
                raise ContractError("directory entry has invalid raw name")
            counters.charge_entry(name)
            counters.charge_stat()
            try:
                info = os.stat(name, dir_fd=handle.fd, follow_symlinks=False)
            except OSError as exc:
                raise ContractError(f"immediate fstatat failed: {exc.errno}") from exc
            rows.append((name, stat.S_IFMT(info.st_mode)))
    finally:
        try:
            iterator.close()
        finally:
            counters.fd_closed()
    after = _fstat(handle.fd, counters)
    if not _same_stat(handle.info, after):
        raise IntegrityError("directory changed during immediate inventory")
    rows.sort(key=lambda item: item[0])
    type_counts = {"directory": 0, "regular": 0, "symlink": 0, "other": 0}
    entry_digests: list[bytes] = []
    for name, mode in rows:
        type_counts[_classify_mode(mode)] += 1
        entry_digests.append(H("source-immediate-entry-v1", Bytes(name), U64(mode)))
    names_hash = H("source-immediate-inventory-v1", U64(len(rows)), Bytes(b"".join(entry_digests))).hex()
    return ImmediateInventory(
        entries=len(rows),
        name_bytes=sum(len(name) for name, _ in rows),
        names_hash=names_hash,
        type_counts=type_counts,
    )


def list_raw_names(
    directory_fd: int,
    counters: ProbeCounters,
    *,
    maximum: int = 16,
) -> tuple[bytes, ...]:
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
        raise ContractError("directory name cap must be nonnegative")
    names: list[bytes] = []
    counters.fd_opened()
    try:
        iterator = os.scandir(directory_fd)
    except Exception:
        counters.fd_closed()
        raise
    try:
        while True:
            counters.charge_closed_set_iterator()
            try:
                entry = next(iterator)
            except StopIteration:
                break
            name = os.fsencode(entry.name)
            counters.charge_closed_set_name(name)
            if not name or name in {b".", b".."} or b"/" in name or b"\x00" in name:
                raise ContractError("directory closed set contains an unsafe name")
            try:
                name.decode("utf-8", "strict")
            except UnicodeError as exc:
                raise ContractError("directory closed set contains a non-UTF-8 name") from exc
            names.append(name)
            if len(names) > maximum:
                raise ContractError("directory closed-set entry cap exceeded")
    finally:
        try:
            iterator.close()
        finally:
            counters.fd_closed()
    return tuple(sorted(names))
