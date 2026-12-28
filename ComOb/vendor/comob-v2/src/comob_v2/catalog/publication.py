"""Durable single-attempt CLAIM and no-replace probe publication."""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import fcntl
import hashlib
import os
import stat
from typing import Any, Callable, Mapping

from comob_v2.catalog.admission import (
    ProbeAuthority,
    output_binding_hash,
    source_probe_claim_hash,
    source_probe_ready_hash,
    source_probe_report_hash,
)
from comob_v2.catalog.confined_fs import (
    DirectoryHandle,
    ProbeCounters,
    list_raw_names,
    open_absolute_directory,
    open_directory_at,
    open_regular_at,
    parse_absolute_path,
    validate_probe_counter_record,
)
from comob_v2.catalog.models import DEFAULT_CAPS, ProbeCaps, digest_bytes
from comob_v2.catalog.probe import validate_probe_report
from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H
from comob_v2.contracts.schemas import validate_record

CLAIM_PARTIAL = b".CLAIM.json.partial"
CLAIM_NAME = b"CLAIM.json"
STAGING_NAME = b".c1-schema-probe-v1.partial"
FINAL_NAME = b"c1-schema-probe-v1"
REPORT_NAME = b"report.json"
READY_NAME = b"READY.json"
EMPTY_SET: tuple[bytes, ...] = ()
CLAIM_SET = (CLAIM_NAME,)
FINAL_SET = (CLAIM_NAME, FINAL_NAME)
MEMBER_SET = (READY_NAME, REPORT_NAME)
RENAME_NOREPLACE = 1

CrashHook = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class PublicationResult:
    status: str
    claim_hash: str
    report_semantic_hash: str | None = None
    report_sha256: str | None = None
    ready_hash: str | None = None
    ready_file_sha256: str | None = None
    sealed_directory_hash: str | None = None
    report: dict[str, Any] | None = None


def _rename_noreplace(directory_fd: int, old_name: bytes, new_name: bytes) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(library, "renameat2", None)
    if renameat2 is None:
        raise ContractError("renameat2(RENAME_NOREPLACE) is unavailable")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(directory_fd, old_name, directory_fd, new_name, RENAME_NOREPLACE) != 0:
        error = ctypes.get_errno()
        raise ContractError(f"renameat2(RENAME_NOREPLACE) failed: {error}")


def _file_bytes(record: Mapping[str, Any], expected_schema: str, cap: int) -> bytes:
    validate_record(record, expected_schema=expected_schema)
    payload = canonical_dumps(dict(record))
    result = payload + b"\n"
    if len(result) > cap:
        raise ContractError(f"{expected_schema} file exceeds its byte cap")
    return result


def _decode_file_bytes(data: bytes, expected_schema: str, cap: int) -> dict[str, Any]:
    if len(data) > cap:
        raise ContractError(f"{expected_schema} file exceeds its byte cap")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ContractError(f"{expected_schema} file must end in exactly one LF")
    value = strict_loads(data[:-1], require_canonical=True)
    if not isinstance(value, dict):
        raise ContractError(f"{expected_schema} file must contain one object")
    validate_record(value, expected_schema=expected_schema)
    return value


def _same_identity(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    ) == (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )


def _read_regular_at(
    directory_fd: int,
    name: bytes,
    counters: ProbeCounters,
    *,
    cap: int,
) -> tuple[bytes, os.stat_result]:
    with open_regular_at(directory_fd, name, counters, byte_cap=cap) as handle:
        data, _ = handle.read_all(byte_cap=cap, charge_manifest_reads=False)
        return data, handle.before


def _create_file_at(
    directory_fd: int,
    name: bytes,
    data: bytes,
    counters: ProbeCounters,
    *,
    event: Callable[[str], None],
    prefix: str,
) -> None:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    counters.charge_open()
    try:
        fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
    except OSError as exc:
        raise ContractError(f"exclusive publication file create failed: {exc.errno}") from exc
    try:
        counters.fd_opened()
    except Exception:
        os.close(fd)
        raise
    event(prefix + "_created")
    try:
        counters.charge_stat()
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != 0:
            raise IntegrityError("new publication object is not an empty regular file")
        offset = 0
        while offset < len(data):
            counters.check_resources()
            try:
                written = os.write(fd, data[offset : offset + counters.caps.read_chunk])
            except OSError as exc:
                raise ContractError(f"bounded publication write failed: {exc.errno}") from exc
            if written <= 0:
                raise ContractError("bounded publication write made no progress")
            offset += written
        event(prefix + "_written")
        os.fsync(fd)
        event(prefix + "_fsynced")
        os.lseek(fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = len(data)
        while remaining:
            counters.check_resources()
            chunk = os.read(fd, min(remaining, counters.caps.read_chunk))
            if not chunk:
                raise IntegrityError("publication same-FD readback ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(fd, 1):
            raise IntegrityError("publication same-FD readback found trailing bytes")
        if b"".join(chunks) != data:
            raise IntegrityError("publication same-FD readback mismatch")
        counters.charge_stat()
        after = os.fstat(fd)
        if not stat.S_ISREG(after.st_mode) or after.st_size != len(data):
            raise IntegrityError("publication file identity/size changed")
        event(prefix + "_readback")
    finally:
        try:
            os.close(fd)
        finally:
            counters.fd_closed()


def sealed_directory_hash(report_sha256: str, ready_file_sha256: str) -> str:
    try:
        report_digest = bytes.fromhex(report_sha256)
        ready_digest = bytes.fromhex(ready_file_sha256)
    except ValueError as exc:
        raise ContractError("sealed-directory inputs must be hexadecimal") from exc
    if len(report_digest) != 32 or report_digest.hex() != report_sha256:
        raise ContractError("report file digest is not canonical")
    if len(ready_digest) != 32 or ready_digest.hex() != ready_file_sha256:
        raise ContractError("READY file digest is not canonical")
    return H(
        "source-probe-sealed-directory-v1",
        Bytes(report_digest),
        Bytes(ready_digest),
    ).hex()


class PublicationSession:
    """Hold the output-root lock from pre-claim inspection through sealing."""

    def __init__(
        self,
        *,
        output_root: str,
        base_operational: Mapping[str, Any],
        authority: ProbeAuthority,
        caps: ProbeCaps = DEFAULT_CAPS,
        crash_hook: CrashHook | None = None,
    ) -> None:
        self.output_root = output_root
        self.base_operational = dict(base_operational)
        self.authority = authority
        self.caps = caps
        self.counters = ProbeCounters(caps=caps)
        self.crash_hook = crash_hook
        self.root: DirectoryHandle | None = None
        self._claimed = False
        self._source_dispatched = False
        self._probe_counters: dict[str, int] | None = None

    def _event(self, name: str) -> None:
        self.counters.check_resources()
        if self.crash_hook is not None:
            self.crash_hook(name)

    def __enter__(self) -> "PublicationSession":
        parts = parse_absolute_path(self.output_root, self.caps)
        raw_path = b"/" + b"/".join(parts)
        canonical_path = raw_path.decode("utf-8", "strict")
        if canonical_path != self.output_root:
            raise ContractError("output root must use exact canonical path bytes")
        parent_path = b"/" + b"/".join(parts[:-1])
        if parent_path == b"/":
            raise ContractError("output root directly under / is unsupported")
        with open_absolute_directory(parent_path, self.counters) as parent:
            if (parent.info.st_dev, parent.info.st_ino) != (
                self.base_operational["parent_dev"],
                self.base_operational["parent_ino"],
            ):
                raise IntegrityError("output parent identity differs from base admission")
        root = open_absolute_directory(raw_path, self.counters)
        try:
            if parts[-1].decode("utf-8") != self.base_operational["root_leaf"]:
                raise IntegrityError("output root leaf differs from base admission")
            if (root.info.st_dev, root.info.st_ino) != (
                self.base_operational["root_dev"],
                self.base_operational["root_ino"],
            ):
                raise IntegrityError("output root identity differs from base admission")
            actual_output_hash = output_binding_hash(
                canonical_path,
                root.info.st_dev,
                root.info.st_ino,
            )
            if actual_output_hash != self.authority.output_binding_hash:
                raise IntegrityError("output root differs from probe execution binding")
            try:
                fcntl.flock(root.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                raise ContractError("probe output root is locked by another owner") from exc
        except Exception:
            root.close()
            raise
        self.root = root
        return self

    def close(self) -> None:
        if self.root is not None:
            self.root.close()
            self.root = None

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def root_fd(self) -> int:
        if self.root is None:
            raise IntegrityError("publication session is not open")
        return self.root.fd

    def _claim_bytes(self) -> bytes:
        return _file_bytes(self.authority.claim_record(), "source-probe-claim-v1", self.caps.ready_bytes)

    def _verify_claim(self) -> tuple[str, str]:
        expected = self._claim_bytes()
        observed, _ = _read_regular_at(
            self.root_fd,
            CLAIM_NAME,
            self.counters,
            cap=self.caps.ready_bytes,
        )
        record = _decode_file_bytes(observed, "source-probe-claim-v1", self.caps.ready_bytes)
        if observed != expected or record != self.authority.claim_record():
            raise IntegrityError("CLAIM.json does not bind the admitted execution")
        return source_probe_claim_hash(record), hashlib.sha256(observed).hexdigest()

    def inspect(self, *, expected_sealed_directory_hash: str | None = None) -> PublicationResult | None:
        if expected_sealed_directory_hash is not None:
            digest_bytes(expected_sealed_directory_hash, "expected sealed-directory hash")
        names = list_raw_names(self.root_fd, self.counters, maximum=4)
        if names == EMPTY_SET:
            if expected_sealed_directory_hash is not None:
                raise IntegrityError("externally expected sealed probe result is absent")
            return None
        if names == CLAIM_SET:
            if expected_sealed_directory_hash is not None:
                raise IntegrityError("externally expected sealed probe result is incomplete")
            claim_hash, _ = self._verify_claim()
            return PublicationResult(status="ATTEMPT_ALREADY_CLAIMED", claim_hash=claim_hash)
        if names == FINAL_SET:
            if expected_sealed_directory_hash is None:
                raise IntegrityError("sealed probe replay requires an external expected digest")
            result = self._verify_final(status="ALREADY_SEALED")
            if result.sealed_directory_hash != expected_sealed_directory_hash:
                raise IntegrityError("sealed probe result differs from the external expected digest")
            return result
        raise IntegrityError("probe output root is not an accepted closed state")

    def claim(self) -> str:
        self._event("before_empty_check")
        if list_raw_names(self.root_fd, self.counters, maximum=4) != EMPTY_SET:
            raise IntegrityError("new probe attempt requires an exactly empty output root")
        claim_bytes = self._claim_bytes()
        _create_file_at(
            self.root_fd,
            CLAIM_PARTIAL,
            claim_bytes,
            self.counters,
            event=self._event,
            prefix="claim_partial",
        )
        _decode_file_bytes(claim_bytes, "source-probe-claim-v1", self.caps.ready_bytes)
        _rename_noreplace(self.root_fd, CLAIM_PARTIAL, CLAIM_NAME)
        self._event("claim_renamed")
        os.fsync(self.root_fd)
        self._event("claim_parent_fsynced")
        claim_hash, _ = self._verify_claim()
        self._event("claim_reopened")
        if list_raw_names(self.root_fd, self.counters, maximum=4) != CLAIM_SET:
            raise IntegrityError("claim publication did not leave its exact closed set")
        self._event("claim_closed_set_verified")
        self._claimed = True
        return claim_hash

    def authorize_source_dispatch(self) -> None:
        if not self._claimed:
            raise IntegrityError("source dispatch requires a claim created by this session")
        self._verify_claim()
        if list_raw_names(self.root_fd, self.counters, maximum=4) != CLAIM_SET:
            raise IntegrityError("source dispatch fence changed after claim publication")
        self._event("before_source_dispatch")
        self._source_dispatched = True

    def absorb_probe_counters(self, observed: Mapping[str, int]) -> None:
        """Merge the finished child budget before any final-output syscall."""

        if not self._claimed or not self._source_dispatched:
            raise IntegrityError("probe counters require the durable source-dispatch fence")
        if self._probe_counters is not None:
            raise IntegrityError("probe child counters may be absorbed only once")
        child = validate_probe_counter_record(
            dict(observed),
            self.caps,
            successful_child=True,
            expected_configured_open_calls=self.authority.expected_configured_open_calls,
            expected_configured_object_count=self.authority.expected_configured_object_count,
        )

        additive = (
            "immediate_entries",
            "immediate_name_bytes",
            "iterator_calls",
            "open_calls",
            "payload_bytes_read",
            "read_calls",
            "stat_calls",
        )
        for name in additive:
            setattr(self.counters, name, getattr(self.counters, name) + child[name])
        self.counters.configured_open_calls += child["configured_open_calls"]
        child_peak = child["peak_fds"]
        self.counters.peak_fds = max(
            self.counters.peak_fds,
            self.counters.live_fds + 1 + child_peak,
        )
        self.counters.peak_rss = max(self.counters.peak_rss, child["peak_rss"])
        if self.counters.open_calls > self.caps.open_calls:
            raise ContractError("source_probe_open_call_cap")
        if self.counters.stat_calls > self.caps.stat_calls:
            raise ContractError("source_probe_stat_call_cap")
        if self.counters.iterator_calls > self.caps.iterator_calls:
            raise ContractError("source_probe_iterator_call_cap")
        if self.counters.read_calls > self.caps.read_calls:
            raise ContractError("source_probe_read_call_cap")
        if self.counters.peak_fds > self.caps.live_fds:
            raise ContractError("source_probe_live_fd_cap")
        if self.counters.immediate_entries > self.caps.immediate_entries:
            raise ContractError("source_probe_immediate_entry_cap")
        if self.counters.immediate_name_bytes > self.caps.aggregate_name_bytes:
            raise ContractError("source_probe_aggregate_name_byte_cap")
        if self.counters.payload_bytes_read != 0:
            raise IntegrityError("zero-locator probe reported payload bytes")
        self.counters.check_resources()
        self._probe_counters = child

    def _validate_report(
        self,
        report: Mapping[str, Any],
        *,
        child_counters: Mapping[str, int],
    ) -> dict[str, Any]:
        return validate_probe_report(
            report,
            expected_source_policy_hash=self.authority.source_policy_hash,
            expected_manifest_sha256=self.authority.manifest_sha256,
            expected_manifest_size=self.authority.manifest_size,
            caps=self.caps,
            child_counters=child_counters,
            expected_configured_open_calls=self.authority.expected_configured_open_calls,
            expected_configured_object_count=self.authority.expected_configured_object_count,
        )

    def _ready_record(
        self,
        report_bytes: bytes,
        report: Mapping[str, Any],
        claim_file_sha256: str,
        probe_counters: Mapping[str, int],
    ) -> dict[str, Any]:
        sealed_counters = validate_probe_counter_record(
            dict(probe_counters),
            self.caps,
            successful_child=True,
            expected_configured_open_calls=self.authority.expected_configured_open_calls,
            expected_configured_object_count=self.authority.expected_configured_object_count,
        )
        result: dict[str, Any] = {
            "schema": "source-probe-ready-v1",
            "status": "COMPLETE",
            "member_names": ["READY.json", "report.json"],
            "report_file": "report.json",
            "report_size": len(report_bytes),
            "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "report_semantic_hash": source_probe_report_hash(report),
            "probe_counters": sealed_counters,
            "claim_file": "CLAIM.json",
            "claim_file_sha256": claim_file_sha256,
            **self.authority.ready_bindings(),
        }
        validate_record(result, expected_schema="source-probe-ready-v1")
        return result

    def publish(self, report: Mapping[str, Any]) -> PublicationResult:
        if not self._claimed or not self._source_dispatched:
            raise IntegrityError("final publication requires the durable source-dispatch fence")
        if self._probe_counters is None:
            raise IntegrityError("final publication requires complete probe child counters")
        validated_report = self._validate_report(report, child_counters=self._probe_counters)
        if list_raw_names(self.root_fd, self.counters, maximum=4) != CLAIM_SET:
            raise IntegrityError("output root changed before final staging")
        report_bytes = _file_bytes(validated_report, "source-probe-report-v1", self.caps.report_bytes)
        _, claim_file_sha256 = self._verify_claim()
        ready = self._ready_record(
            report_bytes,
            validated_report,
            claim_file_sha256,
            self._probe_counters,
        )
        ready_bytes = _file_bytes(ready, "source-probe-ready-v1", self.caps.ready_bytes)

        try:
            os.mkdir(STAGING_NAME, mode=0o700, dir_fd=self.root_fd)
        except OSError as exc:
            raise ContractError(f"exclusive probe staging directory create failed: {exc.errno}") from exc
        self._event("staging_created")
        with open_directory_at(self.root_fd, STAGING_NAME, self.counters) as staging:
            _create_file_at(
                staging.fd,
                REPORT_NAME,
                report_bytes,
                self.counters,
                event=self._event,
                prefix="report",
            )
            _create_file_at(
                staging.fd,
                READY_NAME,
                ready_bytes,
                self.counters,
                event=self._event,
                prefix="ready",
            )
            if list_raw_names(staging.fd, self.counters, maximum=2) != MEMBER_SET:
                raise IntegrityError("probe staging member set is not closed")
            observed_report, _ = _read_regular_at(
                staging.fd, REPORT_NAME, self.counters, cap=self.caps.report_bytes
            )
            observed_ready, _ = _read_regular_at(
                staging.fd, READY_NAME, self.counters, cap=self.caps.ready_bytes
            )
            if observed_report != report_bytes or observed_ready != ready_bytes:
                raise IntegrityError("probe staging readback differs from staged bytes")
            os.fsync(staging.fd)
            self._event("staging_fsynced")

        _rename_noreplace(self.root_fd, STAGING_NAME, FINAL_NAME)
        self._event("final_renamed")
        os.fsync(self.root_fd)
        self._event("final_parent_fsynced")
        if list_raw_names(self.root_fd, self.counters, maximum=4) != FINAL_SET:
            raise IntegrityError("final probe publication did not retain CLAIM fence")
        result = self._verify_final(status="SEALED")
        self._event("final_reverified")
        return result

    def _verify_final(self, *, status: str) -> PublicationResult:
        claim_hash, claim_file_sha256 = self._verify_claim()
        with open_directory_at(self.root_fd, FINAL_NAME, self.counters) as final:
            before = final.info
            try:
                members = list_raw_names(final.fd, self.counters, maximum=2)
            except ContractError as exc:
                raise IntegrityError("sealed probe directory member set is not closed") from exc
            if members != MEMBER_SET:
                raise IntegrityError("sealed probe directory member set is not closed")
            report_bytes, _ = _read_regular_at(
                final.fd, REPORT_NAME, self.counters, cap=self.caps.report_bytes
            )
            ready_bytes, _ = _read_regular_at(
                final.fd, READY_NAME, self.counters, cap=self.caps.ready_bytes
            )
            report = _decode_file_bytes(report_bytes, "source-probe-report-v1", self.caps.report_bytes)
            ready = _decode_file_bytes(ready_bytes, "source-probe-ready-v1", self.caps.ready_bytes)
            sealed_counters = validate_probe_counter_record(
                ready["probe_counters"],
                self.caps,
                successful_child=True,
                expected_configured_open_calls=self.authority.expected_configured_open_calls,
                expected_configured_object_count=self.authority.expected_configured_object_count,
            )
            report = self._validate_report(report, child_counters=sealed_counters)
            expected_ready = self._ready_record(
                report_bytes,
                report,
                claim_file_sha256,
                sealed_counters,
            )
            if ready != expected_ready or ready_bytes != _file_bytes(
                expected_ready, "source-probe-ready-v1", self.caps.ready_bytes
            ):
                raise IntegrityError("READY.json does not bind exact report/claim/authority bytes")
            self.counters.charge_stat()
            after = os.fstat(final.fd)
            if not _same_identity(before, after):
                raise IntegrityError("sealed probe directory changed during verification")
        if list_raw_names(self.root_fd, self.counters, maximum=4) != FINAL_SET:
            raise IntegrityError("output root changed during sealed verification")
        report_sha256 = hashlib.sha256(report_bytes).hexdigest()
        ready_file_sha256 = hashlib.sha256(ready_bytes).hexdigest()
        return PublicationResult(
            status=status,
            claim_hash=claim_hash,
            report_semantic_hash=source_probe_report_hash(report),
            report_sha256=report_sha256,
            ready_hash=source_probe_ready_hash(ready),
            ready_file_sha256=ready_file_sha256,
            sealed_directory_hash=sealed_directory_hash(report_sha256, ready_file_sha256),
            report=report,
        )
