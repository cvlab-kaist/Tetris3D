"""Bounded, zero-locator C1 source-schema probe.

The probe observes one admitted CSV manifest and the immediate entry set of
the admitted 3D-FRONT root.  It never resolves a CSV locator, descends into a
3D-FRONT child, or opens a payload/GLB.
"""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing
import os
import queue
import signal
import threading
import time
import unicodedata
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from comob_v2.catalog.admission import control_instruction_set_hash
from comob_v2.catalog.confined_fs import (
    DirectoryHandle,
    ProbeCounters,
    configured_counter_shape,
    open_absolute_directory,
    open_absolute_regular,
    scan_immediate,
    validate_probe_counter_record,
)
from comob_v2.catalog.models import (
    DEFAULT_CAPS,
    LOGICAL_ROOT_ORDER,
    ProbeCaps,
    source_policy_hash,
    source_root_map_digest,
)
from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.schemas import validate_record

SourceDispatchHook = Callable[[], None]
RESULT_FRAME_OVERHEAD_BYTES = 65_536
ERROR_TEXT_BYTES = 4_096
CHILD_RESULT_SCHEMA = "source-probe-child-result-v1"


@dataclass(frozen=True, slots=True)
class CsvProbeSummary:
    header: tuple[str, ...]
    data_records: int
    logical_records: int
    physical_lines: int
    field_count_histogram: tuple[tuple[int, int], ...]
    contains_shared: int
    does_not_contain_shared: int


@dataclass(frozen=True, slots=True)
class ProbeResult:
    report: dict[str, Any]
    counters: dict[str, int]


def _expected_counter_shape(
    source_root_map: Mapping[str, Any],
    control_instruction_paths: Sequence[str],
    caps: ProbeCaps,
) -> tuple[int, int]:
    paths = (
        *tuple(control_instruction_paths),
        *(entry["path"] for entry in source_root_map["roots"]),
        source_root_map["manifest"]["path"],
    )
    return configured_counter_shape(paths, caps)


def child_result_frame_cap(caps: ProbeCaps = DEFAULT_CAPS) -> int:
    # report_bytes includes the required trailing LF, while the report nested
    # in the child frame is the canonical JSON payload without that LF.
    return caps.report_bytes - 1 + RESULT_FRAME_OVERHEAD_BYTES


def validate_probe_report(
    report: Mapping[str, Any],
    *,
    expected_source_policy_hash: str,
    expected_manifest_sha256: str,
    expected_manifest_size: int,
    caps: ProbeCaps = DEFAULT_CAPS,
    child_counters: Mapping[str, int] | None = None,
    expected_configured_open_calls: int | None = None,
    expected_configured_object_count: int | None = None,
) -> dict[str, Any]:
    """Bind a semantic report to policy and prove its closed arithmetic."""

    validate_record(report, expected_schema="source-probe-report-v1")
    result = dict(report)
    if result["source_policy_hash"] != expected_source_policy_hash:
        raise IntegrityError("source probe report policy differs from execution authority")
    if result["manifest_sha256"] != expected_manifest_sha256:
        raise IntegrityError("source probe report manifest digest differs from source policy")
    if result["manifest_size"] != expected_manifest_size:
        raise IntegrityError("source probe report manifest size differs from source policy")
    if result["manifest_size"] > caps.manifest_bytes:
        raise ContractError("source_probe_manifest_byte_cap")

    header = result["header"]
    encoded_header = tuple(item.encode("utf-8", "strict") for item in header)
    if (
        not encoded_header
        or any(not item or b"\x00" in item or len(item) > caps.csv_field_bytes for item in encoded_header)
        or len(encoded_header) > caps.csv_fields
        or len(set(encoded_header)) != len(encoded_header)
        or sum(map(len, encoded_header)) > caps.csv_record_field_bytes
        or any(unicodedata.normalize("NFC", item) != item for item in header)
    ):
        raise IntegrityError("source probe report header is not a possible observed header")
    minimum_header_bytes = 0
    header_embedded_lines = 0
    for raw in encoded_header:
        index = 0
        while index < len(raw):
            if raw[index] == 0x0D:
                if index + 1 >= len(raw) or raw[index + 1] != 0x0A:
                    raise IntegrityError("source probe report header contains a bare CR")
                header_embedded_lines += 1
                index += 2
                continue
            if raw[index] == 0x0A:
                raise IntegrityError("source probe report header contains a bare LF")
            index += 1
        if any(token in raw for token in (b",", b'"', b"\r", b"\n")):
            minimum_header_bytes += len(raw) + raw.count(b'"') + 2
        else:
            minimum_header_bytes += len(raw)
    minimum_header_bytes += len(encoded_header) - 1
    if expected_manifest_size < minimum_header_bytes:
        raise IntegrityError("source probe report header cannot fit in the admitted manifest")

    data_records = result["csv_data_records"]
    logical_records = result["csv_logical_records"]
    physical_lines = result["csv_physical_lines"]
    if data_records > caps.csv_data_records or logical_records != data_records + 1:
        raise IntegrityError("source probe report logical-record arithmetic is impossible")
    if logical_records > caps.csv_logical_records or not logical_records <= physical_lines <= caps.csv_physical_lines:
        raise IntegrityError("source probe report physical-line arithmetic is impossible")
    data_embedded_lines = physical_lines - logical_records - header_embedded_lines
    if data_embedded_lines < 0 or (data_records == 0 and data_embedded_lines != 0):
        raise IntegrityError("source probe report physical-line arithmetic is impossible")

    histogram_total = 0
    previous_field_count = 0
    for row in result["field_count_histogram"]:
        field_count = row["field_count"]
        records = row["records"]
        if not previous_field_count < field_count <= caps.csv_fields or records <= 0:
            raise IntegrityError("source probe report field histogram is noncanonical")
        previous_field_count = field_count
        histogram_total += records
    if histogram_total != data_records:
        raise IntegrityError("source probe report field histogram total mismatch")

    minimum_data_bytes = sum((row["field_count"] - 1) * row["records"] for row in result["field_count_histogram"])
    if data_embedded_lines:
        # At least one data field must be quoted to contain an embedded CRLF.
        # All embedded lines can share that one pair of quotes in the minimum.
        minimum_data_bytes += 2
    elif data_records and minimum_data_bytes == 0:
        # An unterminated final empty record is not emitted by the scanner; at
        # least one byte is needed unless some row already contains a comma.
        minimum_data_bytes = 1
    minimum_manifest_bytes = (
        minimum_header_bytes
        + 2 * data_records
        + minimum_data_bytes
        + 2 * data_embedded_lines
    )
    if expected_manifest_size < minimum_manifest_bytes:
        raise IntegrityError("source probe report records cannot fit in the admitted manifest")

    locator_counts = result["locator_form_counts"]
    if locator_counts["contains_shared"] + locator_counts["does_not_contain_shared"] != data_records:
        raise IntegrityError("source probe report locator-form total mismatch")
    front_entries = result["front_immediate_entries"]
    front_name_bytes = result["front_immediate_name_bytes"]
    if front_entries > caps.immediate_entries or front_name_bytes > caps.aggregate_name_bytes:
        raise ContractError("source probe report immediate inventory exceeds its cap")
    if not front_entries <= front_name_bytes <= front_entries * caps.one_name_bytes:
        raise IntegrityError("source probe report immediate name-byte arithmetic is impossible")
    if sum(result["front_type_counts"].values()) != front_entries:
        raise IntegrityError("source probe report immediate type total mismatch")

    payload = canonical_dumps(result)
    if len(payload) + 1 > caps.report_bytes:
        raise ContractError("source_probe_report_byte_cap")

    if child_counters is not None:
        if expected_configured_open_calls is None or expected_configured_object_count is None:
            raise IntegrityError("source probe report requires exact admitted-path counter expectations")
        counters = validate_probe_counter_record(
            dict(child_counters),
            caps,
            successful_child=True,
            expected_configured_open_calls=expected_configured_open_calls,
            expected_configured_object_count=expected_configured_object_count,
        )
        expected_reads = (expected_manifest_size + caps.read_chunk - 1) // caps.read_chunk + 1
        if counters["read_calls"] != expected_reads:
            raise IntegrityError("source probe child manifest-read count mismatch")
        if counters["immediate_entries"] != front_entries:
            raise IntegrityError("source probe report/child entry count mismatch")
        if counters["immediate_name_bytes"] != front_name_bytes:
            raise IntegrityError("source probe report/child name-byte count mismatch")
        if counters["payload_bytes_read"] != result["payload_bytes"]:
            raise IntegrityError("source probe report/child payload-byte count mismatch")
    return result


class _RawRecordScanner:
    """Yield exact RFC-4180 logical-record bytes without their terminator."""

    _START = 0
    _UNQUOTED = 1
    _QUOTED = 2
    _AFTER_QUOTE = 3

    def __init__(self, data: bytes, caps: ProbeCaps) -> None:
        self._data = data
        self._caps = caps
        self.physical_lines = 0
        self.logical_records = 0

    def _charge_line(self) -> None:
        self.physical_lines += 1
        if self.physical_lines > self._caps.csv_physical_lines:
            raise ContractError("source_probe_csv_physical_line_cap")

    def _emit(self, start: int, end: int) -> bytes:
        size = end - start
        if size > self._caps.csv_record_bytes:
            raise ContractError("source_probe_csv_record_byte_cap")
        self.logical_records += 1
        if self.logical_records > self._caps.csv_logical_records:
            raise ContractError("source_probe_csv_logical_record_cap")
        return self._data[start:end]

    def __iter__(self) -> Iterator[bytes]:
        data = self._data
        size = len(data)
        state = self._START
        record_start = 0
        index = 0
        while index < size:
            value = data[index]
            if value == 0:
                raise ContractError("source_probe_csv_nul")
            if state == self._START:
                if value == 0x22:
                    state = self._QUOTED
                elif value == 0x2C:
                    pass
                elif value == 0x0D:
                    if index + 1 >= size or data[index + 1] != 0x0A:
                        raise ContractError("source_probe_csv_bare_cr")
                    self._charge_line()
                    yield self._emit(record_start, index)
                    index += 2
                    record_start = index
                    state = self._START
                    continue
                elif value == 0x0A:
                    raise ContractError("source_probe_csv_bare_lf")
                else:
                    state = self._UNQUOTED
            elif state == self._UNQUOTED:
                if value == 0x22:
                    raise ContractError("source_probe_csv_quote_in_unquoted_field")
                if value == 0x2C:
                    state = self._START
                elif value == 0x0D:
                    if index + 1 >= size or data[index + 1] != 0x0A:
                        raise ContractError("source_probe_csv_bare_cr")
                    self._charge_line()
                    yield self._emit(record_start, index)
                    index += 2
                    record_start = index
                    state = self._START
                    continue
                elif value == 0x0A:
                    raise ContractError("source_probe_csv_bare_lf")
            elif state == self._QUOTED:
                if value == 0x22:
                    state = self._AFTER_QUOTE
                elif value == 0x0D:
                    if index + 1 >= size or data[index + 1] != 0x0A:
                        raise ContractError("source_probe_csv_bare_cr")
                    self._charge_line()
                    index += 2
                    if index - record_start > self._caps.csv_record_bytes:
                        raise ContractError("source_probe_csv_record_byte_cap")
                    continue
                elif value == 0x0A:
                    raise ContractError("source_probe_csv_bare_lf")
            else:
                if value == 0x22:
                    state = self._QUOTED
                elif value == 0x2C:
                    state = self._START
                elif value == 0x0D:
                    if index + 1 >= size or data[index + 1] != 0x0A:
                        raise ContractError("source_probe_csv_bare_cr")
                    self._charge_line()
                    yield self._emit(record_start, index)
                    index += 2
                    record_start = index
                    state = self._START
                    continue
                else:
                    raise ContractError("source_probe_csv_bytes_after_closing_quote")
            if index - record_start + 1 > self._caps.csv_record_bytes:
                raise ContractError("source_probe_csv_record_byte_cap")
            index += 1

        if state == self._QUOTED:
            raise ContractError("source_probe_csv_unclosed_quote")
        if record_start < size:
            self._charge_line()
            yield self._emit(record_start, size)


def _decode_record(raw: bytes, caps: ProbeCaps) -> tuple[bytes, ...]:
    fields: list[bytes] = []
    field = bytearray()
    state = _RawRecordScanner._START
    index = 0

    def finish_field() -> None:
        value = bytes(field)
        if len(value) > caps.csv_field_bytes:
            raise ContractError("source_probe_csv_field_byte_cap")
        try:
            value.decode("utf-8", "strict")
        except UnicodeError as exc:
            raise ContractError("source_probe_csv_invalid_utf8") from exc
        fields.append(value)
        if len(fields) > caps.csv_fields:
            raise ContractError("source_probe_csv_field_count_cap")
        if sum(map(len, fields)) > caps.csv_record_field_bytes:
            raise ContractError("source_probe_csv_decoded_record_byte_cap")
        field.clear()

    while index < len(raw):
        value = raw[index]
        if value == 0:
            raise ContractError("source_probe_csv_nul")
        if state == _RawRecordScanner._START:
            if value == 0x22:
                state = _RawRecordScanner._QUOTED
            elif value == 0x2C:
                finish_field()
            elif value in (0x0D, 0x0A):
                raise ContractError("source_probe_csv_unquoted_line_break")
            else:
                field.append(value)
                state = _RawRecordScanner._UNQUOTED
        elif state == _RawRecordScanner._UNQUOTED:
            if value == 0x2C:
                finish_field()
                state = _RawRecordScanner._START
            elif value == 0x22 or value in (0x0D, 0x0A):
                raise ContractError("source_probe_csv_invalid_unquoted_byte")
            else:
                field.append(value)
        elif state == _RawRecordScanner._QUOTED:
            if value == 0x22:
                state = _RawRecordScanner._AFTER_QUOTE
            elif value == 0x0D:
                if index + 1 >= len(raw) or raw[index + 1] != 0x0A:
                    raise ContractError("source_probe_csv_bare_cr")
                field.extend(b"\r\n")
                index += 1
            elif value == 0x0A:
                raise ContractError("source_probe_csv_bare_lf")
            else:
                field.append(value)
        else:
            if value == 0x22:
                field.append(0x22)
                state = _RawRecordScanner._QUOTED
            elif value == 0x2C:
                finish_field()
                state = _RawRecordScanner._START
            else:
                raise ContractError("source_probe_csv_bytes_after_closing_quote")
        if len(field) > caps.csv_field_bytes:
            raise ContractError("source_probe_csv_field_byte_cap")
        index += 1
    if state == _RawRecordScanner._QUOTED:
        raise ContractError("source_probe_csv_unclosed_quote")
    finish_field()
    return tuple(fields)


def _has_shared_component(fields: Iterable[bytes]) -> bool:
    return any(any(component == b"shared" for component in field.split(b"/")) for field in fields)


def parse_manifest_csv(
    data: bytes,
    *,
    caps: ProbeCaps = DEFAULT_CAPS,
    counters: ProbeCounters | None = None,
) -> CsvProbeSummary:
    if not isinstance(data, bytes):
        raise ContractError("source probe manifest must be bytes")
    if len(data) > caps.manifest_bytes:
        raise ContractError("source_probe_manifest_byte_cap")
    scanner = _RawRecordScanner(data, caps)
    header: tuple[str, ...] | None = None
    data_records = 0
    histogram: dict[int, int] = {}
    contains_shared = 0
    does_not_contain_shared = 0
    for ordinal, raw in enumerate(scanner):
        fields = _decode_record(raw, caps)
        if ordinal == 0:
            if not fields or any(not item for item in fields) or len(set(fields)) != len(fields):
                raise ContractError("source_probe_csv_header_empty_or_duplicate")
            decoded = tuple(item.decode("utf-8", "strict") for item in fields)
            if any(unicodedata.normalize("NFC", item) != item for item in decoded):
                raise ContractError("source_probe_csv_header_non_nfc")
            header = decoded
        else:
            data_records += 1
            if data_records > caps.csv_data_records:
                raise ContractError("source_probe_csv_data_record_cap")
            histogram[len(fields)] = histogram.get(len(fields), 0) + 1
            if _has_shared_component(fields):
                contains_shared += 1
            else:
                does_not_contain_shared += 1
        if counters is not None:
            counters.check_resources()
    if header is None:
        raise ContractError("source_probe_csv_missing_header")
    return CsvProbeSummary(
        header=header,
        data_records=data_records,
        logical_records=scanner.logical_records,
        physical_lines=scanner.physical_lines,
        field_count_histogram=tuple(sorted(histogram.items())),
        contains_shared=contains_shared,
        does_not_contain_shared=does_not_contain_shared,
    )


def _observe_control_files(
    paths: Sequence[str],
    counters: ProbeCounters,
) -> tuple[dict[str, Any], ...]:
    if len(paths) > 64:
        raise ContractError("source control instruction count cap exceeded")
    raw_paths = tuple(path.encode("utf-8", "strict") for path in paths)
    if len(set(raw_paths)) != len(raw_paths):
        raise ContractError("duplicate source control instruction path")
    records: list[dict[str, Any]] = []
    for path in sorted(paths, key=lambda item: item.encode("utf-8")):
        with open_absolute_regular(
            path,
            counters,
            byte_cap=1 << 20,
            configured=True,
        ) as handle:
            data, digest = handle.read_all(
                byte_cap=1 << 20,
                charge_manifest_reads=False,
            )
            del data
            records.append(
                {
                    "path": path,
                    "st_dev": handle.before.st_dev,
                    "st_ino": handle.before.st_ino,
                    "st_size": handle.before.st_size,
                    "sha256": digest,
                }
            )
    return tuple(records)


def run_schema_probe(
    *,
    source_policy: Mapping[str, Any],
    source_root_map: Mapping[str, Any],
    expected_control_instruction_set_hash: str,
    control_instruction_paths: Sequence[str] = (),
    caps: ProbeCaps = DEFAULT_CAPS,
    source_dispatch_hook: SourceDispatchHook | None = None,
    supervisor_fd_count: int = 0,
) -> ProbeResult:
    """Execute the admitted observation set directly in the current process."""

    validate_record(source_policy, expected_schema="source-policy-v1")
    source_root_map_digest(source_root_map)
    if tuple(source_policy["logical_source_order"]) != LOGICAL_ROOT_ORDER:
        raise ContractError("source policy logical root order mismatch")
    manifest_entry = source_root_map["manifest"]
    expected_configured_opens, expected_configured_objects = _expected_counter_shape(
        source_root_map,
        control_instruction_paths,
        caps,
    )
    if manifest_entry["st_size"] != source_policy["manifest_size"]:
        raise IntegrityError("manifest/root-map policy size mismatch")
    if manifest_entry["sha256"] != source_policy["manifest_sha256"]:
        raise IntegrityError("manifest/root-map policy digest mismatch")

    if supervisor_fd_count not in {0, 1}:
        raise ContractError("source probe supervisor FD reservation must be zero or one")
    counters = ProbeCounters(caps=caps, reserved_external_fds=supervisor_fd_count)
    if source_dispatch_hook is not None:
        source_dispatch_hook()

    controls = _observe_control_files(tuple(control_instruction_paths), counters)
    if control_instruction_set_hash(controls) != expected_control_instruction_set_hash:
        raise IntegrityError("source control instruction set differs from execution authority")

    roots: list[DirectoryHandle] = []
    manifest_handle = None
    try:
        for expected in source_root_map["roots"]:
            handle = open_absolute_directory(expected["path"], counters, configured=True)
            roots.append(handle)
            if (handle.info.st_dev, handle.info.st_ino) != (expected["st_dev"], expected["st_ino"]):
                raise IntegrityError(f"source root identity mismatch: {expected['logical_id']}")

        manifest_handle = open_absolute_regular(
            manifest_entry["path"],
            counters,
            byte_cap=caps.manifest_bytes,
            configured=True,
        )
        if (
            manifest_handle.before.st_dev,
            manifest_handle.before.st_ino,
            manifest_handle.before.st_size,
        ) != (
            manifest_entry["st_dev"],
            manifest_entry["st_ino"],
            manifest_entry["st_size"],
        ):
            raise IntegrityError("manifest physical identity mismatch")

        manifest_bytes, manifest_sha256 = manifest_handle.read_all(
            byte_cap=caps.manifest_bytes,
            expected_size=source_policy["manifest_size"],
            expected_sha256=source_policy["manifest_sha256"],
        )
        csv = parse_manifest_csv(manifest_bytes, caps=caps, counters=counters)
        del manifest_bytes
        front = scan_immediate(roots[0])
    finally:
        if manifest_handle is not None:
            manifest_handle.close()
        for handle in reversed(roots):
            handle.close()

    if counters.live_fds != 0 or counters.payload_bytes_read != 0:
        raise IntegrityError("source probe leaked an FD or read payload bytes")
    report: dict[str, Any] = {
        "schema": "source-probe-report-v1",
        "status": "PASS",
        "source_policy_hash": source_policy_hash(source_policy),
        "manifest_sha256": manifest_sha256,
        "manifest_size": source_policy["manifest_size"],
        "header": list(csv.header),
        "csv_data_records": csv.data_records,
        "csv_logical_records": csv.logical_records,
        "csv_physical_lines": csv.physical_lines,
        "field_count_histogram": [
            {"field_count": field_count, "records": records}
            for field_count, records in csv.field_count_histogram
        ],
        "locator_form_counts": {
            "contains_shared": csv.contains_shared,
            "does_not_contain_shared": csv.does_not_contain_shared,
        },
        "front_immediate_entries": front.entries,
        "front_immediate_name_bytes": front.name_bytes,
        "front_immediate_names_hash": front.names_hash,
        "front_type_counts": front.type_counts,
        "payload_locator_count": 0,
        "payload_bytes": 0,
        "front_glb_opens": 0,
    }
    counters.check_resources()
    counter_record = counters.record()
    validated_report = validate_probe_report(
        report,
        expected_source_policy_hash=source_policy_hash(source_policy),
        expected_manifest_sha256=source_policy["manifest_sha256"],
        expected_manifest_size=source_policy["manifest_size"],
        caps=caps,
        child_counters=counter_record,
        expected_configured_open_calls=expected_configured_opens,
        expected_configured_object_count=expected_configured_objects,
    )
    return ProbeResult(report=validated_report, counters=counter_record)


def _error_text(exc: BaseException) -> str:
    raw = str(exc).encode("ascii", "backslashreplace")[:ERROR_TEXT_BYTES]
    return raw.decode("ascii", "strict")


def _success_child_frame(result: ProbeResult, caps: ProbeCaps) -> bytes:
    validate_record(result.report, expected_schema="source-probe-report-v1")
    validate_probe_counter_record(result.counters, caps, successful_child=True)
    if len(canonical_dumps(result.report)) + 1 > caps.report_bytes:
        raise ContractError("source_probe_report_byte_cap")
    frame = canonical_dumps(
        {
            "counters": result.counters,
            "report": result.report,
            "schema": CHILD_RESULT_SCHEMA,
            "status": "PASS",
        }
    )
    if len(frame) > child_result_frame_cap(caps):
        raise ContractError("source_probe_child_result_frame_cap")
    return frame


def _error_child_frame(exc: BaseException) -> bytes:
    return canonical_dumps(
        {
            "error": _error_text(exc),
            "error_type": type(exc).__name__[:256],
            "schema": CHILD_RESULT_SCHEMA,
            "status": "ERROR",
        }
    )


def _probe_child(connection: Any, kwargs: dict[str, Any], affinity_cpu: int | None) -> None:
    try:
        os.setsid()
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if affinity_cpu is not None:
            os.sched_setaffinity(0, {affinity_cpu})
        result = run_schema_probe(**kwargs)
        frame = _success_child_frame(result, kwargs["caps"])
    except BaseException as exc:
        frame = _error_child_frame(exc)
    try:
        connection.send_bytes(frame)
    except (BrokenPipeError, EOFError, OSError):
        # The parent may have enforced the hard deadline and closed its read
        # end.  No second result or external side effect is attempted.
        pass
    finally:
        connection.close()


def _receive_child_frame(
    connection: Any,
    maximum: int,
    result_queue: "queue.Queue[tuple[str, object]]",
) -> None:
    try:
        result_queue.put(("FRAME", connection.recv_bytes(maxlength=maximum)))
    except BaseException as exc:
        result_queue.put(("ERROR", (type(exc).__name__, _error_text(exc))))
    finally:
        connection.close()


def _kill_probe_tree(process: multiprocessing.Process, process_group_id: int | None = None) -> None:
    group_id = process.pid if process_group_id is None else process_group_id
    try:
        if group_id is not None:
            os.killpg(group_id, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        if process.is_alive():
            process.kill()


def _wait_probe_tree_exit(
    process: multiprocessing.Process,
    process_group_id: int,
    receiver: threading.Thread,
) -> None:
    """Bound cleanup and verify that neither leader, group nor reader survives."""

    process.join(5)
    receiver.join(5)
    deadline = time.monotonic() + 5
    while True:
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            group_alive = False
        except OSError:
            group_alive = False
        else:
            group_alive = True
        if not process.is_alive() and not receiver.is_alive() and not group_alive:
            return
        if time.monotonic() >= deadline:
            raise ContractError("source_probe_parent_cleanup_failed")
        time.sleep(0.01)


def _decode_child_frame(
    frame: bytes,
    *,
    source_policy: Mapping[str, Any],
    source_root_map: Mapping[str, Any],
    control_instruction_paths: Sequence[str],
    caps: ProbeCaps,
) -> ProbeResult:
    value = strict_loads(frame, require_canonical=True)
    if not isinstance(value, dict) or value.get("schema") != CHILD_RESULT_SCHEMA:
        raise IntegrityError("source probe child returned an invalid result frame")
    if value.get("status") == "ERROR":
        if set(value) != {"schema", "status", "error_type", "error"}:
            raise IntegrityError("source probe child error frame is not closed")
        raise ContractError(f"source probe child failed ({value['error_type']}): {value['error']}")
    if value.get("status") != "PASS" or set(value) != {"schema", "status", "report", "counters"}:
        raise IntegrityError("source probe child success frame is not closed")
    report = value["report"]
    counters = value["counters"]
    if not isinstance(report, dict) or not isinstance(counters, dict):
        raise IntegrityError("source probe child result has invalid members")
    expected_configured_opens, expected_configured_objects = _expected_counter_shape(
        source_root_map,
        control_instruction_paths,
        caps,
    )
    validated_report = validate_probe_report(
        report,
        expected_source_policy_hash=source_policy_hash(source_policy),
        expected_manifest_sha256=source_policy["manifest_sha256"],
        expected_manifest_size=source_policy["manifest_size"],
        caps=caps,
        child_counters=counters,
        expected_configured_open_calls=expected_configured_opens,
        expected_configured_object_count=expected_configured_objects,
    )
    return ProbeResult(
        report=validated_report,
        counters=validate_probe_counter_record(
            counters,
            caps,
            successful_child=True,
            expected_configured_open_calls=expected_configured_opens,
            expected_configured_object_count=expected_configured_objects,
        ),
    )


def run_schema_probe_supervised(
    *,
    source_policy: Mapping[str, Any],
    source_root_map: Mapping[str, Any],
    expected_control_instruction_set_hash: str,
    control_instruction_paths: Sequence[str] = (),
    caps: ProbeCaps = DEFAULT_CAPS,
    affinity_cpu: int | None = None,
) -> ProbeResult:
    """Run the probe in one CPU-only child with a hard parent watchdog."""

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    kwargs = {
        "source_policy": dict(source_policy),
        "source_root_map": dict(source_root_map),
        "expected_control_instruction_set_hash": expected_control_instruction_set_hash,
        "control_instruction_paths": tuple(control_instruction_paths),
        "caps": caps,
        "supervisor_fd_count": 1,
    }
    process = context.Process(target=_probe_child, args=(child, kwargs, affinity_cpu), daemon=False)
    result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)
    deadline = time.monotonic() + caps.deadline_seconds
    try:
        process.start()
    except BaseException:
        parent.close()
        child.close()
        raise
    if process.pid is None:
        parent.close()
        child.close()
        raise ContractError("source probe child has no process-group identity")
    process_group_id = process.pid
    child.close()
    receiver = threading.Thread(
        target=_receive_child_frame,
        args=(parent, child_result_frame_cap(caps), result_queue),
        name="c1-probe-result-reader",
        daemon=True,
    )
    receiver.start()

    process.join(max(0.0, deadline - time.monotonic()))
    if process.is_alive() or time.monotonic() > deadline:
        _kill_probe_tree(process, process_group_id)
        _wait_probe_tree_exit(process, process_group_id, receiver)
        raise ContractError("source_probe_parent_watchdog_exceeded")

    receiver.join(max(0.0, deadline - time.monotonic()))
    if receiver.is_alive():
        _kill_probe_tree(process, process_group_id)
        _wait_probe_tree_exit(process, process_group_id, receiver)
        raise ContractError("source_probe_parent_watchdog_exceeded")
    if process.exitcode != 0:
        raise ContractError(f"source probe child exited without a clean result: {process.exitcode}")
    try:
        kind, payload = result_queue.get_nowait()
    except queue.Empty as exc:
        raise ContractError("source probe child exited without a result frame") from exc
    if kind != "FRAME" or not isinstance(payload, bytes):
        detail = payload if isinstance(payload, tuple) else ("UnknownError", "missing frame")
        raise ContractError(f"source probe result transfer failed ({detail[0]}): {detail[1]}")
    return _decode_child_frame(
        payload,
        source_policy=source_policy,
        source_root_map=source_root_map,
        control_instruction_paths=control_instruction_paths,
        caps=caps,
    )
