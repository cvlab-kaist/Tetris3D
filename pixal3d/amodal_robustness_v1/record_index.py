"""Manifest-pinned membership for lazily consumed sidecar records."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Iterable, Mapping


PINNED_RECORD_INDEX_SCHEMA = "pixal3d-amodal-pinned-record-index-v1"
PINNED_RECORD_INDEX_FILENAME = "_pinned_records.ndjson"


class PinnedRecordIndexError(RuntimeError):
    """Raised when a consumed record is outside its sealed root build."""


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _safe_relative(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or "\0" in value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise PinnedRecordIndexError(f"unsafe indexed relative path: {value!r}")
    return value


def _sha256_hex(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise PinnedRecordIndexError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise PinnedRecordIndexError(f"{label} is not hexadecimal") from exc
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pinned_record_index(
    records: Iterable[tuple[str, str]],
) -> tuple[bytes, int]:
    """Return canonical header+rows for `(source-relative, artifact-SHA)`.

    Builders call this only after every sidecar was successfully created or
    verified.  Sorting here makes worker completion order irrelevant.
    """
    normalized = []
    for relative, artifact_sha256 in records:
        normalized.append(
            (
                _safe_relative(str(relative)),
                _sha256_hex(
                    artifact_sha256,
                    label="indexed artifact SHA-256",
                ),
            )
        )
    normalized.sort(key=lambda item: item[0].encode("utf-8"))
    if any(
        normalized[index - 1][0] == normalized[index][0]
        for index in range(1, len(normalized))
    ):
        raise PinnedRecordIndexError("pinned record index contains duplicates")
    payload = bytearray(
        _canonical_json(
            {
                "schema_version": PINNED_RECORD_INDEX_SCHEMA,
                "row_count": len(normalized),
            }
        )
    )
    for relative, artifact_sha256 in normalized:
        payload.extend(
            _canonical_json(
                {
                    "artifact_sha256": artifact_sha256,
                    "relative_path": relative,
                }
            )
        )
    return bytes(payload), len(normalized)


def pinned_record_index_manifest(
    payload: bytes,
    *,
    row_count: int,
) -> dict[str, Any]:
    """Describe the exact index bytes embedded in a root manifest."""
    if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
        raise PinnedRecordIndexError("pinned record row_count is invalid")
    return {
        "schema_version": PINNED_RECORD_INDEX_SCHEMA,
        "relative_path": PINNED_RECORD_INDEX_FILENAME,
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "row_count": row_count,
    }


@dataclass(frozen=True)
class PinnedRecordIndex:
    """Read-only mapping authenticated by one already-pinned root manifest."""

    records: Mapping[str, str]
    index_sha256: str

    def expected_sha256(self, relative_path: str) -> str:
        relative = _safe_relative(relative_path)
        try:
            return self.records[relative]
        except KeyError as exc:
            raise PinnedRecordIndexError(
                f"record is absent from pinned root index: {relative}"
            ) from exc

    def verify_file(self, relative_path: str, artifact_path: str | Path) -> None:
        """Reject replacement before the record payload reaches a consumer."""
        path = Path(artifact_path)
        if path.is_symlink() or not path.is_file():
            raise PinnedRecordIndexError(
                f"pinned record is not a regular file: {relative_path}"
            )
        expected = self.expected_sha256(relative_path)
        if _file_sha256(path) != expected:
            raise PinnedRecordIndexError(
                f"record bytes differ from pinned root index: {relative_path}"
            )


def load_pinned_record_index(
    root: str | Path,
    root_manifest: Mapping[str, Any],
) -> PinnedRecordIndex:
    """Load and authenticate the membership index named by a root manifest."""
    entry = root_manifest.get("record_index")
    required = {
        "schema_version",
        "relative_path",
        "size_bytes",
        "sha256",
        "row_count",
    }
    if (
        not isinstance(entry, Mapping)
        or set(entry) != required
        or entry.get("schema_version") != PINNED_RECORD_INDEX_SCHEMA
        or entry.get("relative_path") != PINNED_RECORD_INDEX_FILENAME
    ):
        raise PinnedRecordIndexError("root manifest record_index differs")
    size = entry.get("size_bytes")
    count = entry.get("row_count")
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size <= 0
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
    ):
        raise PinnedRecordIndexError("root record-index size/count is invalid")
    expected_sha = _sha256_hex(entry.get("sha256"), label="record index SHA-256")
    root_path = Path(root).expanduser().resolve(strict=True)
    index_path = root_path / PINNED_RECORD_INDEX_FILENAME
    if index_path.is_symlink() or not index_path.is_file():
        raise PinnedRecordIndexError("pinned record index is not a regular file")
    payload = index_path.read_bytes()
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != expected_sha:
        raise PinnedRecordIndexError("pinned record index bytes differ")

    lines = payload.splitlines(keepends=True)
    if not lines:
        raise PinnedRecordIndexError("pinned record index is empty")
    try:
        header = json.loads(lines[0].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PinnedRecordIndexError("pinned record header cannot decode") from exc
    if (
        not isinstance(header, dict)
        or set(header) != {"schema_version", "row_count"}
        or header.get("schema_version") != PINNED_RECORD_INDEX_SCHEMA
        or header.get("row_count") != count
        or lines[0] != _canonical_json(header)
        or len(lines) != count + 1
    ):
        raise PinnedRecordIndexError("pinned record header/count differs")

    records: dict[str, str] = {}
    previous: bytes | None = None
    for line_number, line in enumerate(lines[1:], start=2):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PinnedRecordIndexError(
                f"pinned record row {line_number} cannot decode"
            ) from exc
        if (
            not isinstance(row, dict)
            or set(row) != {"artifact_sha256", "relative_path"}
            or line != _canonical_json(row)
        ):
            raise PinnedRecordIndexError(
                f"pinned record row {line_number} schema differs"
            )
        relative = _safe_relative(row["relative_path"])
        digest = _sha256_hex(
            row["artifact_sha256"],
            label=f"pinned record row {line_number} SHA-256",
        )
        key = relative.encode("utf-8")
        if previous is not None and key <= previous:
            raise PinnedRecordIndexError(
                "pinned record rows are duplicated or not strictly sorted"
            )
        records[relative] = digest
        previous = key
    return PinnedRecordIndex(
        records=MappingProxyType(records),
        index_sha256=expected_sha,
    )


__all__ = [
    "PINNED_RECORD_INDEX_FILENAME",
    "PINNED_RECORD_INDEX_SCHEMA",
    "PinnedRecordIndex",
    "PinnedRecordIndexError",
    "build_pinned_record_index",
    "load_pinned_record_index",
    "pinned_record_index_manifest",
]
