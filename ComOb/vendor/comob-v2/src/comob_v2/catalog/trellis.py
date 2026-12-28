"""Byte-total Trellis manifest routing for the complete C3 corpus."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from typing import Iterable, Mapping

from comob_v2.catalog.models import (
    DEFAULT_CAPS,
    ProbeCaps,
    source_id,
    trellis_archive_source_digest,
    trellis_direct_source_digest,
)
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text


def _decode_record(raw: bytes, caps: ProbeCaps) -> tuple[bytes, ...]:
    """Decode one bounded CSV record, including escaped quotes and quoted newlines."""
    _START, _UNQUOTED, _QUOTED, _AFTER_QUOTE = range(4)
    fields: list[bytes] = []
    field = bytearray()
    state = _START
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
        if state == _START:
            if value == 0x22:
                state = _QUOTED
            elif value == 0x2C:
                finish_field()
            elif value in (0x0D, 0x0A):
                raise ContractError("source_probe_csv_unquoted_line_break")
            else:
                field.append(value)
                state = _UNQUOTED
        elif state == _UNQUOTED:
            if value == 0x2C:
                finish_field()
                state = _START
            elif value == 0x22 or value in (0x0D, 0x0A):
                raise ContractError("source_probe_csv_invalid_unquoted_byte")
            else:
                field.append(value)
        elif state == _QUOTED:
            if value == 0x22:
                state = _AFTER_QUOTE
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
                state = _QUOTED
            elif value == 0x2C:
                finish_field()
                state = _START
            else:
                raise ContractError("source_probe_csv_bytes_after_closing_quote")
        if len(field) > caps.csv_field_bytes:
            raise ContractError("source_probe_csv_field_byte_cap")
        index += 1
    if state == _QUOTED:
        raise ContractError("source_probe_csv_unclosed_quote")
    finish_field()
    return tuple(fields)


MANIFEST_HEADER = (
    b"quality_rank",
    b"source",
    b"sha256",
    b"file_identifier",
    b"aesthetic_score",
    b"status",
    b"transport",
    b"local_path",
    b"archive_path",
    b"member_path",
    b"size_bytes",
    b"attempts",
    b"error_category",
    b"error",
)
MANIFEST_SHA256 = "a0a5d707ee6f7a0ca4354890aae15b7c2f55daf6ead7050d76809cdf6b73de85"
MANIFEST_SIZE = 58_577_709
MANIFEST_ROWS = 97_630
PRIMARY_PAYLOAD_CAP = 256 << 20

PARTITION_BY_SOURCE = {
    b"HSSD": "HSSD",
    b"ObjaverseXL_github": "OBJAVERSE_GITHUB",
    b"ObjaverseXL_sketchfab": "OBJAVERSE_SKETCHFAB",
}
ROUTE_BY_SUFFIX = {
    b".glb": "C2_GLB_V1",
    b".fbx": "ASSIMP_STATIC_V1",
    b".gltf": "ASSIMP_GLTF_BUNDLE_V1",
    b".obj": "ASSIMP_STATIC_V1",
    b".blend": "ASSIMP_STATIC_V1",
    b".dae": "ASSIMP_STATIC_V1",
    b".stl": "ASSIMP_STATIC_V1",
    b".ply": "ASSIMP_STATIC_V1",
    b".abc": "BPY_ALEMBIC_V1",
}
FORMAT_GOLDENS = {
    ".glb": 46_078,
    ".fbx": 28_830,
    ".gltf": 9_067,
    ".obj": 7_372,
    ".blend": 4_090,
    ".dae": 1_967,
    ".stl": 197,
    ".ply": 28,
    ".abc": 1,
}
SOURCE_GOLDENS = {
    "HSSD": 81,
    "OBJAVERSE_GITHUB": 57_977,
    "OBJAVERSE_SKETCHFAB": 39_572,
}
TERMINAL_ORDER = (
    "raw_payload_too_large",
    "payload_missing",
    "payload_size_mismatch",
    "payload_sha256_mismatch",
    "route_invalid",
    "gltf_primary_invalid",
    "gltf_sidecar_confinement_invalid",
    "gltf_sidecar_missing",
    "gltf_sidecar_size_or_hash_mismatch",
    "gltf_bundle_too_large",
    "gltf_sidecar_changed_before_decode",
    "decode_rejected",
    "canonical_solid_rejected",
    "canonicalized",
)


class TrellisRejected(ContractError):
    """A row reached one named source-inventory terminal."""

    def __init__(self, code: str, message: str) -> None:
        if code not in TERMINAL_ORDER:
            raise ContractError(f"unknown Trellis terminal: {code}")
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class TrellisManifestRow:
    ordinal: int
    source_record_id: str
    partition: str
    declared_sha256: str
    declared_size: int
    file_identifier: str
    transport: str
    shared_suffix: str
    member_path: str | None
    route_suffix: str
    decoder_id: str
    raw_record_sha256: str

    @property
    def is_archive(self) -> bool:
        return self.member_path is not None


def _strict_utf8(raw: bytes, label: str, *, allow_empty: bool = False) -> str:
    try:
        value = raw.decode("utf-8", "strict")
    except UnicodeError as exc:
        raise ContractError(f"{label} is not strict UTF-8") from exc
    if not allow_empty and not raw:
        raise ContractError(f"{label} must be nonempty")
    if b"\x00" in raw:
        raise ContractError(f"{label} contains NUL")
    return value


def _relative_posix_path(raw: bytes, label: str) -> tuple[bytes, ...]:
    _strict_utf8(raw, label)
    if raw.startswith(b"/") or b"\\" in raw:
        raise TrellisRejected("route_invalid", f"{label} is not a relative POSIX path")
    components = tuple(raw.split(b"/"))
    if any(component in {b"", b".", b".."} for component in components):
        raise TrellisRejected("route_invalid", f"{label} has a forbidden component")
    return components


def shared_suffix(raw_absolute: bytes, label: str) -> bytes:
    """Strip through the first exact ``/shared/`` component."""

    _strict_utf8(raw_absolute, label)
    marker = b"/shared/"
    offset = raw_absolute.find(marker)
    if offset < 0:
        raise TrellisRejected("route_invalid", f"{label} has no /shared/ component")
    suffix = raw_absolute[offset + len(marker) :]
    _relative_posix_path(suffix, f"{label} shared suffix")
    return suffix


def route_payload_name(route_name: bytes) -> tuple[str, str]:
    """Apply the approved raw-byte suffix rule without URL interpretation."""

    final_component = _relative_posix_path(route_name, "route name")[-1]
    dot = final_component.rfind(b".")
    if dot < 0:
        raise TrellisRejected("route_invalid", "route name has no suffix")
    raw_suffix = final_component[dot:]
    folded = bytes(value + 32 if 0x41 <= value <= 0x5A else value for value in raw_suffix)
    decoder_id = ROUTE_BY_SUFFIX.get(folded)
    if decoder_id is None:
        raise TrellisRejected("route_invalid", "route suffix is outside the closed decoder enum")
    return folded.decode("ascii", "strict"), decoder_id


def _canonical_u64(raw: bytes, label: str) -> int:
    if not raw or not raw.isdigit() or (len(raw) > 1 and raw.startswith(b"0")):
        raise ContractError(f"{label} must be canonical unsigned decimal")
    value = int(raw)
    if value > (1 << 64) - 1:
        raise ContractError(f"{label} exceeds u64")
    return value


def _digest32(raw: bytes, label: str) -> bytes:
    if len(raw) != 64 or raw.lower() != raw:
        raise ContractError(f"{label} must be lowercase SHA-256")
    try:
        digest = bytes.fromhex(raw.decode("ascii", "strict"))
    except (UnicodeError, ValueError) as exc:
        raise ContractError(f"{label} must be lowercase SHA-256") from exc
    if len(digest) != 32:
        raise ContractError(f"{label} must be lowercase SHA-256")
    return digest


def _manifest_lf_records(data: bytes, caps: ProbeCaps) -> Iterable[bytes]:
    """Read LF-terminated manifest records and reject ambiguous line endings."""

    if len(data) > caps.manifest_bytes or not data.endswith(b"\n") or b"\r" in data:
        raise ContractError("Trellis manifest must use strict LF record endings")
    start = 0
    quoted = False
    index = 0
    logical_records = 0
    while index < len(data):
        value = data[index]
        if value == 0:
            raise ContractError("Trellis manifest contains NUL")
        if value == 0x22:
            if quoted and index + 1 < len(data) and data[index + 1] == 0x22:
                index += 2
                continue
            quoted = not quoted
        elif value == 0x0A:
            if quoted:
                raise ContractError("Trellis manifest contains a quoted LF")
            record = data[start:index]
            if len(record) > caps.csv_record_bytes:
                raise ContractError("Trellis manifest record exceeds byte cap")
            logical_records += 1
            if logical_records > caps.csv_logical_records:
                raise ContractError("Trellis manifest exceeds logical-record cap")
            yield record
            start = index + 1
        index += 1
    if quoted or start != len(data):
        raise ContractError("Trellis manifest has an unterminated record")


def parse_trellis_manifest(
    data: bytes,
    *,
    expected_manifest_sha256: str = MANIFEST_SHA256,
    require_population_goldens: bool = True,
    caps: ProbeCaps = DEFAULT_CAPS,
) -> tuple[TrellisManifestRow, ...]:
    """Parse every successful row while preserving raw-record identity."""

    if not isinstance(data, bytes):
        raise ContractError("Trellis manifest must be immutable bytes")
    actual_manifest_sha256 = hashlib.sha256(data).hexdigest()
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise IntegrityError("Trellis manifest SHA-256 mismatch")
    manifest_digest = bytes.fromhex(actual_manifest_sha256)
    rows: list[TrellisManifestRow] = []
    seen_payloads: set[bytes] = set()
    seen_identifiers: set[bytes] = set()
    source_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    for logical_ordinal, raw_record in enumerate(_manifest_lf_records(data, caps)):
        fields = _decode_record(raw_record, caps)
        if logical_ordinal == 0:
            if fields != MANIFEST_HEADER:
                raise IntegrityError("Trellis manifest header drift")
            continue
        if len(fields) != len(MANIFEST_HEADER):
            raise IntegrityError("Trellis manifest row field-count drift")
        field = dict(zip(MANIFEST_HEADER, fields, strict=True))
        if field[b"status"] != b"success" or field[b"error_category"] or field[b"error"]:
            raise IntegrityError("pinned successes manifest contains a non-success row")
        partition = PARTITION_BY_SOURCE.get(field[b"source"])
        if partition is None:
            raise IntegrityError("Trellis source partition drift")
        declared_digest = _digest32(field[b"sha256"], "declared payload digest")
        declared_size = _canonical_u64(field[b"size_bytes"], "declared payload size")
        file_identifier = _strict_utf8(field[b"file_identifier"], "file identifier")
        transport = _strict_utf8(field[b"transport"], "transport")
        local_path = field[b"local_path"]
        archive_path = field[b"archive_path"]
        member_path = field[b"member_path"]
        if bool(archive_path) != bool(member_path):
            raise IntegrityError("archive/member locator pairing drift")
        if archive_path:
            archive_suffix = shared_suffix(archive_path, "archive path")
            _relative_posix_path(member_path, "archive member path")
            route_name = member_path
            if local_path != archive_path + b"::" + member_path:
                raise IntegrityError("archive local locator drift")
            digest = trellis_archive_source_digest(
                manifest_digest,
                logical_ordinal - 1,
                raw_record,
                partition,
                declared_digest,
                declared_size,
                archive_suffix,
                member_path,
            )
            suffix = archive_suffix
            member_text: str | None = _strict_utf8(member_path, "archive member path")
        else:
            direct_suffix = shared_suffix(local_path, "local path")
            route_name = direct_suffix
            digest = trellis_direct_source_digest(
                manifest_digest,
                logical_ordinal - 1,
                raw_record,
                partition,
                declared_digest,
                declared_size,
                direct_suffix,
            )
            suffix = direct_suffix
            member_text = None
        route_suffix, decoder_id = route_payload_name(route_name)
        if declared_digest in seen_payloads or field[b"file_identifier"] in seen_identifiers:
            raise IntegrityError("Trellis declared payload or file identifier is duplicated")
        seen_payloads.add(declared_digest)
        seen_identifiers.add(field[b"file_identifier"])
        source_counts[partition] += 1
        format_counts[route_suffix] += 1
        rows.append(
            TrellisManifestRow(
                ordinal=logical_ordinal - 1,
                source_record_id=source_id(digest),
                partition=partition,
                declared_sha256=declared_digest.hex(),
                declared_size=declared_size,
                file_identifier=file_identifier,
                transport=transport,
                shared_suffix=_strict_utf8(suffix, "shared suffix"),
                member_path=member_text,
                route_suffix=route_suffix,
                decoder_id=decoder_id,
                raw_record_sha256=hashlib.sha256(raw_record).hexdigest(),
            )
        )
    if len({row.source_record_id for row in rows}) != len(rows):
        raise IntegrityError("Trellis source-record ID collision")
    if require_population_goldens:
        if len(rows) != MANIFEST_ROWS:
            raise IntegrityError("Trellis manifest row-count drift")
        if dict(source_counts) != SOURCE_GOLDENS:
            raise IntegrityError("Trellis source-count drift")
        if dict(format_counts) != FORMAT_GOLDENS:
            raise IntegrityError("Trellis format-count drift")
        if sum(row.declared_size > PRIMARY_PAYLOAD_CAP for row in rows) != 68:
            raise IntegrityError("Trellis oversize-count drift")
    return tuple(rows)


SAMPLE_PARTITIONS = (
    "HSSD",
    "OBJAVERSE_GITHUB",
    "OBJAVERSE_SKETCHFAB",
    "OBJAVERSE_GITHUB_FORMAT_FBX",
    "OBJAVERSE_GITHUB_FORMAT_GLTF",
    "OBJAVERSE_GITHUB_FORMAT_OBJ",
    "OBJAVERSE_GITHUB_FORMAT_BLEND",
    "OBJAVERSE_GITHUB_FORMAT_DAE",
    "OBJAVERSE_GITHUB_FORMAT_STL",
    "OBJAVERSE_GITHUB_FORMAT_PLY",
    "OBJAVERSE_GITHUB_FORMAT_ABC",
)
_FORMAT_TOKEN_SUFFIX = {
    token: "." + token.rsplit("_", 1)[1].lower()
    for token in SAMPLE_PARTITIONS
    if "_FORMAT_" in token
}


def sample_score(snapshot_digest: bytes, partition_token: str, source_record_id: str) -> bytes:
    if not isinstance(snapshot_digest, bytes) or len(snapshot_digest) != 32:
        raise ContractError("source snapshot digest must be 32 bytes")
    return H(
        "c3-sample-score-v1",
        Bytes(snapshot_digest),
        Text(partition_token),
        Text(source_record_id),
    )


def select_trellis_sample(
    rows: Iterable[TrellisManifestRow],
    snapshot_digest: bytes,
) -> Mapping[str, tuple[TrellisManifestRow, ...]]:
    """Select the outcome-blind 814-row Trellis part of the 1,070 sample."""

    population = tuple(rows)
    selected: dict[str, tuple[TrellisManifestRow, ...]] = {}
    for token in SAMPLE_PARTITIONS:
        if token == "HSSD":
            candidates = [row for row in population if row.partition == "HSSD" and row.route_suffix == ".glb"]
            limit = len(candidates)
        elif token in {"OBJAVERSE_GITHUB", "OBJAVERSE_SKETCHFAB"}:
            candidates = [row for row in population if row.partition == token and row.route_suffix == ".glb"]
            limit = 256
        else:
            suffix = _FORMAT_TOKEN_SUFFIX[token]
            candidates = [
                row
                for row in population
                if row.partition == "OBJAVERSE_GITHUB" and row.route_suffix == suffix
            ]
            limit = min(32, len(candidates))
        candidates.sort(
            key=lambda row: (
                sample_score(snapshot_digest, token, row.source_record_id),
                row.source_record_id.encode("utf-8"),
            )
        )
        selected[token] = tuple(candidates[:limit])
    return selected
