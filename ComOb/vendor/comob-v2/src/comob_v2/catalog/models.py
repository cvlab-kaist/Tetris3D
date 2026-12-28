"""Canonical C1 source identities and closed probe budgets.

This module is deliberately pure: it hashes already supplied values and never
opens a source, output, or control path.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import struct
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.schemas import validate_record

MAX_U64 = (1 << 64) - 1
NO_INDEX = MAX_U64
PARTITION_ORDER = (
    "3D_FRONT",
    "HSSD",
    "OBJAVERSE_GITHUB",
    "OBJAVERSE_SKETCHFAB",
)
LOGICAL_ROOT_ORDER = ("3D_FRONT", "TRELLIS_SSD", "TRELLIS_DATA4")
ACCESSOR_TYPES = (
    b"SCALAR",
    b"VEC2",
    b"VEC3",
    b"VEC4",
    b"MAT2",
    b"MAT3",
    b"MAT4",
)
COMPONENT_TYPES = frozenset((5120, 5121, 5122, 5123, 5125, 5126))
BLUEPRINT_DECISION_SHA256 = "15dfeebd7102f11eca9e64b3390e125aa5a6ac2eee1ce3816140cfdd1733ad10"
SLICE_B_R3_DECISION_SHA256 = "badd7f79978fbe15efbc3dd44cbad0ba130197f2776d473c79f0e071221610aa"
C1_CODE_SCOPE_PATHS = (
    "configs/sources/source-policy-v1.json",
    "schemas/source-policy-v1.schema.json",
    "schemas/source-probe-claim-v1.schema.json",
    "schemas/source-probe-execution-decision-v1.schema.json",
    "schemas/source-probe-execution-manifest-v1.schema.json",
    "schemas/source-probe-operational-v1.schema.json",
    "schemas/source-probe-ready-v1.schema.json",
    "schemas/source-probe-report-v1.schema.json",
    "schemas/source-probe-scope-v1.schema.json",
    "schemas/source-record-v1.schema.json",
    "schemas/source-root-map-v1.schema.json",
    "schemas/source-snapshot-v1.schema.json",
    "src/comob_v2/catalog/__init__.py",
    "src/comob_v2/catalog/admission.py",
    "src/comob_v2/catalog/confined_fs.py",
    "src/comob_v2/catalog/models.py",
    "src/comob_v2/catalog/probe.py",
    "src/comob_v2/catalog/publication.py",
    "src/comob_v2/cli.py",
    "src/comob_v2/contracts/schemas.py",
)


def _u64(value: int, label: str, *, allow_no_index: bool = True) -> int:
    maximum = MAX_U64 if allow_no_index else MAX_U64 - 1
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ContractError(f"{label} must be an unsigned 64-bit integer")
    return value


def _bool(value: bool, label: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{label} must be a JSON boolean")
    return value


def _digest32(value: bytes, label: str) -> bytes:
    if not isinstance(value, bytes) or len(value) != 32:
        raise ContractError(f"{label} must contain exactly 32 bytes")
    return value


def digest_bytes(value: str, label: str = "digest") -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise ContractError(f"{label} must be 64 lowercase hex characters")
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise ContractError(f"{label} is not hexadecimal") from exc
    if value != value.lower() or len(raw) != 32:
        raise ContractError(f"{label} must be canonical lowercase hex")
    return raw


def _raw_utf8(value: bytes | str, label: str, *, allow_empty: bool = False) -> bytes:
    if isinstance(value, str):
        try:
            raw = value.encode("utf-8", "strict")
        except UnicodeError as exc:
            raise ContractError(f"{label} is not strict UTF-8") from exc
    elif isinstance(value, bytes):
        raw = value
        try:
            raw.decode("utf-8", "strict")
        except UnicodeError as exc:
            raise ContractError(f"{label} is not strict UTF-8") from exc
    else:
        raise ContractError(f"{label} must be text bytes")
    if not allow_empty and not raw:
        raise ContractError(f"{label} must be nonempty")
    if b"\x00" in raw:
        raise ContractError(f"{label} contains NUL")
    return raw


def typed_record_hash(domain: str, record: Mapping[str, Any]) -> str:
    return H(domain, Bytes(canonical_dumps(dict(record)))).hex()


@dataclass(frozen=True, slots=True)
class ProbeCaps:
    absolute_path_bytes: int = 4096
    path_components: int = 64
    component_bytes: int = 255
    open_calls: int = 256
    stat_calls: int = 16_384
    iterator_calls: int = 8_193
    live_fds: int = 16
    immediate_entries: int = 8_192
    one_name_bytes: int = 255
    aggregate_name_bytes: int = 1_048_576
    manifest_bytes: int = 134_217_728
    read_chunk: int = 1_048_576
    read_calls: int = 129
    csv_data_records: int = 100_000
    csv_logical_records: int = 100_001
    csv_physical_lines: int = 200_000
    csv_fields: int = 256
    csv_record_bytes: int = 1_048_576
    csv_field_bytes: int = 262_144
    csv_record_field_bytes: int = 1_048_576
    absolute_peak_rss: int = 1_073_741_824
    rss_increase: int = 268_435_456
    deadline_seconds: int = 300
    report_bytes: int = 8_388_608
    ready_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContractError(f"probe cap {item.name} must be a positive integer")

    def record(self) -> dict[str, int]:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    def digest(self) -> str:
        return typed_record_hash("source-probe-caps-v1", self.record())


DEFAULT_CAPS = ProbeCaps()


def load_source_policy(path: str | Path) -> dict[str, Any]:
    data = read_regular_nofollow(path, max_bytes=1 << 20)
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ContractError("source policy must end in exactly one LF")
    value = strict_loads(data[:-1], require_canonical=True)
    if not isinstance(value, dict):
        raise ContractError("source policy must be an object")
    validate_record(value, expected_schema="source-policy-v1")
    return value


def source_policy_hash(record: Mapping[str, Any]) -> str:
    validate_record(record, expected_schema="source-policy-v1")
    return typed_record_hash("source-policy-v1", record)


def root_entry_digest(entry: Mapping[str, Any]) -> bytes:
    if entry.get("expected_type") != "directory":
        raise ContractError("source root entry must describe a directory")
    logical_id = entry.get("logical_id")
    if logical_id not in LOGICAL_ROOT_ORDER:
        raise ContractError("unknown logical source root ID")
    return H(
        "source-root-map-entry-v1",
        Text(str(logical_id)),
        Bytes(_raw_utf8(entry.get("path"), "source root path")),
        U64(_u64(entry.get("st_dev"), "source root st_dev")),
        U64(_u64(entry.get("st_ino"), "source root st_ino")),
        Text("directory"),
    )


def manifest_locator_digest(entry: Mapping[str, Any]) -> bytes:
    if entry.get("logical_id") != "TRELLIS_MANIFEST" or entry.get("expected_type") != "regular":
        raise ContractError("manifest locator has the wrong logical identity/type")
    return H(
        "source-manifest-locator-v1",
        Bytes(_raw_utf8(entry.get("path"), "manifest path")),
        U64(_u64(entry.get("st_dev"), "manifest st_dev")),
        U64(_u64(entry.get("st_ino"), "manifest st_ino")),
        U64(_u64(entry.get("st_size"), "manifest st_size")),
        Bytes(digest_bytes(entry.get("sha256"), "manifest sha256")),
    )


def source_root_map_digest(record: Mapping[str, Any], *, verify_declared: bool = True) -> bytes:
    validate_record(record, expected_schema="source-root-map-v1")
    roots = tuple(record["roots"])
    if tuple(item["logical_id"] for item in roots) != LOGICAL_ROOT_ORDER:
        raise ContractError("source root map order mismatch")
    entries = tuple(root_entry_digest(item) for item in roots)
    result = H(
        "source-root-map-v1",
        Bytes(manifest_locator_digest(record["manifest"])),
        U64(len(entries)),
        Bytes(b"".join(entries)),
    )
    if verify_declared and record["root_map_hash"] != result.hex():
        raise IntegrityError("source root map declared hash mismatch")
    return result


def trellis_direct_source_digest(
    manifest_sha256: bytes,
    ordinal: int,
    raw_record: bytes,
    partition: str,
    declared_payload_sha256: bytes,
    declared_size: int,
    direct_shared_suffix: bytes,
) -> bytes:
    if partition not in PARTITION_ORDER[1:]:
        raise ContractError("invalid Trellis partition")
    return H(
        "trellis-direct-source-id-v1",
        Bytes(_digest32(manifest_sha256, "manifest digest")),
        U64(_u64(ordinal, "Trellis ordinal")),
        Bytes(hashlib.sha256(raw_record).digest()),
        Text(partition),
        Bytes(_digest32(declared_payload_sha256, "declared payload digest")),
        U64(_u64(declared_size, "declared payload size")),
        Bytes(_raw_utf8(direct_shared_suffix, "direct shared suffix")),
    )


def trellis_archive_source_digest(
    manifest_sha256: bytes,
    ordinal: int,
    raw_record: bytes,
    partition: str,
    declared_payload_sha256: bytes,
    declared_size: int,
    archive_shared_suffix: bytes,
    member_posix_name: bytes,
) -> bytes:
    if partition not in PARTITION_ORDER[1:]:
        raise ContractError("invalid Trellis partition")
    return H(
        "trellis-archive-source-id-v1",
        Bytes(_digest32(manifest_sha256, "manifest digest")),
        U64(_u64(ordinal, "Trellis ordinal")),
        Bytes(hashlib.sha256(raw_record).digest()),
        Text(partition),
        Bytes(_digest32(declared_payload_sha256, "declared payload digest")),
        U64(_u64(declared_size, "declared payload size")),
        Bytes(_raw_utf8(archive_shared_suffix, "archive shared suffix")),
        Bytes(_raw_utf8(member_posix_name, "archive member name")),
    )


def source_id(digest: bytes) -> str:
    return "src_" + _digest32(digest, "source digest").hex()


def front_room_digest(relative_path: bytes, room_size: int, room_sha256: bytes) -> bytes:
    return H(
        "front-room-source-id-v1",
        Bytes(_raw_utf8(relative_path, "3D-FRONT relative room path")),
        U64(_u64(room_size, "room size")),
        Bytes(_digest32(room_sha256, "room digest")),
    )


def front_room_id(digest: bytes) -> str:
    return "room_" + _digest32(digest, "room digest").hex()


def canonical_primitive_mode(value: Any = None, *, present: bool = False) -> int:
    if not present:
        return 4
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 6:
        raise ContractError("front_primitive_mode_invalid")
    return value


@dataclass(frozen=True, slots=True)
class AccessorRef:
    role: str
    semantic: bytes
    accessor_index: int
    buffer_view: int | None
    byte_offset: int
    component_type: int
    accessor_type: bytes
    normalized: bool
    element_count: int
    sparse_count: int

    def __post_init__(self) -> None:
        if self.role not in {"indices", "attribute"}:
            raise ContractError("front accessor role is invalid")
        semantic = _raw_utf8(self.semantic, "front accessor semantic")
        object.__setattr__(self, "semantic", semantic)
        if self.role == "indices" and semantic != b"INDICES":
            raise ContractError("indices accessor semantic must be INDICES")
        _u64(self.accessor_index, "accessor index", allow_no_index=False)
        if self.buffer_view is not None:
            _u64(self.buffer_view, "buffer view index", allow_no_index=False)
        _u64(self.byte_offset, "accessor byte offset")
        if (
            isinstance(self.component_type, bool)
            or not isinstance(self.component_type, int)
            or self.component_type not in COMPONENT_TYPES
        ):
            raise ContractError("front_accessor_component_type_invalid")
        if not isinstance(self.accessor_type, bytes) or self.accessor_type not in ACCESSOR_TYPES:
            raise ContractError("front_accessor_type_invalid")
        _bool(self.normalized, "accessor normalized")
        _u64(self.element_count, "accessor element count")
        _u64(self.sparse_count, "accessor sparse count")

    def digest(self) -> bytes:
        return H(
            "front-accessor-ref-v1",
            Text(self.role),
            Bytes(self.semantic),
            U64(self.accessor_index),
            U64(NO_INDEX if self.buffer_view is None else self.buffer_view),
            U64(self.byte_offset),
            U64(self.component_type),
            Bytes(self.accessor_type),
            U64(int(self.normalized)),
            U64(self.element_count),
            U64(self.sparse_count),
        )


def _pack_u64s(values: Iterable[int], label: str) -> bytes:
    packed: list[bytes] = []
    for value in values:
        packed.append(struct.pack(">Q", _u64(value, label, allow_no_index=False)))
    return b"".join(packed)


@dataclass(frozen=True, slots=True)
class PrimitiveAccessor:
    relative_child_slot_path: tuple[int, ...]
    mesh_index: int
    primitive_ordinal: int
    mode: int
    indices: AccessorRef | None
    attributes: tuple[AccessorRef, ...]

    def __post_init__(self) -> None:
        path = tuple(self.relative_child_slot_path)
        for slot in path:
            _u64(slot, "relative child slot", allow_no_index=False)
        object.__setattr__(self, "relative_child_slot_path", path)
        _u64(self.mesh_index, "mesh index", allow_no_index=False)
        _u64(self.primitive_ordinal, "primitive ordinal", allow_no_index=False)
        mode = canonical_primitive_mode(self.mode, present=True)
        object.__setattr__(self, "mode", mode)
        if self.indices is not None and self.indices.role != "indices":
            raise ContractError("primitive index reference has wrong role")
        attributes = tuple(self.attributes)
        if not attributes or any(item.role != "attribute" for item in attributes):
            raise ContractError("primitive attributes must be nonempty attribute references")
        ordered = tuple(sorted(attributes, key=lambda item: item.semantic))
        if len({item.semantic for item in ordered}) != len(ordered):
            raise ContractError("duplicate front attribute semantic")
        if sum(item.semantic == b"POSITION" for item in ordered) != 1:
            raise ContractError("front primitive requires exactly one POSITION attribute")
        object.__setattr__(self, "attributes", ordered)

    @property
    def key(self) -> tuple[tuple[int, ...], int, int]:
        return self.relative_child_slot_path, self.mesh_index, self.primitive_ordinal

    def digest(self) -> bytes:
        index_digest = b"" if self.indices is None else self.indices.digest()
        attribute_digests = tuple(item.digest() for item in self.attributes)
        return H(
            "front-primitive-accessor-v1",
            U64(len(self.relative_child_slot_path)),
            Bytes(_pack_u64s(self.relative_child_slot_path, "relative child slot")),
            U64(self.mesh_index),
            U64(self.primitive_ordinal),
            U64(self.mode),
            U64(int(self.indices is not None)),
            Bytes(index_digest),
            U64(len(attribute_digests)),
            Bytes(b"".join(attribute_digests)),
        )


def front_accessor_collection_digest(primitives: Iterable[PrimitiveAccessor]) -> bytes:
    rows = tuple(sorted(tuple(primitives), key=lambda item: item.key))
    if not rows:
        raise ContractError("front accessor collection must be nonempty")
    keys = tuple(item.key for item in rows)
    if len(set(keys)) != len(keys):
        raise ContractError("duplicate front primitive accessor key")
    return H(
        "front-accessor-collection-v1",
        U64(len(rows)),
        Bytes(b"".join(item.digest() for item in rows)),
    )


def front_occurrence_digest(
    room_digest: bytes,
    room_instance_path: Sequence[tuple[int, int]],
    uuid_rfc4122_16: bytes,
    node_name_raw_utf8: bytes,
    primitives: Iterable[PrimitiveAccessor],
) -> bytes:
    pairs = tuple(room_instance_path)
    packed = b"".join(
        struct.pack(">QQ", _u64(node, "room node index", allow_no_index=False), _u64(slot, "room child slot", allow_no_index=False))
        for node, slot in pairs
    )
    if not isinstance(uuid_rfc4122_16, bytes) or len(uuid_rfc4122_16) != 16:
        raise ContractError("3D-FRONT UUID must contain exactly 16 bytes")
    return H(
        "front-occurrence-source-id-v1",
        Bytes(_digest32(room_digest, "front room digest")),
        U64(len(pairs)),
        Bytes(packed),
        Bytes(uuid_rfc4122_16),
        Bytes(_raw_utf8(node_name_raw_utf8, "front node name")),
        Bytes(front_accessor_collection_digest(primitives)),
    )


def direct_locator_digest(root_entry: bytes, suffix: bytes, size: int, payload_sha256: bytes) -> bytes:
    return H(
        "source-direct-locator-v1",
        Bytes(_digest32(root_entry, "root entry digest")),
        Bytes(_raw_utf8(suffix, "direct locator suffix")),
        U64(_u64(size, "direct locator size")),
        Bytes(_digest32(payload_sha256, "direct payload digest")),
    )


def archive_locator_digest(
    root_entry: bytes,
    archive_suffix: bytes,
    archive_size: int,
    archive_sha256: bytes,
    member_name: bytes,
    member_size: int,
    member_sha256: bytes,
) -> bytes:
    return H(
        "source-archive-locator-v1",
        Bytes(_digest32(root_entry, "root entry digest")),
        Bytes(_raw_utf8(archive_suffix, "archive locator suffix")),
        U64(_u64(archive_size, "archive size")),
        Bytes(_digest32(archive_sha256, "archive digest")),
        Bytes(_raw_utf8(member_name, "archive member name")),
        U64(_u64(member_size, "archive member size")),
        Bytes(_digest32(member_sha256, "archive member digest")),
    )


def code_scope_hash(root: str | Path, relative_paths: Iterable[str]) -> str:
    repository = Path(root).absolute()
    rows: list[bytes] = []
    names = tuple(sorted(set(relative_paths), key=lambda item: item.encode("utf-8")))
    if not names:
        raise ContractError("code scope must contain at least one file")
    for name in names:
        raw_name = _raw_utf8(name, "code-scope relative path")
        if name.startswith("/") or any(part in {"", ".", ".."} for part in name.split("/")):
            raise ContractError("code-scope path must be safe and relative")
        data = read_regular_nofollow(repository / name, max_bytes=16 << 20)
        rows.append(H("code-scope-entry-v1", Bytes(raw_name), U64(len(data)), Bytes(hashlib.sha256(data).digest())))
    return H("code-scope-v1", U64(len(rows)), Bytes(b"".join(rows))).hex()
