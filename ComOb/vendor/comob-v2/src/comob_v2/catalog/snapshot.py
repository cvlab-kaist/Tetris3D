"""Outcome-blind C3 source snapshots with fail-closed real/fixture domains."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import struct
from types import MappingProxyType
import uuid as uuid_module
from typing import Iterable, Mapping

from comob_v2.catalog.front import (
    FRONT_CATEGORY_GOLDENS,
    FRONT_GROUP_GOLDEN,
    FRONT_HOUSE_GOLDEN,
    FRONT_OCCURRENCE_GOLDEN,
    FRONT_ROOM_BYTES_GOLDEN,
    FRONT_ROOM_GOLDEN,
    FrontGroupRecord,
    FrontInventory,
    FrontOccurrenceRecord,
    build_front_groups,
    select_front_sample,
    uuid_matches,
    validate_front_group_partition,
    validate_front_group_record,
)
from comob_v2.catalog.models import front_room_digest, front_room_id
from comob_v2.catalog.trellis import (
    FORMAT_GOLDENS,
    MANIFEST_ROWS,
    PRIMARY_PAYLOAD_CAP,
    SAMPLE_PARTITIONS,
    SOURCE_GOLDENS,
    TrellisManifestRow,
    route_payload_name,
    select_trellis_sample,
)
from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


FIXTURE_SNAPSHOT_SCOPE = "c3-source-snapshot-fixture-v1"
REAL_SNAPSHOT_SCOPE = "c3-source-snapshot-real-v1"
SNAPSHOT_SCOPES = frozenset((FIXTURE_SNAPSHOT_SCOPE, REAL_SNAPSHOT_SCOPE))

_BASE_SAMPLE_PARTITIONS = SAMPLE_PARTITIONS[:3]
_FORMAT_SAMPLE_PARTITIONS = SAMPLE_PARTITIONS[3:]
MEMBERSHIP_PARTITION_ORDER = (
    *_BASE_SAMPLE_PARTITIONS,
    "3D_FRONT",
    *_FORMAT_SAMPLE_PARTITIONS,
)
REAL_SAMPLE_COUNTS = {
    "HSSD": 81,
    "OBJAVERSE_GITHUB": 256,
    "OBJAVERSE_SKETCHFAB": 256,
    "3D_FRONT": 256,
    "OBJAVERSE_GITHUB_FORMAT_FBX": 32,
    "OBJAVERSE_GITHUB_FORMAT_GLTF": 32,
    "OBJAVERSE_GITHUB_FORMAT_OBJ": 32,
    "OBJAVERSE_GITHUB_FORMAT_BLEND": 32,
    "OBJAVERSE_GITHUB_FORMAT_DAE": 32,
    "OBJAVERSE_GITHUB_FORMAT_STL": 32,
    "OBJAVERSE_GITHUB_FORMAT_PLY": 28,
    "OBJAVERSE_GITHUB_FORMAT_ABC": 1,
}
REAL_TRELLIS_SAMPLE_COUNT = 814
REAL_SAMPLE_COUNT = 1_070


def _line(record: Mapping[str, object]) -> bytes:
    return canonical_dumps(dict(record)) + b"\n"


def _iter_snapshot_records(jsonl: bytes):
    if not isinstance(jsonl, bytes) or (jsonl and not jsonl.endswith(b"\n")):
        raise IntegrityError("C3 source snapshot must use complete LF records")
    for raw_line in io.BytesIO(jsonl):
        record = strict_loads(raw_line[:-1], require_canonical=True)
        if not isinstance(record, dict):
            raise IntegrityError("C3 source-snapshot row is not an object")
        yield record


def _canonical_digest(value: str, label: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64 or value.lower() != value:
        raise IntegrityError(f"{label} is not canonical lowercase SHA-256")
    try:
        result = bytes.fromhex(value)
    except ValueError as exc:
        raise IntegrityError(f"{label} is not canonical lowercase SHA-256") from exc
    if len(result) != 32:
        raise IntegrityError(f"{label} is not canonical lowercase SHA-256")
    return result


def _trellis_record(row: TrellisManifestRow, scope: str) -> dict[str, object]:
    return {
        "decoder_id": row.decoder_id,
        "declared_sha256": row.declared_sha256,
        "declared_size": row.declared_size,
        "file_identifier": row.file_identifier,
        "kind": "trellis",
        "member_path": row.member_path,
        "ordinal": row.ordinal,
        "partition": row.partition,
        "raw_record_sha256": row.raw_record_sha256,
        "route_suffix": row.route_suffix,
        "schema": "c3-source-record-v1",
        "shared_suffix": row.shared_suffix,
        "snapshot_scope": scope,
        "source_record_id": row.source_record_id,
        "transport": row.transport,
    }


def _front_record(
    row: FrontOccurrenceRecord, front_group_id: str, scope: str
) -> dict[str, object]:
    return {
        "accessor_collection_sha256": row.accessor_collection_sha256,
        "category_hint": row.category_hint,
        "front_group_id": front_group_id,
        "kind": "front_occurrence",
        "node_name": row.node_name,
        "partition": "3D_FRONT",
        "primitive_count": row.primitive_count,
        "room_id": row.room_id,
        "room_instance_path": [list(pair) for pair in row.room_instance_path],
        "room_relative_path": row.room_relative_path,
        "room_sha256": row.room_sha256,
        "room_size": row.room_size,
        "schema": "c3-source-record-v1",
        "snapshot_scope": scope,
        "source_record_id": row.source_record_id,
        "uuid": row.uuid,
    }


def _front_group_index(front: FrontInventory) -> dict[str, str]:
    validate_front_group_partition(front.occurrences, front.groups)
    result: dict[str, str] = {}
    known = {row.source_record_id: row for row in front.occurrences}
    for group in front.groups:
        validate_front_group_record(group)
        for occurrence in group.occurrences:
            expected = known.get(occurrence.source_record_id)
            if expected is None or occurrence != expected:
                raise IntegrityError("3D-FRONT group contains a foreign occurrence")
            if occurrence.source_record_id in result:
                raise IntegrityError("3D-FRONT occurrence belongs to multiple groups")
            result[occurrence.source_record_id] = group.front_group_id
    if set(result) != set(known):
        raise IntegrityError("3D-FRONT group membership is incomplete")
    return result


@dataclass(frozen=True, slots=True)
class C3SourceSnapshot:
    scope: str
    jsonl: bytes
    sha256: str
    row_count: int
    trellis_count: int
    front_occurrence_count: int
    front_group_count: int

    def __post_init__(self) -> None:
        if self.scope not in SNAPSHOT_SCOPES:
            raise ContractError("unknown C3 source-snapshot scope")
        if hashlib.sha256(self.jsonl).hexdigest() != self.sha256:
            raise IntegrityError("C3 source-snapshot bytes do not match their SHA-256")
        if self.row_count != self.trellis_count + self.front_occurrence_count:
            raise IntegrityError("C3 source-snapshot row accounting is invalid")
        source_ids: set[str] = set()
        front_group_ids: set[str] = set()
        front_group_claims: dict[str, tuple[set[str], set[str]]] = {}
        trellis_count = 0
        front_count = 0
        row_count = 0
        previous_source_id: str | None = None
        for record in _iter_snapshot_records(self.jsonl):
            row_count += 1
            if (
                record.get("schema") != "c3-source-record-v1"
                or record.get("snapshot_scope") != self.scope
            ):
                raise IntegrityError("C3 source-snapshot row has the wrong schema/scope")
            source_record_id = record.get("source_record_id")
            if (
                not isinstance(source_record_id, str)
                or not source_record_id.startswith("src_")
                or len(source_record_id) != 68
                or source_record_id[4:].lower() != source_record_id[4:]
            ):
                raise IntegrityError("C3 source-snapshot row has an invalid source ID")
            try:
                bytes.fromhex(source_record_id[4:])
            except ValueError as exc:
                raise IntegrityError("C3 source-snapshot row has an invalid source ID") from exc
            if source_record_id in source_ids:
                raise IntegrityError("C3 source-snapshot row has a duplicate source ID")
            if previous_source_id is not None and source_record_id <= previous_source_id:
                raise IntegrityError("C3 source-snapshot rows are not in source-ID order")
            source_ids.add(source_record_id)
            previous_source_id = source_record_id
            if record.get("kind") == "trellis":
                trellis_count += 1
                if self.scope == REAL_SNAPSHOT_SCOPE:
                    trellis_row = TrellisManifestRow(
                        ordinal=record.get("ordinal"),
                        source_record_id=source_record_id,
                        partition=record.get("partition"),
                        declared_sha256=record.get("declared_sha256"),
                        declared_size=record.get("declared_size"),
                        file_identifier=record.get("file_identifier"),
                        transport=record.get("transport"),
                        shared_suffix=record.get("shared_suffix"),
                        member_path=record.get("member_path"),
                        route_suffix=record.get("route_suffix"),
                        decoder_id=record.get("decoder_id"),
                        raw_record_sha256=record.get("raw_record_sha256"),
                    )
                    if _expected_trellis_source_id(trellis_row) != source_record_id:
                        raise IntegrityError("real snapshot contains a substituted Trellis row")
                    _validate_trellis_route(trellis_row)
            elif record.get("kind") == "front_occurrence":
                front_count += 1
                group_id = record.get("front_group_id")
                if (
                    not isinstance(group_id, str)
                    or not group_id.startswith("fg_")
                    or len(group_id) != 67
                ):
                    raise IntegrityError("C3 source-snapshot row has an invalid front group ID")
                try:
                    group_digest = bytes.fromhex(group_id[3:])
                except ValueError as exc:
                    raise IntegrityError("C3 source-snapshot row has an invalid front group ID") from exc
                if len(group_digest) != 32 or group_id[3:].lower() != group_id[3:]:
                    raise IntegrityError("C3 source-snapshot row has an invalid front group ID")
                front_group_ids.add(group_id)
                uuid_text = record.get("uuid")
                if not isinstance(uuid_text, str):
                    raise IntegrityError("C3 source-snapshot row has an invalid front UUID")
                ids, claims = front_group_claims.setdefault(
                    uuid_text, (set(), set())
                )
                ids.add(source_record_id)
                claims.add(group_id)
                if self.scope == REAL_SNAPSHOT_SCOPE:
                    path = record.get("room_instance_path")
                    if not isinstance(path, list):
                        raise IntegrityError("real snapshot has an invalid front occurrence path")
                    occurrence = FrontOccurrenceRecord(
                        source_record_id=source_record_id,
                        room_id=record.get("room_id"),
                        room_relative_path=record.get("room_relative_path"),
                        room_size=record.get("room_size"),
                        room_sha256=record.get("room_sha256"),
                        room_instance_path=tuple(tuple(pair) for pair in path),
                        uuid=uuid_text,
                        node_name=record.get("node_name"),
                        category_hint=record.get("category_hint"),
                        accessor_collection_sha256=record.get(
                            "accessor_collection_sha256"
                        ),
                        primitive_count=record.get("primitive_count"),
                    )
                    expected_room_id, expected_source_id = _expected_front_occurrence_id(
                        occurrence
                    )
                    if (
                        occurrence.room_id != expected_room_id
                        or source_record_id != expected_source_id
                    ):
                        raise IntegrityError(
                            "real snapshot contains a substituted front occurrence"
                        )
            else:
                raise IntegrityError("C3 source-snapshot row has an unknown kind")
        claimed_group_to_uuid: dict[str, str] = {}
        for uuid_text, (ids, claims) in front_group_claims.items():
            try:
                parsed_uuid = uuid_module.UUID(uuid_text)
            except (AttributeError, ValueError) as exc:
                raise IntegrityError("C3 source-snapshot row has an invalid front UUID") from exc
            if str(parsed_uuid) != uuid_text or parsed_uuid.variant != uuid_module.RFC_4122:
                raise IntegrityError("C3 source-snapshot row has an invalid front UUID")
            expected_group_id = "fg_" + H(
                "front-group-id-v1",
                Bytes(parsed_uuid.bytes),
                U64(len(ids)),
                Bytes(
                    b"".join(
                        bytes.fromhex(source_id[4:])
                        for source_id in sorted(ids, key=lambda value: value.encode("ascii"))
                    )
                ),
            ).hex()
            if claims != {expected_group_id}:
                raise IntegrityError("C3 source-snapshot front group identity is invalid")
            prior_uuid = claimed_group_to_uuid.setdefault(expected_group_id, uuid_text)
            if prior_uuid != uuid_text:
                raise IntegrityError("C3 source-snapshot front group merges UUIDs")
        if (
            row_count != self.row_count
            or trellis_count != self.trellis_count
            or front_count != self.front_occurrence_count
            or len(front_group_ids) != self.front_group_count
        ):
            raise IntegrityError("C3 source-snapshot declared accounting differs from its bytes")
        if self.scope == REAL_SNAPSHOT_SCOPE and (
            self.trellis_count != MANIFEST_ROWS
            or self.front_occurrence_count != FRONT_OCCURRENCE_GOLDEN
            or self.front_group_count != FRONT_GROUP_GOLDEN
        ):
            raise IntegrityError("real source snapshot does not contain the complete universe")

    @property
    def digest(self) -> bytes:
        return _canonical_digest(self.sha256, "source snapshot digest")

    def require_real(self) -> None:
        if self.scope != REAL_SNAPSHOT_SCOPE:
            raise IntegrityError("fixture source snapshot cannot enter a real build")


def _build_c3_source_snapshot(
    trellis_rows: Iterable[TrellisManifestRow],
    front: FrontInventory,
    *,
    scope: str,
) -> C3SourceSnapshot:
    if scope not in SNAPSHOT_SCOPES:
        raise ContractError("unknown C3 source-snapshot scope")
    trellis = tuple(trellis_rows)
    group_by_occurrence = _front_group_index(front)
    records = [_trellis_record(row, scope) for row in trellis]
    records.extend(
        _front_record(row, group_by_occurrence[row.source_record_id], scope)
        for row in front.occurrences
    )
    records.sort(key=lambda row: str(row["source_record_id"]).encode("utf-8"))
    ids = tuple(str(row["source_record_id"]) for row in records)
    if len(ids) != len(set(ids)):
        raise IntegrityError("combined C3 source-record ID collision")
    payload = b"".join(_line(row) for row in records)
    return C3SourceSnapshot(
        scope=scope,
        jsonl=payload,
        sha256=hashlib.sha256(payload).hexdigest(),
        row_count=len(records),
        trellis_count=len(trellis),
        front_occurrence_count=len(front.occurrences),
        front_group_count=len(front.groups),
    )


def build_fixture_c3_source_snapshot(
    trellis_rows: Iterable[TrellisManifestRow], front: FrontInventory
) -> C3SourceSnapshot:
    """Build explicitly non-promotable procedural bytes for bounded tests."""

    return _build_c3_source_snapshot(
        trellis_rows, front, scope=FIXTURE_SNAPSHOT_SCOPE
    )


def _expected_trellis_source_id(row: TrellisManifestRow) -> str:
    common = (
        Bytes(bytes.fromhex("a0a5d707ee6f7a0ca4354890aae15b7c2f55daf6ead7050d76809cdf6b73de85")),
        U64(row.ordinal),
        Bytes(_canonical_digest(row.raw_record_sha256, "Trellis raw-record digest")),
        Text(row.partition),
        Bytes(_canonical_digest(row.declared_sha256, "Trellis payload digest")),
        U64(row.declared_size),
        Bytes(row.shared_suffix.encode("utf-8", "strict")),
    )
    if row.member_path is None:
        digest = H("trellis-direct-source-id-v1", *common)
    else:
        digest = H(
            "trellis-archive-source-id-v1",
            *common,
            Bytes(row.member_path.encode("utf-8", "strict")),
        )
    return "src_" + digest.hex()


def _validate_trellis_route(row: TrellisManifestRow) -> None:
    """Re-derive one real row's decoder route from its authenticated locator."""

    if type(row.shared_suffix) is not str or (
        row.member_path is not None and type(row.member_path) is not str
    ):
        raise IntegrityError("real Trellis locator identity is invalid")
    route_name = row.member_path if row.member_path is not None else row.shared_suffix
    try:
        expected_suffix, expected_decoder = route_payload_name(
            route_name.encode("utf-8", "strict")
        )
    except (ContractError, UnicodeError) as exc:
        raise IntegrityError("real Trellis locator route is invalid") from exc
    if (
        type(row.route_suffix) is not str
        or type(row.decoder_id) is not str
        or (row.route_suffix, row.decoder_id)
        != (expected_suffix, expected_decoder)
    ):
        raise IntegrityError(
            "real Trellis route/decoder does not match its locator"
        )


def _validate_real_trellis_population(rows: tuple[TrellisManifestRow, ...]) -> None:
    if len(rows) != MANIFEST_ROWS:
        raise IntegrityError("real Trellis universe does not contain 97,630 rows")
    if {row.ordinal for row in rows} != set(range(MANIFEST_ROWS)):
        raise IntegrityError("real Trellis ordinal set is incomplete or substituted")
    source_ids = tuple(row.source_record_id for row in rows)
    if len(source_ids) != len(set(source_ids)):
        raise IntegrityError("real Trellis source-ID set contains duplicates")
    declared = tuple(row.declared_sha256 for row in rows)
    identifiers = tuple(row.file_identifier for row in rows)
    if len(declared) != len(set(declared)) or len(identifiers) != len(set(identifiers)):
        raise IntegrityError("real Trellis payload or file-identifier set is not unique")
    for row in rows:
        if row.source_record_id != _expected_trellis_source_id(row):
            raise IntegrityError("real Trellis source ID does not match its row identity")
        _validate_trellis_route(row)
    if dict(Counter(row.partition for row in rows)) != SOURCE_GOLDENS:
        raise IntegrityError("real Trellis source population drift")
    if dict(Counter(row.route_suffix for row in rows)) != FORMAT_GOLDENS:
        raise IntegrityError("real Trellis format population drift")
    if sum(row.declared_size > PRIMARY_PAYLOAD_CAP for row in rows) != 68:
        raise IntegrityError("real Trellis oversize population drift")


def _expected_front_occurrence_id(row: FrontOccurrenceRecord) -> tuple[str, str]:
    room_digest = front_room_digest(
        row.room_relative_path.encode("utf-8", "strict"),
        row.room_size,
        _canonical_digest(row.room_sha256, "3D-FRONT room payload digest"),
    )
    try:
        parsed_uuid = uuid_module.UUID(row.uuid)
    except (AttributeError, ValueError) as exc:
        raise IntegrityError("3D-FRONT occurrence UUID is invalid") from exc
    if str(parsed_uuid) != row.uuid or parsed_uuid.variant != uuid_module.RFC_4122:
        raise IntegrityError("3D-FRONT occurrence UUID is not canonical RFC-4122 text")
    path = tuple(row.room_instance_path)
    if not path:
        raise IntegrityError("3D-FRONT occurrence path is empty")
    try:
        packed_path = b"".join(struct.pack(">QQ", node, slot) for node, slot in path)
    except (struct.error, TypeError) as exc:
        raise IntegrityError("3D-FRONT occurrence path is outside uint64") from exc
    name = row.node_name.encode("utf-8", "strict")
    matches = uuid_matches(name)
    if len(matches) != 1 or matches[0][2] != parsed_uuid.bytes:
        raise IntegrityError("3D-FRONT occurrence name/UUID identity is inconsistent")
    prefix = name[: matches[0][0]].rstrip(b"_- ").decode("utf-8", "strict")
    if prefix != row.category_hint:
        raise IntegrityError("3D-FRONT occurrence category hint is not reproducible")
    digest = H(
        "front-occurrence-source-id-v1",
        Bytes(room_digest),
        U64(len(path)),
        Bytes(packed_path),
        Bytes(parsed_uuid.bytes),
        Bytes(name),
        Bytes(
            _canonical_digest(
                row.accessor_collection_sha256,
                "3D-FRONT accessor-collection digest",
            )
        ),
    )
    return front_room_id(room_digest), "src_" + digest.hex()


def _validate_real_front_population(front: FrontInventory) -> None:
    observed = (
        front.house_count,
        len(front.rooms),
        front.room_bytes,
        len(front.occurrences),
        len(front.groups),
    )
    expected = (
        FRONT_HOUSE_GOLDEN,
        FRONT_ROOM_GOLDEN,
        FRONT_ROOM_BYTES_GOLDEN,
        FRONT_OCCURRENCE_GOLDEN,
        FRONT_GROUP_GOLDEN,
    )
    if observed != expected:
        raise IntegrityError(f"real 3D-FRONT population drift: {observed!r}")
    if dict(front.category_counts) != FRONT_CATEGORY_GOLDENS:
        raise IntegrityError("real 3D-FRONT category population drift")
    if sum(room.payload_size for room in front.rooms) != front.room_bytes:
        raise IntegrityError("real 3D-FRONT room-byte accounting is inconsistent")
    room_by_id = {}
    room_paths: set[str] = set()
    for room in front.rooms:
        expected_room_digest = front_room_digest(
            room.relative_path.encode("utf-8", "strict"),
            room.payload_size,
            _canonical_digest(room.payload_sha256, "3D-FRONT room payload digest"),
        )
        if room.room_id != front_room_id(expected_room_digest):
            raise IntegrityError("3D-FRONT room ID does not match its payload identity")
        if room.room_id in room_by_id:
            raise IntegrityError("3D-FRONT room universe contains duplicate IDs")
        if room.relative_path in room_paths:
            raise IntegrityError("3D-FRONT room universe contains duplicate paths")
        room_by_id[room.room_id] = room
        room_paths.add(room.relative_path)
    occurrence_ids = tuple(row.source_record_id for row in front.occurrences)
    if len(occurrence_ids) != len(set(occurrence_ids)):
        raise IntegrityError("3D-FRONT occurrence universe contains duplicate IDs")
    room_counts: Counter[str] = Counter()
    for row in front.occurrences:
        expected_room_id, expected_source_id = _expected_front_occurrence_id(row)
        if row.room_id != expected_room_id or row.source_record_id != expected_source_id:
            raise IntegrityError("3D-FRONT occurrence identity is substituted")
        room = room_by_id.get(row.room_id)
        if (
            room is None
            or row.room_relative_path != room.relative_path
            or row.room_size != room.payload_size
            or row.room_sha256 != room.payload_sha256
        ):
            raise IntegrityError("3D-FRONT occurrence references foreign room metadata")
        if row.primitive_count <= 0:
            raise IntegrityError("3D-FRONT occurrence has no retained primitives")
        room_counts[row.room_id] += 1
    if any(room_counts[room.room_id] != room.occurrence_count for room in front.rooms):
        raise IntegrityError("3D-FRONT room occurrence accounting is inconsistent")
    if dict(Counter(row.category_hint for row in front.occurrences)) != dict(
        front.category_counts
    ):
        raise IntegrityError("3D-FRONT category accounting differs from occurrences")
    validate_front_group_partition(front.occurrences, front.groups)
    if front.groups != build_front_groups(front.occurrences):
        raise IntegrityError("3D-FRONT groups are not the exact UUID partition")


def build_real_c3_source_snapshot(
    trellis_rows: Iterable[TrellisManifestRow], front: FrontInventory
) -> C3SourceSnapshot:
    """Build the only snapshot domain admissible to a real C3 build."""

    trellis = tuple(trellis_rows)
    _validate_real_trellis_population(trellis)
    _validate_real_front_population(front)
    snapshot = _build_c3_source_snapshot(
        trellis, front, scope=REAL_SNAPSHOT_SCOPE
    )
    if (
        snapshot.trellis_count != MANIFEST_ROWS
        or snapshot.front_occurrence_count != FRONT_OCCURRENCE_GOLDEN
        or snapshot.front_group_count != FRONT_GROUP_GOLDEN
    ):
        raise IntegrityError("real C3 snapshot accounting changed after validation")
    return snapshot


@dataclass(frozen=True, slots=True)
class C3SampleMembership:
    scope: str
    source_snapshot_sha256: str
    digest: str
    partition_counts: Mapping[str, int]
    item_ids: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.scope not in SNAPSHOT_SCOPES:
            raise ContractError("unknown C3 sample-membership scope")
        _canonical_digest(self.source_snapshot_sha256, "membership snapshot digest")
        _canonical_digest(self.digest, "sample-membership digest")
        counts = dict(self.partition_counts)
        if tuple(counts) != MEMBERSHIP_PARTITION_ORDER:
            raise IntegrityError("sample-membership partition order is not canonical")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counts.values()
        ):
            raise IntegrityError("sample-membership partition count is invalid")
        if sum(counts.values()) != len(self.item_ids):
            raise IntegrityError("sample-membership item accounting is invalid")
        expected_partitions = tuple(
            partition
            for partition in MEMBERSHIP_PARTITION_ORDER
            for _ in range(counts[partition])
        )
        if tuple(partition for partition, _ in self.item_ids) != expected_partitions:
            raise IntegrityError("sample-membership rows are not in canonical partition order")
        item_ids = tuple(item_id for _, item_id in self.item_ids)
        if len(item_ids) != len(set(item_ids)) or any(
            not isinstance(item_id, str) for item_id in item_ids
        ):
            raise IntegrityError("sample-membership item IDs are invalid or duplicated")
        for partition, item_id in self.item_ids:
            prefix = "fg_" if partition == "3D_FRONT" else "src_"
            if not item_id.startswith(prefix) or len(item_id) != len(prefix) + 64:
                raise IntegrityError("sample-membership item ID has the wrong type")
            try:
                digest = bytes.fromhex(item_id[len(prefix) :])
            except ValueError as exc:
                raise IntegrityError("sample-membership item ID is not hexadecimal") from exc
            if len(digest) != 32 or item_id[len(prefix) :].lower() != item_id[len(prefix) :]:
                raise IntegrityError("sample-membership item ID is not canonical")
        row_digests = tuple(
            H("c3-sample-membership-row-v1", Text(partition), Text(item_id))
            for partition, item_id in self.item_ids
        )
        expected_digest = H(
            "c3-sample-membership-v2",
            Text(self.scope),
            Bytes(_canonical_digest(self.source_snapshot_sha256, "membership snapshot digest")),
            U64(len(self.item_ids)),
            Bytes(b"".join(row_digests)),
        ).hex()
        if self.digest != expected_digest:
            raise IntegrityError("sample-membership digest does not match its rows")
        if self.scope == REAL_SNAPSHOT_SCOPE:
            _validate_real_sample_counts(counts, len(self.item_ids))
        object.__setattr__(self, "partition_counts", MappingProxyType(counts))

    def require_real(self) -> None:
        if self.scope != REAL_SNAPSHOT_SCOPE:
            raise IntegrityError("fixture sample membership cannot enter a real build")


def _build_c3_sample_membership(
    snapshot: C3SourceSnapshot,
    trellis_selected: Mapping[str, tuple[TrellisManifestRow, ...]],
    front_selected: Iterable[FrontGroupRecord],
    *,
    require_real_counts: bool,
) -> C3SampleMembership:
    if set(trellis_selected) != set(SAMPLE_PARTITIONS):
        raise ContractError("Trellis sample partitions are not the closed set")
    selected_front = tuple(front_selected)
    for group in selected_front:
        validate_front_group_record(group)
    rows: list[tuple[str, str]] = []
    counts: dict[str, int] = {}
    for partition in MEMBERSHIP_PARTITION_ORDER:
        if partition == "3D_FRONT":
            ids = tuple(group.front_group_id for group in selected_front)
        else:
            selected = tuple(trellis_selected[partition])
            ids = tuple(row.source_record_id for row in selected)
        if len(ids) != len(set(ids)):
            raise IntegrityError(f"duplicate sample item in {partition}")
        counts[partition] = len(ids)
        rows.extend((partition, value) for value in ids)
    item_ids = tuple(value for _, value in rows)
    if len(item_ids) != len(set(item_ids)):
        raise IntegrityError("sample item is repeated across partitions")
    if require_real_counts:
        if snapshot.scope != REAL_SNAPSHOT_SCOPE:
            raise IntegrityError("real sample requires a real source snapshot")
        _validate_real_sample_counts(counts, len(rows))
    row_digests = tuple(
        H("c3-sample-membership-row-v1", Text(partition), Text(item_id))
        for partition, item_id in rows
    )
    digest = H(
        "c3-sample-membership-v2",
        Text(snapshot.scope),
        Bytes(snapshot.digest),
        U64(len(rows)),
        Bytes(b"".join(row_digests)),
    ).hex()
    return C3SampleMembership(
        scope=snapshot.scope,
        source_snapshot_sha256=snapshot.sha256,
        digest=digest,
        partition_counts=counts,
        item_ids=tuple(rows),
    )


def build_fixture_c3_sample_membership(
    snapshot: C3SourceSnapshot,
    trellis_selected: Mapping[str, tuple[TrellisManifestRow, ...]],
    front_selected: Iterable[FrontGroupRecord],
) -> C3SampleMembership:
    """Build a fixture-domain membership which real admission always rejects."""

    if snapshot.scope != FIXTURE_SNAPSHOT_SCOPE:
        raise IntegrityError("fixture membership requires a fixture snapshot")
    return _build_c3_sample_membership(
        snapshot,
        trellis_selected,
        front_selected,
        require_real_counts=False,
    )


def build_real_c3_sample_membership(
    snapshot: C3SourceSnapshot,
    trellis_rows: Iterable[TrellisManifestRow],
    front: FrontInventory,
) -> C3SampleMembership:
    """Recompute the frozen 814+256 score selections from one real universe."""

    snapshot.require_real()
    trellis = tuple(trellis_rows)
    rebuilt = build_real_c3_source_snapshot(trellis, front)
    if rebuilt.sha256 != snapshot.sha256 or rebuilt.jsonl != snapshot.jsonl:
        raise IntegrityError("membership universe differs from the real source snapshot")
    selected_trellis = select_trellis_sample(trellis, snapshot.digest)
    selected_front = select_front_sample(front.groups, snapshot.digest, limit=256)
    return _build_c3_sample_membership(
        snapshot,
        selected_trellis,
        selected_front,
        require_real_counts=True,
    )


def require_real_c3_sample(
    snapshot: C3SourceSnapshot, membership: C3SampleMembership
) -> None:
    """Admission boundary shared by every later real descriptor/tag build."""

    snapshot.require_real()
    membership.require_real()
    if membership.source_snapshot_sha256 != snapshot.sha256:
        raise IntegrityError("real sample membership binds a different snapshot")
    if dict(membership.partition_counts) != REAL_SAMPLE_COUNTS:
        raise IntegrityError("real sample membership has wrong partition counts")
    if len(membership.item_ids) != REAL_SAMPLE_COUNT:
        raise IntegrityError("real sample membership does not contain 1,070 items")
    expected = _expected_real_membership_rows(snapshot)
    if membership.item_ids != expected:
        raise IntegrityError(
            "real sample membership is not the frozen score selection from snapshot bytes"
        )


def _validate_real_sample_counts(counts: Mapping[str, int], total: int) -> None:
    if dict(counts) != REAL_SAMPLE_COUNTS:
        raise IntegrityError("real sample partition counts are not exactly 814+256")
    trellis_count = sum(
        counts[partition]
        for partition in MEMBERSHIP_PARTITION_ORDER
        if partition != "3D_FRONT"
    )
    if trellis_count != REAL_TRELLIS_SAMPLE_COUNT or total != REAL_SAMPLE_COUNT:
        raise IntegrityError("real sample cardinality is not exactly 1,070")


def _expected_real_membership_rows(
    snapshot: C3SourceSnapshot,
) -> tuple[tuple[str, str], ...]:
    """Recompute the published selection using only authenticated JSONL bytes."""

    snapshot.require_real()
    trellis: list[tuple[str, str, str]] = []
    front_group_ids: set[str] = set()
    for record in _iter_snapshot_records(snapshot.jsonl):
        if record["kind"] == "trellis":
            source_id = record.get("source_record_id")
            partition = record.get("partition")
            suffix = record.get("route_suffix")
            if not all(isinstance(value, str) for value in (source_id, partition, suffix)):
                raise IntegrityError("real snapshot has malformed Trellis selection fields")
            trellis.append((source_id, partition, suffix))
        else:
            group_id = record.get("front_group_id")
            if not isinstance(group_id, str):
                raise IntegrityError("real snapshot has malformed front group selection field")
            front_group_ids.add(group_id)

    result: list[tuple[str, str]] = []
    for token in _BASE_SAMPLE_PARTITIONS:
        candidates = [
            source_id
            for source_id, partition, suffix in trellis
            if partition == token and suffix == ".glb"
        ]
        limit = len(candidates) if token == "HSSD" else 256
        candidates.sort(
            key=lambda source_id: (
                H(
                    "c3-sample-score-v1",
                    Bytes(snapshot.digest),
                    Text(token),
                    Text(source_id),
                ),
                source_id.encode("utf-8"),
            )
        )
        result.extend((token, source_id) for source_id in candidates[:limit])

    front_candidates = sorted(
        front_group_ids,
        key=lambda group_id: (
            H(
                "c3-sample-score-v1",
                Bytes(snapshot.digest),
                Text("3D_FRONT"),
                Text(group_id),
            ),
            group_id.encode("ascii"),
        ),
    )
    result.extend(("3D_FRONT", group_id) for group_id in front_candidates[:256])

    for token in _FORMAT_SAMPLE_PARTITIONS:
        suffix = "." + token.rsplit("_", 1)[1].lower()
        candidates = [
            source_id
            for source_id, partition, route_suffix in trellis
            if partition == "OBJAVERSE_GITHUB" and route_suffix == suffix
        ]
        candidates.sort(
            key=lambda source_id: (
                H(
                    "c3-sample-score-v1",
                    Bytes(snapshot.digest),
                    Text(token),
                    Text(source_id),
                ),
                source_id.encode("utf-8"),
            )
        )
        result.extend((token, source_id) for source_id in candidates[: min(32, len(candidates))])
    rows = tuple(result)
    counts = Counter(partition for partition, _ in rows)
    ordered_counts = {partition: counts[partition] for partition in MEMBERSHIP_PARTITION_ORDER}
    _validate_real_sample_counts(ordered_counts, len(rows))
    return rows
