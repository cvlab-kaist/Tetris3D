"""Deterministic 3D-FRONT aggregate-room inventory and UUID grouping."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import uuid as uuid_module
from typing import Iterable, Mapping, Sequence

from comob_v2.assets.importer import MAX_PAYLOAD_BYTES, _glb_json
from comob_v2.catalog.models import (
    AccessorRef,
    PrimitiveAccessor,
    canonical_primitive_mode,
    front_accessor_collection_digest,
    front_occurrence_digest,
    front_room_digest,
    front_room_id,
    source_id,
)
from comob_v2.catalog.trellis import sample_score
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, U64


FRONT_HOUSE_GOLDEN = 6_802
FRONT_ROOM_GOLDEN = 23_496
FRONT_ROOM_BYTES_GOLDEN = 196_165_621_400
FRONT_OCCURRENCE_GOLDEN = 176_039
FRONT_GROUP_GOLDEN = 13_967
FRONT_CATEGORY_GOLDENS = {
    "Bed": 11_339,
    "Cabinet_Shelf_Desk": 63_866,
    "Chair": 31_571,
    "Lighting": 29_554,
    "Others": 12_519,
    "Pier_Stool": 3_094,
    "Sofa": 12_495,
    "Table": 11_601,
}
MAX_ROOM_INSTANCES = 1_000_000

_UUID_TEXT = (
    rb"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    rb"[89ABab][0-9A-Fa-f]{3}-[0-9A-Fa-f]{12}"
)
UUID_PATTERN = re.compile(rb"(?<![0-9A-Fa-f])(" + _UUID_TEXT + rb")(?![0-9A-Fa-f])")


class FrontRejected(ContractError):
    """A room or occurrence is outside the closed 3D-FRONT boundary."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _reject(code: str, message: str) -> None:
    raise FrontRejected(code, message)


def _raw_utf8(value: object, label: str, *, allow_empty: bool = False) -> bytes:
    if not isinstance(value, str):
        _reject("front_parser_error", f"{label} must be JSON text")
    try:
        raw = value.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise FrontRejected("front_parser_error", f"{label} is not strict UTF-8") from exc
    if (not raw and not allow_empty) or b"\x00" in raw:
        _reject("front_parser_error", f"{label} is empty or contains NUL")
    return raw


def _index(value: object, limit: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < limit:
        _reject("front_parser_error", f"{label} is outside its array")
    return value


def _nonnegative(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _reject("front_parser_error", f"{label} must be a nonnegative integer")
    return value


def uuid_matches(node_name_raw: bytes) -> tuple[tuple[int, int, bytes], ...]:
    """Return canonical RFC-4122 matches as ``(start, end, bytes16)``."""

    if not isinstance(node_name_raw, bytes):
        raise ContractError("3D-FRONT node-name input must be bytes")
    matches: list[tuple[int, int, bytes]] = []
    for match in UUID_PATTERN.finditer(node_name_raw):
        try:
            parsed = uuid_module.UUID(match.group(1).decode("ascii"))
        except (UnicodeError, ValueError):
            continue
        if parsed.variant == uuid_module.RFC_4122:
            matches.append((match.start(1), match.end(1), parsed.bytes))
    return tuple(matches)


def _category_hint(node_name_raw: bytes, uuid_start: int) -> str:
    prefix = node_name_raw[:uuid_start].rstrip(b"_- ")
    if not prefix:
        return ""
    try:
        return prefix.decode("utf-8", "strict")
    except UnicodeError as exc:  # node_name_raw has already been checked
        raise FrontRejected("front_parser_error", "category prefix is not UTF-8") from exc


def _arrays(document: Mapping[str, object]) -> tuple[list[object], list[object], list[object]]:
    nodes = document.get("nodes")
    meshes = document.get("meshes")
    accessors = document.get("accessors")
    if not isinstance(nodes, list) or not isinstance(meshes, list) or not isinstance(accessors, list):
        _reject("front_parser_error", "nodes, meshes, and accessors must be arrays")
    return nodes, meshes, accessors


def _default_roots(document: Mapping[str, object], node_count: int) -> tuple[int, ...]:
    scenes = document.get("scenes")
    scene_index = document.get("scene", 0)
    if not isinstance(scenes, list) or not scenes:
        _reject("front_parser_error", "room has no scene")
    scene_index = _index(scene_index, len(scenes), "default scene index")
    scene = scenes[scene_index]
    if not isinstance(scene, dict) or not isinstance(scene.get("nodes"), list):
        _reject("front_parser_error", "default scene roots are invalid")
    return tuple(_index(value, node_count, "default scene root") for value in scene["nodes"])


def _children(node: object, node_count: int) -> tuple[int, ...]:
    if not isinstance(node, dict):
        _reject("front_parser_error", "room node must be an object")
    values = node.get("children", [])
    if not isinstance(values, list):
        _reject("front_parser_error", "node children must be an array")
    return tuple(_index(value, node_count, "child node index") for value in values)


def _room_instances(document: Mapping[str, object]) -> tuple[tuple[int, tuple[tuple[int, int], ...]], ...]:
    nodes, _, _ = _arrays(document)
    roots = _default_roots(document, len(nodes))
    result: list[tuple[int, tuple[tuple[int, int], ...]]] = []

    def visit(node_index: int, path: tuple[tuple[int, int], ...], stack: frozenset[int]) -> None:
        if node_index in stack:
            _reject("front_cycle", "default-scene graph contains a cycle")
        result.append((node_index, path))
        if len(result) > MAX_ROOM_INSTANCES:
            _reject("front_complexity_cap", "room instance cap exceeded")
        next_stack = stack | {node_index}
        for slot, child in enumerate(_children(nodes[node_index], len(nodes))):
            visit(child, (*path, (child, slot)), next_stack)

    for root_slot, root in enumerate(roots):
        visit(root, ((root, root_slot),), frozenset())
    return tuple(result)


def _accessor_ref(
    accessors: Sequence[object], accessor_index: object, *, role: str, semantic: bytes
) -> AccessorRef:
    index = _index(accessor_index, len(accessors), "accessor index")
    value = accessors[index]
    if not isinstance(value, dict):
        _reject("front_parser_error", "accessor must be an object")
    buffer_view = value.get("bufferView")
    if buffer_view is not None:
        buffer_view = _nonnegative(buffer_view, "bufferView index")
    normalized = value.get("normalized", False)
    if not isinstance(normalized, bool):
        _reject("front_parser_error", "accessor normalized must be boolean")
    sparse = value.get("sparse")
    if sparse is None:
        sparse_count = 0
    elif isinstance(sparse, dict):
        sparse_count = _nonnegative(sparse.get("count"), "sparse count")
    else:
        _reject("front_parser_error", "accessor sparse must be an object")
    component_type = value.get("componentType")
    accessor_type = _raw_utf8(value.get("type"), "accessor type")
    try:
        return AccessorRef(
            role=role,
            semantic=semantic,
            accessor_index=index,
            buffer_view=buffer_view,
            byte_offset=_nonnegative(value.get("byteOffset", 0), "accessor byte offset"),
            component_type=component_type,
            accessor_type=accessor_type,
            normalized=normalized,
            element_count=_nonnegative(value.get("count"), "accessor count"),
            sparse_count=sparse_count,
        )
    except ContractError as exc:
        raise FrontRejected("front_accessor_invalid", str(exc)) from exc


def _primitive_accessors(
    document: Mapping[str, object],
    root_node: int,
) -> tuple[PrimitiveAccessor, ...]:
    nodes, meshes, accessors = _arrays(document)
    entries: list[PrimitiveAccessor] = []

    def visit(node_index: int, relative_path: tuple[int, ...], stack: frozenset[int]) -> None:
        if node_index in stack:
            _reject("front_cycle", "retained UUID subtree contains a cycle")
        node = nodes[node_index]
        if not isinstance(node, dict):
            _reject("front_parser_error", "room node must be an object")
        if relative_path:
            name = _raw_utf8(node.get("name", ""), "descendant node name", allow_empty=True)
            if uuid_matches(name):
                return
        mesh_index = node.get("mesh")
        if mesh_index is not None:
            mesh_index = _index(mesh_index, len(meshes), "mesh index")
            mesh = meshes[mesh_index]
            if not isinstance(mesh, dict) or not isinstance(mesh.get("primitives"), list):
                _reject("front_parser_error", "mesh primitives are invalid")
            for ordinal, primitive in enumerate(mesh["primitives"]):
                if not isinstance(primitive, dict):
                    _reject("front_parser_error", "mesh primitive must be an object")
                attributes = primitive.get("attributes")
                if not isinstance(attributes, dict):
                    _reject("front_parser_error", "primitive attributes must be an object")
                attribute_rows: list[AccessorRef] = []
                for semantic, accessor_index in attributes.items():
                    semantic_raw = _raw_utf8(semantic, "attribute semantic")
                    attribute_rows.append(
                        _accessor_ref(
                            accessors,
                            accessor_index,
                            role="attribute",
                            semantic=semantic_raw,
                        )
                    )
                indices = primitive.get("indices")
                index_ref = None
                if indices is not None:
                    index_ref = _accessor_ref(
                        accessors,
                        indices,
                        role="indices",
                        semantic=b"INDICES",
                    )
                try:
                    mode = canonical_primitive_mode(
                        primitive.get("mode"), present="mode" in primitive
                    )
                    entries.append(
                        PrimitiveAccessor(
                            relative_child_slot_path=relative_path,
                            mesh_index=mesh_index,
                            primitive_ordinal=ordinal,
                            mode=mode,
                            indices=index_ref,
                            attributes=tuple(attribute_rows),
                        )
                    )
                except ContractError as exc:
                    raise FrontRejected("front_accessor_invalid", str(exc)) from exc
        next_stack = stack | {node_index}
        for slot, child in enumerate(_children(node, len(nodes))):
            visit(child, (*relative_path, slot), next_stack)

    visit(root_node, (), frozenset())
    if not entries:
        _reject("front_non_geometry", "UUID occurrence has no retained mesh primitive")
    return tuple(sorted(entries, key=lambda item: item.key))


def _packed_instance_path(path: Sequence[tuple[int, int]]) -> bytes:
    return b"".join(
        int(node).to_bytes(8, "big") + int(slot).to_bytes(8, "big")
        for node, slot in path
    )


@dataclass(frozen=True, slots=True)
class FrontRoomRecord:
    room_id: str
    relative_path: str
    payload_size: int
    payload_sha256: str
    occurrence_count: int


@dataclass(frozen=True, slots=True)
class FrontOccurrenceRecord:
    source_record_id: str
    room_id: str
    room_relative_path: str
    room_size: int
    room_sha256: str
    room_instance_path: tuple[tuple[int, int], ...]
    uuid: str
    node_name: str
    category_hint: str
    accessor_collection_sha256: str
    primitive_count: int

    @property
    def occurrence_key(self) -> str:
        packed = _packed_instance_path(self.room_instance_path)
        return self.room_relative_path + "\x1f" + packed.hex()

    @property
    def sort_key(self) -> tuple[bytes, bytes]:
        return self.room_relative_path.encode("utf-8"), _packed_instance_path(self.room_instance_path)


def front_group_digest(uuid_rfc4122_16: bytes, occurrence_ids: Iterable[str]) -> bytes:
    ids = tuple(sorted(occurrence_ids, key=lambda value: value.encode("ascii")))
    if len(uuid_rfc4122_16) != 16 or not ids or len(set(ids)) != len(ids):
        raise ContractError("3D-FRONT group input is invalid")
    digests: list[bytes] = []
    for value in ids:
        if not value.startswith("src_") or len(value) != 68:
            raise ContractError("3D-FRONT occurrence ID is invalid")
        try:
            digest = bytes.fromhex(value[4:])
        except ValueError as exc:
            raise ContractError("3D-FRONT occurrence ID is invalid") from exc
        if digest.hex() != value[4:]:
            raise ContractError("3D-FRONT occurrence ID is not canonical")
        digests.append(digest)
    return H(
        "front-group-id-v1",
        Bytes(uuid_rfc4122_16),
        U64(len(digests)),
        Bytes(b"".join(digests)),
    )


@dataclass(frozen=True, slots=True)
class FrontGroupRecord:
    front_group_id: str
    uuid: str
    occurrences: tuple[FrontOccurrenceRecord, ...]

    @property
    def representative(self) -> FrontOccurrenceRecord:
        return self.occurrences[0]


def validate_front_group_record(group: FrontGroupRecord) -> None:
    """Recompute one UUID-group identity at every consumption boundary."""

    if not isinstance(group, FrontGroupRecord):
        raise IntegrityError("3D-FRONT group has the wrong record type")
    try:
        parsed_uuid = uuid_module.UUID(group.uuid)
    except (AttributeError, ValueError) as exc:
        raise IntegrityError("3D-FRONT group UUID is invalid") from exc
    if (
        str(parsed_uuid) != group.uuid
        or parsed_uuid.variant != uuid_module.RFC_4122
    ):
        raise IntegrityError("3D-FRONT group UUID is not canonical RFC-4122 text")
    rows = group.occurrences
    if not isinstance(rows, tuple) or not rows:
        raise IntegrityError("3D-FRONT group must contain a nonempty occurrence tuple")
    expected_order = tuple(sorted(rows, key=lambda row: row.sort_key))
    if rows != expected_order:
        raise IntegrityError("3D-FRONT group occurrence order is not canonical")
    source_ids = tuple(row.source_record_id for row in rows)
    if len(source_ids) != len(set(source_ids)):
        raise IntegrityError("3D-FRONT group contains a duplicate occurrence")
    if any(row.uuid != group.uuid for row in rows):
        raise IntegrityError("3D-FRONT group merges occurrences from different UUIDs")
    expected_id = "fg_" + front_group_digest(parsed_uuid.bytes, source_ids).hex()
    if group.front_group_id != expected_id:
        raise IntegrityError("3D-FRONT group ID does not match its UUID membership")
    if group.representative != expected_order[0]:
        raise IntegrityError("3D-FRONT group representative is not canonical")


def validate_front_group_partition(
    occurrences: Iterable[FrontOccurrenceRecord],
    groups: Iterable[FrontGroupRecord],
) -> None:
    """Prove that groups are exactly the canonical UUID partition."""

    rows = tuple(occurrences)
    source_ids = tuple(row.source_record_id for row in rows)
    if len(source_ids) != len(set(source_ids)):
        raise IntegrityError("3D-FRONT occurrence universe contains duplicate source IDs")
    supplied = tuple(groups)
    if len({group.front_group_id for group in supplied}) != len(supplied):
        raise IntegrityError("3D-FRONT group universe contains duplicate group IDs")
    for group in supplied:
        validate_front_group_record(group)
    expected = build_front_groups(rows)
    if supplied != expected:
        raise IntegrityError(
            "3D-FRONT groups are not the exact canonical UUID partition"
        )


@dataclass(frozen=True, slots=True)
class FrontInventory:
    rooms: tuple[FrontRoomRecord, ...]
    occurrences: tuple[FrontOccurrenceRecord, ...]
    groups: tuple[FrontGroupRecord, ...]
    house_count: int
    room_bytes: int
    category_counts: Mapping[str, int]


def inventory_front_room(relative_path: str, data: bytes) -> tuple[FrontRoomRecord, tuple[FrontOccurrenceRecord, ...]]:
    """Inventory one immutable aggregate-room GLB without decoding geometry."""

    if not isinstance(data, bytes):
        raise ContractError("3D-FRONT room payload must be immutable bytes")
    relative_raw = _raw_utf8(relative_path, "relative room path")
    if relative_raw.startswith(b"/") or b"\\" in relative_raw:
        _reject("front_path_invalid", "room path must be relative POSIX UTF-8")
    components = relative_raw.split(b"/")
    if len(components) != 2 or any(value in {b"", b".", b".."} for value in components):
        _reject("front_path_invalid", "aggregate room path must have two components")
    if not components[-1].lower().endswith(b".glb") or components[-1].lower().endswith(b"_full.glb"):
        _reject("front_path_invalid", "room path is not an aggregate non-full GLB")
    digest = hashlib.sha256(data).digest()
    room_digest = front_room_digest(relative_raw, len(data), digest)
    document = _glb_json(data)
    nodes, _, _ = _arrays(document)
    occurrences: list[FrontOccurrenceRecord] = []
    for node_index, path in _room_instances(document):
        node = nodes[node_index]
        if not isinstance(node, dict):
            _reject("front_parser_error", "room node must be an object")
        node_name_raw = _raw_utf8(node.get("name", ""), "node name", allow_empty=True)
        matches = uuid_matches(node_name_raw)
        if len(matches) != 1:
            continue
        start, _, uuid_bytes = matches[0]
        primitives = _primitive_accessors(document, node_index)
        occurrence_digest = front_occurrence_digest(
            room_digest,
            path,
            uuid_bytes,
            node_name_raw,
            primitives,
        )
        occurrences.append(
            FrontOccurrenceRecord(
                source_record_id=source_id(occurrence_digest),
                room_id=front_room_id(room_digest),
                room_relative_path=relative_path,
                room_size=len(data),
                room_sha256=digest.hex(),
                room_instance_path=path,
                uuid=str(uuid_module.UUID(bytes=uuid_bytes)),
                node_name=node_name_raw.decode("utf-8"),
                category_hint=_category_hint(node_name_raw, start),
                accessor_collection_sha256=front_accessor_collection_digest(primitives).hex(),
                primitive_count=len(primitives),
            )
        )
    occurrences.sort(key=lambda row: row.sort_key)
    if len({row.source_record_id for row in occurrences}) != len(occurrences):
        raise IntegrityError("3D-FRONT occurrence source-ID collision")
    room = FrontRoomRecord(
        room_id=front_room_id(room_digest),
        relative_path=relative_path,
        payload_size=len(data),
        payload_sha256=digest.hex(),
        occurrence_count=len(occurrences),
    )
    return room, tuple(occurrences)


def build_front_groups(occurrences: Iterable[FrontOccurrenceRecord]) -> tuple[FrontGroupRecord, ...]:
    grouped: dict[str, list[FrontOccurrenceRecord]] = defaultdict(list)
    for row in occurrences:
        grouped[row.uuid].append(row)
    result: list[FrontGroupRecord] = []
    for uuid_text, rows in grouped.items():
        ordered = tuple(sorted(rows, key=lambda row: row.sort_key))
        uuid_bytes = uuid_module.UUID(uuid_text).bytes
        digest = front_group_digest(uuid_bytes, (row.source_record_id for row in ordered))
        result.append(FrontGroupRecord("fg_" + digest.hex(), uuid_text, ordered))
    result.sort(key=lambda row: row.front_group_id.encode("ascii"))
    if len({row.front_group_id for row in result}) != len(result):
        raise IntegrityError("3D-FRONT group-ID collision")
    return tuple(result)


def select_front_sample(
    groups: Iterable[FrontGroupRecord], snapshot_digest: bytes, *, limit: int = 256
) -> tuple[FrontGroupRecord, ...]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ContractError("3D-FRONT sample limit must be nonnegative")
    rows = list(groups)
    for row in rows:
        validate_front_group_record(row)
    rows.sort(
        key=lambda row: (
            sample_score(snapshot_digest, "3D_FRONT", row.front_group_id),
            row.front_group_id.encode("ascii"),
        )
    )
    return tuple(rows[:limit])


def discover_front_rooms(root: str | Path) -> tuple[tuple[str, ...], int]:
    """Return aggregate-room relative paths without following symlinks."""

    root_bytes = os.fsencode(Path(root))
    houses: list[bytes] = []
    try:
        with os.scandir(root_bytes) as entries:
            for entry in entries:
                if entry.is_symlink():
                    _reject("filesystem_symlink_rejected", "3D-FRONT root contains a symlink")
                if entry.is_dir(follow_symlinks=False):
                    entry.name.decode("utf-8", "strict")
                    houses.append(entry.name)
                elif not entry.is_file(follow_symlinks=False):
                    _reject("front_path_invalid", "3D-FRONT root contains an unsupported type")
    except UnicodeError as exc:
        raise FrontRejected("front_path_invalid", "3D-FRONT house name is not UTF-8") from exc
    except OSError as exc:
        raise FrontRejected("front_path_invalid", "3D-FRONT root cannot be scanned") from exc
    result: list[str] = []
    for house in sorted(houses):
        house_path = os.path.join(root_bytes, house)
        names: dict[bytes, tuple[bool, bool]] = {}
        try:
            with os.scandir(house_path) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        _reject("filesystem_symlink_rejected", "3D-FRONT house contains a symlink")
                    entry.name.decode("utf-8", "strict")
                    names[entry.name] = (
                        entry.is_dir(follow_symlinks=False),
                        entry.is_file(follow_symlinks=False),
                    )
        except UnicodeError as exc:
            raise FrontRejected("front_path_invalid", "3D-FRONT room name is not UTF-8") from exc
        except OSError as exc:
            raise FrontRejected("front_path_invalid", "3D-FRONT house cannot be scanned") from exc
        for name in sorted(names):
            is_dir, is_file = names[name]
            folded = name.lower()
            if not is_file or not folded.endswith(b".glb") or folded.endswith(b"_full.glb"):
                continue
            stem = name[:-4]
            if not names.get(stem, (False, False))[0]:
                continue
            result.append((house + b"/" + name).decode("utf-8", "strict"))
    return tuple(result), len(houses)


def read_front_room_nofollow(root: str | Path, relative_path: str) -> bytes:
    """Read one discovered aggregate room through no-follow descriptors."""

    components = relative_path.encode("utf-8", "strict").split(b"/")
    if len(components) != 2 or any(value in {b"", b".", b".."} for value in components):
        _reject("front_path_invalid", "aggregate room path must have two components")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    regular_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    root_fd = house_fd = room_fd = -1
    try:
        root_fd = os.open(os.fsencode(Path(root)), directory_flags)
        house_fd = os.open(components[0], directory_flags, dir_fd=root_fd)
        room_fd = os.open(components[1], regular_flags, dir_fd=house_fd)
        before = os.fstat(room_fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_PAYLOAD_BYTES:
            _reject("front_payload_invalid", "aggregate room is not a bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(room_fd, min(remaining, 8 << 20))
            if not chunk:
                _reject("front_payload_changed", "aggregate room ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(room_fd, 1):
            _reject("front_payload_changed", "aggregate room grew during read")
        after = os.fstat(room_fd)
        if (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
        ):
            _reject("front_payload_changed", "aggregate room changed during read")
        return b"".join(chunks)
    except FrontRejected:
        raise
    except OSError as exc:
        raise FrontRejected("front_payload_invalid", "aggregate room no-follow open failed") from exc
    finally:
        for fd in (room_fd, house_fd, root_fd):
            if fd >= 0:
                os.close(fd)


def build_front_inventory(
    root: str | Path, *, require_population_goldens: bool = True
) -> FrontInventory:
    """Build the full aggregate-room metadata snapshot; geometry is not decoded."""

    relative_paths, house_count = discover_front_rooms(root)
    rooms: list[FrontRoomRecord] = []
    occurrences: list[FrontOccurrenceRecord] = []
    for relative_path in relative_paths:
        room, rows = inventory_front_room(
            relative_path,
            read_front_room_nofollow(root, relative_path),
        )
        rooms.append(room)
        occurrences.extend(rows)
    rooms.sort(key=lambda row: row.room_id.encode("ascii"))
    occurrences.sort(key=lambda row: row.source_record_id.encode("ascii"))
    if len({row.room_id for row in rooms}) != len(rooms):
        raise IntegrityError("3D-FRONT room-ID collision")
    if len({row.source_record_id for row in occurrences}) != len(occurrences):
        raise IntegrityError("3D-FRONT occurrence source-ID collision")
    groups = build_front_groups(occurrences)
    category_counts = Counter(row.category_hint for row in occurrences)
    room_bytes = sum(row.payload_size for row in rooms)
    if require_population_goldens:
        observed = (
            house_count,
            len(rooms),
            room_bytes,
            len(occurrences),
            len(groups),
        )
        expected = (
            FRONT_HOUSE_GOLDEN,
            FRONT_ROOM_GOLDEN,
            FRONT_ROOM_BYTES_GOLDEN,
            FRONT_OCCURRENCE_GOLDEN,
            FRONT_GROUP_GOLDEN,
        )
        if observed != expected:
            raise IntegrityError(f"3D-FRONT population drift: {observed!r}")
        if dict(category_counts) != FRONT_CATEGORY_GOLDENS:
            raise IntegrityError("3D-FRONT category-hint population drift")
    return FrontInventory(
        rooms=tuple(rooms),
        occurrences=tuple(occurrences),
        groups=groups,
        house_count=house_count,
        room_bytes=room_bytes,
        category_counts=dict(sorted(category_counts.items())),
    )
