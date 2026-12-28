"""3D-FRONT retained-occurrence decode and streaming UUID congruence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import isfinite
import struct
from typing import Callable, Mapping, Sequence

import numpy as np

from comob_v2.assets.front_congruence import (
    FrontCongruenceResult,
    FrontOccurrence,
    align_front_occurrence,
    front_anchor_indices,
)
from comob_v2.assets.importer import (
    ImportedMesh,
    ImportRejected,
    MAX_FACES,
    MAX_NODES,
    MAX_VERTICES,
    Y_UP_TO_Z_UP,
    _glb_json,
)
from comob_v2.catalog.front import (
    FrontGroupRecord,
    FrontOccurrenceRecord,
    FrontRejected,
    _children,
    _default_roots,
    _primitive_accessors,
    validate_front_group_record,
    uuid_matches,
)
from comob_v2.catalog.models import (
    AccessorRef,
    PrimitiveAccessor,
    front_accessor_collection_digest,
    front_occurrence_digest,
    front_room_digest,
    front_room_id,
    source_id,
)
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


BIN_CHUNK = 0x004E4942
_COMPONENT_DTYPE = {
    5120: np.dtype("i1"),
    5121: np.dtype("u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_TYPE_COMPONENTS = {
    b"SCALAR": 1,
    b"VEC2": 2,
    b"VEC3": 3,
    b"VEC4": 4,
    b"MAT2": 4,
    b"MAT3": 9,
    b"MAT4": 16,
}


def _decode_reject(code: str, message: str) -> None:
    raise ImportRejected(code, message)


def _nonnegative(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _decode_reject("front_decode_parser_error", f"{label} must be nonnegative")
    return value


def _glb_document_bin(data: bytes) -> tuple[Mapping[str, object], bytes]:
    document = _glb_json(data)
    offset = 12
    binary_chunks: list[bytes] = []
    while offset < len(data):
        length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + length]
        offset += length
        if chunk_type == BIN_CHUNK:
            binary_chunks.append(chunk)
    if len(binary_chunks) != 1:
        _decode_reject("front_decode_parser_error", "room GLB requires exactly one BIN chunk")
    buffers = document.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1 or not isinstance(buffers[0], dict):
        _decode_reject("front_decode_parser_error", "room GLB requires one internal buffer")
    if "uri" in buffers[0]:
        _decode_reject("front_decode_unsupported", "external 3D-FRONT buffers are unsupported")
    declared = _nonnegative(buffers[0].get("byteLength"), "buffer byteLength")
    if declared > len(binary_chunks[0]) or len(binary_chunks[0]) - declared > 3:
        _decode_reject("front_decode_parser_error", "BIN padding or declared length is invalid")
    # The final zero-to-three BIN bytes are GLB chunk padding, not part of the
    # declared glTF buffer.  Returning only the declared buffer makes it
    # impossible for an accessor to consume padding as geometry storage.
    return document, binary_chunks[0][:declared]


def _accessor_storage(
    document: Mapping[str, object], binary: bytes, reference: AccessorRef
) -> tuple[np.dtype, int, int, int, int]:
    """Validate one retained accessor without materializing ignored values."""

    accessors = document.get("accessors")
    if (
        not isinstance(accessors, list)
        or not 0 <= reference.accessor_index < len(accessors)
        or not isinstance(accessors[reference.accessor_index], dict)
    ):
        _decode_reject("front_decode_parser_error", "accessor record is invalid")
    raw_accessor = accessors[reference.accessor_index]
    assert isinstance(raw_accessor, dict)
    if "sparse" in raw_accessor or reference.sparse_count:
        _decode_reject("front_decode_unsupported", "sparse 3D-FRONT accessors are unsupported")
    if reference.buffer_view is None:
        _decode_reject("front_decode_unsupported", "implicit-zero 3D-FRONT accessors are unsupported")
    views = document.get("bufferViews")
    if not isinstance(views, list) or not 0 <= reference.buffer_view < len(views):
        _decode_reject("front_decode_parser_error", "accessor bufferView is invalid")
    view = views[reference.buffer_view]
    if (
        not isinstance(view, dict)
        or type(view.get("buffer")) is not int
        or view.get("buffer") != 0
    ):
        _decode_reject("front_decode_parser_error", "bufferView buffer is invalid")
    view_offset = _nonnegative(view.get("byteOffset", 0), "bufferView byteOffset")
    view_length = _nonnegative(view.get("byteLength"), "bufferView byteLength")
    if view_offset > len(binary) or view_length > len(binary) - view_offset:
        _decode_reject("front_decode_parser_error", "bufferView exceeds the declared buffer")
    dtype = _COMPONENT_DTYPE[reference.component_type]
    components = _TYPE_COMPONENTS[reference.accessor_type]
    element_bytes = dtype.itemsize * components
    stride = _nonnegative(view.get("byteStride", element_bytes), "bufferView byteStride")
    if (
        view_offset % dtype.itemsize
        or reference.byte_offset % dtype.itemsize
        or stride < element_bytes
        or stride % dtype.itemsize
    ):
        _decode_reject("front_decode_parser_error", "accessor alignment or stride is invalid")
    start = view_offset + reference.byte_offset
    if reference.element_count:
        end = start + (reference.element_count - 1) * stride + element_bytes
    else:
        end = start
    if start < view_offset or end > view_offset + view_length or end > len(binary):
        _decode_reject("front_decode_parser_error", "accessor exceeds its bufferView")
    return dtype, components, start, stride, element_bytes


def _accessor_array(
    document: Mapping[str, object], binary: bytes, reference: AccessorRef
) -> np.ndarray:
    dtype, components, start, stride, _ = _accessor_storage(
        document, binary, reference
    )
    if reference.element_count == 0:
        result = np.empty((0, components), dtype=dtype)
    else:
        result = np.ndarray(
            shape=(reference.element_count, components),
            dtype=dtype,
            buffer=binary,
            offset=start,
            strides=(stride, dtype.itemsize),
        ).copy()
    if components == 1:
        return result[:, 0]
    return result


def _float_sequence(value: object, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        _decode_reject("front_decode_parser_error", f"{label} has invalid length")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            _decode_reject("front_decode_parser_error", f"{label} contains a non-number")
        converted = float(item)
        if not isfinite(converted):
            _decode_reject("front_decode_nonfinite", f"{label} contains a non-finite number")
        result.append(converted)
    return tuple(result)


def _node_matrix(node: object) -> np.ndarray:
    if not isinstance(node, dict):
        _decode_reject("front_decode_parser_error", "node must be an object")
    if "matrix" in node:
        if any(key in node for key in ("translation", "rotation", "scale")):
            _decode_reject("front_decode_parser_error", "node mixes matrix and TRS")
        values = _float_sequence(node["matrix"], 16, "node matrix")
        matrix = np.asarray(values, dtype=np.float64).reshape((4, 4), order="F")
    else:
        translation = _float_sequence(node.get("translation", [0.0, 0.0, 0.0]), 3, "node translation")
        rotation = _float_sequence(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), 4, "node rotation")
        scale = _float_sequence(node.get("scale", [1.0, 1.0, 1.0]), 3, "node scale")
        x, y, z, w = rotation
        norm = x * x + y * y + z * z + w * w
        if norm <= 0.0 or abs(norm - 1.0) > 1e-5:
            _decode_reject("front_decode_parser_error", "node quaternion is not unit length")
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        rotation_matrix = np.asarray(
            (
                (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
                (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
                (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
            ),
            dtype=np.float64,
        )
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = rotation_matrix @ np.diag(np.asarray(scale, dtype=np.float64))
        matrix[:3, 3] = translation
    if not np.isfinite(matrix).all() or not np.array_equal(matrix[3], np.asarray((0.0, 0.0, 0.0, 1.0))):
        _decode_reject("front_decode_nonfinite", "node transform is non-affine or non-finite")
    return matrix


def _outer_world(
    document: Mapping[str, object], path: Sequence[tuple[int, int]]
) -> tuple[int, np.ndarray]:
    nodes = document.get("nodes")
    if not isinstance(nodes, list) or not path:
        _decode_reject("front_decode_parser_error", "occurrence path is empty")
    roots = _default_roots(document, len(nodes))
    first_node, root_slot = path[0]
    if not 0 <= root_slot < len(roots) or roots[root_slot] != first_node:
        _decode_reject("front_occurrence_changed", "occurrence root path no longer resolves")
    matrix = np.eye(4, dtype=np.float64)
    parent = None
    for offset, (node_index, child_slot) in enumerate(path):
        if not 0 <= node_index < len(nodes):
            _decode_reject("front_occurrence_changed", "occurrence node index no longer resolves")
        if offset:
            assert parent is not None
            children = _children(nodes[parent], len(nodes))
            if not 0 <= child_slot < len(children) or children[child_slot] != node_index:
                _decode_reject("front_occurrence_changed", "occurrence child slot no longer resolves")
        matrix = matrix @ _node_matrix(nodes[node_index])
        parent = node_index
    return path[-1][0], matrix


def _retained_worlds(
    document: Mapping[str, object], root_node: int, root_world: np.ndarray
) -> Mapping[tuple[int, ...], tuple[int, np.ndarray]]:
    nodes = document.get("nodes")
    if not isinstance(nodes, list):
        _decode_reject("front_decode_parser_error", "room nodes are invalid")
    result: dict[tuple[int, ...], tuple[int, np.ndarray]] = {}

    def visit(
        node_index: int,
        relative_path: tuple[int, ...],
        world: np.ndarray,
        stack: frozenset[int],
    ) -> None:
        if node_index in stack:
            _decode_reject("front_cycle", "retained UUID subtree contains a cycle")
        if relative_path:
            node = nodes[node_index]
            if not isinstance(node, dict):
                _decode_reject("front_decode_parser_error", "node must be an object")
            name = node.get("name", "")
            if not isinstance(name, str):
                _decode_reject("front_decode_parser_error", "node name must be text")
            try:
                raw_name = name.encode("utf-8", "strict")
            except UnicodeError as exc:
                raise ImportRejected("front_decode_parser_error", "node name is not UTF-8") from exc
            if uuid_matches(raw_name):
                return
        result[relative_path] = (node_index, world)
        if len(result) > MAX_NODES:
            _decode_reject("import_complexity_cap", "retained UUID node cap exceeded")
        next_stack = stack | {node_index}
        for slot, child in enumerate(_children(nodes[node_index], len(nodes))):
            visit(
                child,
                (*relative_path, slot),
                world @ _node_matrix(nodes[child]),
                next_stack,
            )

    visit(root_node, (), root_world, frozenset())
    return result


def _layout_accessor(reference: AccessorRef) -> bytes:
    return H(
        "front-layout-accessor-v1",
        Text(reference.role),
        Bytes(reference.semantic),
        U64(reference.component_type),
        Bytes(reference.accessor_type),
        U64(int(reference.normalized)),
        U64(reference.element_count),
        U64(reference.sparse_count),
    )


def _layout_primitive(
    primitive: PrimitiveAccessor,
    canonical_indices: np.ndarray,
    position_count: int,
) -> bytes:
    attributes = tuple(sorted(primitive.attributes, key=lambda value: value.semantic))
    index_digest = b"" if primitive.indices is None else _layout_accessor(primitive.indices)
    path = b"".join(int(slot).to_bytes(8, "big") for slot in primitive.relative_child_slot_path)
    indices = np.ascontiguousarray(canonical_indices, dtype="<u4")
    return H(
        "front-layout-primitive-v1",
        U64(len(primitive.relative_child_slot_path)),
        Bytes(path),
        U64(primitive.primitive_ordinal),
        U64(primitive.mode),
        U64(int(primitive.indices is not None)),
        Bytes(index_digest),
        U64(len(attributes)),
        Bytes(b"".join(_layout_accessor(value) for value in attributes)),
        U64(position_count),
        U64(indices.size),
        Bytes(indices.tobytes(order="C")),
    )


@dataclass(frozen=True, slots=True)
class FrontDecodedOccurrence:
    record: FrontOccurrenceRecord
    mesh: ImportedMesh
    congruence: FrontOccurrence
    layout_hash: str
    raw_transformed_positions_sha256: str


def decode_front_occurrence(data: bytes, record: FrontOccurrenceRecord) -> FrontDecodedOccurrence:
    """Decode exactly the UUID-root occurrence bound by one inventory row."""

    if len(data) != record.room_size or hashlib.sha256(data).hexdigest() != record.room_sha256:
        raise IntegrityError("3D-FRONT room payload differs from inventory")
    document, binary = _glb_document_bin(data)
    try:
        root_node, root_world = _outer_world(document, record.room_instance_path)
    except FrontRejected as exc:
        raise ImportRejected(exc.code, str(exc)) from exc
    nodes = document.get("nodes")
    if not isinstance(nodes, list) or not isinstance(nodes[root_node], dict):
        _decode_reject("front_occurrence_changed", "occurrence root node is invalid")
    name = nodes[root_node].get("name", "")
    if not isinstance(name, str) or name != record.node_name:
        _decode_reject("front_occurrence_changed", "occurrence node name changed")
    matches = uuid_matches(name.encode("utf-8", "strict"))
    if len(matches) != 1 or matches[0][2].hex() != record.uuid.replace("-", ""):
        _decode_reject("front_occurrence_changed", "occurrence UUID changed")
    try:
        primitives = _primitive_accessors(document, root_node)
        retained = _retained_worlds(document, root_node, root_world)
    except FrontRejected as exc:
        raise ImportRejected(exc.code, str(exc)) from exc
    accessor_hash = front_accessor_collection_digest(primitives).hex()
    if accessor_hash != record.accessor_collection_sha256 or len(primitives) != record.primitive_count:
        _decode_reject("front_occurrence_changed", "occurrence accessor collection changed")
    room_digest = front_room_digest(
        record.room_relative_path.encode("utf-8", "strict"),
        record.room_size,
        bytes.fromhex(record.room_sha256),
    )
    if front_room_id(room_digest) != record.room_id:
        _decode_reject("front_occurrence_changed", "occurrence room ID is not authentic")
    occurrence_digest = front_occurrence_digest(
        room_digest,
        record.room_instance_path,
        bytes.fromhex(record.uuid.replace("-", "")),
        record.node_name.encode("utf-8", "strict"),
        primitives,
    )
    if source_id(occurrence_digest) != record.source_record_id:
        _decode_reject("front_occurrence_changed", "occurrence source ID is not authentic")
    meshes = document.get("meshes")
    if not isinstance(meshes, list):
        _decode_reject("front_decode_parser_error", "room meshes are invalid")
    vertex_rows: list[np.ndarray] = []
    face_rows: list[np.ndarray] = []
    layout_rows: list[bytes] = []
    vertex_offset = 0
    mesh_instance_count = 0
    for primitive in primitives:
        retained_row = retained.get(primitive.relative_child_slot_path)
        if retained_row is None:
            _decode_reject("front_occurrence_changed", "retained primitive path changed")
        _, world = retained_row
        position_ref = next(
            (value for value in primitive.attributes if value.semantic == b"POSITION"),
            None,
        )
        if position_ref is None or position_ref.component_type != 5126 or position_ref.accessor_type != b"VEC3":
            _decode_reject("front_decode_unsupported", "POSITION must be unnormalized float32 VEC3")
        if position_ref.normalized:
            _decode_reject("front_decode_unsupported", "normalized POSITION is unsupported")
        # Layout hashes bind every plural attribute, so every one must first
        # pass the same closed-buffer structural validation as POSITION.
        for attribute_ref in primitive.attributes:
            _accessor_storage(document, binary, attribute_ref)
        positions = np.asarray(_accessor_array(document, binary, position_ref), dtype=np.float64)
        if len(positions) == 0 or not np.isfinite(positions).all():
            _decode_reject("front_decode_nonfinite", "POSITION is empty or non-finite")
        if primitive.mode != 4:
            _decode_reject("front_decode_unsupported", "only triangle primitives are supported")
        if primitive.indices is None:
            indices = np.arange(len(positions), dtype=np.uint32)
        else:
            if (
                primitive.indices.component_type not in {5121, 5123, 5125}
                or primitive.indices.accessor_type != b"SCALAR"
                or primitive.indices.normalized
            ):
                _decode_reject("front_decode_unsupported", "triangle indices have unsupported type")
            indices = np.asarray(_accessor_array(document, binary, primitive.indices), dtype=np.uint32)
        if indices.ndim != 1 or len(indices) == 0 or len(indices) % 3:
            _decode_reject("front_decode_parser_error", "triangle index count is invalid")
        if int(np.max(indices)) >= len(positions):
            _decode_reject("front_decode_parser_error", "triangle index is out of range")
        faces = indices.reshape((-1, 3)).copy()
        if float(np.linalg.det(world[:3, :3])) < 0.0:
            faces = faces[:, (0, 2, 1)]
        homogeneous = np.concatenate((positions, np.ones((len(positions), 1))), axis=1)
        transformed_h = homogeneous @ world.T
        w = transformed_h[:, 3]
        if np.any(w == 0.0) or not np.isfinite(transformed_h).all():
            _decode_reject("front_decode_nonfinite", "node transform produced invalid positions")
        transformed = transformed_h[:, :3] / w[:, None]
        transformed = transformed @ Y_UP_TO_Z_UP.T
        if not np.isfinite(transformed).all():
            _decode_reject("front_decode_nonfinite", "axis conversion produced non-finite positions")
        vertex_rows.append(np.ascontiguousarray(transformed))
        face_rows.append(np.ascontiguousarray(faces.astype(np.int64) + vertex_offset))
        layout_rows.append(_layout_primitive(primitive, faces, len(positions)))
        vertex_offset += len(positions)
        mesh_instance_count += 1
    vertices = np.concatenate(vertex_rows, axis=0)
    faces = np.concatenate(face_rows, axis=0)
    if len(vertices) > MAX_VERTICES or len(faces) > MAX_FACES:
        _decode_reject("import_complexity_cap", "retained UUID vertex or face cap exceeded")
    extent = np.ptp(vertices, axis=0)
    if not np.isfinite(extent).all() or float(np.max(extent)) <= 0.0:
        _decode_reject("import_zero_extent", "retained UUID geometry has zero extent")
    layout_hash = H(
        "front-layout-v1",
        U64(len(layout_rows)),
        Bytes(b"".join(layout_rows)),
    ).hex()
    raw_hash = hashlib.sha256(np.asarray(vertices, dtype="<f8").tobytes(order="C")).hexdigest()
    mesh = ImportedMesh(vertices, faces, len(retained), mesh_instance_count)
    occurrence = FrontOccurrence(record.occurrence_key, layout_hash, vertices)
    return FrontDecodedOccurrence(record, mesh, occurrence, layout_hash, raw_hash)


@dataclass(frozen=True, slots=True)
class FrontVerifiedGroup:
    group: FrontGroupRecord
    representative: FrontDecodedOccurrence
    congruence: FrontCongruenceResult


def verify_front_group_streaming(
    group: FrontGroupRecord,
    room_loader: Callable[[FrontOccurrenceRecord], bytes],
) -> FrontVerifiedGroup:
    """Verify one UUID group while retaining only its representative mesh."""

    validate_front_group_record(group)
    rows = tuple(sorted(group.occurrences, key=lambda value: value.sort_key))
    if rows != group.occurrences or any(row.uuid != group.uuid for row in rows):
        raise IntegrityError("3D-FRONT group membership/order is invalid")
    representative = decode_front_occurrence(room_loader(rows[0]), rows[0])
    anchors = front_anchor_indices(representative.congruence)
    alignments = [
        align_front_occurrence(
            representative.congruence,
            representative.congruence,
            anchors,
        )
    ]
    for row in rows[1:]:
        decoded = decode_front_occurrence(room_loader(row), row)
        alignments.append(
            align_front_occurrence(representative.congruence, decoded.congruence, anchors)
        )
    result = FrontCongruenceResult(
        representative_key=representative.congruence.key,
        anchor_indices=anchors,
        alignments=tuple(alignments),
    )
    return FrontVerifiedGroup(group, representative, result)
