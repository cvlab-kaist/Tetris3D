"""Small, deterministic base-pose triangle importer for GLB assets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np
import trimesh

# Importing dracox registers the KHR_draco_mesh_compression preprocessor with
# trimesh.  Without this registration trimesh silently reads the placeholder
# accessors carried by Draco GLBs and can manufacture [0, 0, 0] triangles.
import dracox  # noqa: F401

from comob_v2.contracts.errors import CanonicalizationError


GLB_MAGIC = b"glTF"
GLB_VERSION = 2
JSON_CHUNK = 0x4E4F534A
MAX_PAYLOAD_BYTES = 256 << 20
# The full general-role pass keeps a 256 MiB source-byte ceiling, but node and
# decoded triangle counts are resource policy rather than geometry quality.
# Large rows take the general-envelope fast path and never enter strict C2/CoACD.
MAX_NODES = 4_096
MAX_VERTICES = 5_000_000
MAX_FACES = 5_000_000
Y_UP_TO_Z_UP = np.asarray(
    ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    dtype=np.float64,
)
_RUNTIME_NODE_SUFFIX = re.compile(r"^(?P<base>.+)_[0-9a-f]{6}$")


class ImportRejected(CanonicalizationError):
    """A GLB cannot enter the C2 static geometry boundary."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _reject(code: str, message: str) -> None:
    raise ImportRejected(code, message)


@dataclass(frozen=True, slots=True)
class ImportedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    node_count: int
    instance_count: int

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,):
            raise CanonicalizationError("imported vertices must have shape (N,3)")
        if faces.ndim != 2 or faces.shape[1:] != (3,):
            raise CanonicalizationError("imported faces must have shape (M,3)")
        vertices = np.ascontiguousarray(vertices)
        faces = np.ascontiguousarray(faces)
        vertices.setflags(write=False)
        faces.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)


def compact_referenced_geometry(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Drop every vertex that is not referenced by one decoded triangle."""

    if not len(faces):
        return vertices[:0], faces
    referenced = np.unique(faces.reshape(-1))
    return (
        np.ascontiguousarray(vertices[referenced]),
        np.ascontiguousarray(np.searchsorted(referenced, faces), dtype=np.int64),
    )


def _closed_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _reject("import_parser_error", f"duplicate GLB JSON key: {key}")
        result[key] = value
    return result


def _glb_json(data: bytes) -> dict[str, Any]:
    if len(data) > MAX_PAYLOAD_BYTES:
        _reject("raw_payload_too_large", "GLB exceeds the 256 MiB C2 cap")
    if len(data) < 20 or data[:4] != GLB_MAGIC:
        _reject("import_parser_error", "input is not a GLB container")
    _, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if version != GLB_VERSION or declared_length != len(data):
        _reject("import_parser_error", "GLB version or declared length is invalid")
    offset = 12
    chunks: list[tuple[int, bytes]] = []
    while offset < len(data):
        if offset + 8 > len(data):
            _reject("import_parser_error", "truncated GLB chunk header")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        end = offset + chunk_length
        if end > len(data):
            _reject("import_parser_error", "truncated GLB chunk")
        chunks.append((chunk_type, data[offset:end]))
        offset = end
    if offset != len(data) or not chunks or chunks[0][0] != JSON_CHUNK:
        _reject("import_parser_error", "GLB must begin with exactly one JSON chunk")
    if sum(chunk_type == JSON_CHUNK for chunk_type, _ in chunks) != 1:
        _reject("import_parser_error", "GLB contains multiple JSON chunks")
    try:
        value = json.loads(
            chunks[0][1].rstrip(b" \t\r\n\x00").decode("utf-8", "strict"),
            object_pairs_hook=_closed_json_object,
        )
    except ImportRejected:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ImportRejected("import_parser_error", "invalid GLB JSON") from exc
    if not isinstance(value, dict):
        _reject("import_parser_error", "GLB JSON root must be an object")
    return value


def _validate_static_features(document: dict[str, Any]) -> int:
    # Animation channels are not sampled. Default skin and morph transforms
    # are evaluated before treating their resulting mesh as a rigid object.
    scenes = document.get("scenes")
    scene_index = document.get("scene", 0)
    if not isinstance(scenes, list) or not scenes:
        _reject("import_parser_error", "GLB has no scene")
    if isinstance(scene_index, bool) or not isinstance(scene_index, int) or not 0 <= scene_index < len(scenes):
        _reject("import_parser_error", "GLB default scene index is invalid")
    nodes = document.get("nodes", [])
    if not isinstance(nodes, list) or len(nodes) > MAX_NODES:
        _reject("import_complexity_cap", "GLB node cap exceeded")
    accessors = document.get("accessors", [])
    if not isinstance(accessors, list):
        _reject("import_parser_error", "GLB accessors must be an array")
    buffers = document.get("buffers", [])
    if not isinstance(buffers, list) or any(
        not isinstance(buffer, dict) or "uri" in buffer for buffer in buffers
    ):
        _reject("import_unsupported_static_feature", "external buffers are not supported")
    images = document.get("images", [])
    if not isinstance(images, list):
        _reject("import_parser_error", "GLB images must be an array")
    meshes = document.get("meshes", [])
    if not isinstance(meshes, list):
        _reject("import_parser_error", "GLB meshes must be an array")
    for mesh in meshes:
        if not isinstance(mesh, dict) or not isinstance(mesh.get("primitives"), list):
            _reject("import_parser_error", "GLB mesh primitives are invalid")
        for primitive in mesh["primitives"]:
            if not isinstance(primitive, dict):
                _reject("import_parser_error", "GLB primitive is invalid")
            mode = primitive.get("mode", 4)
            if isinstance(mode, bool) or not isinstance(mode, int) or not 0 <= mode <= 6:
                _reject("import_parser_error", "GLB primitive mode is invalid")
            if mode != 4:
                continue
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict) or "POSITION" not in attributes:
                _reject("import_parser_error", "triangle primitive has no POSITION accessor")
    return len(nodes)


def import_glb_bytes(data: bytes) -> ImportedMesh:
    """Decode all geometry instances in the default static GLB scene."""

    if not isinstance(data, bytes):
        raise CanonicalizationError("GLB input must be immutable bytes")
    document = _glb_json(data)
    node_count = _validate_static_features(document)
    from .gltf_rest_pose import RestPoseError, needs_rest_pose
    from .gltf_skin_grid import decode_rest_pose_with_grid_recovery
    try:
        if needs_rest_pose(document):
            evaluated = decode_rest_pose_with_grid_recovery(data, document, max_vertices=MAX_VERTICES, max_faces=MAX_FACES)
            return ImportedMesh(evaluated.vertices @ Y_UP_TO_Z_UP.T, evaluated.faces,
                                node_count, evaluated.instance_count)
    except (RestPoseError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise ImportRejected('import_rest_pose_error', 'GLB default-pose evaluation failed: '+str(exc)) from exc
    try:
        loaded = trimesh.load(
            io.BytesIO(data),
            file_type="glb",
            force="scene",
            process=False,
        )
    except Exception as exc:  # trimesh normalizes many parser exception types
        raise ImportRejected("import_parser_error", "trimesh could not decode the GLB") from exc
    scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
    instances: list[
        tuple[str, bytes, bytes, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for node_name in scene.graph.nodes_geometry:
        try:
            transform, geometry_name = scene.graph.get(node_name)
            geometry = scene.geometry[geometry_name]
        except (KeyError, ValueError, TypeError) as exc:
            raise ImportRejected("import_parser_error", "scene graph geometry binding is invalid") from exc
        if not isinstance(geometry, trimesh.Trimesh):
            # Lines and points may coexist with the object's triangle mesh.
            # They are not rigid collision geometry and are simply omitted.
            continue
        vertices = np.asarray(geometry.vertices, dtype=np.float64)
        faces = np.asarray(geometry.faces, dtype=np.int64)
        matrix = np.asarray(transform, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or faces.ndim != 2 or faces.shape[1:] != (3,):
            _reject("import_parser_error", "decoded geometry arrays are invalid")
        vertices, faces = compact_referenced_geometry(vertices, faces)
        if not len(faces):
            continue
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            _reject("import_nonfinite", "node transform is non-finite")
        # trimesh appends a random suffix when a GLB contains repeated node
        # names.  Sorting those runtime node names made otherwise identical
        # imports concatenate mesh instances in a different order.  Geometry
        # bytes and transforms are the stable instance authority; instances
        # with both equal are byte-identical, so their relative order cannot
        # affect the flattened arrays.
        geometry_digest = hashlib.sha256(
            np.ascontiguousarray(vertices, dtype="<f8").tobytes(order="C")
            + np.ascontiguousarray(faces, dtype="<i8").tobytes(order="C")
        ).digest()
        transform_bytes = np.ascontiguousarray(matrix, dtype="<f8").tobytes(
            order="C"
        )
        instances.append(
            (
                str(node_name),
                geometry_digest,
                transform_bytes,
                vertices,
                faces,
                matrix,
            )
        )

    # Preserve the legacy byte order for ordinary stable node names.  Only a
    # repeated-name group carrying trimesh's six-hex runtime suffix receives a
    # content-derived tie-break; this keeps the determinism fix local to the
    # case that was non-deterministic in the first place.
    suffix_bases = {
        match.group("base")
        for name, *_ in instances
        if (match := _RUNTIME_NODE_SUFFIX.fullmatch(name)) is not None
    }
    collision_counts: Counter[str] = Counter()
    for name, *_ in instances:
        match = _RUNTIME_NODE_SUFFIX.fullmatch(name)
        base = match.group("base") if match is not None else name
        if base in suffix_bases:
            collision_counts[base] += 1
    collision_bases = {base for base, count in collision_counts.items() if count > 1}

    def instance_order(
        row: tuple[str, bytes, bytes, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[bytes, bytes, bytes]:
        name, geometry_digest, transform_bytes, *_ = row
        match = _RUNTIME_NODE_SUFFIX.fullmatch(name)
        base = match.group("base") if match is not None else name
        if base in collision_bases:
            return base.encode("utf-8"), geometry_digest, transform_bytes
        return name.encode("utf-8"), b"", b""

    vertex_rows: list[np.ndarray] = []
    face_rows: list[np.ndarray] = []
    vertex_offset = 0
    for _, _, _, vertices, faces, matrix in sorted(instances, key=instance_order):
        homogeneous = np.concatenate((vertices, np.ones((len(vertices), 1))), axis=1)
        transformed_h = homogeneous @ matrix.T
        w = transformed_h[:, 3]
        if np.any(w == 0.0) or not np.isfinite(transformed_h).all():
            _reject("import_nonfinite", "node transform produced invalid homogeneous coordinates")
        transformed = transformed_h[:, :3] / w[:, None]
        transformed = transformed @ Y_UP_TO_Z_UP.T
        if np.linalg.det(matrix[:3, :3]) < 0.0:
            faces = faces[:, (0, 2, 1)]
        vertex_rows.append(np.ascontiguousarray(transformed))
        face_rows.append(np.ascontiguousarray(faces + vertex_offset))
        vertex_offset += len(vertices)
    if not vertex_rows:
        _reject("import_empty", "default scene contains no triangle geometry")
    vertices = np.concatenate(vertex_rows, axis=0)
    faces = np.concatenate(face_rows, axis=0)
    if len(vertices) > MAX_VERTICES or len(faces) > MAX_FACES:
        _reject("import_complexity_cap", "decoded vertex or face cap exceeded")
    referenced = np.unique(faces.reshape(-1))
    if not np.isfinite(vertices[referenced]).all():
        _reject("import_nonfinite", "decoded vertices are non-finite")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        _reject("import_parser_error", "decoded face index is out of range")
    extent = np.ptp(vertices, axis=0)
    if not np.isfinite(extent).all() or float(np.max(extent)) <= 0.0:
        _reject("import_zero_extent", "decoded geometry has zero extent")
    return ImportedMesh(vertices, faces, node_count, len(instances))


def import_glb_path(path: str | Path) -> ImportedMesh:
    candidate = Path(path)
    try:
        size = candidate.stat().st_size
    except OSError as exc:
        raise ImportRejected("raw_payload_missing", "GLB path is unavailable") from exc
    if size > MAX_PAYLOAD_BYTES:
        _reject("raw_payload_too_large", "GLB exceeds the 256 MiB C2 cap")
    try:
        data = candidate.read_bytes()
    except OSError as exc:
        raise ImportRejected("raw_payload_missing", "GLB could not be read") from exc
    return import_glb_bytes(data)
