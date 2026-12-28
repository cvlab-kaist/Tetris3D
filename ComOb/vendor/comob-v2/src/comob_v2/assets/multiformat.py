"""Minimal multi-format adapter into the approved C2 mesh boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from comob_v2.assets.importer import (
    ImportedMesh,
    ImportRejected,
    MAX_FACES,
    MAX_NODES,
    MAX_PAYLOAD_BYTES,
    MAX_VERTICES,
    Y_UP_TO_Z_UP,
    compact_referenced_geometry,
)
from comob_v2.contracts.errors import CanonicalizationError


ASSIMP_SUFFIXES = frozenset({".fbx", ".gltf", ".obj", ".blend", ".dae", ".stl", ".ply"})
ALEMBIC_SUFFIX = ".abc"


def _reject(code: str, message: str, cause: BaseException | None = None) -> None:
    error = ImportRejected(code, message)
    if cause is None:
        raise error
    raise error from cause


def _checked_path(path: str | Path, allowed_suffixes: frozenset[str]) -> Path:
    candidate = Path(path)
    suffix = candidate.suffix.lower()
    if suffix not in allowed_suffixes:
        _reject("route_invalid", f"decoder does not accept suffix {suffix!r}")
    try:
        size = candidate.stat().st_size
    except OSError as exc:
        _reject("raw_payload_missing", "decoder path is unavailable", exc)
    if size > MAX_PAYLOAD_BYTES:
        _reject("raw_payload_too_large", "payload exceeds the 256 MiB cap")
    if not candidate.is_file():
        _reject("raw_payload_missing", "decoder path is not a regular file")
    return candidate


def _mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    try:
        vertex_count = int(mesh.num_vertices)
        face_count = int(mesh.num_faces)
        vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape((-1, 3))
        indices = np.asarray(mesh.indices, dtype=np.int64).reshape(-1)
    except (AttributeError, TypeError, ValueError) as exc:
        _reject("import_parser_error", "Assimp returned invalid mesh arrays", exc)
    if vertex_count != len(vertices) or face_count * 3 != len(indices):
        _reject("import_unsupported_static_feature", "Assimp scene contains non-triangle geometry")
    faces = indices.reshape((-1, 3))
    vertices, faces = compact_referenced_geometry(vertices, faces)
    if not np.isfinite(vertices).all():
        _reject("import_nonfinite", "Assimp returned non-finite vertices")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        _reject("import_parser_error", "Assimp returned an out-of-range face index")
    return vertices, faces


def _transform_instance(
    vertices: np.ndarray,
    faces: np.ndarray,
    matrix: np.ndarray,
    *,
    convert_y_up: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        _reject("import_nonfinite", "scene node transform is invalid")
    homogeneous = np.concatenate((vertices, np.ones((len(vertices), 1), dtype=np.float64)), axis=1)
    transformed_h = homogeneous @ matrix.T
    w = transformed_h[:, 3]
    if np.any(w == 0.0) or not np.isfinite(transformed_h).all():
        _reject("import_nonfinite", "scene node transform produced invalid coordinates")
    transformed = transformed_h[:, :3] / w[:, None]
    if convert_y_up:
        transformed = transformed @ Y_UP_TO_Z_UP.T
    if np.linalg.det(matrix[:3, :3]) < 0.0:
        faces = faces[:, (0, 2, 1)]
    return np.ascontiguousarray(transformed), np.ascontiguousarray(faces)


def _finish_mesh(
    vertex_rows: list[np.ndarray],
    face_rows: list[np.ndarray],
    *,
    node_count: int,
    instance_count: int,
) -> ImportedMesh:
    if not vertex_rows or not face_rows:
        _reject("import_empty", "decoded scene contains no triangle geometry")
    vertices = np.concatenate(vertex_rows, axis=0)
    faces = np.concatenate(face_rows, axis=0)
    if len(vertices) == 0 or len(faces) == 0:
        _reject("import_empty", "decoded scene contains no triangle geometry")
    if len(vertices) > MAX_VERTICES or len(faces) > MAX_FACES:
        _reject("import_complexity_cap", "decoded vertex or face cap exceeded")
    if not np.isfinite(vertices).all():
        _reject("import_nonfinite", "decoded vertices are non-finite")
    extent = np.ptp(vertices, axis=0)
    if not np.isfinite(extent).all() or float(np.max(extent)) <= 0.0:
        _reject("import_zero_extent", "decoded geometry has zero extent")
    return ImportedMesh(vertices, faces, node_count, instance_count)


def import_assimp_path(path: str | Path) -> ImportedMesh:
    """Decode an approved Assimp route and flatten its scene graph once."""

    candidate = _checked_path(path, ASSIMP_SUFFIXES)
    try:
        import assimp_py
    except (ImportError, OSError) as exc:
        _reject("decoder_backend_unavailable", "assimp_py 1.1.0 is unavailable", exc)
    flags = (
        assimp_py.Process_Triangulate
        | assimp_py.Process_ValidateDataStructure
        | assimp_py.Process_SortByPType
    )
    try:
        scene = assimp_py.import_file(str(candidate), flags)
    except (FileNotFoundError, RuntimeError, MemoryError, ValueError, OSError) as exc:
        _reject("import_parser_error", "Assimp could not decode the payload", exc)

    vertex_rows: list[np.ndarray] = []
    face_rows: list[np.ndarray] = []
    vertex_offset = 0
    node_count = 0
    instance_count = 0

    def visit(node: Any, parent: np.ndarray) -> None:
        nonlocal vertex_offset, node_count, instance_count
        node_count += 1
        if node_count > MAX_NODES:
            _reject("import_complexity_cap", "decoded node cap exceeded")
        try:
            local = np.asarray(node.transformation, dtype=np.float64)
            mesh_indices = tuple(int(value) for value in node.mesh_indices)
            children = tuple(node.children)
        except (AttributeError, TypeError, ValueError) as exc:
            _reject("import_parser_error", "Assimp returned an invalid scene node", exc)
        if local.shape != (4, 4) or not np.isfinite(local).all():
            _reject("import_nonfinite", "Assimp returned an invalid node transform")
        world = parent @ local
        for mesh_index in mesh_indices:
            if not 0 <= mesh_index < len(scene.meshes):
                _reject("import_parser_error", "Assimp node references an invalid mesh")
            vertices, faces = _mesh_arrays(scene.meshes[mesh_index])
            # Assimp can expose empty placeholder meshes.  They do not count
            # as geometry instances; an all-empty scene is rejected by the
            # post-flatten boundary below.
            if len(faces) == 0:
                continue
            if len(vertices) == 0:
                _reject("import_parser_error", "Assimp mesh has faces but no vertices")
            vertices, faces = _transform_instance(vertices, faces, world, convert_y_up=True)
            if vertex_offset + len(vertices) > MAX_VERTICES or sum(len(row) for row in face_rows) + len(faces) > MAX_FACES:
                _reject("import_complexity_cap", "decoded vertex or face cap exceeded")
            vertex_rows.append(vertices)
            face_rows.append(np.ascontiguousarray(faces + vertex_offset))
            vertex_offset += len(vertices)
            instance_count += 1
        for child in children:
            visit(child, world)

    try:
        root = scene.root_node
    except AttributeError as exc:
        _reject("import_parser_error", "Assimp scene has no root node", exc)
    visit(root, np.eye(4, dtype=np.float64))
    return _finish_mesh(
        vertex_rows,
        face_rows,
        node_count=node_count,
        instance_count=instance_count,
    )


def import_alembic_path(path: str | Path) -> ImportedMesh:
    """Decode the one approved Alembic route through Blender 4.2 LTS."""

    candidate = _checked_path(path, frozenset({ALEMBIC_SUFFIX}))
    try:
        import bpy
    except (ImportError, OSError) as exc:
        _reject("decoder_backend_unavailable", "bpy 4.2.23 is unavailable", exc)
    if tuple(bpy.app.version[:2]) != (4, 2):
        _reject("decoder_backend_unavailable", "Alembic decoder requires Blender 4.2")
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        result = bpy.ops.wm.alembic_import(filepath=str(candidate), as_background_job=False)
        if "FINISHED" not in set(result):
            _reject("import_parser_error", "Blender did not finish Alembic import")
        bpy.context.scene.frame_set(int(bpy.context.scene.frame_start), subframe=0.0)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        objects = tuple(sorted(bpy.context.scene.objects, key=lambda item: item.name.encode("utf-8")))
    except ImportRejected:
        raise
    except Exception as exc:
        _reject("import_parser_error", "Blender could not decode the Alembic payload", exc)
    if len(objects) > MAX_NODES:
        _reject("import_complexity_cap", "decoded node cap exceeded")

    vertex_rows: list[np.ndarray] = []
    face_rows: list[np.ndarray] = []
    vertex_offset = 0
    instance_count = 0
    for source_object in objects:
        if source_object.type != "MESH":
            continue
        evaluated = source_object.evaluated_get(depsgraph)
        mesh = None
        try:
            mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
            mesh.calc_loop_triangles()
            vertices = np.asarray(
                [tuple(vertex.co) for vertex in mesh.vertices],
                dtype=np.float64,
            ).reshape((-1, 3))
            faces = np.asarray(
                [tuple(triangle.vertices) for triangle in mesh.loop_triangles],
                dtype=np.int64,
            ).reshape((-1, 3))
            vertices, faces = compact_referenced_geometry(vertices, faces)
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
            vertices, faces = _transform_instance(vertices, faces, matrix, convert_y_up=False)
        except ImportRejected:
            raise
        except Exception as exc:
            _reject("import_parser_error", "Blender returned invalid Alembic mesh data", exc)
        finally:
            if mesh is not None:
                evaluated.to_mesh_clear()
        if not len(vertices) or not len(faces):
            continue
        if vertex_offset + len(vertices) > MAX_VERTICES or sum(len(row) for row in face_rows) + len(faces) > MAX_FACES:
            _reject("import_complexity_cap", "decoded vertex or face cap exceeded")
        vertex_rows.append(vertices)
        face_rows.append(np.ascontiguousarray(faces + vertex_offset))
        vertex_offset += len(vertices)
        instance_count += 1
    return _finish_mesh(
        vertex_rows,
        face_rows,
        node_count=len(objects),
        instance_count=instance_count,
    )
