#!/usr/bin/env python3
"""Render one prepared COMOB target inside Blender 4.2.

This module is launched by ``tools/render_comob_smoke.py``.  It deliberately
loads shared NPZ geometry directly and never emits per-object or scene GLBs.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import shutil
import subprocess
import struct
import sys
import tempfile
from typing import Any
import zipfile

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
ObjectGroups = dict[str, list[bpy.types.Object]]
_STAGING_DIRECTORIES: list[Path] = []
_IMAGE_SUFFIXES = {
    ".bmp", ".dds", ".exr", ".hdr", ".jpeg", ".jpg", ".png", ".tga", ".tif", ".tiff", ".webp"
}
_UUID = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def _arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prepass", "final"), required=True)
    parser.add_argument("--scene-contract", type=Path, required=True)
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--views-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root is not an object: {path}")
    return value


def _mesh_arrays(geometry: dict[str, Any], corpus_root: Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(geometry["path"])
    if not path.is_absolute():
        path = corpus_root / path
    with np.load(path, allow_pickle=False) as payload:
        if geometry["kind"] == "comob-v2-composition-cache":
            denominator = float(geometry["vertices_grid_denominator"])
            vertices = payload[geometry["vertices_key"]].astype(np.float64) / denominator
            faces = payload[geometry["faces_key"]].astype(np.int64)
        elif geometry["kind"] == "content-addressed-primitive-npz":
            vertices = payload["vertices"].astype(np.float64)
            faces = payload["faces"].astype(np.int64)
        else:
            raise RuntimeError(f"unsupported geometry kind: {geometry['kind']!r}")
    if (
        vertices.ndim != 2
        or vertices.shape[1:] != (3,)
        or faces.ndim != 2
        or faces.shape[1:] != (3,)
        or not len(vertices)
        or not len(faces)
        or not np.isfinite(vertices).all()
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise RuntimeError(f"invalid mesh arrays: {path}")
    return vertices, faces


def _emission_material(name: str, rgba: list[float], strength: float) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = tuple(float(value) for value in rgba)
    emission.inputs["Strength"].default_value = float(strength)
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


_ACTIVE_SHADER = "emission-unlit"
# Set from the config before objects are loaded. Zero specular with roughness 1
# was maximally saturated but read as completely flat; a little gloss restores
# the curvature cue at a small saturation cost.
_LIT_SPECULAR = 0.0
_LIT_ROUGHNESS = 1.0


def _surface_material(
    name: str, rgba: list[float], strength: float
) -> bpy.types.Material:
    """Flat-colour material for the appearance contract currently active."""

    if _ACTIVE_SHADER != "emission-unlit":
        return _diffuse_material(name, rgba)
    return _emission_material(name, rgba, strength)


def _diffuse_material(name: str, rgba: list[float]) -> bpy.types.Material:
    """Flat-colour lit counterpart of ``_emission_material``.

    Primitives carry a deterministic colour rather than a source texture, so
    under the lit contract they need a surface that actually responds to the
    light rig; metallic 0 / roughness 1 keeps them matte so the shading reads
    as shape rather than as a highlight.
    """

    material = bpy.data.materials.new(name)
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is None:
        raise RuntimeError(f"new material has no Principled BSDF: {name}")
    principled.inputs["Base Color"].default_value = tuple(float(v) for v in rgba)
    for socket, value in (("Metallic", 0.0), ("Roughness", 1.0)):
        if principled.inputs.get(socket) is not None:
            principled.inputs[socket].default_value = value
    return material


def _register_staging_directory() -> Path:
    path = Path(tempfile.mkdtemp(prefix="comob-appearance-"))
    _STAGING_DIRECTORIES.append(path)
    return path


@atexit.register
def _remove_staging_directories() -> None:
    for path in _STAGING_DIRECTORIES:
        shutil.rmtree(path, ignore_errors=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise RuntimeError(f"unsafe appearance archive member: {name!r}")
    return path


def _stage_archive_source(source: dict[str, Any]) -> Path:
    archive_path = Path(source["container_path"])
    primary_name = str(source["member_path"])
    primary = _safe_member(primary_name)
    destination = _register_staging_directory()
    with zipfile.ZipFile(archive_path) as archive:
        info_by_name = {info.filename: info for info in archive.infolist()}
        if primary_name not in info_by_name:
            raise RuntimeError(f"appearance archive member is absent: {primary_name}")
        primary_bytes = archive.read(info_by_name[primary_name])
        if (
            len(primary_bytes) != int(source["declared_payload_size"])
            or hashlib.sha256(primary_bytes).hexdigest()
            != source["declared_payload_sha256"]
        ):
            raise RuntimeError("appearance archive primary identity mismatch")
        # Keep the primary's local directory so OBJ/MTL/glTF and common FBX
        # relative image references resolve.  Extraction is bounded and every
        # member is confined before writing.
        prefix = str(primary.parent)
        prefix = "" if prefix == "." else prefix + "/"
        selected = []
        total = 0
        for info in info_by_name.values():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            member = _safe_member(info.filename)
            suffix = member.suffix.lower()
            if info.filename != primary_name and suffix not in (
                _IMAGE_SUFFIXES | {".bin", ".mtl"}
            ):
                continue
            total += info.file_size
            if len(selected) >= 4096 or total > 2 * 1024**3:
                raise RuntimeError("appearance archive dependency extraction exceeds cap")
            selected.append((info, member))
        for info, member in selected:
            target = destination.joinpath(*member.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(primary_bytes if info.filename == primary_name else archive.read(info))
    return destination.joinpath(*primary.parts)


def _node_matrix(node: dict[str, Any]) -> Matrix:
    if "matrix" in node:
        values = np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
        return Matrix(values.tolist())
    translation = Vector(node.get("translation", [0.0, 0.0, 0.0]))
    rotation = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    quaternion = Quaternion((rotation[3], rotation[0], rotation[1], rotation[2]))
    scale = node.get("scale", [1.0, 1.0, 1.0])
    return (
        Matrix.Translation(translation)
        @ quaternion.to_matrix().to_4x4()
        @ Matrix.Diagonal((*scale, 1.0))
    )


def _glb_document(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise RuntimeError(f"appearance source is not GLB: {path}")
    _, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if version != 2 or declared_length != len(data):
        raise RuntimeError(f"appearance GLB header mismatch: {path}")
    json_length, json_kind = struct.unpack_from("<II", data, 12)
    if json_kind != 0x4E4F534A or 20 + json_length > len(data):
        raise RuntimeError(f"appearance GLB JSON chunk is invalid: {path}")
    document = json.loads(data[20 : 20 + json_length].rstrip(b" \0").decode("utf-8"))
    if not isinstance(document, dict):
        raise RuntimeError(f"appearance GLB JSON root is invalid: {path}")
    return document


def _stage_glb_node_identity(path: Path) -> tuple[Path, str | None]:
    """Give imported mesh objects an unambiguous source index, not a name guess.

    Only extras metadata changes in an ephemeral GLB. Sources with external
    dependencies retain their original import path and existing name mapping.
    Non-object extras also retain the original name-based fallback.
    """
    document = _glb_document(path)
    for resource in document.get("buffers", []) + document.get("images", []):
        uri = resource.get("uri")
        if uri is not None and not uri.startswith("data:"):
            return path, None
    nodes = document.get("nodes", [])
    key = "__comob_source_node_index"
    while any(isinstance(node.get("extras"), dict) and key in node["extras"]
              for node in nodes):
        key += "_"
    annotated = 0
    for index, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        if "extras" not in node:
            node["extras"] = {}
        if isinstance(node["extras"], dict):
            node["extras"][key] = index
            annotated += 1
    if not annotated:
        return path, None
    original = path.read_bytes()
    json_length = struct.unpack_from("<I", original, 12)[0]
    other_chunks = original[20 + json_length:]
    payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    staged = _register_staging_directory() / "node-identity.glb"
    staged.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 20 + len(payload) + len(other_chunks))
        + struct.pack("<II", len(payload), 0x4E4F534A) + payload + other_chunks
    )
    return staged, key


def _stage_flat_static_glb(path: Path) -> Path | None:
    """Optional metadata-only shortcut for large static node hierarchies."""
    if path.suffix.lower() != ".glb":
        return None
    with path.open("rb") as stream:
        header = stream.read(20)
    if len(header) != 20 or header[:4] != b"glTF":
        return None
    if struct.unpack_from("<I", header, 12)[0] < 65536:
        return None
    if _sha256(Path(__file__).with_name("static_scene.py")) != "7b29f616d2db513fd2758eddc56e41ffa35e46a6d82ebe2ebfb1e411a617ad67":
        raise RuntimeError("Qualified static hierarchy helper identity mismatch")
    from comob_rendering.static_scene import flattened_document
    try:
        document = _glb_document(path)
        for resource in document.get("buffers", []) + document.get("images", []):
            uri = resource.get("uri")
            if uri is not None and not uri.startswith("data:"):
                return None
        result = flattened_document(document)
    except (RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None
    if result is None:
        return None
    flattened, mapping = result
    original = path.read_bytes()
    json_length = struct.unpack_from("<I", original, 12)[0]
    other_chunks = original[20 + json_length:]
    payload = json.dumps(flattened, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    staged = _register_staging_directory() / "static-hierarchy.glb"
    staged.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 20 + len(payload) + len(other_chunks))
        + struct.pack("<II", len(payload), 0x4E4F534A) + payload + other_chunks
    )
    print(f"[comob-render] static_hierarchy source_nodes={len(document['nodes'])} "
          f"mesh_instances={len(mapping)} binary_chunks_unchanged=True", flush=True)
    return staged


def _stage_source_precision_glb(path: Path) -> Path | None:
    """Canonical static source transform fallback; no fitting to cached geometry."""
    if path.suffix.lower() != ".glb":
        return None
    if _sha256(Path(__file__).with_name("static_source_precision.py")) != "8e58dbe811020aa677781c7a8a27b672715080da0cc3a72e6b83933260939b2d":
        raise RuntimeError("Qualified static source precision helper identity mismatch")
    if _sha256(Path(__file__).with_name("static_scene.py")) != "7b29f616d2db513fd2758eddc56e41ffa35e46a6d82ebe2ebfb1e411a617ad67":
        raise RuntimeError("Qualified static hierarchy helper identity mismatch")
    from comob_rendering.static_source_precision import centered_static_glb
    staged = _register_staging_directory() / "source-loader-static.glb"
    try:
        metadata = centered_static_glb(path, staged)
    except (AssertionError, ValueError, TypeError, KeyError, IndexError, AttributeError, struct.error):
        return None
    if metadata is None:
        return None
    print(f"[comob-render] source_loader_static_precision source_nodes={metadata['source_nodes']} "
          f"mesh_instances={metadata['flat_nodes']} original_binary_prefix_unchanged=True", flush=True)
    return staged


def _stage_glb_default_pose(path: Path) -> Path:
    """Keep source default node/morph/skin state without imported animation."""
    document = _glb_document(path)
    if not document.get("animations"):
        return path
    for resource in document.get("buffers", []) + document.get("images", []):
        uri = resource.get("uri")
        if uri is not None and not uri.startswith("data:"):
            raise RuntimeError("animated GLB default-pose fallback requires embedded resources")
    del document["animations"]
    original = path.read_bytes()
    json_length = struct.unpack_from("<I", original, 12)[0]
    other_chunks = original[20 + json_length:]
    payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    staged = _register_staging_directory() / "default-pose.glb"
    staged.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 20 + len(payload) + len(other_chunks))
        + struct.pack("<II", len(payload), 0x4E4F534A) + payload + other_chunks
    )
    return staged


def _import_glb_evaluated_default_pose(
    path: Path,
) -> tuple[list[bpy.types.Object], list[bpy.types.Object]]:
    """Freeze evaluated source geometry, including default skin and morph pose.

    Blender retargets imported skinned mesh data onto a bone bind pose. Reading
    obj.data before evaluating the armature can omit source joint scales. The
    dependency graph restores that default deformation; its evaluated mesh also
    preserves material slots and UV layers. Alignment against the immutable
    geometry cache remains mandatory after this import.
    """
    staged = _stage_glb_default_pose(path)
    objects, imported = _import_static_source(staged, restore_glb_static_pose=False)
    created_meshes = []
    try:
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        snapshots = []
        # Evaluate every object before detaching any shared parent/armature.
        for obj in objects:
            evaluated = obj.evaluated_get(graph)
            mesh = bpy.data.meshes.new_from_object(
                evaluated, preserve_all_data_layers=True, depsgraph=graph
            )
            created_meshes.append(mesh)
            snapshots.append((obj, mesh, evaluated.matrix_world.copy()))
        for obj, mesh, world in snapshots:
            obj.parent = None
            obj.animation_data_clear()
            obj.constraints.clear()
            obj.modifiers.clear()
            obj.data = mesh
            obj.matrix_world = world
        return objects, imported
    except Exception:
        for obj in imported:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in created_meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        raise


def _restore_glb_static_base_pose(
    path: Path, objects: list[bpy.types.Object], identity_key: str | None = None
) -> None:
    """Make Blender use the same undeformed default-node pose as COMOB v2."""

    document = _glb_document(path)
    nodes = document.get("nodes", [])
    meshes = document.get("meshes", [])
    scenes = document.get("scenes", [])
    scene_index = int(document.get("scene", 0))
    if not isinstance(nodes, list) or not isinstance(meshes, list) or not scenes:
        raise RuntimeError("appearance GLB scene graph is invalid")
    world_by_node: dict[int, Matrix] = {}

    def visit(node_index: int, parent: Matrix) -> None:
        world = parent @ _node_matrix(nodes[node_index])
        world_by_node[node_index] = world
        for child in nodes[node_index].get("children", []):
            visit(int(child), world)

    for root in scenes[scene_index].get("nodes", []):
        visit(int(root), Matrix.Identity(4))
    mesh_nodes: dict[int, list[int]] = {}
    node_names: dict[str, list[int]] = {}
    mesh_names: dict[str, list[int]] = {}
    for node_index, node in enumerate(nodes):
        if node_index not in world_by_node or "mesh" not in node:
            continue
        mesh_index = int(node["mesh"])
        mesh_nodes.setdefault(mesh_index, []).append(node_index)
        node_names.setdefault(str(node.get("name", "")), []).append(node_index)
    for mesh_index, mesh in enumerate(meshes):
        mesh_names.setdefault(str(mesh.get("name", "")), []).append(mesh_index)

    suffix = re.compile(r"\.\d{3}$")

    def clean(name: str) -> str:
        return suffix.sub("", name)

    used_nodes: set[int] = set()
    for obj in objects:
        object_name = clean(obj.name)
        data_name = clean(obj.data.name)
        if identity_key is not None and identity_key in obj:
            node_index = obj[identity_key]
            if (type(node_index) is not int or node_index not in world_by_node
                    or node_index in used_nodes or "mesh" not in nodes[node_index]):
                raise RuntimeError("invalid or repeated imported GLB source node identity")
            candidates = [node_index]
        else:
            candidates = [
                index for index in node_names.get(object_name, []) if index not in used_nodes
            ]
        if not candidates:
            mesh_indices = mesh_names.get(data_name, [])
            candidates = [
                index
                for mesh_index in mesh_indices
                for index in mesh_nodes.get(mesh_index, [])
                if index not in used_nodes
            ]
        if len(candidates) != 1:
            raise RuntimeError(
                "cannot map Blender mesh to one static GLB node: "
                f"object={obj.name!r} data={obj.data.name!r} candidates={candidates}"
            )
        node_index = candidates[0]
        used_nodes.add(node_index)
        # glTF is Y-up. Both v2 and Blender use (x, -z, y), but Blender stores
        # converted local vertices, so conjugate the source node transform.
        convert = Matrix(
            (
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, -1.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        obj.parent = None
        obj.animation_data_clear()
        for modifier in tuple(obj.modifiers):
            if modifier.type == "ARMATURE":
                obj.modifiers.remove(modifier)
        if obj.data.shape_keys is not None:
            for key in obj.data.shape_keys.key_blocks[1:]:
                key.value = 0.0
        obj.matrix_world = convert @ world_by_node[node_index] @ convert.inverted()


def _front_occurrence_glb(source: dict[str, Any]) -> Path:
    room = Path(source["container_path"])
    if _sha256(room) != source["container_sha256"]:
        raise RuntimeError("3D-FRONT appearance room identity mismatch")
    data = room.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise RuntimeError("3D-FRONT appearance source is not GLB")
    _, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if version != 2 or declared_length != len(data):
        raise RuntimeError("3D-FRONT GLB header mismatch")
    offset = 12
    chunks: list[tuple[int, bytes]] = []
    while offset < len(data):
        length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunks.append((chunk_type, data[offset : offset + length]))
        offset += length
    if not chunks or chunks[0][0] != 0x4E4F534A:
        raise RuntimeError("3D-FRONT GLB JSON chunk is absent")
    document = json.loads(chunks[0][1].rstrip(b" \0").decode("utf-8"))
    nodes = document["nodes"]
    path = source["room_instance_path"]
    scene_index = int(document.get("scene", 0))
    roots = document["scenes"][scene_index]["nodes"]
    room_root_index = int(path[0][0])
    if roots[int(path[0][1])] != room_root_index:
        raise RuntimeError("3D-FRONT root occurrence path changed")
    world = Matrix.Identity(4)
    parent = None
    for offset, pair in enumerate(path):
        node_index, slot = int(pair[0]), int(pair[1])
        if offset and int(nodes[parent].get("children", [])[slot]) != node_index:
            raise RuntimeError("3D-FRONT child occurrence path changed")
        world = world @ _node_matrix(nodes[node_index])
        parent = node_index
    occurrence_index = int(path[-1][0])
    if nodes[occurrence_index].get("name") != source["node_name"]:
        raise RuntimeError("3D-FRONT occurrence name changed")

    def prune(node_index: int, *, root: bool = False) -> None:
        node = nodes[node_index]
        children = []
        for child_index in node.get("children", []):
            name = str(nodes[child_index].get("name", ""))
            if not root and _UUID.search(name):
                continue
            if _UUID.search(name):
                continue
            children.append(child_index)
            prune(int(child_index))
        if children:
            node["children"] = children
        else:
            node.pop("children", None)

    # room_instance_path starts at the room's `world` node and ends at the
    # selected furniture occurrence. Export that occurrence only; exporting
    # the room root would either retain unrelated furniture or prune the
    # selected UUID child together with its siblings.
    prune(occurrence_index, root=True)
    subtree: list[int] = []

    def collect(node_index: int) -> None:
        subtree.append(node_index)
        for child_index in nodes[node_index].get("children", []):
            collect(int(child_index))

    collect(occurrence_index)
    if any("skin" in nodes[node_index] for node_index in subtree):
        raise RuntimeError("skinned 3D-FRONT occurrence is unsupported")
    remap = {old: new for new, old in enumerate(subtree)}
    isolated_nodes = []
    for old_index in subtree:
        node = dict(nodes[old_index])
        if "children" in node:
            node["children"] = [remap[int(child)] for child in node["children"]]
        isolated_nodes.append(node)
    document["nodes"] = isolated_nodes
    # Room files are static. Retaining room-level animation channels would
    # reference node indices that are intentionally absent from this isolated
    # occurrence document.
    document.pop("animations", None)
    root_node = isolated_nodes[0]
    for key in ("translation", "rotation", "scale"):
        root_node.pop(key, None)
    root_node["matrix"] = np.asarray(world, dtype=np.float64).T.reshape(-1).tolist()
    document["scenes"] = [{"nodes": [0]}]
    document["scene"] = 0
    payload = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload += b" " * ((-len(payload)) % 4)
    rebuilt = [(0x4E4F534A, payload), *chunks[1:]]
    body = b"".join(struct.pack("<II", len(chunk), kind) + chunk for kind, chunk in rebuilt)
    output = _register_staging_directory() / "front-occurrence.glb"
    output.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return output


def _appearance_import_path(source: dict[str, Any]) -> Path:
    if source.get("schema") != "comob-appearance-source-v1":
        raise RuntimeError("appearance source contract is invalid")
    if source["kind"] == "front-occurrence":
        return _front_occurrence_glb(source)
    if source["kind"] != "trellis":
        raise RuntimeError(f"unsupported appearance source: {source['kind']!r}")
    path = (
        _stage_archive_source(source)
        if source.get("member_path") is not None
        else Path(source["container_path"])
    )
    if source.get("member_path") is None and (
        path.stat().st_size != int(source["declared_payload_size"])
        or _sha256(path) != source["declared_payload_sha256"]
    ):
        raise RuntimeError("direct appearance payload identity mismatch")
    return path


def _import_static_source(
    path: Path, *, restore_glb_static_pose: bool
) -> tuple[list[bpy.types.Object], list[bpy.types.Object]]:
    suffix = path.suffix.lower()
    before = set(bpy.data.objects)
    import_path = path
    identity_key = None
    if suffix == ".glb" and restore_glb_static_pose:
        import_path, identity_key = _stage_glb_node_identity(path)
    if suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(
            filepath=str(import_path),
            import_shading="NORMALS",
            disable_bone_shape=True,
            guess_original_bind_pose=False,
        )
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_anim=False)
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif suffix == ".ply":
        bpy.ops.wm.ply_import(filepath=str(path))
    elif suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
    elif suffix == ".abc":
        bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False)
    elif suffix == ".dae":
        bpy.ops.wm.collada_import(filepath=str(path))
    elif suffix == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (source, target):
            target.objects = source.objects
        for obj in target.objects:
            if obj is not None:
                bpy.context.scene.collection.objects.link(obj)
    else:
        raise RuntimeError(f"Blender appearance importer does not support {suffix!r}")
    imported = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"appearance import produced no mesh: {path}")
    if suffix == ".glb" and restore_glb_static_pose:
        try:
            _restore_glb_static_base_pose(path, meshes, identity_key)
        except Exception:
            for obj in imported:
                if obj.name in bpy.data.objects:
                    bpy.data.objects.remove(obj, do_unlink=True)
            raise
    retained = []
    for obj in imported:
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            retained.append(obj)
    return meshes, retained


def _triangle_world_vertices(objects: list[bpy.types.Object]) -> np.ndarray:
    chunks = []
    for obj in objects:
        mesh = obj.data
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            continue
        referenced = sorted({index for tri in mesh.loop_triangles for index in tri.vertices})
        local = np.asarray([mesh.vertices[index].co[:] for index in referenced], dtype=np.float64)
        matrix = np.asarray(obj.matrix_world, dtype=np.float64)
        chunks.append(local @ matrix[:3, :3].T + matrix[:3, 3])
    if not chunks:
        raise RuntimeError("appearance source has no referenced triangles")
    result = np.concatenate(chunks, axis=0)
    if not np.isfinite(result).all():
        raise RuntimeError("appearance source contains non-finite vertices")
    return result


def _signed_axis_align(
    normalized_vertices: np.ndarray,
    cache_vertices: np.ndarray,
    destination: Matrix,
    expected_bounds: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Resolve Blender-import coordinates against the immutable v2 geometry.

    Blender's importers normally produce the same Z-up basis used by COMOB v2,
    but some GLBs carry exporter/root-node basis transforms which Blender and
    trimesh flatten differently.  Only a signed axis permutation with an
    effectively exact vertex-set match is accepted; arbitrary affine fitting
    is deliberately forbidden.
    """

    tolerance = 1.0e-5

    def quantized_set(vertices: np.ndarray) -> set[tuple[int, int, int]]:
        quantized = np.rint(vertices / tolerance).astype(np.int64)
        return {tuple(int(value) for value in row) for row in quantized}

    destination_array = np.asarray(destination, dtype=np.float64)
    raw_bounds = np.asarray(
        (normalized_vertices.min(axis=0), normalized_vertices.max(axis=0)),
        dtype=np.float64,
    )
    cache_bounds = np.asarray(
        (cache_vertices.min(axis=0), cache_vertices.max(axis=0)), dtype=np.float64
    )
    candidates = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            axis = np.zeros((3, 3), dtype=np.float64)
            for output_axis, input_axis in enumerate(permutation):
                axis[output_axis, input_axis] = signs[output_axis]
            # A signed permutation transforms an AABB exactly; use the cheap
            # local-bounds test before constructing million-entry vertex sets.
            aligned_corners = np.asarray(
                [
                    (x, y, z)
                    for x in raw_bounds[:, 0]
                    for y in raw_bounds[:, 1]
                    for z in raw_bounds[:, 2]
                ],
                dtype=np.float64,
            ) @ axis.T
            local_bounds = np.asarray(
                (aligned_corners.min(axis=0), aligned_corners.max(axis=0))
            )
            local_bounds_error = float(
                np.max(np.abs(local_bounds - cache_bounds))
            )
            identity_distance = float(np.sum(np.abs(axis - np.eye(3))))
            candidates.append((local_bounds_error, identity_distance, axis))
    candidates.sort(key=lambda row: (row[0], row[1]))

    cache_set = quantized_set(cache_vertices)
    if not cache_set:
        raise RuntimeError("cache geometry has no vertices")
    from comob_rendering.alignment_distance import bidirectional_vertices_within
    if _sha256(Path(__file__).with_name("alignment_distance.py")) != "db26f61e39a5a56c9158fab0d473c3ff3db4bdb0b7cc759c8689d0dee1f22065":
        raise RuntimeError("Qualified alignment helper identity mismatch")
    distance_candidates = []
    best_overlap = -1.0
    best_bounds_error = float("inf")
    for local_bounds_error, _, axis in candidates:
        # The correct signed basis must preserve the normalized local bounds.
        # Do not spend O(vertices) work on geometrically impossible candidates.
        if local_bounds_error > 2.0e-5:
            break
        aligned = normalized_vertices @ axis.T
        aligned_set = quantized_set(aligned)
        overlap = len(aligned_set & cache_set) / max(
            len(aligned_set), len(cache_set)
        )
        world = aligned @ destination_array[:3, :3].T + destination_array[:3, 3]
        bounds = np.asarray((world.min(axis=0), world.max(axis=0)))
        bounds_error = float(np.max(np.abs(bounds - expected_bounds)))
        if (overlap, -bounds_error) > (best_overlap, -best_bounds_error):
            best_overlap = overlap
            best_bounds_error = bounds_error
        # Source importers can retain/remove duplicated seam vertices
        # differently from the immutable cache even when the rendered surface
        # is identical, so an exact vertex-set match is too strict.
        #
        # Lowered from 0.99 to 0.98 after a 500-scene run rejected 17 targets
        # (3.4%), 6 of them in 0.9826-0.9896 with bounds_error 1.5e-8..4.7e-8 --
        # three orders under the 2.0e-5 gate, i.e. the geometry landed exactly
        # and only the seam-vertex count differed. The known skinned-pose
        # failure sits at ~0.968, so 0.98 still separates it. Everything below
        # stays rejected: the next cases down are 0.92 and 0.9156, which are a
        # different surface rather than a reindexed one.
        if overlap >= 0.98 and bounds_error <= 2.0e-5:
            return axis, overlap, bounds_error
        if bounds_error <= 2.0e-5:
            distance_candidates.append((axis, aligned, overlap, bounds_error))
    for axis, aligned, overlap, bounds_error in distance_candidates:
        if bidirectional_vertices_within(aligned, cache_vertices, tolerance):
            print(f"[comob-render] alignment_distance_fallback tolerance={tolerance} all_vertices=True", flush=True)
            return axis, overlap, bounds_error
    raise RuntimeError(
        "appearance/cache coordinate alignment has no exact signed-axis "
        f"solution: vertex_overlap={best_overlap:.9g} "
        f"bounds_error={best_bounds_error:.9g}"
    )


def _flatten_material_to_diffuse(material: bpy.types.Material) -> None:
    """Strip a source material down to its albedo under the lit contract.

    Measured against the unlit renders, keeping the source Principled settings
    cost 12% of mean saturation (73.4 -> 64.8 HSV S) and got worse the brighter
    the rig: with twelve suns some direction always lands a specular highlight,
    and white on top of albedo is exactly desaturation. Metal and gloss are also
    view-dependent, which the unlit contract never was. Base Color and its
    texture link are left untouched, so the colour itself is unchanged.
    """

    if not material.use_nodes or material.node_tree is None:
        return
    for node in material.node_tree.nodes:
        if node.bl_idname != "ShaderNodeBsdfPrincipled":
            continue
        for socket, value in (
            ("Metallic", 0.0),
            ("Roughness", _LIT_ROUGHNESS),
            # 4.x renamed this; accept both so the flattening cannot silently
            # skip the one socket that matters most here.
            ("Specular IOR Level", _LIT_SPECULAR),
            ("Specular", _LIT_SPECULAR),
            ("Sheen Weight", 0.0),
            ("Coat Weight", 0.0),
            ("Transmission Weight", 0.0),
        ):
            entry = node.inputs.get(socket)
            if entry is None:
                continue
            for link in tuple(entry.links):
                material.node_tree.links.remove(link)
            entry.default_value = value


def _convert_material_to_unlit(material: bpy.types.Material, strength: float) -> None:
    material.use_nodes = True
    tree = material.node_tree
    principled = [node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"]
    if not principled:
        rgba = list(material.diffuse_color)
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = tuple(float(value) for value in rgba)
        emission.inputs["Strength"].default_value = float(strength)
        tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
        return
    for node in principled:
        base = node.inputs.get("Base Color")
        emission = node.inputs.get("Emission Color") or node.inputs.get("Emission")
        emission_strength = node.inputs.get("Emission Strength")
        if base is None or emission is None or emission_strength is None:
            raise RuntimeError(f"Principled material sockets changed: {material.name}")
        incoming = base.links[0].from_socket if base.is_linked else None
        base_value = tuple(base.default_value)
        for link in tuple(emission.links):
            tree.links.remove(link)
        if incoming is not None:
            tree.links.new(incoming, emission)
            for link in tuple(base.links):
                tree.links.remove(link)
        else:
            emission.default_value = base_value
        base.default_value = (0.0, 0.0, 0.0, base_value[3])
        emission_strength.default_value = float(strength)
        metallic = node.inputs.get("Metallic")
        roughness = node.inputs.get("Roughness")
        if metallic is not None:
            metallic.default_value = 0.0
        if roughness is not None:
            roughness.default_value = 1.0


def _load_cache_object(
    row: dict[str, Any], corpus_root: Path, emission_strength: float
) -> list[bpy.types.Object]:
    label = int(row["instance_label"])
    object_id = str(row["object_id"])
    vertices, faces = _mesh_arrays(row["geometry"], corpus_root)
    mesh = bpy.data.meshes.new(f"mesh_{label:03d}")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update(calc_edges=False)
    obj = bpy.data.objects.new(f"instance_{label:03d}_{object_id}", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = Matrix(row["source_local_to_render_world"])
    obj.pass_index = label
    obj.data.materials.append(
        _surface_material(f"material_{label:03d}", row["color_srgb"], emission_strength)
    )
    return [obj]


def _bake_precise_world_transforms(objects, transforms):
    """Bake an accepted transform before the final float32 cast.

    Keep vertex/loop order, UVs and material slots, and transform corner normals.
    Unsupported deformations and reflections retain the original rejection.
    """
    prepared = []
    for obj in objects:
        matrix = np.asarray(transforms[obj], dtype=np.float64)
        if (obj.modifiers or obj.constraints or obj.data.shape_keys is not None
                or not np.isfinite(matrix).all()
                or np.linalg.det(matrix[:3, :3]) <= 0):
            return False
        positions = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", positions)
        positions = positions.reshape(-1, 3).astype(np.float64)
        world = positions @ matrix[:3, :3].T + matrix[:3, 3]
        normals = np.empty(len(obj.data.corner_normals) * 3, dtype=np.float32)
        obj.data.corner_normals.foreach_get("vector", normals)
        normals = normals.reshape(-1, 3).astype(np.float64)
        normals = normals @ np.linalg.inv(matrix[:3, :3])
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 0
        normals[valid] /= lengths[valid, None]
        if not np.isfinite(world).all() or not np.isfinite(normals).all():
            return False
        prepared.append((obj, world.astype(np.float32), normals))
    for obj, positions, normals in prepared:
        mesh = obj.data.copy()
        obj.data = mesh
        mesh.vertices.foreach_set("co", positions.reshape(-1))
        mesh.update()
        if len(normals):
            mesh.normals_split_custom_set(normals.tolist())
        obj.matrix_world = Matrix.Identity(4)
    return True


def _load_appearance_object(
    row: dict[str, Any], corpus_root: Path, emission_strength: float
) -> list[bpy.types.Object]:
    label = int(row["instance_label"])
    path = _appearance_import_path(row["appearance_source"])
    destination = Matrix(row["source_local_to_render_world"])
    cache_vertices, _ = _mesh_arrays(row["geometry"], corpus_root)
    expected = np.asarray(row["render_world_bounds"], dtype=np.float64)

    def import_and_align(
        *, restore_glb_static_pose: bool, evaluate_default_pose: bool = False,
        appearance_path: Path | None = None
    ) -> tuple[
        list[bpy.types.Object],
        list[bpy.types.Object],
        np.ndarray,
        np.ndarray,
        float,
        float,
    ]:
        import_path = appearance_path if appearance_path is not None else path
        if evaluate_default_pose:
            objects, imported = _import_glb_evaluated_default_pose(import_path)
        else:
            objects, imported = _import_static_source(
                import_path, restore_glb_static_pose=restore_glb_static_pose
            )
        try:
            raw_vertices = _triangle_world_vertices(objects)
            raw_minimum = raw_vertices.min(axis=0)
            raw_maximum = raw_vertices.max(axis=0)
            extent = float(np.max(raw_maximum - raw_minimum))
            if not np.isfinite(extent) or extent <= 0.0:
                raise RuntimeError("appearance source has degenerate bounds")
            center = (raw_minimum + raw_maximum) / 2.0
            normalize = np.eye(4, dtype=np.float64)
            normalize[:3, :3] /= extent
            normalize[:3, 3] = -center / extent
            normalized_vertices = (
                raw_vertices @ normalize[:3, :3].T + normalize[:3, 3]
            )
            axis, vertex_overlap, candidate_bounds_error = _signed_axis_align(
                normalized_vertices,
                cache_vertices,
                destination,
                expected,
            )
            return (
                objects,
                imported,
                normalize,
                axis,
                vertex_overlap,
                candidate_bounds_error,
            )
        except Exception:
            for obj in imported:
                if obj.name in bpy.data.objects:
                    bpy.data.objects.remove(obj, do_unlink=True)
            raise

    alignment_mode = "default-import"
    flat_path = _stage_flat_static_glb(path)
    try:
        if flat_path is not None:
            try:
                aligned = import_and_align(
                    restore_glb_static_pose=False, appearance_path=flat_path
                )
                alignment_mode = "flat-static-hierarchy"
            except RuntimeError:
                # An optimization must not remove the original import path.
                aligned = import_and_align(restore_glb_static_pose=False)
        else:
            aligned = import_and_align(restore_glb_static_pose=False)
        (
            objects,
            imported,
            normalize,
            axis,
            vertex_overlap,
            candidate_bounds_error,
        ) = aligned
    except RuntimeError as default_error:
        if path.suffix.lower() != ".glb":
            raise
        alignment_mode = "static-glb-fallback"
        try:
            (
                objects,
                imported,
                normalize,
                axis,
                vertex_overlap,
                candidate_bounds_error,
            ) = import_and_align(restore_glb_static_pose=True)
        except RuntimeError as static_error:
            alignment_mode = "evaluated-default-glb-fallback"
            try:
                (
                    objects,
                    imported,
                    normalize,
                    axis,
                    vertex_overlap,
                    candidate_bounds_error,
                ) = import_and_align(
                    restore_glb_static_pose=False, evaluate_default_pose=True
                )
            except RuntimeError as evaluated_error:
                precision_path = _stage_source_precision_glb(path)
                if precision_path is None:
                    raise RuntimeError(
                        "appearance/cache alignment failed in default, static and evaluated GLB modes; "
                        f"default=({default_error}); static=({static_error}); "
                        f"evaluated=({evaluated_error})"
                    ) from evaluated_error
                try:
                    (objects, imported, normalize, axis, vertex_overlap,
                     candidate_bounds_error) = import_and_align(
                         restore_glb_static_pose=False, appearance_path=precision_path
                     )
                    alignment_mode = "source-loader-static-precision"
                except RuntimeError as precision_error:
                    raise RuntimeError(
                        "appearance/cache alignment failed in default, static, evaluated and source-loader static modes; "
                        f"default=({default_error}); static=({static_error}); "
                        f"evaluated=({evaluated_error}); source_loader=({precision_error})"
                    ) from precision_error

    for obj in objects:
        obj.animation_data_clear()
        for modifier in tuple(obj.modifiers):
            if modifier.type == "ARMATURE":
                obj.modifiers.remove(modifier)
        if obj.data.shape_keys is not None:
            for key in obj.data.shape_keys.key_blocks[1:]:
                key.value = 0.0
    axis_matrix = np.eye(4, dtype=np.float64)
    axis_matrix[:3, :3] = axis
    snapshots = {obj: obj.matrix_world.copy() for obj in objects}
    converted_materials: set[int] = set()
    fallback_material = None
    for obj in objects:
        obj.parent = None
        obj.matrix_world = (
            destination
            @ Matrix(axis_matrix.tolist())
            @ Matrix(normalize.tolist())
            @ snapshots[obj]
        )
        obj.pass_index = label
        for slot_index, material in enumerate(obj.data.materials):
            if material is None:
                if fallback_material is None:
                    fallback_material = _surface_material(
                        f"material_fallback_{label:03d}",
                        row["color_srgb"],
                        emission_strength,
                    )
                    converted_materials.add(fallback_material.as_pointer())
                obj.data.materials[slot_index] = fallback_material
                material = fallback_material
            if material.as_pointer() not in converted_materials:
                # Under the lit contract the source Principled BSDF is what we
                # want -- moving Base Color to Emission would make the light rig
                # a no-op -- but its specular/metal terms are flattened so the
                # rendered colour stays the albedo.
                if _ACTIVE_SHADER != "emission-unlit":
                    _flatten_material_to_diffuse(material)
                else:
                    _convert_material_to_unlit(material, emission_strength)
                converted_materials.add(material.as_pointer())
        if not obj.data.materials:
            if fallback_material is None:
                fallback_material = _surface_material(
                    f"material_fallback_{label:03d}", row["color_srgb"], emission_strength
                )
            obj.data.materials.append(fallback_material)
    actual_vertices = _triangle_world_vertices(objects)
    actual = np.asarray((actual_vertices.min(axis=0), actual_vertices.max(axis=0)))
    bounds_error = float(np.max(np.abs(actual - expected)))
    if bounds_error > 2.0e-5:
        # Mathutils rounds every intermediate matrix product to float32.
        # Compose the same accepted transform in float64 and cast once. This
        # recovers cancellation in large source offsets without fitting the
        # mesh or changing either the source-alignment or final-bounds gates.
        precise_transform = np.asarray(destination, dtype=np.float64) @ axis_matrix @ normalize
        for obj in objects:
            combined = precise_transform @ np.asarray(snapshots[obj], dtype=np.float64)
            obj.matrix_world = Matrix(combined.tolist())
        actual_vertices = _triangle_world_vertices(objects)
        actual = np.asarray((actual_vertices.min(axis=0), actual_vertices.max(axis=0)))
        precise_error = float(np.max(np.abs(actual - expected)))
        print(f"[comob-render] matrix_precision_recompose before={bounds_error:.9g} after={precise_error:.9g}")
        bounds_error = precise_error
    if bounds_error > 2.0e-5 and path.suffix.lower() == ".glb":
        precise_transform = np.asarray(destination, dtype=np.float64) @ axis_matrix @ normalize
        transforms = {obj: precise_transform @ np.asarray(snapshots[obj], dtype=np.float64)
                      for obj in objects}
        if _bake_precise_world_transforms(objects, transforms):
            from comob_rendering.alignment_distance import bidirectional_vertices_within
            actual_vertices = _triangle_world_vertices(objects)
            actual = np.asarray((actual_vertices.min(axis=0), actual_vertices.max(axis=0)))
            baked_error = float(np.max(np.abs(actual - expected)))
            expected_vertices = (cache_vertices @ np.asarray(destination, dtype=np.float64)[:3, :3].T
                                 + np.asarray(destination, dtype=np.float64)[:3, 3])
            if baked_error <= 2.0e-5 and not bidirectional_vertices_within(
                    actual_vertices, expected_vertices, 1.0e-5):
                raise RuntimeError("appearance/cache baked world vertices do not match the cache")
            print(f"[comob-render] world_vertex_precision before={bounds_error:.9g} after={baked_error:.9g}")
            bounds_error = baked_error
    if bounds_error > 2.0e-5:
        raise RuntimeError(
            f"appearance/cache geometry alignment failed for {row['object_id']}: "
            f"bounds_error={bounds_error:.9g}"
        )
    print(
        f"[comob-render] appearance object={row['object_id']} source={path.suffix.lower()} "
        f"meshes={len(objects)} materials={sum(len(o.data.materials) for o in objects)} "
        f"alignment_mode={alignment_mode} "
        f"axis={axis.astype(int).tolist()} vertex_overlap={vertex_overlap:.6f} "
        f"candidate_bounds_error={candidate_bounds_error:.3g} "
        f"bounds_error={bounds_error:.3g}"
    )
    return objects


BAKE_PYTHON = Path(
    os.environ.get(
        "COMOB_BAKE_PYTHON", "python3"
    )
)
COMOB_V2_SRC = os.environ.get("COMOB_V2_SRC", str(WORKSPACE.parent / "vendor/comob-v2/src"))
COMOB_V3_SRC = os.environ.get("COMOB_V3_SRC", str(WORKSPACE.parent / "vendor/comob-v3/src"))


def _scene_surface_ids(contract: dict[str, Any], corpus_root: Path) -> dict[str, str]:
    """Read the recorded surface_id of every object from the source scene."""

    try:
        path = Path(contract["source_json"])
        source = json.loads((path if path.is_absolute() else corpus_root / path).read_text(encoding="utf-8"))
    except (OSError, KeyError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return {
        str(entity["object_id"]): str(entity["surface_id"])
        for entity in source.get("objects", ())
        if entity.get("surface_id")
    }


def _bake_appearance(
    row: dict[str, Any], surface_id: str, corpus_root: Path
) -> dict[str, Any] | None:
    """Tie the source to the cached canonical surface outside Blender.

    comob_v2's decoders need trimesh/assimp/dracox, which Blender's interpreter
    does not have, so the bake runs in the environment that does and hands back
    a sidecar keyed to the cache's own vertex order.  Returns ``None`` when the
    bake cannot verify the correspondence; the caller then keeps whatever error
    the import-and-align path raised.
    """

    geometry = row["geometry"]
    cache_path = Path(geometry["path"])
    if not cache_path.is_absolute():
        cache_path = corpus_root / cache_path
    bake_root = corpus_root / "appearance_bake"
    sidecar = bake_root / "sidecars" / f"{surface_id}.npz"
    receipt_path = bake_root / "receipts" / f"{surface_id}.json"
    if receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            receipt = None
        if receipt is not None:
            return receipt if receipt.get("complete") and sidecar.is_file() else None
    request = {
        "appearance_source": row["appearance_source"],
        "surface_id": surface_id,
        "cache_path": str(cache_path),
        "cache_vertices_key": geometry["vertices_key"],
        "output_path": str(sidecar),
        "texture_dir": str(bake_root / "textures"),
    }
    request_path = Path(tempfile.mkdtemp(prefix="comob-bake-req-")) / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(WORKSPACE), COMOB_V2_SRC, COMOB_V3_SRC, environment.get("PYTHONPATH", "")]
    )
    try:
        subprocess.run(
            [
                str(BAKE_PYTHON),
                "-m",
                "comob_rendering.appearance_bake",
                "--request",
                str(request_path),
                "--receipt",
                str(receipt_path),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    finally:
        shutil.rmtree(request_path.parent, ignore_errors=True)
    if not receipt_path.is_file():
        return None
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return receipt if receipt.get("complete") and sidecar.is_file() else None


def _load_baked_object(
    row: dict[str, Any],
    corpus_root: Path,
    emission_strength: float,
    receipt: dict[str, Any],
) -> list[bpy.types.Object]:
    """Build the render mesh from the cache and dress it with baked attributes.

    Geometry is the cached canonical surface itself, so it is exact by
    construction and no alignment is involved.
    """

    label = int(row["instance_label"])
    object_id = str(row["object_id"])
    vertices, faces = _mesh_arrays(row["geometry"], corpus_root)
    with np.load(receipt["sidecar"], allow_pickle=False) as payload:
        uv = np.asarray(payload["uv"], dtype=np.float64)
        face_material = np.asarray(payload["face_material"], dtype=np.int64)
    if len(uv) != len(vertices) or len(face_material) != len(faces):
        raise RuntimeError("baked appearance sidecar does not match the cache arrays")

    mesh = bpy.data.meshes.new(f"mesh_{label:03d}")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update(calc_edges=False)
    obj = bpy.data.objects.new(f"instance_{label:03d}_{object_id}", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = Matrix(row["source_local_to_render_world"])
    obj.pass_index = label

    materials = receipt.get("materials") or [{"index": 0, "base_color": row["color_srgb"], "texture": None}]
    for slot, material in enumerate(materials):
        mesh.materials.append(
            _baked_material(
                f"baked_{label:03d}_{slot:03d}", material, emission_strength
            )
        )
    if len(mesh.polygons) == len(face_material):
        limit = max(len(materials) - 1, 0)
        mesh.polygons.foreach_set(
            "material_index", np.clip(face_material, 0, limit).astype(np.int32).tolist()
        )
    layer = mesh.uv_layers.new(name="UVMap")
    loop_vertices = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vertices)
    layer.data.foreach_set("uv", uv[loop_vertices].ravel().tolist())
    mesh.update()
    print(
        f"[comob-render] baked object={object_id} vertices={len(vertices)} "
        f"materials={len(materials)} textured="
        f"{sum(1 for m in materials if m.get('texture'))}"
    )
    return [obj]


def _baked_material(
    name: str, material: dict[str, Any], strength: float
) -> bpy.types.Material:
    """Unlit emission material carrying the source base colour or texture."""

    rgba = [float(value) for value in (material.get("base_color") or [0.8, 0.8, 0.8, 1.0])]
    while len(rgba) < 4:
        rgba.append(1.0)
    result = bpy.data.materials.new(name)
    result.use_nodes = True
    result.use_backface_culling = False
    tree = result.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = float(strength)
    emission.inputs["Color"].default_value = tuple(rgba[:4])
    texture_path = material.get("texture")
    if texture_path and Path(texture_path).is_file():
        try:
            image = bpy.data.images.load(str(texture_path), check_existing=True)
        except RuntimeError:
            image = None
        if image is not None:
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            node.interpolation = "Linear"
            tree.links.new(node.outputs["Color"], emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return result


def _load_objects(
    contract: dict[str, Any],
    corpus_root: Path,
    emission_strength: float,
    mode: str,
    shader: str = "emission-unlit",
    surface: dict[str, Any] | None = None,
) -> ObjectGroups:
    # Single entry point for building a scene's objects, so the appearance
    # contract is latched here rather than threaded through every material
    # helper below it.
    global _ACTIVE_SHADER, _LIT_SPECULAR, _LIT_ROUGHNESS
    _ACTIVE_SHADER = shader
    _LIT_SPECULAR = float(surface.get("specular", 0.0)) if surface else 0.0
    _LIT_ROUGHNESS = float(surface.get("roughness", 1.0)) if surface else 1.0
    result: ObjectGroups = {}
    surface_ids = (
        _scene_surface_ids(contract, corpus_root) if mode == "final" else {}
    )
    for row in contract["objects"]:
        appearance = row.get("appearance_source")
        if appearance and not Path(appearance["container_path"]).is_absolute():
            row = {**row, "appearance_source": {**appearance,
                "container_path": str(corpus_root / appearance["container_path"])}}
        label = int(row["instance_label"])
        if not 1 <= label <= 255:
            raise RuntimeError(f"instance label is outside uint8 range: {label}")
        object_id = str(row["object_id"])
        if mode == "final" and row["source_type"] == "real_object":
            try:
                result[object_id] = _load_appearance_object(
                    row, corpus_root, emission_strength
                )
                continue
            except RuntimeError as align_error:
                # The cached surface is a canonical form, not a signed-axis
                # permutation of the source, so the import-and-align search can
                # legitimately fail. Recover through the verified bake instead
                # of discarding the target.
                surface_id = surface_ids.get(object_id)
                receipt = (
                    _bake_appearance(row, surface_id, corpus_root)
                    if surface_id and row.get("appearance_source")
                    else None
                )
                if receipt is None:
                    raise
                print(
                    f"[comob-render] appearance fallback object={object_id} "
                    f"reason={str(align_error)[:120]}"
                )
                result[object_id] = _load_baked_object(
                    row, corpus_root, emission_strength, receipt
                )
                continue
        result[object_id] = _load_cache_object(row, corpus_root, emission_strength)
    return result


def _configure_color(scene: bpy.types.Scene, config: dict[str, Any]) -> None:
    appearance = config["appearance"]
    scene.render.film_transparent = bool(appearance["film_transparent"])
    scene.view_settings.view_transform = str(appearance["view_transform"])
    scene.view_settings.look = str(appearance["look"])
    scene.view_settings.exposure = float(appearance["exposure"])
    scene.view_settings.gamma = float(appearance["gamma"])
    scene.render.image_settings.file_format = "WEBP"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.quality = int(appearance["webp_quality"])
    world = bpy.data.worlds.new("transparent_world")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    background.inputs["Strength"].default_value = 0.0
    scene.world = world


def _lighting_mode(config: dict[str, Any]) -> str:
    """Which appearance contract this run renders under."""

    shader = str(config["appearance"].get("shader", "emission-unlit"))
    if shader not in {"emission-unlit", "uniform-lit", "backbone-random", "mixed"}:
        raise RuntimeError(f"unsupported appearance shader: {shader!r}")
    return shader


# Vertices of a regular icosahedron, normalized at use. Twelve directions is
# the smallest arrangement that is both isotropic and free of an axis-aligned
# bias, so no face of an axis-aligned primitive is systematically brighter.
_GOLDEN = (1.0 + 5.0**0.5) / 2.0
_LIGHT_DIRECTIONS = tuple(
    (x, y, z)
    for a, b in ((1.0, _GOLDEN),)
    for x, y, z in (
        (0.0, a, b), (0.0, a, -b), (0.0, -a, b), (0.0, -a, -b),
        (a, b, 0.0), (a, -b, 0.0), (-a, b, 0.0), (-a, -b, 0.0),
        (b, 0.0, a), (-b, 0.0, a), (b, 0.0, -a), (-b, 0.0, -a),
    )
)


def _configure_uniform_lighting(scene: bpy.types.Scene, config: dict[str, Any]) -> None:
    """Even world-space illumination for the shaded appearance contract.

    A perfectly uniform environment gives every surface point the same
    irradiance regardless of its normal, so an isotropic rig renders as flat as
    the unlit shader -- which is what the first version did. Form needs the
    incident light to vary with direction, so the twelve icosahedral suns are
    weighted towards a key direction: `elevation_bias` 0 keeps the old
    isotropic rig, 1 lights the object only from the key side.

    The rig is fixed in world space and fully deterministic: the same object
    renders with the same shading from every camera, which is the property the
    emission-unlit contract had and the reason not to attach lights to the view.
    Shadows stay off by default -- they would make one object's appearance
    depend on what happens to sit near it, and the occlusion signal is already
    carried exactly by the instance and amodal masks.
    """

    appearance = config["appearance"]
    lighting = appearance.get("lighting", {})
    sun_energy = float(lighting.get("sun_energy", 1.6))
    ambient = float(lighting.get("ambient_strength", 0.35))
    use_shadows = bool(lighting.get("shadows", False))

    world = bpy.data.worlds.new("uniform_world")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = ambient
    scene.world = world

    # Ambient occlusion is the one shape cue that survives an untextured
    # surface: it darkens creases and contacts from geometry alone, so a flat
    # colour object still reads as solid. It is also view-independent, which
    # the directional term is not, so it does not reintroduce the per-camera
    # appearance the unlit contract avoided. Distance is in render-world units
    # and the scene is normalised into a unit cube.
    occlusion = float(lighting.get("ambient_occlusion", 0.0))
    if occlusion > 0.0:
        scene.eevee.use_gtao = True
        scene.eevee.gtao_factor = occlusion
        scene.eevee.gtao_distance = float(lighting.get("ao_distance", 0.2))
        scene.eevee.use_gtao_bent_normals = True

    vectors = []
    for direction in _LIGHT_DIRECTIONS:
        vector = Vector(direction)
        vector.normalize()
        vectors.append(vector)
    key = Vector(lighting.get("key_direction", (0.35, -0.5, 1.0)))
    key.normalize()
    bias = float(lighting.get("elevation_bias", 0.0))
    # Cosine falloff from the key direction, renormalised so the total energy is
    # independent of the bias: changing the bias changes where the light comes
    # from, not how bright the render is.
    weights = [(1.0 - bias) + bias * max(v.dot(key), 0.0) for v in vectors]
    total = sum(weights) or 1.0
    for index, (vector, weight) in enumerate(zip(vectors, weights)):
        lamp = bpy.data.lights.new(f"uniform_sun_{index:02d}", type="SUN")
        lamp.energy = sun_energy * weight / total
        lamp.angle = 0.0
        lamp.use_shadow = use_shadows
        obj = bpy.data.objects.new(f"uniform_sun_{index:02d}", lamp)
        # A sun points down its own -Z; aim that at the origin from `vector`.
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = (-vector).to_track_quat("-Z", "Y")
        bpy.context.scene.collection.objects.link(obj)


def resolve_lighting_variant(
    config: dict[str, Any], scene_id: str, target_id: str
) -> dict[str, Any]:
    """Pick this target's lighting variant from the configured mix.

    Mixing rigs spreads the corpus over several illumination distributions
    instead of committing to one. The draw is per target rather than per view so
    a target's views stay under one rig -- except the backbone rig, which
    re-randomises per view by its own design.

    Deterministic: the draw is a sha256 of (run_seed, scene, target), never
    Python hash(), so a rerun reproduces the same assignment.
    """

    appearance = config["appearance"]
    mix = appearance.get("lighting_mix")
    if not mix:
        return {
            "shader": str(appearance.get("shader", "emission-unlit")),
            "lighting": appearance.get("lighting", {}),
        }
    weights = [max(float(entry.get("weight", 1.0)), 0.0) for entry in mix]
    total = sum(weights)
    if total <= 0.0:
        raise RuntimeError("lighting_mix weights sum to zero")
    digest = hashlib.sha256(
        f"lighting-mix-v1|{config['run_seed']}|{scene_id}|{target_id}".encode()
    ).digest()
    draw = int.from_bytes(digest[:8], "big") / float(1 << 64) * total
    cumulative = 0.0
    for entry, weight in zip(mix, weights):
        cumulative += weight
        if draw < cumulative:
            return entry
    return mix[-1]


def apply_lighting_variant(
    scene: bpy.types.Scene,
    config: dict[str, Any],
    variant: dict[str, Any],
    view: dict[str, Any] | None = None,
) -> None:
    """Install one variant's rig, replacing whatever was there before."""

    shader = str(variant.get("shader", "uniform-lit"))
    merged = dict(config)
    merged["appearance"] = dict(config["appearance"])
    merged["appearance"]["lighting"] = variant.get("lighting", {})
    if shader == "backbone-random":
        if view is None:
            return
        configure_backbone_lighting(scene, merged, view)
        return
    for obj in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(obj, do_unlink=True)
    _configure_uniform_lighting(scene, merged)


def lighting_seed(config: dict[str, Any], scene_id: str, target_id: str, view: int) -> int:
    """Deterministic per-view seed, never Python hash()."""
    digest = hashlib.sha256(
        f"backbone-lighting-v1|{config['run_seed']}|{scene_id}|{target_id}|{view}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF


def configure_backbone_lighting(
    scene: bpy.types.Scene, config: dict[str, Any], view: dict[str, Any]
) -> None:
    """Reproduce the Pixal3D backbone's per-view random point-light rig.

    Ported from data_toolkit/blender_script/render_cond.py::init_random_lighting
    so this corpus can be rendered under the same illumination distribution the
    backbone trains its conditional views on: 1-3 point lights on an
    upward-biased random direction with soft shadows, an energy budget split
    between the lights and the residual environment, and inverse-square
    compensation so distance does not change exposure.

    The backbone seeds this from global RNG state; here it is seeded from
    (run_seed, scene, target, view) so a rerun reproduces the same lighting
    exactly. That keeps the corpus deterministic without changing the
    distribution being sampled from.
    """

    for obj in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(obj, do_unlink=True)

    lighting = config["appearance"].get("lighting", {})
    total_strength = float(lighting.get("backbone_total_strength", 1.5))
    seed = int(view.get("lighting_seed", 0))
    rng = np.random.default_rng(seed)

    camera = np.asarray(view["camera_position_render"], dtype=np.float64)
    look = np.asarray(view["look_at_render"], dtype=np.float64)
    camera_dir = camera - look
    norm = float(np.linalg.norm(camera_dir))
    camera_dir = camera_dir / norm if norm > 1.0e-9 else np.asarray([0.0, 0.0, 1.0])

    for index in range(int(rng.integers(1, 4))):
        distance = 1.0 / rng.uniform(1.0 / 100.0, 1.0 / 10.0)
        direction = rng.standard_normal(3)
        direction[2] += 0.6
        direction = direction / np.linalg.norm(direction)
        alignment = float(np.dot(camera_dir, direction))
        toward_camera = max(alignment * 0.5 + 0.5, 0.0)
        max_energy = total_strength / (alignment * 0.45 + 0.55)
        strength = float(np.sqrt(rng.uniform(0.01, 1.0))) * max_energy
        total_strength -= toward_camera * strength

        lamp = bpy.data.lights.new(f"backbone_light_{index}", type="POINT")
        lamp.color = (1.0, 1.0, 1.0)
        lamp.energy = strength * distance**2 * 31.4
        lamp.shadow_soft_size = float(rng.uniform(0.1, 0.1 * distance))
        obj = bpy.data.objects.new(f"backbone_light_{index}", lamp)
        obj.location = tuple(direction * distance)
        scene.collection.objects.link(obj)

    world = scene.world or bpy.data.worlds.new("backbone_world")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        background.inputs["Strength"].default_value = max(total_strength, 0.0)
    scene.world = world


def _configure_cycles(scene: bpy.types.Scene, config: dict[str, Any]) -> str:
    render = config["rendering"]
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(render["cycles_samples"])
    scene.cycles.use_denoising = bool(render["cycles_use_denoising"])
    preferences = bpy.context.preferences.addons["cycles"].preferences
    chosen = None
    for device_type in ("OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = device_type
            preferences.get_devices()
        except Exception:
            continue
        usable = [device for device in preferences.devices if device.type == device_type]
        if usable:
            chosen = device_type
            break
    if chosen is None:
        raise RuntimeError("Cycles GPU unavailable; refusing CPU fallback")
    for device in preferences.devices:
        device.use = device.type == chosen
    scene.cycles.device = "GPU"
    return chosen


def _configure_prepass(scene: bpy.types.Scene, config: dict[str, Any]) -> str:
    resolution = int(config["camera_policy"]["candidate_preview_resolution"])
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = int(
        config["rendering"]["candidate_preview_samples"]
    )
    scene.view_settings.view_transform = "Raw"
    return "EEVEE_NEXT_VISIBLE_GPU"


def _configure_final(scene: bpy.types.Scene, config: dict[str, Any]) -> str:
    resolution = int(config["resolution"])
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    engine = str(config["rendering"]["blender_engine"])
    if engine == "BLENDER_EEVEE_NEXT":
        scene.render.engine = engine
        scene.eevee.taa_render_samples = int(config["rendering"]["cycles_samples"])
        return "EEVEE_NEXT_VISIBLE_GPU"
    if engine == "CYCLES":
        return _configure_cycles(scene, config)
    raise RuntimeError(f"unsupported renderer: {engine}")


def _camera(scene: bpy.types.Scene, config: dict[str, Any]) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("camera")
    policy = config["camera_policy"]
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.clip_start = float(policy["near_clip"])
    camera_data.clip_end = float(policy["far_clip"])
    camera = bpy.data.objects.new("camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def _set_camera(camera: bpy.types.Object, view: dict[str, Any]) -> None:
    camera.matrix_world = Matrix(view["cam2world"])
    camera.data.angle = math.radians(float(view["fov_degrees"]))


def _set_visibility(objects: ObjectGroups, only: str | None) -> None:
    for object_id, group in objects.items():
        for obj in group:
            obj.hide_render = only is not None and object_id != only


def _set_instance_materials(objects: ObjectGroups) -> None:
    materials: dict[int, bpy.types.Material] = {}
    for group in objects.values():
        for obj in group:
            label = int(obj.pass_index)
            material = materials.get(label)
            if material is None:
                material = _emission_material(
                    f"preview_instance_{label:03d}",
                    [float(label), float(label), float(label), 1.0],
                    1.0,
                )
                materials[label] = material
            obj.data.materials.clear()
            obj.data.materials.append(material)


def _configure_scalar_composite(scene: bpy.types.Scene, pass_name: str) -> None:
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    nodes.clear()
    render_layers = nodes.new("CompositorNodeRLayers")
    render_layers.layer = scene.view_layers[0].name
    source = None
    for socket in render_layers.outputs:
        if socket.identifier == pass_name or socket.name == pass_name:
            source = socket
            break
    if source is None:
        available = [(socket.name, socket.identifier) for socket in render_layers.outputs]
        raise RuntimeError(f"render pass {pass_name!r} is absent: {available}")
    combine = nodes.new("CompositorNodeCombineColor")
    combine.mode = "RGB"
    for channel in range(3):
        scene.node_tree.links.new(source, combine.inputs[channel])
    composite = nodes.new("CompositorNodeComposite")
    scene.node_tree.links.new(combine.outputs[0], composite.inputs["Image"])


def _render_scalar_exr(scene: bpy.types.Scene, pass_name: str, path: Path) -> None:
    _configure_scalar_composite(scene, pass_name)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.exr_codec = "ZIP"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _render_instance_material_exr(scene: bpy.types.Scene, path: Path) -> None:
    scene.use_nodes = False
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.exr_codec = "ZIP"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _configure_final_file_outputs(scene: bpy.types.Scene, output_dir: Path) -> None:
    scene.view_layers[0].use_pass_z = True
    scene.view_layers[0].use_pass_object_index = True
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    nodes.clear()
    render_layers = nodes.new("CompositorNodeRLayers")
    render_layers.layer = scene.view_layers[0].name

    composite = nodes.new("CompositorNodeComposite")
    scene.node_tree.links.new(render_layers.outputs["Image"], composite.inputs["Image"])

    depth_rgb = nodes.new("CompositorNodeCombineColor")
    depth_rgb.mode = "RGB"
    for channel in range(3):
        scene.node_tree.links.new(render_layers.outputs["Depth"], depth_rgb.inputs[channel])
    depth = nodes.new("CompositorNodeOutputFile")
    depth.base_path = str(output_dir)
    depth.format.file_format = "OPEN_EXR"
    depth.format.color_depth = "32"
    depth.format.color_mode = "RGB"
    depth.format.exr_codec = "ZIP"
    depth.file_slots[0].path = "depth_raw_"
    scene.node_tree.links.new(depth_rgb.outputs[0], depth.inputs[0])

    instance_rgb = nodes.new("CompositorNodeCombineColor")
    instance_rgb.mode = "RGB"
    for channel in range(3):
        scene.node_tree.links.new(
            render_layers.outputs["IndexOB"], instance_rgb.inputs[channel]
        )
    instance = nodes.new("CompositorNodeOutputFile")
    instance.base_path = str(output_dir)
    instance.format.file_format = "OPEN_EXR"
    instance.format.color_depth = "32"
    instance.format.color_mode = "RGB"
    instance.format.exr_codec = "ZIP"
    instance.file_slots[0].path = "instance_raw_"
    scene.node_tree.links.new(instance_rgb.outputs[0], instance.inputs[0])


def _render_prepass(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    objects: ObjectGroups,
    target_id: str,
    views: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_instance_materials(objects)
    # One-sample EEVEE produces one z-buffer winner per preview pixel. Object
    # labels are linear emission values, avoiding EEVEE's empty IndexOB pass.
    for view in views:
        index = int(view["candidate_index"])
        scene.frame_set(index)
        _set_camera(camera, view)
        _set_visibility(objects, None)
        _render_instance_material_exr(
            scene,
            output_dir / f"instance_{index:04d}.exr",
        )

    # Target-only alpha uses the exact same rasterizer and cameras.
    for view in views:
        index = int(view["candidate_index"])
        scene.frame_set(index)
        _set_camera(camera, view)
        _set_visibility(objects, target_id)
        scene.use_nodes = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.filepath = str(output_dir / f"amodal_{index:04d}.png")
        bpy.ops.render.render(write_still=True)


def _render_final(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    objects: ObjectGroups,
    target_id: str,
    views: list[dict[str, Any]],
    output_dir: Path,
    config: dict[str, Any],
) -> None:
    scene_dir = output_dir / "scene"
    target_dir = output_dir / "target"
    scene_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    _configure_final_file_outputs(scene, scene_dir)
    for view in views:
        index = int(view["view_index"])
        scene.frame_set(index)
        _set_camera(camera, view)
        _set_visibility(objects, None)
        scene.use_nodes = True
        scene.cycles.samples = int(config["rendering"]["cycles_samples"])
        scene.render.image_settings.file_format = "WEBP"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.filepath = str(scene_dir / f"rgb_{index:04d}.webp")
        bpy.ops.render.render(write_still=True)

        _set_visibility(objects, target_id)
        scene.use_nodes = False
        scene.cycles.samples = int(config["rendering"]["cycles_samples"])
        scene.render.image_settings.file_format = "WEBP"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.quality = int(
            config["appearance"]["webp_quality"]
        )
        scene.render.filepath = str(target_dir / f"rgb_{index:04d}.webp")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    args = _arguments()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    config = _load_json(args.config)
    contract = _load_json(args.scene_contract)
    views_root = _load_json(args.views_json)
    corpus_root = args.scene_contract.resolve().parents[3]
    shader = _lighting_mode(config)
    objects = _load_objects(
        contract,
        corpus_root,
        float(config["appearance"]["emission_strength"]),
        args.mode,
        shader,
        config["appearance"].get("surface"),
    )
    if args.target_id not in objects:
        raise RuntimeError(f"target object is absent from scene: {args.target_id}")
    scene = bpy.context.scene
    _configure_color(scene, config)
    if shader == "uniform-lit" and args.mode == "final":
        _configure_uniform_lighting(scene, config)
    camera = _camera(scene, config)
    if args.mode == "prepass":
        device = _configure_prepass(scene, config)
        views = views_root["candidates"]
        _render_prepass(scene, camera, objects, args.target_id, views, args.output_dir)
    else:
        device = _configure_final(scene, config)
        views = views_root["selected"]
        _render_final(
            scene,
            camera,
            objects,
            args.target_id,
            views,
            args.output_dir,
            config,
        )
    print(
        f"[comob-render] DONE mode={args.mode} target={args.target_id} "
        f"views={len(views)} device={device}"
    )


if __name__ == "__main__":
    main()
