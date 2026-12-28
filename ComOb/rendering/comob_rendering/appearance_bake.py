#!/usr/bin/env python3
"""Bake source appearance onto the cached canonical surface.

The composition cache stores a *canonical* surface, not the source mesh:
degenerate faces are dropped, only referenced vertices survive, the result is
centred on its own AABB, uniformly scaled to a maximum extent of 1, rounded onto
a 1e-9 grid, and that whole step repeats whenever gridding collapses another
face.  Searching for a signed axis permutation between a Blender import and that
surface therefore cannot work in general, and it is what rejected 12.8% of all
targets.

This module removes the search.  It decodes the source with **comob_v2's own
decoder** - the one v2 recorded for that item - canonicalizes with v2's own
routine through ``comob_v3.appearance``, and confirms the correspondence against
the recorded ``surface_id``.  Geometry then comes from the cache verbatim, and
only UVs and materials ride along through ``source_vertex_indices`` /
``source_face_indices``.

The attribute walk mirrors v2's decoder instance-for-instance and asserts that
its own vertex and face arrays equal v2's byte for byte, so a UV can never be
attached to the wrong vertex: either the arrays agree and the mapping is exact,
or the bake refuses and the caller falls back.

Runs in an environment that has comob_v2's decoder stack (trimesh + assimp_py +
dracox), which is neither trellis2 nor Blender - see ``--python`` in the CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any
import zipfile

import numpy as np


class AppearanceBakeError(RuntimeError):
    """Raised when the source cannot be tied to the cached canonical surface."""


_IMAGE_SUFFIXES = frozenset(
    {".bmp", ".dds", ".exr", ".hdr", ".jpeg", ".jpg", ".png", ".tga", ".tif", ".tiff", ".webp"}
)
# v2 routes .glb through its own trimesh-based GLB decoder and every other
# approved static suffix through assimp; .abc goes through Blender.
_ASSIMP_SUFFIXES = frozenset({".fbx", ".gltf", ".obj", ".blend", ".dae", ".stl", ".ply"})
_GRID_DENOMINATOR = 1_000_000_000


def _v2_modules():
    from comob_v2.assets.importer import (
        Y_UP_TO_Z_UP,
        compact_referenced_geometry,
        import_glb_path,
    )
    from comob_v2.assets.multiformat import import_alembic_path, import_assimp_path

    return {
        "Y_UP_TO_Z_UP": Y_UP_TO_Z_UP,
        "compact_referenced_geometry": compact_referenced_geometry,
        "import_glb_path": import_glb_path,
        "import_assimp_path": import_assimp_path,
        "import_alembic_path": import_alembic_path,
    }


def _canonicalizer():
    from comob_v3.appearance import canonicalize_source_mesh, matches_surface_id

    return canonicalize_source_mesh, matches_surface_id


# --------------------------------------------------------------------------
# source staging
# --------------------------------------------------------------------------


def stage_source(source: dict[str, Any], staging_root: Path) -> Path:
    """Materialize the appearance payload, keeping sibling textures reachable."""

    container = Path(source["container_path"])
    member = source.get("member_path")
    if member is None:
        return container
    with zipfile.ZipFile(container) as archive:
        names = set(archive.namelist())
        if member not in names:
            raise AppearanceBakeError(f"appearance archive member is absent: {member}")
        prefix = str(Path(member).parent)
        prefix = "" if prefix == "." else prefix + "/"
        total = 0
        selected = []
        for info in archive.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            suffix = Path(info.filename).suffix.lower()
            if info.filename != member and suffix not in (_IMAGE_SUFFIXES | {".bin", ".mtl"}):
                continue
            total += info.file_size
            if len(selected) >= 4096 or total > 2 * 1024**3:
                raise AppearanceBakeError("appearance dependency extraction exceeds cap")
            selected.append(info)
        for info in selected:
            destination = staging_root / info.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(info))
    return staging_root / member


# --------------------------------------------------------------------------
# attribute walks, mirroring comob_v2's decoders instance for instance
# --------------------------------------------------------------------------


def _glb_attributes(path: Path, v2: dict[str, Any]) -> dict[str, Any]:
    """Mirror ``comob_v2.assets.importer.import_glb_bytes`` and keep UVs."""

    import trimesh
    from comob_v2.assets.importer import _RUNTIME_NODE_SUFFIX

    loaded = trimesh.load(str(path), file_type="glb", force="scene", process=False)
    scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
    compact = v2["compact_referenced_geometry"]

    instances = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph.get(node_name)
        geometry = scene.geometry[geometry_name]
        if not isinstance(geometry, trimesh.Trimesh):
            continue
        vertices = np.asarray(geometry.vertices, dtype=np.float64)
        faces = np.asarray(geometry.faces, dtype=np.int64)
        referenced = np.unique(faces.reshape(-1)) if len(faces) else np.empty(0, dtype=np.int64)
        vertices, faces = compact(vertices, faces)
        if not len(faces):
            continue
        matrix = np.asarray(transform, dtype=np.float64)
        uv = _trimesh_uv(geometry, referenced, len(vertices))
        digest = hashlib.sha256(
            np.ascontiguousarray(vertices, dtype="<f8").tobytes(order="C")
            + np.ascontiguousarray(faces, dtype="<i8").tobytes(order="C")
        ).digest()
        instances.append(
            {
                "name": str(node_name),
                "digest": digest,
                "transform_bytes": np.ascontiguousarray(matrix, dtype="<f8").tobytes(order="C"),
                "vertices": vertices,
                "faces": faces,
                "matrix": matrix,
                "uv": uv,
                "material": _trimesh_material(geometry, path),
            }
        )
    if not instances:
        raise AppearanceBakeError("GLB scene contains no triangle geometry")

    suffix_bases = {
        match.group("base")
        for row in instances
        if (match := _RUNTIME_NODE_SUFFIX.fullmatch(row["name"])) is not None
    }
    counts: dict[str, int] = {}
    for row in instances:
        match = _RUNTIME_NODE_SUFFIX.fullmatch(row["name"])
        base = match.group("base") if match is not None else row["name"]
        if base in suffix_bases:
            counts[base] = counts.get(base, 0) + 1
    collisions = {base for base, count in counts.items() if count > 1}

    def order(row: dict[str, Any]):
        match = _RUNTIME_NODE_SUFFIX.fullmatch(row["name"])
        base = match.group("base") if match is not None else row["name"]
        if base in collisions:
            return base.encode("utf-8"), row["digest"], row["transform_bytes"]
        return row["name"].encode("utf-8"), b"", b""

    vertex_rows, face_rows, uv_rows, face_material = [], [], [], []
    materials: list[dict[str, Any]] = []
    offset = 0
    for row in sorted(instances, key=order):
        vertices, faces, matrix = row["vertices"], row["faces"], row["matrix"]
        homogeneous = np.concatenate((vertices, np.ones((len(vertices), 1))), axis=1)
        transformed = homogeneous @ matrix.T
        w = transformed[:, 3]
        transformed = transformed[:, :3] / w[:, None]
        transformed = transformed @ v2["Y_UP_TO_Z_UP"].T
        if np.linalg.det(matrix[:3, :3]) < 0.0:
            faces = faces[:, (0, 2, 1)]
        vertex_rows.append(np.ascontiguousarray(transformed))
        face_rows.append(np.ascontiguousarray(faces + offset))
        uv_rows.append(row["uv"])
        material_index = _intern_material(materials, row["material"])
        face_material.append(np.full(len(faces), material_index, dtype=np.int32))
        offset += len(vertices)
    return {
        "vertices": np.concatenate(vertex_rows, axis=0),
        "faces": np.concatenate(face_rows, axis=0),
        "uv": np.concatenate(uv_rows, axis=0),
        "face_material": np.concatenate(face_material, axis=0),
        "materials": materials,
    }


def _trimesh_uv(geometry: Any, referenced: np.ndarray, count: int) -> np.ndarray:
    visual = getattr(geometry, "visual", None)
    uv = getattr(visual, "uv", None) if visual is not None else None
    if uv is None or not len(uv):
        return np.zeros((count, 2), dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    if len(referenced) and referenced.max() < len(uv):
        uv = uv[referenced]
    if len(uv) != count:
        return np.zeros((count, 2), dtype=np.float64)
    return np.ascontiguousarray(uv)


def _trimesh_material(geometry: Any, source_path: Path) -> dict[str, Any]:
    visual = getattr(geometry, "visual", None)
    material = getattr(visual, "material", None) if visual is not None else None
    base = [0.8, 0.8, 0.8, 1.0]
    image = None
    if material is not None:
        for attribute in ("baseColorFactor", "diffuse"):
            value = getattr(material, attribute, None)
            if value is not None and len(value) >= 3:
                value = np.asarray(value, dtype=np.float64).ravel()
                if value.max() > 1.0:
                    value = value / 255.0
                base = [float(value[i]) if i < len(value) else 1.0 for i in range(4)]
                break
        for attribute in ("baseColorTexture", "image"):
            candidate = getattr(material, attribute, None)
            if candidate is not None:
                image = candidate
                break
    return {"base_color": base, "image": image, "source": str(source_path)}


def _assimp_attributes(path: Path, v2: dict[str, Any]) -> dict[str, Any]:
    """Mirror ``comob_v2.assets.multiformat.import_assimp_path`` and keep UVs."""

    import assimp_py

    flags = (
        assimp_py.Process_Triangulate
        | assimp_py.Process_ValidateDataStructure
        | assimp_py.Process_SortByPType
    )
    scene = assimp_py.import_file(str(path), flags)
    vertex_rows, face_rows, uv_rows, face_material = [], [], [], []
    materials: list[dict[str, Any]] = []
    state = {"offset": 0}

    def visit(node: Any, parent: np.ndarray) -> None:
        local = np.asarray(node.transformation, dtype=np.float64)
        world = parent @ local
        for mesh_index in tuple(int(value) for value in node.mesh_indices):
            mesh = scene.meshes[mesh_index]
            vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape((-1, 3))
            faces = np.asarray(mesh.indices, dtype=np.int64).reshape((-1, 3))
            if not len(faces):
                continue
            uv = _assimp_uv(mesh, len(vertices))
            rotation = world[:3, :3]
            translation = world[:3, 3]
            transformed = (vertices @ rotation.T + translation) @ v2["Y_UP_TO_Z_UP"].T
            if np.linalg.det(rotation) < 0.0:
                faces = faces[:, (0, 2, 1)]
            vertex_rows.append(np.ascontiguousarray(transformed))
            face_rows.append(np.ascontiguousarray(faces + state["offset"]))
            uv_rows.append(uv)
            index = _intern_material(
                materials, _assimp_material(scene, mesh, path)
            )
            face_material.append(np.full(len(faces), index, dtype=np.int32))
            state["offset"] += len(vertices)
        for child in node.children:
            visit(child, world)

    visit(scene.root_node, np.eye(4, dtype=np.float64))
    if not vertex_rows:
        raise AppearanceBakeError("Assimp scene contains no triangle geometry")
    return {
        "vertices": np.concatenate(vertex_rows, axis=0),
        "faces": np.concatenate(face_rows, axis=0),
        "uv": np.concatenate(uv_rows, axis=0),
        "face_material": np.concatenate(face_material, axis=0),
        "materials": materials,
    }


def _assimp_uv(mesh: Any, count: int) -> np.ndarray:
    coords = getattr(mesh, "texcoords", None)
    if not coords:
        return np.zeros((count, 2), dtype=np.float64)
    channel = coords[0]
    if channel is None or not len(channel):
        return np.zeros((count, 2), dtype=np.float64)
    uv = np.asarray(channel, dtype=np.float64)
    uv = uv.reshape((len(uv), -1))[:, :2] if uv.ndim > 1 else uv.reshape((-1, 2))
    if len(uv) != count:
        return np.zeros((count, 2), dtype=np.float64)
    return np.ascontiguousarray(uv)


def _assimp_material(scene: Any, mesh: Any, source_path: Path) -> dict[str, Any]:
    base = [0.8, 0.8, 0.8, 1.0]
    image = None
    try:
        material = scene.materials[int(mesh.material_index)]
    except (AttributeError, IndexError, TypeError, ValueError):
        return {"base_color": base, "image": None, "source": str(source_path)}
    colour = material.get("COLOR_DIFFUSE") if hasattr(material, "get") else None
    if colour is not None and len(colour) >= 3:
        base = [float(colour[i]) if i < len(colour) else 1.0 for i in range(4)]
    textures = material.get("TEXTURES") if hasattr(material, "get") else None
    if isinstance(textures, dict):
        import assimp_py

        for kind in (assimp_py.TextureType_DIFFUSE, assimp_py.TextureType_BASE_COLOR
                     if hasattr(assimp_py, "TextureType_BASE_COLOR") else assimp_py.TextureType_DIFFUSE):
            entries = textures.get(kind)
            if entries:
                image = str(entries[0])
                break
    return {"base_color": base, "image": image, "source": str(source_path)}


def _recover_vertex_map(
    vertices: np.ndarray, source_faces: np.ndarray, surface: Any
) -> np.ndarray:
    """Recover canonical vertex -> source vertex without re-deriving the rules.

    Canonicalization is a uniform scale plus a translation taken from the
    retained vertices' AABB, so the retained set is the fixed point of "keep the
    source vertices that land on a canonical point". Iterating from the
    face-referenced set converges in a couple of rounds, and the result is
    accepted only when every canonical vertex is matched exactly.
    """

    canonical = np.rint(
        np.asarray(surface.vertices, dtype=np.float64) * _GRID_DENOMINATOR
    ).astype(np.int64)
    target = {tuple(int(v) for v in row): index for index, row in enumerate(canonical)}
    # Start from the vertices of triangles that carry area: unreferenced padding
    # rows and zero-area triangles would otherwise distort the very AABB we are
    # solving for, which is exactly why the pipeline drops them first.
    source_faces = np.asarray(source_faces, dtype=np.int64)
    if len(source_faces):
        distinct = (
            (source_faces[:, 0] != source_faces[:, 1])
            & (source_faces[:, 0] != source_faces[:, 2])
            & (source_faces[:, 1] != source_faces[:, 2])
        )
        candidate = source_faces[distinct]
        if len(candidate):
            edge_a = vertices[candidate[:, 1]] - vertices[candidate[:, 0]]
            edge_b = vertices[candidate[:, 2]] - vertices[candidate[:, 0]]
            area = np.linalg.norm(np.cross(edge_a, edge_b), axis=1)
            candidate = candidate[area > 0.0]
        keep = (
            np.unique(candidate.reshape(-1))
            if len(candidate)
            else np.unique(source_faces.reshape(-1))
        )
    else:
        keep = np.arange(len(vertices), dtype=np.int64)
    for _ in range(8):
        subset = vertices[keep]
        minimum = subset.min(axis=0)
        maximum = subset.max(axis=0)
        centre = (minimum + maximum) * 0.5
        extent = float(np.max(maximum - minimum))
        if not np.isfinite(extent) or extent <= 0.0:
            raise AppearanceBakeError("cannot recover the canonical attribute map")
        grid = np.rint((vertices - centre) * (_GRID_DENOMINATOR / extent)).astype(np.int64)
        mapping = np.full(len(canonical), -1, dtype=np.int64)
        matched = []
        for index in keep:
            slot = target.get(tuple(int(v) for v in grid[index]))
            if slot is not None:
                matched.append(index)
                if mapping[slot] < 0:
                    mapping[slot] = index
        if np.all(mapping >= 0):
            return mapping
        if not matched or len(matched) == len(keep):
            break
        keep = np.asarray(matched, dtype=np.int64)
    raise AppearanceBakeError("canonical vertex attribute map is unavailable")


def _intern_material(materials: list[dict[str, Any]], material: dict[str, Any]) -> int:
    key = (tuple(material["base_color"]), _image_key(material.get("image")))
    for index, existing in enumerate(materials):
        if (tuple(existing["base_color"]), _image_key(existing.get("image"))) == key:
            return index
    materials.append(material)
    return len(materials) - 1


def _image_key(image: Any) -> str:
    if image is None:
        return ""
    if isinstance(image, str):
        return image
    return f"{type(image).__name__}:{getattr(image, 'size', None)}"


# --------------------------------------------------------------------------
# bake
# --------------------------------------------------------------------------


def bake_appearance(
    *,
    source: dict[str, Any],
    surface_id: str,
    cache_path: Path,
    cache_vertices_key: str,
    output_path: Path,
    texture_dir: Path,
) -> dict[str, Any]:
    """Attach source UVs/materials to the cached canonical surface.

    Returns a receipt.  Raises :class:`AppearanceBakeError` when the decode does
    not reproduce the recorded ``surface_id``; the caller then falls back to the
    legacy import-and-align path instead of publishing a wrong mapping.
    """

    v2 = _v2_modules()
    canonicalize_source_mesh, matches_surface_id = _canonicalizer()
    route = str(source.get("route_suffix") or "").lower()
    staging = Path(tempfile.mkdtemp(prefix="comob-bake-"))
    try:
        path = stage_source(source, staging)
        if route == ".glb":
            imported = v2["import_glb_path"](path)
            attributes = _glb_attributes(path, v2)
        elif route in _ASSIMP_SUFFIXES:
            imported = v2["import_assimp_path"](path)
            attributes = _assimp_attributes(path, v2)
        else:
            raise AppearanceBakeError(f"no attribute walk for route {route!r}")

        # The walk must reproduce v2's arrays exactly; otherwise a UV could be
        # attached to the wrong vertex.
        if not np.array_equal(
            np.asarray(imported.vertices, dtype=np.float64), attributes["vertices"]
        ) or not np.array_equal(
            np.asarray(imported.faces, dtype=np.int64), attributes["faces"]
        ):
            raise AppearanceBakeError("attribute walk diverged from the v2 decoder")

        surface = canonicalize_source_mesh(imported.vertices, imported.faces)
        if not matches_surface_id(surface, surface_id):
            raise AppearanceBakeError(
                f"canonical surface does not match the recorded surface_id {surface_id}"
            )
        vertex_map = np.asarray(surface.source_vertex_indices, dtype=np.int64)
        face_map = np.asarray(surface.source_face_indices, dtype=np.int64)
        if len(vertex_map) != len(surface.vertices) or np.any(vertex_map < 0):
            # The API withholds the map whenever zero-area faces were dropped.
            # Recover it from the canonical output itself rather than
            # re-deriving the pipeline's degeneracy rules.
            vertex_map = _recover_vertex_map(
                np.asarray(imported.vertices, dtype=np.float64),
                np.asarray(imported.faces, dtype=np.int64),
                surface,
            )

        with np.load(cache_path, allow_pickle=False) as payload:
            cache_int = np.asarray(payload[cache_vertices_key], dtype=np.int64)
        canonical_int = np.rint(
            np.asarray(surface.vertices, dtype=np.float64) * _GRID_DENOMINATOR
        ).astype(np.int64)
        if canonical_int.shape != cache_int.shape or not np.array_equal(
            canonical_int, cache_int
        ):
            raise AppearanceBakeError(
                "canonical vertices differ from the cached surface array order"
            )

        uv = np.asarray(attributes["uv"], dtype=np.float32)[vertex_map]
        faces = np.asarray(surface.faces, dtype=np.int64)
        if len(face_map) == len(faces) and np.all(face_map >= 0):
            face_material = np.asarray(attributes["face_material"], dtype=np.int32)[face_map]
        else:
            face_material = np.zeros(len(faces), dtype=np.int32)

        materials = _export_materials(attributes["materials"], texture_dir, surface_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}.npz")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                uv=uv,
                face_material=face_material,
                faces=faces.astype(np.int32),
            )
        temporary.replace(output_path)
        return {
            "schema": "comob-appearance-bake-v1",
            "complete": True,
            "surface_id": surface_id,
            "route_suffix": route,
            "canonical_vertices": int(len(surface.vertices)),
            "canonical_faces": int(len(faces)),
            "materials": materials,
            "uv_present": bool(np.any(uv)),
            "sidecar": str(output_path),
        }
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _export_materials(
    materials: list[dict[str, Any]], texture_dir: Path, surface_id: str
) -> list[dict[str, Any]]:
    """Write referenced textures next to the sidecar and describe each slot."""

    exported = []
    for index, material in enumerate(materials):
        record = {"index": index, "base_color": material["base_color"], "texture": None}
        image = material.get("image")
        if image is not None:
            try:
                texture_dir.mkdir(parents=True, exist_ok=True)
                destination = texture_dir / f"{surface_id}-{index:03d}.png"
                if isinstance(image, str):
                    candidate = Path(material["source"]).parent / image
                    if candidate.is_file():
                        shutil.copyfile(candidate, destination)
                        record["texture"] = str(destination)
                else:
                    image.save(destination)
                    record["texture"] = str(destination)
            except Exception:  # noqa: BLE001 - a texture is never fatal
                record["texture"] = None
        exported.append(record)
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="JSON bake request")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    try:
        receipt = bake_appearance(
            source=request["appearance_source"],
            surface_id=request["surface_id"],
            cache_path=Path(request["cache_path"]),
            cache_vertices_key=request["cache_vertices_key"],
            output_path=Path(request["output_path"]),
            texture_dir=Path(request["texture_dir"]),
        )
    except Exception as exc:  # noqa: BLE001 - the caller falls back on any failure
        receipt = {
            "schema": "comob-appearance-bake-v1",
            "complete": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt.get("complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
