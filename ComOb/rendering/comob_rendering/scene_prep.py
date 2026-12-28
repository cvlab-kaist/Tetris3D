"""COMOB source reconstruction and compact renderer-contract preparation."""

from __future__ import annotations

import hashlib
import json
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from comob_v2.pipeline import composition_cache
from tools.export_scene_glbs import reconstruct_primitive, rotation_matrix_wxyz

from .camera_policy import sample_target_candidates


class ScenePreparationError(ValueError):
    """Raised when a source scene cannot satisfy the render contract."""


@lru_cache(maxsize=4096)
def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_array_hash(vertices: np.ndarray, faces: np.ndarray) -> str:
    digest = hashlib.sha256(b"comob-mesh-arrays-v1\0")
    for value, dtype in ((vertices, "<f8"), (faces, "<i8")):
        array = np.ascontiguousarray(value, dtype=dtype)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _iter_scene_paths(run_root: Path) -> Iterable[Path]:
    scenes_root = run_root / "scenes"
    if not scenes_root.is_dir():
        raise FileNotFoundError(f"source scenes root not found: {scenes_root}")
    for object_dir in sorted(scenes_root.glob("object-*"), key=lambda path: path.name):
        if not object_dir.is_dir():
            continue
        for interaction_dir in sorted(object_dir.iterdir(), key=lambda path: path.name):
            if not interaction_dir.is_dir():
                continue
            yield from sorted(interaction_dir.glob("sample-*.json"), key=lambda path: path.name)


def select_random_scene_paths(
    run_root: Path, *, count: int, seed: int, on_progress: Any = None
) -> tuple[list[Path], int]:
    """Uniform reservoir sample over the stable source traversal order.

    ``on_progress`` is called with the running scene count. Walking a
    400k-scene source tree takes minutes with nothing else to show, so the
    caller can surface that instead of appearing to hang.
    """

    if count < 1:
        raise ScenePreparationError("scene count must be positive")
    rng = random.Random(seed)
    selected: list[Path] = []
    total = 0
    for path in _iter_scene_paths(run_root):
        total += 1
        if on_progress is not None and total % 5000 == 0:
            on_progress(total)
        if len(selected) < count:
            selected.append(path)
            continue
        replacement = rng.randrange(total)
        if replacement < count:
            selected[replacement] = path
    if total < count:
        raise ScenePreparationError(f"source has only {total} scenes, requested {count}")
    selected.sort(key=lambda path: str(path.relative_to(run_root)))
    return selected, total


@lru_cache(maxsize=4)
def _cached_materialized_arrays(
    cache_root: Path, *, item_id: str, asset_id: str, surface_id: str
):
    """Decompress one composition-cache entry at most once per worker run.

    The cache NPZ is zip-compressed and costs ~161 ms to open cold (median
    0.15 MiB but up to 29 MiB). Scenes are dispatched one object at a time and
    an object contributes about five scenes, all sharing this one entry, so a
    tiny cache turns four of every five decompressions into a hit. The cap is
    deliberately small because a single entry can hold millions of triangles.
    """

    return composition_cache.load_cached_materialized_arrays(
        cache_root, item_id=item_id, asset_id=asset_id, surface_id=surface_id
    )


def _entity_local_mesh(
    entity: dict[str, Any], *, cache_root: Path, interaction: str
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    kind = entity.get("kind")
    if kind == "real_object":
        arrays = _cached_materialized_arrays(
            cache_root,
            item_id=entity["item_id"],
            asset_id=entity["asset_id"],
            surface_id=entity["surface_id"],
        )
        if arrays is None:
            raise FileNotFoundError(f'cache entry not found: {entity["item_id"]}')
        cache_path = composition_cache.cache_entry_path(cache_root, entity["item_id"])
        cache_path = cache_path.resolve()
        cache_root_resolved = cache_root.resolve()
        try:
            resolver_relative_path = cache_path.relative_to(cache_root_resolved)
        except ValueError as exc:
            raise ScenePreparationError(
                f"composition cache escaped resolver root: {cache_path}"
            ) from exc
        vertices = np.ascontiguousarray(arrays.surface_vertices, dtype=np.float64)
        faces = np.ascontiguousarray(arrays.surface_faces, dtype=np.int64)
        geometry = {
            "kind": "comob-v2-composition-cache",
            "path": str(cache_path),
            "sha256": _sha256_file(cache_path),
            "resolver_root_key": "source_cache_root",
            "resolver_relative_path": resolver_relative_path.as_posix(),
            "vertices_key": "surface_vertices_int",
            "faces_key": "surface_faces",
            "vertices_grid_denominator": 1_000_000_000,
            "item_id": entity["item_id"],
            "asset_id": entity["asset_id"],
            "surface_id": entity["surface_id"],
        }
        return vertices, faces, geometry
    if kind == "primitive":
        primitive = entity["primitive"]
        mesh = reconstruct_primitive(
            primitive["kind"], primitive["parameters"], interaction
        )
        vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
        expected = np.asarray(
            (primitive["bounds"]["minimum"], primitive["bounds"]["maximum"]),
            dtype=np.float64,
        )
        error = float(np.max(np.abs(np.asarray(mesh.bounds) - expected)))
        if error > 2.0e-6:
            raise ScenePreparationError(
                f'{entity["object_id"]} primitive reconstruction error {error:.9g}'
            )
        return vertices, faces, {
            "kind": "content-addressed-primitive-npz",
            "primitive_kind": primitive["kind"],
            "parameters": primitive["parameters"],
            "array_sha256": _canonical_array_hash(vertices, faces),
        }
    raise ScenePreparationError(f"unsupported object kind: {kind!r}")


def _pose_affine(entity: dict[str, Any]) -> np.ndarray:
    scale = float(entity["scale_m"]) if entity["kind"] == "real_object" else 1.0
    rotation = rotation_matrix_wxyz(entity["quaternion_wxyz"])
    translation = np.asarray(entity["position_xyz_m"], dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0.0 or not np.isfinite(translation).all():
        raise ScenePreparationError("object pose is invalid")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation * scale
    result[:3, 3] = translation
    return result


def _transform(vertices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return vertices @ affine[:3, :3].T + affine[:3, 3]


def _normalization(bounds: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    minimum, maximum = bounds
    extent = maximum - minimum
    longest = float(np.max(extent))
    if not np.isfinite(bounds).all() or longest <= 0.0:
        raise ScenePreparationError("scene union bounds are degenerate")
    center = (minimum + maximum) / 2.0
    scale = 1.0 / longest
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] *= scale
    affine[:3, 3] = -scale * center
    render_bounds = _transform(bounds, affine)
    return affine, {
        "convention": "3dfront-longest-aabb-extent-unit-centered-v1",
        "source_bounds": bounds.tolist(),
        "source_center": center.tolist(),
        "source_extent": extent.tolist(),
        "uniform_scale": scale,
        "source_to_render_world": affine.tolist(),
        "render_world_to_source": np.linalg.inv(affine).tolist(),
        "render_bounds": render_bounds.tolist(),
        "target_unit_cube": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        "padding": 0.0,
        "preserve_ground_z": False,
    }


def _color_srgb(identity: str, *, primitive: bool) -> list[float]:
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    hue = int.from_bytes(digest[:2], "little") / 65535.0
    saturation = 0.45 if primitive else 0.58
    value = 0.62 if primitive else 0.72
    import colorsys

    return [float(x) for x in colorsys.hsv_to_rgb(hue, saturation, value)] + [1.0]


def prepare_scene_contract(
    scene_path: Path,
    *,
    run_root: Path,
    cache_root: Path,
    corpus_root: Path,
    dataset_name: str,
    camera_policy: dict[str, Any],
    run_seed: int,
    appearance_sources: dict[str, dict[str, object]],
    preparation_identity_sha256: str | None = None,
) -> dict[str, Any]:
    """Materialize one compact scene contract and target camera candidate stream."""

    record = json.loads(scene_path.read_text(encoding="utf-8"))
    if record.get("schema") not in {"comob-v3-pilot-scene-v1", "comob-generator-scene-v1"}:
        raise ScenePreparationError(f'unsupported source schema: {record.get("schema")}')
    scene_id = str(record["scene_id"])
    if not scene_id.startswith(("v3_", "comob_")) or any(c in scene_id for c in ("/", "\\", "\0")) or ".." in scene_id:
        raise ScenePreparationError(f"unsafe scene id: {scene_id!r}")

    local_rows: list[dict[str, Any]] = []
    source_world_vertices: list[np.ndarray] = []
    primitive_payloads: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for entity in record["objects"]:
        object_id = str(entity["object_id"])
        if "/" in object_id or "\0" in object_id:
            raise ScenePreparationError(f"unsafe object id: {object_id!r}")
        vertices, faces, geometry = _entity_local_mesh(
            entity, cache_root=Path(entity.get("cache_root", cache_root)), interaction=record["interaction"]
        )
        pose = _pose_affine(entity)
        world_vertices = _transform(vertices, pose)
        source_world_vertices.append(world_vertices)
        if geometry["kind"] == "content-addressed-primitive-npz":
            primitive_payloads[geometry["array_sha256"]] = (vertices, faces)
        local_rows.append(
            {
                "entity": entity,
                "vertices": vertices,
                "faces": faces,
                "geometry": geometry,
                "pose": pose,
                "source_world_vertices": world_vertices,
            }
        )
    if not local_rows:
        raise ScenePreparationError("scene has no objects")
    union = np.concatenate(source_world_vertices, axis=0)
    source_bounds = np.asarray((union.min(axis=0), union.max(axis=0)), dtype=np.float64)
    source_to_render, normalization = _normalization(source_bounds)
    floor_source = float(source_bounds[0, 2])
    floor_render = float(_transform(np.asarray([[0.0, 0.0, floor_source]]), source_to_render)[0, 2])

    for digest, (vertices, faces) in primitive_payloads.items():
        relative = Path("mesh_store") / "primitives" / f"{digest}.npz"
        destination = corpus_root / relative
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}.npz")
            # Uncompressed: these primitive payloads average 1.6 KB, so zlib
            # only adds write latency on the hot path.
            np.savez(
                temporary,
                vertices=np.ascontiguousarray(vertices, dtype="<f8"),
                faces=np.ascontiguousarray(faces, dtype="<i8"),
            )
            temporary.replace(destination)

    objects: list[dict[str, Any]] = []
    targets: list[str] = []
    target_bounds: dict[str, np.ndarray] = {}
    for label, row in enumerate(local_rows, start=1):
        entity = row["entity"]
        object_id = str(entity["object_id"])
        role = "target" if entity["kind"] == "real_object" else "context-only"
        if role == "target":
            targets.append(object_id)
        render_affine = source_to_render @ row["pose"]
        render_vertices = _transform(row["vertices"], render_affine)
        if role == "target":
            target_bounds[object_id] = np.asarray(
                (render_vertices.min(axis=0), render_vertices.max(axis=0)),
                dtype=np.float64,
            )
        geometry = dict(row["geometry"])
        if geometry["kind"] == "content-addressed-primitive-npz":
            geometry["path"] = str(
                Path("mesh_store") / "primitives" / f'{geometry["array_sha256"]}.npz'
            )
        objects.append(
            {
                "object_id": object_id,
                "source_type": entity["kind"],
                "role": role,
                "instance_label": label,
                "geometry": geometry,
                "source_local_to_source_world": row["pose"].tolist(),
                "source_local_to_render_world": render_affine.tolist(),
                "source_world_bounds": [
                    row["source_world_vertices"].min(axis=0).tolist(),
                    row["source_world_vertices"].max(axis=0).tolist(),
                ],
                "render_world_bounds": [
                    render_vertices.min(axis=0).tolist(),
                    render_vertices.max(axis=0).tolist(),
                ],
                "mesh_array_sha256": _canonical_array_hash(row["vertices"], row["faces"]),
                "color_srgb": _color_srgb(
                    entity.get("asset_id", object_id),
                    primitive=entity["kind"] == "primitive",
                ),
                "appearance_source": (
                    appearance_sources[entity["item_id"]]
                    if entity["kind"] == "real_object"
                    else None
                ),
            }
        )
    if not targets:
        raise ScenePreparationError("scene has no real target object")

    scene_dir = corpus_root / "rendering" / dataset_name / scene_id
    source_json_sha = _sha256_file(scene_path)
    scene_contract = {
        "schema": "comob-compact-render-scene-v1",
        "preparation_identity_sha256": preparation_identity_sha256,
        "scene_id": scene_id,
        "source_json": str(scene_path.resolve()),
        "source_json_relative_to_run": str(scene_path.relative_to(run_root)),
        "source_json_sha256": source_json_sha,
        "interaction": record["interaction"],
        "object_rank": record.get("object_rank"),
        "sample_index": record.get("sample_index", record.get("requested_sample_index")),
        "world_convention": "source/render world are Z-up; render world is normalized",
        "geometry_resolver_contract": {
            "policy_version": "content-hash-external-root-v1",
            "real_object_root_key": "source_cache_root",
            "real_object_path": "resolver_root / resolver_relative_path",
            "real_object_file_identity": "geometry.sha256",
            "logical_mesh_identity": "object.mesh_array_sha256",
            "primitive_path": "corpus-root-relative content-addressed NPZ",
            "self_contained": False,
        },
        "normalization": normalization,
        "objects_rendered": [row["object_id"] for row in objects],
        "target_object_ids": targets,
        "objects": objects,
    }
    floor_contract = {
        "schema": "comob-virtual-floor-v1",
        "preparation_identity_sha256": preparation_identity_sha256,
        "scene_id": scene_id,
        "derivation": "minimum-z-over-all-materialized-real-and-primitive-vertices",
        "floor_value_source": floor_source,
        "floor_value_render": floor_render,
        "is_object": False,
        "instance_label": None,
        "r16_below_rule": "grid-node-center-world-z < floor_value_render",
        "r16_surface_band": "cell-aabb-intersects-plane-exact_depth_floor_v1",
        "surface_normal_render": [0.0, 0.0, 1.0],
        "slat_nearest_surface": "analytic-infinite-plane",
        "normalization_identity": normalization["source_to_render_world"],
    }
    _write_json(scene_dir / "mesh_instances.json", scene_contract)
    _write_json(scene_dir / "virtual_floor.json", floor_contract)

    target_receipts: list[dict[str, Any]] = []
    framing = {}
    if camera_policy.get("framing_scope") == "complete_scene":
        boxes = np.asarray([row["render_world_bounds"] for row in objects])
        framing["framing_bounds_render"] = np.asarray([boxes[:, 0].min(0), boxes[:, 1].max(0)])
    for target_id in targets:
        candidates = sample_target_candidates(
            scene_id=scene_id,
            target_id=target_id,
            target_bounds_render=target_bounds[target_id],
            floor_value_render=floor_render,
            policy=camera_policy,
            run_seed=run_seed,
            **framing,
        )
        candidates["preparation_identity_sha256"] = preparation_identity_sha256
        target_dir = scene_dir / "targets" / target_id
        _write_json(target_dir / "candidates.json", candidates)
        target_receipts.append(
            {
                "target_object_id": target_id,
                "candidate_count": candidates["candidate_count"],
                "candidate_seed": candidates["seed"],
                "candidate_path": str(
                    (target_dir / "candidates.json").relative_to(corpus_root)
                ),
            }
        )
    receipt = {
        "schema": "comob-scene-prepare-receipt-v2",
        "preparation_identity_sha256": preparation_identity_sha256,
        "scene_id": scene_id,
        "source_json_sha256": source_json_sha,
        "object_count": len(objects),
        "target_count": len(targets),
        "primitive_context_count": len(objects) - len(targets),
        "floor_value_source": floor_source,
        "floor_value_render": floor_render,
        "normalization_scale": normalization["uniform_scale"],
        "targets": target_receipts,
    }
    _write_json(scene_dir / "prepare_receipt.json", receipt)
    return receipt
