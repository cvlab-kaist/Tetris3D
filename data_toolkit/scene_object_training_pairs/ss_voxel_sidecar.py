"""Voxelize R16-local GLB pairs into a cached 64^3 sparse-structure corpus."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.storage_guard import ensure_min_free_space

from .mesh_sidecar import sha256_file


SS_VOXEL_RUN_SCHEMA = "3dfront-camera-r16-ss-voxel-sidecar-run-v1"
SS_VOXEL_ROOM_SCHEMA = "3dfront-camera-r16-ss-voxel-sidecar-room-v1"
SS_VOXEL_OBJECT_SCHEMA = "3dfront-camera-r16-ss-voxel-sidecar-object-v1"
SS_VOXEL_ARRAY_RUN_SCHEMA = "pixal3d-r16-array-ss-voxel-sidecar-run-v1"
SS_VOXEL_ARRAY_ROOM_SCHEMA = "pixal3d-r16-array-ss-voxel-sidecar-room-v1"
SS_VOXEL_ARRAY_OBJECT_SCHEMA = "pixal3d-r16-array-ss-voxel-sidecar-object-v1"
SOURCE_GLB_RUN_SCHEMA = "3dfront-camera-r16-mesh-glb-sidecar-run-v1"

OCCUPANCY_RESOLUTION = 64
VOXEL_AABB = ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
VERTEX_RANGE_EPSILON = 1e-4
MIN_FREE_SPACE_GIB = 20.0
PAIR_OUTPUT_BOUND_BYTES = 16 * 1024


class SsVoxelSidecarError(RuntimeError):
    """Stable failure for inventory, voxelization, or resume drift."""


@dataclass(frozen=True)
class SsVoxelInventory:
    glb_root: Path
    room_ids: tuple[str, ...]
    source_run_identity_sha256: str
    object_count: int
    pair_count: int


@dataclass(frozen=True)
class SsVoxelRoomResult:
    scene_id: str
    object_count: int
    pair_count: int
    skipped_pair_count: int
    elapsed_seconds: float
    status: str


def read_sidecar_json(path: Path, *, error: type[RuntimeError]) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error(f"cannot read JSON: {path}") from exc
    if not isinstance(value, dict):
        raise error(f"JSON root must be an object: {path}")
    return value


def write_bytes_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    write_bytes_new(path, canonical_json_bytes(dict(value)) + b"\n")


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = canonical_json_bytes(dict(value)) + b"\n"
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prepare_sidecar_root(
    output_root: Path,
    identity: Mapping[str, Any],
    *,
    error: type[RuntimeError],
) -> None:
    """Create the root and pin (or verify) its immutable run identity."""
    if output_root.is_symlink():
        raise error("sidecar root cannot be a symlink")
    output_root.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(dict(identity)) + b"\n"
    identity_path = output_root / "run_identity.json"

    def verify_existing_identity() -> None:
        deadline = time.monotonic() + 5.0
        while True:
            actual = identity_path.read_bytes()
            if actual == payload:
                return
            if len(actual) < len(payload) and time.monotonic() < deadline:
                time.sleep(0.01)
                continue
            raise error("sidecar root has another run identity")

    if identity_path.exists():
        verify_existing_identity()
    else:
        try:
            write_bytes_new(identity_path, payload)
        except FileExistsError:
            verify_existing_identity()


def _read_json(path: Path) -> dict[str, Any]:
    return read_sidecar_json(path, error=SsVoxelSidecarError)


def build_ss_voxel_inventory(
    glb_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
) -> SsVoxelInventory:
    """Read the sealed GLB root manifest and select complete source rooms."""
    root = Path(glb_root).expanduser().resolve()
    root_manifest = _read_json(root / "manifest.json")
    if (
        root_manifest.get("schema_version") != SOURCE_GLB_RUN_SCHEMA
        or root_manifest.get("complete") is not True
    ):
        raise SsVoxelSidecarError("source GLB corpus is not complete")
    run_identity = root_manifest.get("run_identity_sha256")
    if not isinstance(run_identity, str):
        raise SsVoxelSidecarError("source GLB run identity is missing")
    rows = root_manifest.get("rooms")
    if not isinstance(rows, list):
        raise SsVoxelSidecarError("source GLB room table is invalid")
    by_scene = {}
    for row in rows:
        scene_id = row.get("scene_id")
        if not isinstance(scene_id, str) or scene_id in by_scene:
            raise SsVoxelSidecarError("source GLB room IDs are invalid")
        by_scene[scene_id] = row
    if room_ids is None:
        selected = tuple(by_scene)
    else:
        selected = tuple(sorted(set(room_ids), key=lambda value: value.encode("utf-8")))
        unknown = sorted(set(selected) - set(by_scene))
        if unknown:
            raise SsVoxelSidecarError(f"unknown requested rooms: {unknown[:3]}")
    object_count = sum(int(by_scene[sid]["object_count"]) for sid in selected)
    pair_count = sum(int(by_scene[sid]["pair_count"]) for sid in selected)
    return SsVoxelInventory(
        glb_root=root,
        room_ids=selected,
        source_run_identity_sha256=run_identity,
        object_count=object_count,
        pair_count=pair_count,
    )


def voxelize_r16_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    source_label: str = "in-memory R16 mesh",
) -> np.ndarray:
    """Rasterize R16-local triangle arrays into 64^3 surface voxels.

    The vertices are used exactly as stored (no normalization, no view
    transform); they must already lie inside [-0.5, 0.5]^3.
    """
    import torch
    import o_voxel

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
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
        raise SsVoxelSidecarError(f"invalid triangle arrays: {source_label}")
    limit = 0.5 + VERTEX_RANGE_EPSILON
    max_abs = float(np.abs(vertices).max())
    if max_abs > limit:
        raise SsVoxelSidecarError(
            f"vertices exceed R16 cube (max_abs={max_abs:.6f}): {source_label}"
        )
    vertices = np.clip(vertices, -0.5, 0.5)
    voxel_indices, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=torch.from_numpy(vertices).float().contiguous(),
        faces=torch.from_numpy(faces).long().contiguous(),
        grid_size=OCCUPANCY_RESOLUTION,
        aabb=[list(VOXEL_AABB[0]), list(VOXEL_AABB[1])],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )
    coords = voxel_indices.cpu().numpy()
    if coords.size == 0:
        raise SsVoxelSidecarError(f"no occupied voxels: {source_label}")
    if coords.min() < 0 or coords.max() >= OCCUPANCY_RESOLUTION:
        raise SsVoxelSidecarError(f"voxel indices out of range: {source_label}")
    return coords.astype(np.uint8)


def voxelize_r16_glb(glb_path: Path) -> np.ndarray:
    """Decode one GLB, then use the representation-neutral array path."""
    import trimesh

    mesh = trimesh.load(glb_path, file_type="glb", force="mesh", process=False)
    return voxelize_r16_arrays(
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        source_label=str(glb_path),
    )


def _voxelize_room(
    glb_root: str, scene_id: str
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Worker: voxelize every pair GLB of one room on the CPU."""
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        os.nice(10)
    except OSError:
        pass
    room_root = Path(glb_root) / Path(scene_id)
    room_manifest = _read_json(room_root / "manifest.json")
    if room_manifest.get("complete") is not True:
        raise SsVoxelSidecarError(f"source GLB room is incomplete: {scene_id}")
    pair_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    for object_row in room_manifest.get("objects", []):
        object_id = str(object_row["object_id"])
        object_root = room_root / "objects" / object_id
        object_manifest = _read_json(object_root / "manifest.json")
        if object_manifest.get("complete") is not True:
            raise SsVoxelSidecarError(
                f"source GLB object is incomplete: {scene_id}/{object_id}"
            )
        for pair in object_manifest.get("pairs", []):
            view_index = int(pair["view_index"])
            glb_path = object_root / str(pair["glb_path"])
            try:
                coords = voxelize_r16_glb(glb_path)
            except SsVoxelSidecarError as exc:
                skipped_rows.append(
                    {
                        "object_id": object_id,
                        "view_index": view_index,
                        "pair_key": pair["pair_key"],
                        "reason": str(exc),
                    }
                )
                continue
            pair_rows.append(
                {
                    "object_id": object_id,
                    "view_index": view_index,
                    "pair_key": pair["pair_key"],
                    "source_glb_sha256": pair["glb_sha256"],
                    "coords": coords,
                }
            )
    return scene_id, pair_rows, skipped_rows


def _validate_room_output(room_root: Path, *, scene_id: str) -> dict[str, Any]:
    manifest = _read_json(room_root / "manifest.json")
    if (
        manifest.get("schema_version") != SS_VOXEL_ROOM_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("scene_id") != scene_id
    ):
        raise SsVoxelSidecarError(f"ss-voxel room manifest mismatch: {scene_id}")
    return manifest


def publish_ss_voxel_room(
    *,
    inventory: SsVoxelInventory,
    output_root: Path,
    scene_id: str,
    pair_rows: Sequence[Mapping[str, Any]],
    skipped_rows: Sequence[Mapping[str, Any]],
    min_free_space_gib: float,
) -> SsVoxelRoomResult:
    """Write one room's coordinate NPZ pairs plus manifests, staged then atomic."""
    started = time.perf_counter()
    final_root = output_root / Path(scene_id)
    if final_root.exists() or final_root.is_symlink():
        manifest = _validate_room_output(final_root, scene_id=scene_id)
        return SsVoxelRoomResult(
            scene_id=scene_id,
            object_count=int(manifest["object_count"]),
            pair_count=int(manifest["pair_count"]),
            skipped_pair_count=int(manifest["skipped_pair_count"]),
            elapsed_seconds=time.perf_counter() - started,
            status="resume-validated",
        )
    ensure_min_free_space(
        output_root,
        estimated_write_bytes=len(pair_rows) * PAIR_OUTPUT_BOUND_BYTES + 16 * 1024 ** 2,
        min_free_space_gib=min_free_space_gib,
    )
    staging_root = output_root / "._staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="ss-voxel-room-", dir=staging_root))
    try:
        by_object: dict[str, list[dict[str, Any]]] = {}
        for row in pair_rows:
            by_object.setdefault(str(row["object_id"]), []).append(dict(row))
        skipped_by_object: dict[str, list[dict[str, Any]]] = {}
        for row in skipped_rows:
            skipped_by_object.setdefault(str(row["object_id"]), []).append(dict(row))
        object_rows = []
        pair_count = 0
        for object_id in sorted(set(by_object) | set(skipped_by_object)):
            object_stage = stage / "objects" / object_id
            entries = by_object.get(object_id, [])
            manifest_pairs = []
            for entry in sorted(entries, key=lambda item: int(item["view_index"])):
                view_index = int(entry["view_index"])
                relative = Path("ss_voxel") / f"{view_index:04d}.npz"
                npz_path = object_stage / relative
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                with npz_path.open("xb") as handle:
                    np.savez_compressed(
                        handle, coords=np.asarray(entry["coords"], dtype=np.uint8)
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                manifest_pairs.append(
                    {
                        "pair_key": entry["pair_key"],
                        "view_index": view_index,
                        "source_glb_sha256": entry["source_glb_sha256"],
                        "npz_path": relative.as_posix(),
                        "npz_sha256": sha256_file(npz_path),
                        "npz_size_bytes": npz_path.stat().st_size,
                        "voxel_count": int(len(entry["coords"])),
                    }
                )
            object_manifest = {
                "schema_version": SS_VOXEL_OBJECT_SCHEMA,
                "complete": True,
                "scene_id": scene_id,
                "object_id": object_id,
                "source_glb_run_identity_sha256": inventory.source_run_identity_sha256,
                "occupancy_resolution": OCCUPANCY_RESOLUTION,
                "pair_count": len(manifest_pairs),
                "pairs": manifest_pairs,
                "skipped_pairs": skipped_by_object.get(object_id, []),
            }
            write_json_new(object_stage / "manifest.json", object_manifest)
            object_rows.append(
                {
                    "object_id": object_id,
                    "pair_count": len(manifest_pairs),
                    "skipped_pair_count": len(skipped_by_object.get(object_id, [])),
                    "manifest_sha256": sha256_file(object_stage / "manifest.json"),
                }
            )
            pair_count += len(manifest_pairs)
        manifest = {
            "schema_version": SS_VOXEL_ROOM_SCHEMA,
            "complete": True,
            "scene_id": scene_id,
            "source_glb_run_identity_sha256": inventory.source_run_identity_sha256,
            "occupancy_resolution": OCCUPANCY_RESOLUTION,
            "object_count": len(object_rows),
            "pair_count": pair_count,
            "skipped_pair_count": len(skipped_rows),
            "objects": object_rows,
        }
        write_json_new(stage / "manifest.json", manifest)
        final_root.parent.mkdir(parents=True, exist_ok=True)
        if final_root.exists() or final_root.is_symlink():
            raise SsVoxelSidecarError(f"foreign ss-voxel room appeared: {final_root}")
        os.replace(stage, final_root)
        return SsVoxelRoomResult(
            scene_id=scene_id,
            object_count=len(object_rows),
            pair_count=pair_count,
            skipped_pair_count=len(skipped_rows),
            elapsed_seconds=time.perf_counter() - started,
            status="completed",
        )
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def run_ss_voxel_sidecar(
    glb_root: str | Path,
    output_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
    rank: int = 0,
    world_size: int = 1,
    workers: int = 8,
    min_free_space_gib: float = MIN_FREE_SPACE_GIB,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Voxelize the selected rooms on CPU workers; resume skips complete rooms."""
    if isinstance(workers, bool) or workers < 1 or workers > 64:
        raise SsVoxelSidecarError("workers must be in [1, 64]")
    if rank < 0 or world_size < 1 or rank >= world_size:
        raise SsVoxelSidecarError("invalid rank/world_size")
    started = time.perf_counter()
    inventory = build_ss_voxel_inventory(glb_root, room_ids=room_ids)
    output = Path(output_root).expanduser().resolve()
    prepare_sidecar_root(
        output,
        {
            "schema_version": SS_VOXEL_RUN_SCHEMA,
            "source_glb_root": str(inventory.glb_root),
            "source_glb_run_identity_sha256": inventory.source_run_identity_sha256,
            "occupancy_resolution": OCCUPANCY_RESOLUTION,
            "voxelizer": "o_voxel-mesh_to_flexible_dual_grid-surface-voxels-v1",
            "normalization": "none-r16-local-vertices-trusted-v1",
        },
        error=SsVoxelSidecarError,
    )
    stop_path = output / "STOP"
    if stop_path.exists():
        raise SsVoxelSidecarError(f"stop marker exists: {stop_path}")

    shard = [
        scene_id
        for index, scene_id in enumerate(inventory.room_ids)
        if index % world_size == rank
    ]
    pending_rooms = [
        scene_id for scene_id in shard if not (output / Path(scene_id)).exists()
    ]
    resumed = len(shard) - len(pending_rooms)

    results: list[SsVoxelRoomResult] = []
    progress = None
    if show_progress:
        from tqdm.auto import tqdm

        progress = tqdm(
            total=len(pending_rooms),
            desc=f"SS voxel rooms (rank {rank}/{world_size})",
            unit="room",
            dynamic_ncols=True,
        )

    def _publish(voxelized: tuple[str, list[dict[str, Any]], list[dict[str, Any]]]) -> None:
        scene_id, pair_rows, skipped_rows = voxelized
        result = publish_ss_voxel_room(
            inventory=inventory,
            output_root=output,
            scene_id=scene_id,
            pair_rows=pair_rows,
            skipped_rows=skipped_rows,
            min_free_space_gib=min_free_space_gib,
        )
        results.append(result)
        if progress is not None:
            progress.update(1)
            progress.set_postfix(
                pairs=sum(row.pair_count for row in results),
                skipped=sum(row.skipped_pair_count for row in results),
            )
        atomic_json(
            output / f"progress_rank{rank:02d}.json",
            {
                "schema_version": SS_VOXEL_RUN_SCHEMA,
                "rank": rank,
                "world_size": world_size,
                "completed_room_count": len(results) + resumed,
                "expected_room_count": len(shard),
                "pair_count": sum(row.pair_count for row in results),
                "skipped_pair_count": sum(row.skipped_pair_count for row in results),
                "elapsed_seconds": time.perf_counter() - started,
                "workers": workers,
            },
        )

    try:
        if workers == 1:
            for scene_id in pending_rooms:
                if stop_path.exists():
                    raise SsVoxelSidecarError("stop requested")
                _publish(_voxelize_room(str(inventory.glb_root), scene_id))
        else:
            import multiprocessing as mp

            context = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
                pending = {}
                room_iterator = iter(pending_rooms)
                for _ in range(min(len(pending_rooms), workers * 2)):
                    scene_id = next(room_iterator, None)
                    if scene_id is not None:
                        pending[
                            executor.submit(
                                _voxelize_room, str(inventory.glb_root), scene_id
                            )
                        ] = scene_id
                while pending:
                    if stop_path.exists():
                        raise SsVoxelSidecarError("stop requested")
                    done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                    for future in done:
                        scene_id = pending.pop(future)
                        try:
                            voxelized = future.result()
                        except Exception as exc:
                            raise SsVoxelSidecarError(
                                f"voxelize worker failed for {scene_id}: {exc}"
                            ) from exc
                        _publish(voxelized)
                        next_scene = next(room_iterator, None)
                        if next_scene is not None:
                            pending[
                                executor.submit(
                                    _voxelize_room, str(inventory.glb_root), next_scene
                                )
                            ] = next_scene
    except Exception:
        stop_path.touch(exist_ok=True)
        raise
    finally:
        if progress is not None:
            progress.close()

    return {
        "schema_version": SS_VOXEL_RUN_SCHEMA,
        "rank": rank,
        "world_size": world_size,
        "shard_room_count": len(shard),
        "resumed_room_count": resumed,
        "completed_room_count": len(results),
        "pair_count": sum(row.pair_count for row in results),
        "skipped_pair_count": sum(row.skipped_pair_count for row in results),
        "elapsed_seconds": time.perf_counter() - started,
        "workers": workers,
    }


__all__ = [
    "OCCUPANCY_RESOLUTION",
    "SS_VOXEL_OBJECT_SCHEMA",
    "SS_VOXEL_ARRAY_OBJECT_SCHEMA",
    "SS_VOXEL_ARRAY_ROOM_SCHEMA",
    "SS_VOXEL_ARRAY_RUN_SCHEMA",
    "SS_VOXEL_ROOM_SCHEMA",
    "SS_VOXEL_RUN_SCHEMA",
    "SsVoxelInventory",
    "SsVoxelRoomResult",
    "SsVoxelSidecarError",
    "atomic_json",
    "build_ss_voxel_inventory",
    "prepare_sidecar_root",
    "publish_ss_voxel_room",
    "read_sidecar_json",
    "run_ss_voxel_sidecar",
    "voxelize_r16_arrays",
    "voxelize_r16_glb",
    "write_bytes_new",
    "write_json_new",
]
