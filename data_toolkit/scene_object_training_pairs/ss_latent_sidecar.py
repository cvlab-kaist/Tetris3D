"""Encode the cached 64^3 SS voxel corpus into 16^3 x 8ch latents."""

from __future__ import annotations

from concurrent.futures import (
    ALL_COMPLETED,
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
import hashlib
import io
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pixal3d.utils.storage_guard import ensure_min_free_space

from .mesh_sidecar import sha256_file
from .ss_voxel_sidecar import (
    OCCUPANCY_RESOLUTION,
    SS_VOXEL_ARRAY_ROOM_SCHEMA,
    SS_VOXEL_ARRAY_RUN_SCHEMA,
    SS_VOXEL_ROOM_SCHEMA,
    SS_VOXEL_RUN_SCHEMA,
    atomic_json,
    prepare_sidecar_root,
    read_sidecar_json,
    write_json_new,
)


SS_LATENT_RUN_SCHEMA = "3dfront-camera-r16-ss-latent-sidecar-run-v1"
SS_LATENT_ROOM_SCHEMA = "3dfront-camera-r16-ss-latent-sidecar-room-v1"
SS_LATENT_OBJECT_SCHEMA = "3dfront-camera-r16-ss-latent-sidecar-object-v1"

LATENT_RESOLUTION = 16
LATENT_CHANNELS = 8
DEFAULT_ENC_PRETRAINED = "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
MIN_FREE_SPACE_GIB = 20.0
PAIR_OUTPUT_BOUND_BYTES = 192 * 1024


class SsLatentSidecarError(RuntimeError):
    """Stable failure for inventory, encoding, or resume drift."""


@dataclass(frozen=True)
class SsLatentInventory:
    voxel_root: Path
    room_ids: tuple[str, ...]
    source_voxel_run_identity: dict[str, Any]


@dataclass(frozen=True)
class SsLatentRoomResult:
    scene_id: str
    object_count: int
    pair_count: int
    skipped_pair_count: int
    elapsed_seconds: float
    status: str


def _read_json(path: Path) -> dict[str, Any]:
    return read_sidecar_json(path, error=SsLatentSidecarError)


def _write_npz_new(path: Path, **arrays: np.ndarray) -> tuple[str, int]:
    """Compress once, hash the exact payload in memory, then write once."""
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    payload = stream.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(payload).hexdigest(), len(payload)


def build_ss_latent_inventory(
    voxel_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
) -> SsLatentInventory:
    """Discover stage-1 rooms whose voxel manifests are already complete."""
    root = Path(voxel_root).expanduser().resolve()
    identity = _read_json(root / "run_identity.json")
    if identity.get("schema_version") not in {
        SS_VOXEL_RUN_SCHEMA,
        SS_VOXEL_ARRAY_RUN_SCHEMA,
    }:
        raise SsLatentSidecarError("voxel root run identity has a foreign schema")
    if room_ids is None:
        discovered = []
        for manifest_path in sorted(root.glob("*/*/manifest.json")):
            scene_id = manifest_path.parent.relative_to(root).as_posix()
            discovered.append(scene_id)
        selected = tuple(discovered)
    else:
        selected = tuple(sorted(set(room_ids), key=lambda value: value.encode("utf-8")))
        missing = [
            scene_id
            for scene_id in selected
            if not (root / Path(scene_id) / "manifest.json").exists()
        ]
        if missing:
            raise SsLatentSidecarError(f"voxel rooms are not complete yet: {missing[:3]}")
    return SsLatentInventory(
        voxel_root=root,
        room_ids=selected,
        source_voxel_run_identity=identity,
    )


def load_ss_encoder(
    enc_pretrained: str = DEFAULT_ENC_PRETRAINED, device: str = "cuda"
):
    """Load the pretrained sparse-structure VAE encoder for inference."""
    import torch

    import pixal3d.models as models

    encoder = models.from_pretrained(enc_pretrained).eval().to(device)
    torch.set_grad_enabled(False)
    return encoder


def encode_occupancy_batch(
    encoder,
    coords_batch: Sequence[np.ndarray],
    *,
    device: str = "cuda",
    batch_size: int = 32,
    return_timings: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], dict[str, Any]]:
    """Encode dense 64^3 occupancy grids with one device round trip per batch."""
    import torch

    if batch_size < 1:
        raise SsLatentSidecarError("encode batch size must be positive")
    wall_started = time.perf_counter()
    timings: dict[str, Any] = {
        "pair_count": len(coords_batch),
        "batch_count": 0,
        "occupancy_coord_count": 0,
        "coords_pack_seconds": 0.0,
        "grid_scatter_seconds": 0.0,
        "encoder_seconds": 0.0,
        "device_to_host_seconds": 0.0,
        "output_validation_seconds": 0.0,
    }
    latents: list[np.ndarray] = []
    for start in range(0, len(coords_batch), batch_size):
        chunk = coords_batch[start:start + batch_size]
        pack_started = time.perf_counter()
        values = []
        for index, coords in enumerate(chunk):
            value = np.asarray(coords)
            if value.ndim != 2 or value.shape[1:] != (3,) or not len(value):
                raise SsLatentSidecarError(
                    f"invalid occupancy coordinates: {value.shape}"
                )
            if (value < 0).any() or (value >= OCCUPANCY_RESOLUTION).any():
                raise SsLatentSidecarError("occupancy coordinate is out of range")
            packed = np.empty((len(value), 4), dtype=np.int64)
            packed[:, 0] = index
            packed[:, 1:] = value
            values.append(packed)
            timings["occupancy_coord_count"] += len(value)
        locations_cpu = np.concatenate(values, axis=0)
        timings["coords_pack_seconds"] += time.perf_counter() - pack_started

        use_cuda_events = torch.device(device).type == "cuda"
        if use_cuda_events:
            grid_started = torch.cuda.Event(enable_timing=True)
            encoder_started = torch.cuda.Event(enable_timing=True)
            d2h_started = torch.cuda.Event(enable_timing=True)
            gpu_finished = torch.cuda.Event(enable_timing=True)
            grid_started.record()
        else:
            grid_wall_started = time.perf_counter()
        grid = torch.zeros(
            len(chunk),
            1,
            OCCUPANCY_RESOLUTION,
            OCCUPANCY_RESOLUTION,
            OCCUPANCY_RESOLUTION,
            dtype=torch.float32,
            device=device,
        )
        location = torch.as_tensor(locations_cpu, device=device)
        grid[
            location[:, 0],
            0,
            location[:, 1],
            location[:, 2],
            location[:, 3],
        ] = 1.0
        if use_cuda_events:
            encoder_started.record()
        else:
            timings["grid_scatter_seconds"] += (
                time.perf_counter() - grid_wall_started
            )
            encoder_wall_started = time.perf_counter()
        with torch.inference_mode():
            z = encoder(grid, sample_posterior=False)
        if use_cuda_events:
            d2h_started.record()
        else:
            timings["encoder_seconds"] += time.perf_counter() - encoder_wall_started
        expected = (len(chunk), LATENT_CHANNELS) + (LATENT_RESOLUTION,) * 3
        if tuple(z.shape) != expected:
            raise SsLatentSidecarError(
                f"unexpected latent shape {tuple(z.shape)} != {expected}"
            )
        if not use_cuda_events:
            d2h_wall_started = time.perf_counter()
        z_cpu = z.detach().to(device="cpu", dtype=torch.float32).numpy()
        if use_cuda_events:
            gpu_finished.record()
            gpu_finished.synchronize()
            timings["grid_scatter_seconds"] += (
                grid_started.elapsed_time(encoder_started) / 1000.0
            )
            timings["encoder_seconds"] += (
                encoder_started.elapsed_time(d2h_started) / 1000.0
            )
            timings["device_to_host_seconds"] += (
                d2h_started.elapsed_time(gpu_finished) / 1000.0
            )
        else:
            timings["device_to_host_seconds"] += (
                time.perf_counter() - d2h_wall_started
            )
        validation_started = time.perf_counter()
        if not np.isfinite(z_cpu).all():
            raise SsLatentSidecarError("non-finite latent in encoder output")
        latents.extend(z_cpu)
        timings["output_validation_seconds"] += (
            time.perf_counter() - validation_started
        )
        timings["batch_count"] += 1
    timings["wall_seconds"] = time.perf_counter() - wall_started
    if return_timings:
        return latents, timings
    return latents


def _load_room_coords(
    voxel_root: Path, scene_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read one complete stage-1 room: its manifest plus every coords array."""
    room_root = voxel_root / Path(scene_id)
    manifest = _read_json(room_root / "manifest.json")
    if (
        manifest.get("schema_version") not in {
            SS_VOXEL_ROOM_SCHEMA,
            SS_VOXEL_ARRAY_ROOM_SCHEMA,
        }
        or manifest.get("complete") is not True
        or manifest.get("scene_id") != scene_id
    ):
        raise SsLatentSidecarError(f"voxel room manifest mismatch: {scene_id}")
    pair_rows: list[dict[str, Any]] = []
    for object_row in manifest.get("objects", []):
        object_id = str(object_row["object_id"])
        object_manifest = _read_json(
            room_root / "objects" / object_id / "manifest.json"
        )
        if object_manifest.get("complete") is not True:
            raise SsLatentSidecarError(
                f"voxel object is incomplete: {scene_id}/{object_id}"
            )
        for pair in object_manifest.get("pairs", []):
            npz_path = room_root / "objects" / object_id / str(pair["npz_path"])
            try:
                with np.load(npz_path) as data:
                    coords = np.asarray(data["coords"], dtype=np.uint8)
            except (OSError, KeyError, ValueError) as exc:
                raise SsLatentSidecarError(f"cannot read coords: {npz_path}") from exc
            if len(coords) != int(pair["voxel_count"]):
                raise SsLatentSidecarError(f"coords count drift: {npz_path}")
            pair_rows.append(
                {
                    "object_id": object_id,
                    "view_index": int(pair["view_index"]),
                    "pair_key": pair["pair_key"],
                    "source_voxel_npz_sha256": pair["npz_sha256"],
                    "coords": coords,
                }
            )
    return manifest, pair_rows


def _validate_room_output(room_root: Path, *, scene_id: str) -> dict[str, Any]:
    manifest = _read_json(room_root / "manifest.json")
    if (
        manifest.get("schema_version") != SS_LATENT_ROOM_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("scene_id") != scene_id
    ):
        raise SsLatentSidecarError(f"ss-latent room manifest mismatch: {scene_id}")
    return manifest


def publish_ss_latent_room(
    *,
    output_root: Path,
    scene_id: str,
    voxel_room_manifest: Mapping[str, Any],
    pair_rows: Sequence[Mapping[str, Any]],
    latents: Sequence[np.ndarray],
    enc_pretrained: str,
    min_free_space_gib: float,
) -> SsLatentRoomResult:
    """Write one room's latent NPZ pairs plus manifests, staged then atomic."""
    started = time.perf_counter()
    final_root = output_root / Path(scene_id)
    if final_root.exists() or final_root.is_symlink():
        manifest = _validate_room_output(final_root, scene_id=scene_id)
        return SsLatentRoomResult(
            scene_id=scene_id,
            object_count=int(manifest["object_count"]),
            pair_count=int(manifest["pair_count"]),
            skipped_pair_count=int(manifest["skipped_pair_count"]),
            elapsed_seconds=time.perf_counter() - started,
            status="resume-validated",
        )
    if len(pair_rows) != len(latents):
        raise SsLatentSidecarError(f"pair/latent count mismatch: {scene_id}")
    ensure_min_free_space(
        output_root,
        estimated_write_bytes=len(pair_rows) * PAIR_OUTPUT_BOUND_BYTES + 16 * 1024 ** 2,
        min_free_space_gib=min_free_space_gib,
    )
    staging_root = output_root / "._staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="ss-latent-room-", dir=staging_root))
    try:
        by_object: dict[str, list[dict[str, Any]]] = {}
        for row, z in zip(pair_rows, latents):
            entry = dict(row)
            entry["z"] = z
            by_object.setdefault(str(row["object_id"]), []).append(entry)
        object_rows = []
        pair_count = 0
        for object_id in sorted(by_object):
            object_stage = stage / "objects" / object_id
            manifest_pairs = []
            for entry in sorted(
                by_object[object_id], key=lambda item: int(item["view_index"])
            ):
                view_index = int(entry["view_index"])
                relative = Path("ss_latent") / f"{view_index:04d}.npz"
                npz_path = object_stage / relative
                npz_sha256, npz_size_bytes = _write_npz_new(
                    npz_path, z=np.asarray(entry["z"], dtype=np.float32)
                )
                manifest_pairs.append(
                    {
                        "pair_key": entry["pair_key"],
                        "view_index": view_index,
                        "source_voxel_npz_sha256": entry["source_voxel_npz_sha256"],
                        "npz_path": relative.as_posix(),
                        "npz_sha256": npz_sha256,
                        "npz_size_bytes": npz_size_bytes,
                    }
                )
            object_manifest = {
                "schema_version": SS_LATENT_OBJECT_SCHEMA,
                "complete": True,
                "scene_id": scene_id,
                "object_id": object_id,
                "enc_pretrained": enc_pretrained,
                "occupancy_resolution": OCCUPANCY_RESOLUTION,
                "latent_shape": [LATENT_CHANNELS] + [LATENT_RESOLUTION] * 3,
                "pair_count": len(manifest_pairs),
                "pairs": manifest_pairs,
            }
            write_json_new(object_stage / "manifest.json", object_manifest)
            object_rows.append(
                {
                    "object_id": object_id,
                    "pair_count": len(manifest_pairs),
                    "manifest_sha256": sha256_file(object_stage / "manifest.json"),
                }
            )
            pair_count += len(manifest_pairs)
        manifest = {
            "schema_version": SS_LATENT_ROOM_SCHEMA,
            "complete": True,
            "scene_id": scene_id,
            "enc_pretrained": enc_pretrained,
            "occupancy_resolution": OCCUPANCY_RESOLUTION,
            "latent_shape": [LATENT_CHANNELS] + [LATENT_RESOLUTION] * 3,
            "object_count": len(object_rows),
            "pair_count": pair_count,
            "skipped_pair_count": int(voxel_room_manifest.get("skipped_pair_count", 0)),
            "objects": object_rows,
        }
        write_json_new(stage / "manifest.json", manifest)
        final_root.parent.mkdir(parents=True, exist_ok=True)
        if final_root.exists() or final_root.is_symlink():
            raise SsLatentSidecarError(f"foreign ss-latent room appeared: {final_root}")
        os.replace(stage, final_root)
        return SsLatentRoomResult(
            scene_id=scene_id,
            object_count=len(object_rows),
            pair_count=pair_count,
            skipped_pair_count=int(voxel_room_manifest.get("skipped_pair_count", 0)),
            elapsed_seconds=time.perf_counter() - started,
            status="completed",
        )
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def finalize_ss_latent_root(
    output_root: str | Path, *, expected_rooms: Sequence[str]
) -> dict[str, Any] | None:
    """Publish a root completion manifest once every requested room is sealed."""
    output = Path(output_root).expanduser().resolve()
    rooms = []
    objects = pairs = skipped = 0
    for scene_id in sorted(expected_rooms, key=lambda value: value.encode("utf-8")):
        path = output / Path(scene_id) / "manifest.json"
        if not path.is_file():
            return None
        value = _read_json(path)
        if (
            value.get("schema_version") != SS_LATENT_ROOM_SCHEMA
            or value.get("complete") is not True
            or value.get("scene_id") != scene_id
        ):
            raise SsLatentSidecarError(f"ss-latent room is not sealed: {scene_id}")
        rooms.append({"scene_id": scene_id, "manifest_sha256": sha256_file(path)})
        objects += int(value["object_count"])
        pairs += int(value["pair_count"])
        skipped += int(value["skipped_pair_count"])
    manifest = {
        "schema_version": SS_LATENT_RUN_SCHEMA,
        "complete": True,
        "expected_room_count": len(expected_rooms),
        "completed_room_count": len(rooms),
        "object_count": objects,
        "pair_count": pairs,
        "skipped_pair_count": skipped,
        "run_identity_sha256": sha256_file(output / "run_identity.json"),
        "rooms": rooms,
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest


def run_ss_latent_sidecar(
    voxel_root: str | Path,
    output_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cuda",
    enc_pretrained: str = DEFAULT_ENC_PRETRAINED,
    encoder_factory: Callable[[], Any] | None = None,
    encode_batch_size: int = 32,
    writer_workers: int = 2,
    min_free_space_gib: float = MIN_FREE_SPACE_GIB,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Encode complete rooms using cross-room GPU batches and async writers."""
    if rank < 0 or world_size < 1 or rank >= world_size:
        raise SsLatentSidecarError("invalid rank/world_size")
    if encode_batch_size < 1:
        raise SsLatentSidecarError("encode_batch_size must be positive")
    if writer_workers < 1:
        raise SsLatentSidecarError("writer_workers must be positive")
    started = time.perf_counter()
    inventory_started = time.perf_counter()
    inventory = build_ss_latent_inventory(voxel_root, room_ids=room_ids)
    inventory_seconds = time.perf_counter() - inventory_started
    output = Path(output_root).expanduser().resolve()
    prepare_started = time.perf_counter()
    prepare_sidecar_root(
        output,
        {
            "schema_version": SS_LATENT_RUN_SCHEMA,
            "source_voxel_root": str(inventory.voxel_root),
            "source_voxel_run_identity": inventory.source_voxel_run_identity,
            "enc_pretrained": enc_pretrained,
            "latent_shape": [LATENT_CHANNELS] + [LATENT_RESOLUTION] * 3,
            "encode_batch_size": encode_batch_size,
            "cross_room_batching": True,
        },
        error=SsLatentSidecarError,
    )
    prepare_seconds = time.perf_counter() - prepare_started
    stop_path = output / "STOP"
    if stop_path.exists():
        raise SsLatentSidecarError(f"stop marker exists: {stop_path}")

    shard = [
        scene_id
        for index, scene_id in enumerate(inventory.room_ids)
        if index % world_size == rank
    ]
    pending_rooms = [
        scene_id for scene_id in shard if not (output / Path(scene_id)).exists()
    ]
    resumed = len(shard) - len(pending_rooms)

    results: list[SsLatentRoomResult] = []
    performance: dict[str, Any] = {
        "schema_version": "comob-ss-latent-performance-v1",
        "rank": rank,
        "world_size": world_size,
        "device": device,
        "encode_batch_size": encode_batch_size,
        "writer_workers": writer_workers,
        "inventory_seconds": inventory_seconds,
        "prepare_root_seconds": prepare_seconds,
        "model_load_seconds": 0.0,
        "room_coords_load_seconds": 0.0,
        "room_coords_load_count": 0,
        "encode_call_count": 0,
        "encode_pair_count": 0,
        "occupancy_coord_count": 0,
        "coords_pack_seconds": 0.0,
        "grid_scatter_seconds": 0.0,
        "encoder_seconds": 0.0,
        "device_to_host_seconds": 0.0,
        "output_validation_seconds": 0.0,
        "encode_wall_seconds": 0.0,
        "writer_wait_seconds": 0.0,
        "progress_publish_seconds": 0.0,
        "root_finalize_seconds": 0.0,
    }
    progress = None
    if show_progress:
        from tqdm.auto import tqdm

        progress = tqdm(
            total=len(pending_rooms),
            desc=f"SS latent rooms (rank {rank}/{world_size})",
            unit="room",
            dynamic_ncols=True,
        )

    def record_result(result: SsLatentRoomResult) -> None:
        results.append(result)
        if progress is not None:
            progress.update(1)
            progress.set_postfix(pairs=sum(row.pair_count for row in results))
        progress_started = time.perf_counter()
        atomic_json(
            output / f"progress_rank{rank:02d}.json",
            {
                "schema_version": SS_LATENT_RUN_SCHEMA,
                "rank": rank,
                "world_size": world_size,
                "completed_room_count": len(results) + resumed,
                "expected_room_count": len(shard),
                "pair_count": sum(row.pair_count for row in results),
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        performance["progress_publish_seconds"] += (
            time.perf_counter() - progress_started
        )

    try:
        if pending_rooms:
            model_started = time.perf_counter()
            if encoder_factory is None:
                encoder = load_ss_encoder(enc_pretrained, device=device)
            else:
                encoder = encoder_factory()
            performance["model_load_seconds"] = time.perf_counter() - model_started

            writer_futures: dict[Future, str] = {}

            def drain_writers(*, all_pending: bool = False) -> None:
                while writer_futures and (
                    all_pending or len(writer_futures) >= writer_workers * 2
                ):
                    wait_started = time.perf_counter()
                    completed, _ = wait(
                        writer_futures,
                        return_when=(
                            ALL_COMPLETED if all_pending else FIRST_COMPLETED
                        ),
                    )
                    performance["writer_wait_seconds"] += (
                        time.perf_counter() - wait_started
                    )
                    for future in completed:
                        writer_futures.pop(future)
                        record_result(future.result())
                    if not all_pending:
                        break

            def encode_room_batch(
                batch: Sequence[tuple[str, Mapping[str, Any], list[dict[str, Any]]]],
                writer: ThreadPoolExecutor,
            ) -> None:
                if stop_path.exists():
                    raise SsLatentSidecarError("stop requested")
                rows = [row for _, _, room_rows in batch for row in room_rows]
                latents, encode_performance = encode_occupancy_batch(
                    encoder,
                    [row["coords"] for row in rows],
                    device=device,
                    batch_size=encode_batch_size,
                    return_timings=True,
                )
                performance["encode_call_count"] += 1
                for key in (
                    "pair_count",
                    "occupancy_coord_count",
                    "coords_pack_seconds",
                    "grid_scatter_seconds",
                    "encoder_seconds",
                    "device_to_host_seconds",
                    "output_validation_seconds",
                    "wall_seconds",
                ):
                    destination = (
                        "encode_pair_count" if key == "pair_count"
                        else "encode_wall_seconds" if key == "wall_seconds"
                        else key
                    )
                    performance[destination] += encode_performance[key]
                offset = 0
                for scene_id, voxel_manifest, room_rows in batch:
                    room_latents = latents[offset:offset + len(room_rows)]
                    offset += len(room_rows)
                    future = writer.submit(
                        publish_ss_latent_room,
                        output_root=output,
                        scene_id=scene_id,
                        voxel_room_manifest=voxel_manifest,
                        pair_rows=room_rows,
                        latents=room_latents,
                        enc_pretrained=enc_pretrained,
                        min_free_space_gib=min_free_space_gib,
                    )
                    writer_futures[future] = scene_id
                if offset != len(latents):
                    raise SsLatentSidecarError("cross-room latent split drift")
                drain_writers()

            room_batch: list[tuple[str, Mapping[str, Any], list[dict[str, Any]]]] = []
            batch_pairs = 0
            with ThreadPoolExecutor(
                max_workers=writer_workers,
                thread_name_prefix="ss-latent-writer",
            ) as writer:
                for scene_id in pending_rooms:
                    if stop_path.exists():
                        raise SsLatentSidecarError("stop requested")
                    room_load_started = time.perf_counter()
                    voxel_manifest, pair_rows = _load_room_coords(
                        inventory.voxel_root, scene_id
                    )
                    performance["room_coords_load_seconds"] += (
                        time.perf_counter() - room_load_started
                    )
                    performance["room_coords_load_count"] += 1
                    if room_batch and batch_pairs + len(pair_rows) > encode_batch_size:
                        encode_room_batch(room_batch, writer)
                        room_batch = []
                        batch_pairs = 0
                    room_batch.append((scene_id, voxel_manifest, pair_rows))
                    batch_pairs += len(pair_rows)
                    if batch_pairs >= encode_batch_size:
                        encode_room_batch(room_batch, writer)
                        room_batch = []
                        batch_pairs = 0
                if room_batch:
                    encode_room_batch(room_batch, writer)
                drain_writers(all_pending=True)
    except Exception:
        stop_path.touch(exist_ok=True)
        raise
    finally:
        if progress is not None:
            progress.close()

    root_manifest = None
    if world_size == 1:
        finalize_started = time.perf_counter()
        root_manifest = finalize_ss_latent_root(
            output, expected_rooms=inventory.room_ids
        )
        performance["root_finalize_seconds"] = (
            time.perf_counter() - finalize_started
        )
    elapsed_seconds = time.perf_counter() - started
    performance["writer_task_seconds_sum"] = sum(
        row.elapsed_seconds for row in results
    )
    performance["completed_room_count"] = len(results)
    performance["pair_count"] = sum(row.pair_count for row in results)
    performance["resumed_room_count"] = resumed
    performance["elapsed_seconds"] = elapsed_seconds
    performance_path = output / f"performance_rank{rank:02d}.json"
    atomic_json(performance_path, performance)
    return {
        "schema_version": SS_LATENT_RUN_SCHEMA,
        "rank": rank,
        "world_size": world_size,
        "shard_room_count": len(shard),
        "resumed_room_count": resumed,
        "completed_room_count": len(results),
        "pair_count": sum(row.pair_count for row in results),
        "root_manifest_complete": bool(
            root_manifest and root_manifest.get("complete")
        ),
        "elapsed_seconds": elapsed_seconds,
        "performance_path": str(performance_path),
    }


__all__ = [
    "DEFAULT_ENC_PRETRAINED",
    "LATENT_CHANNELS",
    "LATENT_RESOLUTION",
    "SS_LATENT_OBJECT_SCHEMA",
    "SS_LATENT_ROOM_SCHEMA",
    "SS_LATENT_RUN_SCHEMA",
    "SsLatentInventory",
    "SsLatentRoomResult",
    "SsLatentSidecarError",
    "build_ss_latent_inventory",
    "encode_occupancy_batch",
    "finalize_ss_latent_root",
    "load_ss_encoder",
    "publish_ss_latent_room",
    "run_ss_latent_sidecar",
]
