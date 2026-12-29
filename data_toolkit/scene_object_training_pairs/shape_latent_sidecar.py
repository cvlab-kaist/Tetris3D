"""Stream R16 GLB pairs through 1024^3 dual grids into shape latents."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pixal3d.utils.storage_guard import ensure_min_free_space

from .mesh_sidecar import sha256_file
from .ss_voxel_sidecar import (
    SsVoxelInventory,
    atomic_json,
    build_ss_voxel_inventory,
    prepare_sidecar_root,
    read_sidecar_json,
    write_json_new,
)


SHAPE_LATENT_RUN_SCHEMA = "3dfront-camera-r16-shape-latent-sidecar-run-v2"
SHAPE_LATENT_ROOM_SCHEMA = "3dfront-camera-r16-shape-latent-sidecar-room-v2"
SHAPE_LATENT_OBJECT_SCHEMA = "3dfront-camera-r16-shape-latent-sidecar-object-v2"

DUAL_GRID_RESOLUTION = 1024
LATENT_GRID_RESOLUTION = 64
LATENT_CHANNELS = 32
DEFAULT_ENC_PRETRAINED = "microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16"
SS_IOU_ACCEPT_THRESHOLD = 0.95
MISMATCH_SAMPLE_LIMIT = 16
MIN_FREE_SPACE_GIB = 20.0
PAIR_OUTPUT_BOUND_BYTES = 2 * 1024 * 1024


class ShapeLatentSidecarError(RuntimeError):
    """Stable failure for inventory, voxelization, encoding, or resume drift."""


@dataclass(frozen=True)
class ShapeLatentRoomResult:
    scene_id: str
    object_count: int
    pair_count: int
    skipped_pair_count: int
    low_iou_pair_count: int
    elapsed_seconds: float
    status: str


def _read_json(path: Path) -> dict[str, Any]:
    return read_sidecar_json(path, error=ShapeLatentSidecarError)


def build_shape_latent_inventory(
    glb_root: str | Path,
    *,
    room_ids: Sequence[str] | None = None,
) -> SsVoxelInventory:
    """The sealed GLB corpus drives this stage too; reuse its inventory."""
    return build_ss_voxel_inventory(glb_root, room_ids=room_ids)


def projected_dual_grid_voxel_estimate(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict[str, float | int]:
    """Estimate R1024 active rows and the fast C++ reserve size.

    The scan-line dual-grid implementation emits approximately one row per
    triangle-cell intersection across the three axis projections.  This is a
    cheap scheduling weight, not a replacement for the authoritative C++
    result.
    """
    vertices_value = np.asarray(vertices, dtype=np.float64)
    faces_value = np.asarray(faces, dtype=np.int64)
    if (
        vertices_value.ndim != 2
        or vertices_value.shape[1:] != (3,)
        or faces_value.ndim != 2
        or faces_value.shape[1:] != (3,)
        or not len(vertices_value)
        or not len(faces_value)
        or not np.isfinite(vertices_value).all()
        or np.any(faces_value < 0)
        or np.any(faces_value >= len(vertices_value))
    ):
        raise ShapeLatentSidecarError("cannot estimate an invalid triangle mesh")
    triangles = vertices_value[faces_value]
    twice_projected_area = np.abs(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
    )
    projected_area = float(0.5 * twice_projected_area.sum(dtype=np.float64))
    active_voxel_estimate = projected_area * DUAL_GRID_RESOLUTION**2
    reserve_voxel_count = min(
        DUAL_GRID_RESOLUTION**3,
        max(
            len(faces_value) * 8,
            int(np.ceil(active_voxel_estimate * 1.02)) + 1024,
        ),
    )
    return {
        "projected_area_r16_squared": projected_area,
        "active_voxel_estimate": active_voxel_estimate,
        "reserve_voxel_count": reserve_voxel_count,
    }


def o_voxel_extension_identity() -> dict[str, Any]:
    """Identify the exact imported extension and its local build inputs."""
    import platform

    import o_voxel
    import torch

    extension = Path(o_voxel._C.__file__).resolve(strict=True)
    project_root = Path(o_voxel.__file__).resolve(strict=True).parents[1]
    identity: dict[str, Any] = {
        "extension_path": str(extension),
        "extension_sha256": sha256_file(extension),
        "extension_size_bytes": extension.stat().st_size,
        "module_root": str(project_root),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_cxx11_abi": bool(
            getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False)
        ),
    }
    build_inputs = {}
    for name, relative in (
        ("setup", Path("setup.py")),
        ("core_source", Path("src/convert/flexible_dual_grid.cpp")),
        ("binding_source", Path("src/ext.cpp")),
        ("build_ninja", Path("build/temp.linux-x86_64-cpython-310/build.ninja")),
    ):
        path = project_root / relative
        if path.is_file() and not path.is_symlink():
            build_inputs[name] = {
                "path": str(path.resolve(strict=True)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    identity["build_inputs"] = build_inputs
    return identity


def _voxel_kernel():
    """Import the CPU rasterizer without initializing the Triton GPU stack in check mode."""
    import os
    import sys
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or "o_voxel" in sys.modules:
        import o_voxel
        return o_voxel._C

    from importlib import util
    from importlib.machinery import PathFinder
    package = util.find_spec("o_voxel")
    if package is None:
        raise ImportError("The o_voxel extension is required for training input checks")
    spec = PathFinder.find_spec("o_voxel._C", package.submodule_search_locations)
    if spec is None:
        raise ImportError("Build o_voxel for this Python and PyTorch version")
    kernel = util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    return kernel


def dual_grid_r16_tensors(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    source_label: str = "in-memory R16 mesh",
    return_timings: bool = False,
    indices_only: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, float | int]]:
    """Rasterize R16-local arrays without a tensor -> NumPy -> tensor round trip."""
    voxel_kernel = _voxel_kernel()
    import torch

    total_started = time.perf_counter()
    validation_started = time.perf_counter()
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
        raise ShapeLatentSidecarError(f"invalid triangle arrays: {source_label}")
    max_abs = float(np.abs(vertices).max())
    if max_abs > 0.5:
        raise ShapeLatentSidecarError(
            f"vertices exceed R16 cube (max_abs={max_abs:.6f}): {source_label}"
        )
    validation_seconds = time.perf_counter() - validation_started

    input_started = time.perf_counter()
    vertices_tensor = torch.from_numpy(vertices).float().contiguous()
    faces_tensor = torch.from_numpy(faces).long().contiguous()
    input_tensor_prepare_seconds = time.perf_counter() - input_started

    wrapper_started = time.perf_counter()
    aabb = torch.tensor(
        [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], dtype=torch.float32
    )
    grid_size = torch.tensor(
        [DUAL_GRID_RESOLUTION] * 3, dtype=torch.int32
    )
    voxel_size = (aabb[1] - aabb[0]) / grid_size
    core_vertices = vertices_tensor.float() - aabb[0].reshape(1, 3)
    core_faces = faces_tensor.int()
    grid_range = torch.stack(
        [torch.zeros_like(grid_size), grid_size], dim=0
    ).int()
    wrapper_setup_seconds = time.perf_counter() - wrapper_started

    raw_core_started = time.perf_counter()
    voxel_indices, dual_vertices, intersected = (
        voxel_kernel.mesh_to_flexible_dual_grid_cpu(
            core_vertices,
            core_faces,
            voxel_size,
            grid_range,
            0.0 if indices_only else 1.0,
            0.0 if indices_only else 0.2,
            1e-2,
            False,
        )
    )
    raw_core_seconds = time.perf_counter() - raw_core_started

    quantization_started = time.perf_counter()
    if len(voxel_indices) == 0:
        raise ShapeLatentSidecarError(f"no occupied voxels: {source_label}")
    result = {
        "voxel_indices": voxel_indices.to(dtype=torch.int32).contiguous(),
    }
    if not indices_only:
        offsets_float = (
            dual_vertices.float() * DUAL_GRID_RESOLUTION - voxel_indices.float()
        )
        if offsets_float.min() < -1e-3 or offsets_float.max() > 1 + 1e-3:
            raise ShapeLatentSidecarError(f"dual vertices out of range: {source_label}")
        offsets_u8 = (torch.clamp(offsets_float, 0, 1) * 255).to(torch.uint8)
        result["offsets_u8"] = offsets_u8.contiguous()
        result["intersected_u8"] = intersected.bool().to(dtype=torch.uint8).contiguous()
    quantization_seconds = time.perf_counter() - quantization_started

    release_started = time.perf_counter()
    del dual_vertices, intersected
    if not indices_only:
        del offsets_float, offsets_u8
    del core_vertices, core_faces, vertices_tensor, faces_tensor
    intermediate_release_seconds = time.perf_counter() - release_started
    timings: dict[str, float | int] = {
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "dual_grid_voxel_count": len(result["voxel_indices"]),
        "validation_seconds": validation_seconds,
        "input_tensor_prepare_seconds": input_tensor_prepare_seconds,
        "wrapper_setup_seconds": wrapper_setup_seconds,
        "raw_core_seconds": raw_core_seconds,
        "quantization_seconds": quantization_seconds,
        "intermediate_release_seconds": intermediate_release_seconds,
        "total_seconds": time.perf_counter() - total_started,
    }
    return (result, timings) if return_timings else result


def dual_grid_r16_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    source_label: str = "in-memory R16 mesh",
) -> dict[str, np.ndarray]:
    tensors = dual_grid_r16_tensors(
        vertices,
        faces,
        source_label=source_label,
    )
    return {
        "voxel_indices": tensors["voxel_indices"].cpu().numpy(),
        "offsets_u8": tensors["offsets_u8"].cpu().numpy(),
        "intersected_u8": tensors["intersected_u8"].cpu().numpy(),
    }


def dual_grid_r16_glb(glb_path: Path) -> dict[str, np.ndarray]:
    """Decode one GLB, then use the representation-neutral array path."""
    import trimesh

    mesh = trimesh.load(glb_path, file_type="glb", force="mesh", process=False)
    return dual_grid_r16_arrays(
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        source_label=str(glb_path),
    )


def _voxelize_pair(glb_root: str, scene_id: str, object_id: str, view_index: int,
                   pair_key: str, glb_relative: str, glb_sha256: str) -> dict[str, Any]:
    """Worker: rasterize one pair GLB; returns arrays or a skip record."""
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
    base = {
        "scene_id": scene_id,
        "object_id": object_id,
        "view_index": view_index,
        "pair_key": pair_key,
        "source_glb_sha256": glb_sha256,
    }
    glb_path = Path(glb_root) / Path(scene_id) / "objects" / object_id / glb_relative
    try:
        base["dual_grid"] = dual_grid_r16_glb(glb_path)
    except ShapeLatentSidecarError as exc:
        base["skip_reason"] = str(exc)
    return base


def load_shape_encoder(
    enc_pretrained: str = DEFAULT_ENC_PRETRAINED, device: str = "cuda"
):
    """Load the pretrained TRELLIS.2 shape VAE encoder for inference."""
    import torch

    import pixal3d.models as models

    encoder = models.from_pretrained(enc_pretrained).eval().to(device)
    torch.set_grad_enabled(False)
    return encoder


def encode_dual_grid_batch(
    encoder,
    dual_grids: Sequence[Mapping[str, Any]],
    *,
    device: str = "cuda",
    return_timings: bool = False,
):
    """Encode multiple independent dual grids in one sparse VAE forward pass.

    The leading sparse coordinate is the batch id, so convolution neighborhoods
    cannot cross pair boundaries.  Inputs are packed into one CPU coordinate
    tensor and one uint8 feature tensor before the device transfer.  The entire
    output is copied back once, then split and lexicographically canonicalized
    per pair.  ``return_timings`` uses CUDA events without adding intermediate
    device synchronizations.
    """
    import torch

    from pixal3d.modules import sparse as sp

    if not dual_grids:
        raise ShapeLatentSidecarError("cannot encode an empty dual-grid batch")

    def tensor(value, *, dtype):
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", dtype=dtype).contiguous()
        return torch.as_tensor(np.asarray(value), dtype=dtype).contiguous()

    pack_started = time.perf_counter()
    prepared = []
    total_voxels = 0
    for batch_index, dual_grid in enumerate(dual_grids):
        voxel_indices = tensor(dual_grid["voxel_indices"], dtype=torch.int32)
        offsets_u8 = tensor(dual_grid["offsets_u8"], dtype=torch.uint8)
        intersected_u8 = tensor(dual_grid["intersected_u8"], dtype=torch.uint8)
        count = len(voxel_indices)
        if (
            voxel_indices.shape != (count, 3)
            or offsets_u8.shape != (count, 3)
            or intersected_u8.shape != (count, 3)
            or count == 0
        ):
            raise ShapeLatentSidecarError(
                f"invalid dual-grid tensor shapes at batch index {batch_index}"
            )
        prepared.append((voxel_indices, offsets_u8, intersected_u8))
        total_voxels += count

    coords4_cpu = torch.empty((total_voxels, 4), dtype=torch.int32)
    features_u8_cpu = torch.empty((total_voxels, 6), dtype=torch.uint8)
    offset = 0
    for batch_index, (voxel_indices, offsets_u8, intersected_u8) in enumerate(prepared):
        end = offset + len(voxel_indices)
        coords4_cpu[offset:end, 0] = batch_index
        coords4_cpu[offset:end, 1:] = voxel_indices
        features_u8_cpu[offset:end, :3] = offsets_u8
        features_u8_cpu[offset:end, 3:] = intersected_u8
        offset = end
    pack_seconds = time.perf_counter() - pack_started

    target_device = torch.device(device)
    cuda_events = None
    if target_device.type == "cuda":
        cuda_events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        cuda_events[0].record()
    transfer_started = time.perf_counter()
    coords4 = coords4_cpu.to(target_device)
    features = features_u8_cpu.to(target_device).float()
    offsets = features[:, :3] / 255.0
    intersected = features[:, 3:]
    if cuda_events is not None:
        cuda_events[1].record()
    transfer_wall_seconds = time.perf_counter() - transfer_started

    vertices_st = sp.SparseTensor(offsets, coords4)
    intersected_st = vertices_st.replace(intersected)
    encode_started = time.perf_counter()
    with torch.inference_mode():
        z = encoder(vertices_st, intersected_st)
    if cuda_events is not None:
        cuda_events[2].record()
    encode_wall_seconds = time.perf_counter() - encode_started

    copy_started = time.perf_counter()
    coords4_np = np.ascontiguousarray(z.coords.detach().cpu().numpy(), dtype=np.int32)
    feats_np_all = np.ascontiguousarray(z.feats.detach().float().cpu().numpy(), dtype=np.float32)
    if cuda_events is not None:
        cuda_events[3].record()
        cuda_events[3].synchronize()
    copy_wall_seconds = time.perf_counter() - copy_started

    post_started = time.perf_counter()
    if coords4_np.ndim != 2 or coords4_np.shape[1:] != (4,):
        raise ShapeLatentSidecarError(
            f"unexpected latent coordinate shape {coords4_np.shape}"
        )
    if feats_np_all.shape != (len(coords4_np), LATENT_CHANNELS):
        raise ShapeLatentSidecarError(
            f"unexpected latent shape {feats_np_all.shape}; "
            f"expected ({len(coords4_np)}, {LATENT_CHANNELS})"
        )
    if not np.isfinite(feats_np_all).all():
        raise ShapeLatentSidecarError("non-finite latent in encoder output")

    outputs = []
    batch_ids = coords4_np[:, 0]
    if np.any(batch_ids < 0) or np.any(batch_ids >= len(dual_grids)):
        raise ShapeLatentSidecarError("encoder returned an invalid sparse batch id")
    for batch_index in range(len(dual_grids)):
        selected = batch_ids == batch_index
        coords_np = np.ascontiguousarray(coords4_np[selected, 1:], dtype=np.int32)
        feats_np = np.ascontiguousarray(feats_np_all[selected], dtype=np.float32)
        if len(coords_np) == 0:
            raise ShapeLatentSidecarError(
                f"empty latent at batch index {batch_index}"
            )
        if int(coords_np.max()) >= LATENT_GRID_RESOLUTION or int(coords_np.min()) < 0:
            raise ShapeLatentSidecarError("latent coords out of the 64^3 grid")
        order = np.lexsort((coords_np[:, 2], coords_np[:, 1], coords_np[:, 0]))
        coords_np = np.ascontiguousarray(coords_np[order])
        feats_np = np.ascontiguousarray(feats_np[order])
        if len(coords_np) > 1 and np.any(
            np.all(coords_np[1:] == coords_np[:-1], axis=1)
        ):
            raise ShapeLatentSidecarError("duplicate latent coordinates")
        outputs.append((coords_np, feats_np))
    postprocess_seconds = time.perf_counter() - post_started

    timings = {
        "batch_pair_count": len(dual_grids),
        "batch_dual_voxel_count": total_voxels,
        "pack_seconds": pack_seconds,
        "transfer_submit_wall_seconds": transfer_wall_seconds,
        "encode_submit_wall_seconds": encode_wall_seconds,
        "device_to_host_wall_seconds": copy_wall_seconds,
        "postprocess_seconds": postprocess_seconds,
    }
    if cuda_events is not None:
        timings.update(
            {
                "host_to_device_seconds": cuda_events[0].elapsed_time(cuda_events[1]) / 1000.0,
                "encoder_seconds": cuda_events[1].elapsed_time(cuda_events[2]) / 1000.0,
                "device_to_host_seconds": cuda_events[2].elapsed_time(cuda_events[3]) / 1000.0,
            }
        )
    else:
        timings.update(
            {
                "host_to_device_seconds": transfer_wall_seconds,
                "encoder_seconds": encode_wall_seconds,
                "device_to_host_seconds": copy_wall_seconds,
            }
        )
    return (outputs, timings) if return_timings else outputs


def encode_dual_grid(encoder, dual_grid: Mapping[str, Any], *, device: str = "cuda"):
    """Encode one quantized dual grid into canonical contract payload arrays."""
    return encode_dual_grid_batch(encoder, [dual_grid], device=device)[0]


def ss_voxel_gate(latent_coords: np.ndarray, ss_coords: np.ndarray) -> dict[str, Any]:
    """Compare SLat token cells with the SS voxel cells on the 64^3 lattice."""
    a = set(map(tuple, latent_coords.astype(np.int64)))
    b = set(map(tuple, ss_coords.astype(np.int64)))
    intersection = a & b
    union = a | b
    only_slat = sorted(a - b)
    only_ss = sorted(b - a)
    iou = len(intersection) / len(union) if union else 0.0
    return {
        "iou": iou,
        "coords_set_equal_ss": not only_slat and not only_ss,
        "slat_token_count": len(a),
        "ss_voxel_count": len(b),
        "intersection": len(intersection),
        "union": len(union),
        "only_ss_count": len(only_ss),
        "only_slat_count": len(only_slat),
        "only_ss_sample": [list(map(int, c)) for c in only_ss[:MISMATCH_SAMPLE_LIMIT]],
        "only_slat_sample": [list(map(int, c)) for c in only_slat[:MISMATCH_SAMPLE_LIMIT]],
    }


def _sha256_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def encoder_identity(enc_pretrained: str) -> dict[str, Any]:
    """SHA-256 of the encoder config/weights plus this module's source."""
    identity: dict[str, Any] = {"enc_pretrained": enc_pretrained}
    try:
        config_path = Path(f"{enc_pretrained}.json")
        weights_path = Path(f"{enc_pretrained}.safetensors")
        if not (config_path.exists() and weights_path.exists()):
            from huggingface_hub import hf_hub_download

            parts = enc_pretrained.split("/")
            repo_id = "/".join(parts[:2])
            base = "/".join(parts[2:])
            config_path = Path(hf_hub_download(repo_id, f"{base}.json"))
            weights_path = Path(hf_hub_download(repo_id, f"{base}.safetensors"))
        identity["config_sha256"] = sha256_file(config_path)
        identity["weights_sha256"] = sha256_file(weights_path)
    except Exception as exc:
        identity["error"] = f"{type(exc).__name__}: {exc}"
    identity["preprocessor_source_sha256"] = sha256_file(Path(__file__))
    return identity


def _condition_info(
    pair_data_root: Path | None, scene_id: str, object_id: str, view_index: int
) -> dict[str, Any]:
    if pair_data_root is None:
        return {"condition_npz_path": None, "condition_npz_sha256": None,
                "local_to_world": None}
    npz_path = (
        pair_data_root / Path(scene_id) / "objects" / object_id
        / "data" / f"{view_index:04d}.npz"
    )
    if not npz_path.exists():
        raise ShapeLatentSidecarError(f"condition NPZ missing: {npz_path}")
    with np.load(npz_path) as data:
        local_to_world = np.asarray(data["local_to_world"], np.float64)
    return {
        "condition_npz_path": str(npz_path),
        "condition_npz_sha256": sha256_file(npz_path),
        "local_to_world": local_to_world.tolist(),
    }


def _non_target_sources(
    glb_root: Path,
    pair_data_root: Path | None,
    scene_id: str,
    target_object_id: str,
    view_index: int,
    room_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Same-view GLBs of every other object in the room, for surface-field."""
    rows = []
    for object_row in room_manifest.get("objects", []):
        object_id = str(object_row["object_id"])
        if object_id == target_object_id:
            continue
        object_manifest = _read_json(
            glb_root / Path(scene_id) / "objects" / object_id / "manifest.json"
        )
        match = [
            p for p in object_manifest.get("pairs", [])
            if int(p["view_index"]) == view_index
        ]
        if not match:
            continue
        pair = match[0]
        entry: dict[str, Any] = {
            "source_id": object_id,
            "glb_path": f"{scene_id}/objects/{object_id}/{pair['glb_path']}",
            "glb_sha256": pair["glb_sha256"],
            "local_to_world": None,
        }
        if pair_data_root is not None:
            npz_path = (
                pair_data_root / Path(scene_id) / "objects" / object_id
                / "data" / f"{view_index:04d}.npz"
            )
            if npz_path.exists():
                with np.load(npz_path) as data:
                    entry["local_to_world"] = np.asarray(
                        data["local_to_world"], np.float64
                    ).tolist()
        rows.append(entry)
    rows.sort(key=lambda row: row["source_id"].encode("utf-8"))
    return rows


def _validate_room_output(room_root: Path, *, scene_id: str) -> dict[str, Any]:
    manifest = _read_json(room_root / "manifest.json")
    if (
        manifest.get("schema_version") != SHAPE_LATENT_ROOM_SCHEMA
        or manifest.get("complete") is not True
        or manifest.get("scene_id") != scene_id
    ):
        raise ShapeLatentSidecarError(f"shape-latent room manifest mismatch: {scene_id}")
    return manifest


@dataclass(frozen=True)
class _RoomCounts:
    accepted: int = 0
    rejected: int = 0
    skipped: int = 0


def publish_shape_latent_room(
    *,
    output_root: Path,
    scene_id: str,
    source_run_identity_sha256: str,
    accepted_rows: Sequence[Mapping[str, Any]],
    rejected_rows: Sequence[Mapping[str, Any]],
    skipped_rows: Sequence[Mapping[str, Any]],
    enc_pretrained: str,
    min_free_space_gib: float,
) -> ShapeLatentRoomResult:
    """Write one room's latent NPZ pairs plus manifests, staged then atomic."""
    started = time.perf_counter()
    final_root = output_root / Path(scene_id)
    if final_root.exists() or final_root.is_symlink():
        manifest = _validate_room_output(final_root, scene_id=scene_id)
        return ShapeLatentRoomResult(
            scene_id=scene_id,
            object_count=int(manifest["object_count"]),
            pair_count=int(manifest["accepted_pair_count"]),
            skipped_pair_count=int(manifest["skipped_pair_count"]),
            low_iou_pair_count=int(manifest["rejected_pair_count"]),
            elapsed_seconds=time.perf_counter() - started,
            status="resume-validated",
        )
    ensure_min_free_space(
        output_root,
        estimated_write_bytes=len(accepted_rows) * PAIR_OUTPUT_BOUND_BYTES + 16 * 1024 ** 2,
        min_free_space_gib=min_free_space_gib,
    )
    staging_root = output_root / "._staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="shape-latent-room-", dir=staging_root))
    try:
        by_object: dict[str, dict[str, list]] = {}
        for kind, rows in (
            ("accepted", accepted_rows),
            ("rejected", rejected_rows),
            ("skipped", skipped_rows),
        ):
            for row in rows:
                bucket = by_object.setdefault(
                    str(row["object_id"]), {"accepted": [], "rejected": [], "skipped": []}
                )
                bucket[kind].append(dict(row))
        object_rows = []
        accepted_count = rejected_count = skipped_count = 0
        for object_id in sorted(by_object):
            bucket = by_object[object_id]
            object_stage = stage / "objects" / object_id
            manifest_pairs = []
            for entry in sorted(
                bucket["accepted"], key=lambda item: int(item["view_index"])
            ):
                view_index = int(entry["view_index"])
                relative = Path("shape_latent") / f"view{view_index:02d}.npz"
                npz_path = object_stage / relative
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                coords = np.ascontiguousarray(entry["coords"], dtype=np.int32)
                feats = np.ascontiguousarray(entry["feats"], dtype=np.float32)
                with npz_path.open("xb") as handle:
                    np.savez_compressed(handle, coords=coords, feats=feats)
                    handle.flush()
                    os.fsync(handle.fileno())
                manifest_pairs.append(
                    {
                        "pair_key": entry["pair_key"],
                        "view_index": view_index,
                        "latent_path": relative.as_posix(),
                        "latent_sha256": sha256_file(npz_path),
                        "latent_size_bytes": npz_path.stat().st_size,
                        "coords_payload_sha256": _sha256_bytes(coords.tobytes()),
                        "coords_feats_payload_sha256": _sha256_bytes(
                            coords.tobytes() + feats.tobytes()
                        ),
                        "token_count": int(len(coords)),
                        "dual_grid_voxel_count": int(entry["dual_grid_voxel_count"]),
                        "source_glb_path": entry["source_glb_path"],
                        "source_glb_sha256": entry["source_glb_sha256"],
                        "ss_voxel_path": entry["ss_voxel_path"],
                        "ss_voxel_sha256": entry["ss_voxel_sha256"],
                        "coords_set_equal_ss": entry["gate"]["coords_set_equal_ss"],
                        "ss_gate": entry["gate"],
                        "condition_npz_path": entry["condition_npz_path"],
                        "condition_npz_sha256": entry["condition_npz_sha256"],
                        "local_to_world": entry["local_to_world"],
                        "non_target_sources": entry["non_target_sources"],
                    }
                )
            rejected_pairs = [
                {
                    "pair_key": row["pair_key"],
                    "view_index": int(row["view_index"]),
                    "reason": "ss-gate",
                    "ss_gate": row["gate"],
                    "source_glb_sha256": row["source_glb_sha256"],
                    "ss_voxel_path": row["ss_voxel_path"],
                    "ss_voxel_sha256": row["ss_voxel_sha256"],
                }
                for row in sorted(
                    bucket["rejected"], key=lambda item: int(item["view_index"])
                )
            ]
            skipped_pairs = [
                {
                    "pair_key": row["pair_key"],
                    "view_index": int(row["view_index"]),
                    "reason": row["skip_reason"],
                }
                for row in sorted(
                    bucket["skipped"], key=lambda item: int(item["view_index"])
                )
            ]
            object_manifest = {
                "schema_version": SHAPE_LATENT_OBJECT_SCHEMA,
                "complete": True,
                "scene_id": scene_id,
                "object_id": object_id,
                "source_glb_run_identity_sha256": source_run_identity_sha256,
                "enc_pretrained": enc_pretrained,
                "dual_grid_resolution": DUAL_GRID_RESOLUTION,
                "latent_grid_resolution": LATENT_GRID_RESOLUTION,
                "latent_channels": LATENT_CHANNELS,
                "ss_iou_accept_threshold": SS_IOU_ACCEPT_THRESHOLD,
                "accepted_pair_count": len(manifest_pairs),
                "rejected_pair_count": len(rejected_pairs),
                "skipped_pair_count": len(skipped_pairs),
                "pairs": manifest_pairs,
                "rejected_pairs": rejected_pairs,
                "skipped_pairs": skipped_pairs,
            }
            write_json_new(object_stage / "manifest.json", object_manifest)
            object_rows.append(
                {
                    "object_id": object_id,
                    "accepted_pair_count": len(manifest_pairs),
                    "rejected_pair_count": len(rejected_pairs),
                    "skipped_pair_count": len(skipped_pairs),
                    "manifest_sha256": sha256_file(object_stage / "manifest.json"),
                }
            )
            accepted_count += len(manifest_pairs)
            rejected_count += len(rejected_pairs)
            skipped_count += len(skipped_pairs)
        manifest = {
            "schema_version": SHAPE_LATENT_ROOM_SCHEMA,
            "complete": True,
            "scene_id": scene_id,
            "source_glb_run_identity_sha256": source_run_identity_sha256,
            "enc_pretrained": enc_pretrained,
            "dual_grid_resolution": DUAL_GRID_RESOLUTION,
            "latent_grid_resolution": LATENT_GRID_RESOLUTION,
            "latent_channels": LATENT_CHANNELS,
            "ss_iou_accept_threshold": SS_IOU_ACCEPT_THRESHOLD,
            "object_count": len(object_rows),
            "accepted_pair_count": accepted_count,
            "rejected_pair_count": rejected_count,
            "skipped_pair_count": skipped_count,
            "objects": object_rows,
        }
        write_json_new(stage / "manifest.json", manifest)
        final_root.parent.mkdir(parents=True, exist_ok=True)
        if final_root.exists() or final_root.is_symlink():
            raise ShapeLatentSidecarError(
                f"foreign shape-latent room appeared: {final_root}"
            )
        os.replace(stage, final_root)
        return ShapeLatentRoomResult(
            scene_id=scene_id,
            object_count=len(object_rows),
            pair_count=accepted_count,
            skipped_pair_count=skipped_count,
            low_iou_pair_count=rejected_count,
            elapsed_seconds=time.perf_counter() - started,
            status="completed",
        )
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def _room_pair_tasks(
    glb_root: Path,
    scene_id: str,
    selection: Mapping[str, Mapping[str, Sequence[int]]] | None,
) -> list[tuple[str, ...]]:
    room_root = glb_root / Path(scene_id)
    room_manifest = _read_json(room_root / "manifest.json")
    if room_manifest.get("complete") is not True:
        raise ShapeLatentSidecarError(f"source GLB room is incomplete: {scene_id}")
    selected = None if selection is None else selection.get(scene_id, {})
    tasks = []
    for object_row in room_manifest.get("objects", []):
        object_id = str(object_row["object_id"])
        if selected is not None and object_id not in selected:
            continue
        object_manifest = _read_json(room_root / "objects" / object_id / "manifest.json")
        if object_manifest.get("complete") is not True:
            raise ShapeLatentSidecarError(
                f"source GLB object is incomplete: {scene_id}/{object_id}"
            )
        wanted = None if selected is None else set(int(v) for v in selected[object_id])
        for pair in object_manifest.get("pairs", []):
            view_index = int(pair["view_index"])
            if wanted is not None and view_index not in wanted:
                continue
            tasks.append(
                (
                    scene_id,
                    object_id,
                    view_index,
                    str(pair["pair_key"]),
                    str(pair["glb_path"]),
                    str(pair["glb_sha256"]),
                )
            )
    return tasks


def finalize_root_manifest(
    output_root: Path, *, expected_rooms: Sequence[str]
) -> dict[str, Any] | None:
    """Atomically publish the completion manifest once every room exists."""
    import hashlib

    output_root = Path(output_root)
    rooms = []
    accepted = rejected = skipped = objects = 0
    pair_digest = hashlib.sha256()
    rejection_inventory = []
    for scene_id in sorted(expected_rooms, key=lambda value: value.encode("utf-8")):
        manifest_path = output_root / Path(scene_id) / "manifest.json"
        if not manifest_path.exists():
            return None
        manifest = _read_json(manifest_path)
        rooms.append(
            {"scene_id": scene_id, "manifest_sha256": sha256_file(manifest_path)}
        )
        accepted += int(manifest["accepted_pair_count"])
        rejected += int(manifest["rejected_pair_count"])
        skipped += int(manifest["skipped_pair_count"])
        objects += int(manifest["object_count"])
        for object_row in manifest["objects"]:
            object_manifest = _read_json(
                output_root / Path(scene_id) / "objects"
                / str(object_row["object_id"]) / "manifest.json"
            )
            for pair in object_manifest["pairs"]:
                pair_digest.update(pair["pair_key"].encode("utf-8"))
                pair_digest.update(b"\n")
            for row in object_manifest["rejected_pairs"]:
                rejection_inventory.append(
                    {
                        "scene_id": scene_id,
                        "object_id": str(object_row["object_id"]),
                        "pair_key": row["pair_key"],
                        "reason": row["reason"],
                        "iou": row["ss_gate"]["iou"],
                    }
                )
    manifest = {
        "schema_version": SHAPE_LATENT_RUN_SCHEMA,
        "complete": True,
        "expected_room_count": len(expected_rooms),
        "completed_room_count": len(rooms),
        "object_count": objects,
        "expected_pair_count": accepted + rejected + skipped,
        "accepted_pair_count": accepted,
        "rejected_pair_count": rejected,
        "skipped_pair_count": skipped,
        "accepted_pair_set_sha256": pair_digest.hexdigest(),
        "rejection_inventory": rejection_inventory,
        "rooms": rooms,
    }
    atomic_json(output_root / "manifest.json", manifest)
    return manifest


def run_shape_latent_sidecar(
    glb_root: str | Path,
    output_root: str | Path,
    *,
    ss_voxel_root: str | Path,
    pair_data_root: str | Path | None = None,
    selection: Mapping[str, Mapping[str, Sequence[int]]] | None = None,
    room_ids: Sequence[str] | None = None,
    rank: int = 0,
    world_size: int = 1,
    workers: int = 8,
    device: str = "cuda",
    enc_pretrained: str = DEFAULT_ENC_PRETRAINED,
    encoder_factory: Callable[[], Any] | None = None,
    min_free_space_gib: float = MIN_FREE_SPACE_GIB,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Stream rooms: CPU workers rasterize pairs, the parent encodes/publishes."""
    if isinstance(workers, bool) or workers < 1 or workers > 64:
        raise ShapeLatentSidecarError("workers must be in [1, 64]")
    if rank < 0 or world_size < 1 or rank >= world_size:
        raise ShapeLatentSidecarError("invalid rank/world_size")
    started = time.perf_counter()
    if selection is not None:
        room_ids = sorted(selection, key=lambda value: value.encode("utf-8"))
    inventory = build_shape_latent_inventory(glb_root, room_ids=room_ids)
    voxel_root = Path(ss_voxel_root).expanduser().resolve()
    data_root = (
        Path(pair_data_root).expanduser().resolve() if pair_data_root else None
    )
    output = Path(output_root).expanduser().resolve()
    prepare_sidecar_root(
        output,
        {
            "schema_version": SHAPE_LATENT_RUN_SCHEMA,
            "source_glb_root": str(inventory.glb_root),
            "source_glb_run_identity_sha256": inventory.source_run_identity_sha256,
            "ss_voxel_root": str(voxel_root),
            "pair_data_root": str(data_root) if data_root else None,
            "enc_pretrained": enc_pretrained,
            "encoder_identity": encoder_identity(enc_pretrained)
            if encoder_factory is None
            else {"enc_pretrained": enc_pretrained, "factory": "injected"},
            "dual_grid_resolution": DUAL_GRID_RESOLUTION,
            "latent_grid_resolution": LATENT_GRID_RESOLUTION,
            "latent_channels": LATENT_CHANNELS,
            "coords_dtype": "int32",
            "feats_dtype": "float32",
            "coords_order": "lexicographic-xyz",
            "ss_iou_accept_threshold": SS_IOU_ACCEPT_THRESHOLD,
            "quantization": "uint8-intra-voxel-offsets-upstream-parity-v1",
            "normalization": "none-r16-local-vertices-trusted-v1",
            "dual_grid_cache": "streamed-not-persisted",
            "selection": None if selection is None else {
                scene: {obj: sorted(int(v) for v in views)
                        for obj, views in sorted(objs.items())}
                for scene, objs in sorted(selection.items())
            },
        },
        error=ShapeLatentSidecarError,
    )
    stop_path = output / "STOP"
    if stop_path.exists():
        raise ShapeLatentSidecarError(f"stop marker exists: {stop_path}")

    shard = [
        scene_id
        for index, scene_id in enumerate(inventory.room_ids)
        if index % world_size == rank
    ]
    pending_rooms = [
        scene_id for scene_id in shard if not (output / Path(scene_id)).exists()
    ]
    resumed = len(shard) - len(pending_rooms)

    if encoder_factory is None:
        encoder = load_shape_encoder(enc_pretrained, device=device)
    else:
        encoder = encoder_factory()

    results: list[ShapeLatentRoomResult] = []
    progress = None
    if show_progress:
        from tqdm.auto import tqdm

        progress = tqdm(
            total=len(pending_rooms),
            desc=f"Shape latent rooms (rank {rank}/{world_size})",
            unit="room",
            dynamic_ncols=True,
        )

    def _finish_row(raw: Mapping[str, Any], room_manifest: Mapping[str, Any]):
        """Encode + gate one rasterized pair; route to accepted or rejected."""
        coords, feats = encode_dual_grid(encoder, raw["dual_grid"], device=device)
        scene_id = raw["scene_id"]
        object_id = raw["object_id"]
        view_index = int(raw["view_index"])
        ss_path = (
            voxel_root / Path(scene_id) / "objects" / object_id
            / f"ss_voxel/{view_index:04d}.npz"
        )
        if not ss_path.exists():
            raise ShapeLatentSidecarError(f"SS voxel artifact missing: {ss_path}")
        with np.load(ss_path) as data:
            gate = ss_voxel_gate(coords, data["coords"])
        base = {
            "object_id": object_id,
            "view_index": view_index,
            "pair_key": raw["pair_key"],
            "source_glb_path": f"{scene_id}/objects/{object_id}/data/{view_index:04d}.glb",
            "source_glb_sha256": raw["source_glb_sha256"],
            "ss_voxel_path": str(ss_path),
            "ss_voxel_sha256": sha256_file(ss_path),
            "gate": gate,
        }
        if gate["iou"] < SS_IOU_ACCEPT_THRESHOLD:
            return "rejected", base
        base.update(
            {
                "coords": coords,
                "feats": feats,
                "dual_grid_voxel_count": int(len(raw["dual_grid"]["voxel_indices"])),
                **_condition_info(data_root, scene_id, object_id, view_index),
                "non_target_sources": _non_target_sources(
                    inventory.glb_root, data_root, scene_id, object_id,
                    view_index, room_manifest,
                ),
            }
        )
        return "accepted", base

    def _publish(scene_id, accepted, rejected, skipped) -> None:
        result = publish_shape_latent_room(
            output_root=output,
            scene_id=scene_id,
            source_run_identity_sha256=inventory.source_run_identity_sha256,
            accepted_rows=accepted,
            rejected_rows=rejected,
            skipped_rows=skipped,
            enc_pretrained=enc_pretrained,
            min_free_space_gib=min_free_space_gib,
        )
        results.append(result)
        if progress is not None:
            progress.update(1)
            progress.set_postfix(
                accepted=sum(row.pair_count for row in results),
                rejected=sum(row.low_iou_pair_count for row in results),
            )
        atomic_json(
            output / f"progress_rank{rank:02d}.json",
            {
                "schema_version": SHAPE_LATENT_RUN_SCHEMA,
                "rank": rank,
                "world_size": world_size,
                "completed_room_count": len(results) + resumed,
                "expected_room_count": len(shard),
                "accepted_pair_count": sum(row.pair_count for row in results),
                "rejected_pair_count": sum(row.low_iou_pair_count for row in results),
                "skipped_pair_count": sum(row.skipped_pair_count for row in results),
                "elapsed_seconds": time.perf_counter() - started,
                "workers": workers,
            },
        )

    try:
        if workers == 1:
            for scene_id in pending_rooms:
                if stop_path.exists():
                    raise ShapeLatentSidecarError("stop requested")
                room_manifest = _read_json(
                    inventory.glb_root / Path(scene_id) / "manifest.json"
                )
                accepted, rejected, skipped = [], [], []
                for task in _room_pair_tasks(inventory.glb_root, scene_id, selection):
                    raw = _voxelize_pair(str(inventory.glb_root), *task)
                    if "skip_reason" in raw:
                        skipped.append(raw)
                        continue
                    kind, row = _finish_row(raw, room_manifest)
                    (accepted if kind == "accepted" else rejected).append(row)
                _publish(scene_id, accepted, rejected, skipped)
        else:
            import multiprocessing as mp

            context = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
                for scene_id in pending_rooms:
                    if stop_path.exists():
                        raise ShapeLatentSidecarError("stop requested")
                    room_manifest = _read_json(
                        inventory.glb_root / Path(scene_id) / "manifest.json"
                    )
                    tasks = _room_pair_tasks(inventory.glb_root, scene_id, selection)
                    accepted, rejected, skipped = [], [], []
                    pending: dict[Any, tuple[str, ...]] = {}
                    task_iterator = iter(tasks)
                    for _ in range(min(len(tasks), workers * 2)):
                        task = next(task_iterator, None)
                        if task is not None:
                            pending[
                                executor.submit(
                                    _voxelize_pair, str(inventory.glb_root), *task
                                )
                            ] = task
                    while pending:
                        done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                        for future in done:
                            task = pending.pop(future)
                            try:
                                raw = future.result()
                            except Exception as exc:
                                raise ShapeLatentSidecarError(
                                    f"voxelize worker failed for {task[:3]}: {exc}"
                                ) from exc
                            if "skip_reason" in raw:
                                skipped.append(raw)
                            else:
                                kind, row = _finish_row(raw, room_manifest)
                                (accepted if kind == "accepted" else rejected).append(row)
                            del raw
                            next_task = next(task_iterator, None)
                            if next_task is not None:
                                pending[
                                    executor.submit(
                                        _voxelize_pair, str(inventory.glb_root), *next_task
                                    )
                                ] = next_task
                    _publish(scene_id, accepted, rejected, skipped)
    except Exception:
        stop_path.touch(exist_ok=True)
        raise
    finally:
        if progress is not None:
            progress.close()

    root_manifest = None
    if world_size == 1:
        root_manifest = finalize_root_manifest(
            output, expected_rooms=inventory.room_ids
        )

    return {
        "schema_version": SHAPE_LATENT_RUN_SCHEMA,
        "rank": rank,
        "world_size": world_size,
        "shard_room_count": len(shard),
        "resumed_room_count": resumed,
        "completed_room_count": len(results),
        "accepted_pair_count": sum(row.pair_count for row in results),
        "rejected_pair_count": sum(row.low_iou_pair_count for row in results),
        "skipped_pair_count": sum(row.skipped_pair_count for row in results),
        "root_manifest_complete": bool(root_manifest and root_manifest.get("complete")),
        "elapsed_seconds": time.perf_counter() - started,
        "workers": workers,
    }


__all__ = [
    "DEFAULT_ENC_PRETRAINED",
    "DUAL_GRID_RESOLUTION",
    "LATENT_CHANNELS",
    "LATENT_GRID_RESOLUTION",
    "SHAPE_LATENT_OBJECT_SCHEMA",
    "SHAPE_LATENT_ROOM_SCHEMA",
    "SHAPE_LATENT_RUN_SCHEMA",
    "SS_IOU_ACCEPT_THRESHOLD",
    "ShapeLatentRoomResult",
    "ShapeLatentSidecarError",
    "build_shape_latent_inventory",
    "dual_grid_r16_arrays",
    "dual_grid_r16_tensors",
    "dual_grid_r16_glb",
    "encode_dual_grid",
    "encode_dual_grid_batch",
    "encoder_identity",
    "finalize_root_manifest",
    "load_shape_encoder",
    "o_voxel_extension_identity",
    "projected_dual_grid_voxel_estimate",
    "publish_shape_latent_room",
    "run_shape_latent_sidecar",
    "ss_voxel_gate",
]
