"""Batched canonical-mesh visibility rasterization with nvdiffrast."""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class _LockTimer:
    """Acquire a shared GPU lock per unit of work, accounting for the wait.

    Holding the lock for a whole candidate budget lets one multi-million
    triangle scene stall every other worker on the same GPU; acquiring it per
    batch bounds that blocking to one batch.
    """

    def __init__(self, lock: Any | None) -> None:
        self._lock = lock
        self.wait_seconds = 0.0
        self.acquisitions = 0

    @contextlib.contextmanager
    def hold(self):
        if self._lock is None:
            yield
            return
        started = time.monotonic()
        with self._lock:
            self.wait_seconds += time.monotonic() - started
            self.acquisitions += 1
            yield


class VisibilityRasterError(RuntimeError):
    """Raised when the GPU prepass cannot satisfy its geometry contract."""


# One long-lived rasterization context per GPU. Independent contexts on the
# same GPU contend badly, so every caller in one process shares the cached
# context; per-GPU serialization is enforced by the caller's semaphore.
_CONTEXT_LOCK = threading.Lock()
_CONTEXT_CACHE: dict[int, Any] = {}

# Cap on batch x vertices for the per-batch camera tensor (~384 MB at fp32x3).
_VERTEX_VIEW_BUDGET = 32_000_000


def _cuda_context(device_index: int):
    import nvdiffrast.torch as dr

    with _CONTEXT_LOCK:
        context = _CONTEXT_CACHE.get(device_index)
        if context is None:
            import torch

            context = dr.RasterizeCudaContext(
                device=torch.device(f"cuda:{device_index}")
            )
            _CONTEXT_CACHE[device_index] = context
        return context


def _mesh_arrays(
    geometry: dict[str, Any], corpus_root: Path
) -> tuple[np.ndarray, np.ndarray]:
    path = Path(geometry["path"])
    if not path.is_absolute():
        path = corpus_root / path
    with np.load(path, allow_pickle=False) as payload:
        if geometry["kind"] == "comob-v2-composition-cache":
            vertices = np.asarray(payload[geometry["vertices_key"]], dtype=np.float64)
            vertices /= float(geometry["vertices_grid_denominator"])
            faces = np.asarray(payload[geometry["faces_key"]], dtype=np.int64)
        elif geometry["kind"] == "content-addressed-primitive-npz":
            vertices = np.asarray(payload["vertices"], dtype=np.float64)
            faces = np.asarray(payload["faces"], dtype=np.int64)
        else:
            raise VisibilityRasterError(
                f"unsupported geometry kind: {geometry['kind']!r}"
            )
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
        raise VisibilityRasterError(f"invalid mesh arrays: {path}")
    return vertices, faces


def _scene_arrays(
    contract: dict[str, Any], corpus_root: Path, target_id: str, *, vertices_dtype=np.float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    vertex_chunks: list[np.ndarray] = []
    face_chunks: list[np.ndarray] = []
    triangle_label_chunks: list[np.ndarray] = []
    target_face_chunks: list[np.ndarray] = []
    vertex_offset = 0
    object_metrics = []
    for row in contract["objects"]:
        vertices, faces = _mesh_arrays(row["geometry"], corpus_root)
        affine = np.asarray(row["source_local_to_render_world"], dtype=np.float64)
        world = vertices @ affine[:3, :3].T + affine[:3, 3]
        expected = np.asarray(row["render_world_bounds"], dtype=np.float64)
        actual = np.asarray((world.min(axis=0), world.max(axis=0)), dtype=np.float64)
        bounds_error = float(np.max(np.abs(actual - expected)))
        if bounds_error > 2.0e-6:
            raise VisibilityRasterError(
                f"{row['object_id']} canonical render bounds mismatch: {bounds_error:.9g}"
            )
        global_faces = faces + vertex_offset
        vertex_chunks.append(world)
        face_chunks.append(global_faces)
        label = int(row["instance_label"])
        if not 1 <= label <= 255:
            raise VisibilityRasterError(f"instance label is outside uint8: {label}")
        triangle_label_chunks.append(np.full(len(faces), label, dtype=np.uint8))
        if row["object_id"] == target_id:
            target_face_chunks.append(global_faces)
        object_metrics.append(
            {
                "object_id": row["object_id"],
                "vertices": int(len(vertices)),
                "triangles": int(len(faces)),
                "bounds_error": bounds_error,
            }
        )
        vertex_offset += len(vertices)
    if not target_face_chunks:
        raise VisibilityRasterError(f"target is absent from scene: {target_id}")
    return (
        np.ascontiguousarray(np.concatenate(vertex_chunks), dtype=vertices_dtype),
        np.ascontiguousarray(np.concatenate(face_chunks), dtype=np.int32),
        np.ascontiguousarray(np.concatenate(triangle_label_chunks), dtype=np.uint8),
        np.ascontiguousarray(np.concatenate(target_face_chunks), dtype=np.int32),
        {"objects": object_metrics},
    )


def rasterize_visibility(
    *,
    contract: dict[str, Any],
    corpus_root: Path,
    target_id: str,
    candidates: list[dict[str, Any]],
    resolution: int,
    near_clip: float,
    far_clip: float,
    gpu: str,
    batch_size: int,
    gpu_lock: Any | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Return scene instance and target-amodal masks in top-down image order.

    ``gpu_lock`` serializes GPU use across threads sharing this device.  It is
    acquired per batch rather than for the whole candidate budget, so a scene
    with millions of triangles yields between batches instead of stalling every
    other worker on the same GPU for the duration of its prepass.
    """

    if not candidates or resolution < 1 or batch_size < 1:
        raise VisibilityRasterError("invalid raster prepass shape")
    if not 0.0 < near_clip < far_clip:
        raise VisibilityRasterError("invalid clipping range")
    loaded_at = time.monotonic()
    vertices, faces, triangle_labels, target_faces, metrics = _scene_arrays(
        contract, corpus_root, target_id
    )
    load_seconds = time.monotonic() - loaded_at

    try:
        import torch
        import nvdiffrast.torch as dr
    except ImportError as exc:
        raise VisibilityRasterError("nvdiffrast/torch is unavailable") from exc
    if not torch.cuda.is_available():
        raise VisibilityRasterError("CUDA is unavailable; refusing CPU fallback")
    try:
        device = torch.device(f"cuda:{int(gpu)}")
    except (TypeError, ValueError) as exc:
        raise VisibilityRasterError(f"invalid CUDA GPU id: {gpu!r}") from exc

    started = time.monotonic()
    instances: list[np.ndarray] = []
    amodals: list[np.ndarray] = []
    timer = _LockTimer(gpu_lock)
    with torch.inference_mode(), torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats(device)
        with timer.hold():
            context = _cuda_context(int(gpu))
            world = torch.as_tensor(vertices, dtype=torch.float32, device=device)
            scene_triangles = torch.as_tensor(faces, dtype=torch.int32, device=device)
            target_triangles = torch.as_tensor(
                target_faces, dtype=torch.int32, device=device
            )
            labels = torch.as_tensor(triangle_labels, dtype=torch.uint8, device=device)
            torch.cuda.synchronize(device)
        projection_a = -(far_clip + near_clip) / (far_clip - near_clip)
        projection_b = -(2.0 * far_clip * near_clip) / (far_clip - near_clip)
        setup_seconds = time.monotonic() - started
        raster_started = time.monotonic()
        # The per-batch camera tensor is (batch, vertices, 3) float32. A
        # multi-million vertex scene at the nominal batch size allocates close
        # to a gigabyte, which both lengthens the critical section and thrashes
        # a GPU that is already sharing memory with another job.
        effective_batch = max(
            1, min(batch_size, _VERTEX_VIEW_BUDGET // max(len(vertices), 1))
        )
        metrics["effective_batch_size"] = effective_batch
        for start in range(0, len(candidates), effective_batch):
            with timer.hold():
                _prepass_batch(
                    dr=dr,
                    torch=torch,
                    context=context,
                    device=device,
                    batch=candidates[start : start + effective_batch],
                    world=world,
                    scene_triangles=scene_triangles,
                    target_triangles=target_triangles,
                    labels=labels,
                    resolution=resolution,
                    projection_a=projection_a,
                    projection_b=projection_b,
                    instances=instances,
                    amodals=amodals,
                )
        torch.cuda.synchronize(device)
        raster_seconds = time.monotonic() - raster_started
        peak_memory = int(torch.cuda.max_memory_allocated(device))

    if len(instances) != len(candidates) or len(amodals) != len(candidates):
        raise VisibilityRasterError("raster output count mismatch")
    _finish_metrics(
        metrics,
        candidates=candidates,
        resolution=resolution,
        batch_size=batch_size,
        vertices=vertices,
        faces=faces,
        target_faces=target_faces,
        load_seconds=load_seconds,
        setup_seconds=setup_seconds,
        raster_seconds=raster_seconds,
        device=device,
        peak_memory=peak_memory,
    )
    metrics["gpu_lock_wait_seconds"] = timer.wait_seconds
    metrics["gpu_lock_acquisitions"] = timer.acquisitions
    return instances, amodals, metrics


def _prepass_batch(
    *,
    dr: Any,
    torch: Any,
    context: Any,
    device: Any,
    batch: list[dict[str, Any]],
    world: Any,
    scene_triangles: Any,
    target_triangles: Any,
    labels: Any,
    resolution: int,
    projection_a: float,
    projection_b: float,
    instances: list[np.ndarray],
    amodals: list[np.ndarray],
) -> None:
    """Rasterize one candidate batch; the caller holds the GPU lock."""

    cam2world = torch.as_tensor(
        np.asarray([row["cam2world"] for row in batch], dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    rotation = cam2world[:, :3, :3]
    translation = cam2world[:, :3, 3]
    camera = torch.matmul(world.unsqueeze(0) - translation.unsqueeze(1), rotation)
    fov = torch.as_tensor(
        [row["fov_degrees"] for row in batch],
        dtype=torch.float32,
        device=device,
    )
    focal_ndc = 1.0 / torch.tan(torch.deg2rad(fov) / 2.0)
    w_clip = -camera[..., 2]
    clip = torch.stack(
        (
            camera[..., 0] * focal_ndc[:, None],
            camera[..., 1] * focal_ndc[:, None],
            projection_a * camera[..., 2] + projection_b,
            w_clip,
        ),
        dim=-1,
    ).contiguous()
    scene_raster, _ = dr.rasterize(
        context,
        clip,
        scene_triangles,
        resolution=(resolution, resolution),
        grad_db=False,
    )
    target_raster, _ = dr.rasterize(
        context,
        clip,
        target_triangles,
        resolution=(resolution, resolution),
        grad_db=False,
    )
    triangle_index = scene_raster[..., 3].to(torch.int64) - 1
    valid = triangle_index >= 0
    instance = torch.zeros_like(triangle_index, dtype=torch.uint8)
    instance[valid] = labels[triangle_index[valid]]
    amodal = target_raster[..., 3] > 0
    # nvdiffrast is OpenGL bottom-up; all stored masks are top-down.
    instance = torch.flip(instance, dims=(1,)).cpu().numpy()
    amodal = torch.flip(amodal, dims=(1,)).cpu().numpy()
    instances.extend(np.asarray(row, dtype=np.uint8) for row in instance)
    amodals.extend(np.asarray(row, dtype=np.bool_) for row in amodal)


def _finish_metrics(
    metrics: dict[str, Any],
    *,
    candidates: list[dict[str, Any]],
    resolution: int,
    batch_size: int,
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: np.ndarray,
    load_seconds: float,
    setup_seconds: float,
    raster_seconds: float,
    device: Any,
    peak_memory: int,
) -> dict[str, Any]:
    metrics.update(
        {
            "backend": "nvdiffrast_depth",
            "device": str(device),
            "candidate_count": len(candidates),
            "resolution": [resolution, resolution],
            "batch_size": batch_size,
            "scene_vertices": int(len(vertices)),
            "scene_triangles": int(len(faces)),
            "target_triangles": int(len(target_faces)),
            "geometry_load_seconds": load_seconds,
            "cuda_setup_seconds": setup_seconds,
            "raster_seconds": raster_seconds,
            "total_seconds": load_seconds + setup_seconds + raster_seconds,
            "candidate_views_per_second": len(candidates)
            / max(raster_seconds, 1.0e-12),
            "rasterized_pixels_per_second": (
                2 * len(candidates) * resolution * resolution
            )
            / max(raster_seconds, 1.0e-12),
            "peak_cuda_memory_bytes": peak_memory,
        }
    )
    return metrics


def rasterize_final_views(
    *,
    contract: dict[str, Any],
    corpus_root: Path,
    target_id: str,
    views: list[dict[str, Any]],
    resolution: int,
    near_clip: float,
    far_clip: float,
    gpu: str,
    gpu_lock: Any | None = None,
    view_batch_size: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Rasterize the selected views at final resolution.

    Returns per-view scene instance labels (uint8), target amodal masks
    (bool), and perspective-correct planar depth (float32, camera ``-z`` in
    render-world units, ``inf`` where no triangle covers the pixel center).
    All rasters share one z-buffer and one camera model, so
    ``visible ⊂ amodal`` and depth/instance agreement are exact by
    construction.
    """

    if not views or resolution < 1:
        raise VisibilityRasterError("invalid final raster shape")
    if not 0.0 < near_clip < far_clip:
        raise VisibilityRasterError("invalid clipping range")
    loaded_at = time.monotonic()
    vertices, faces, triangle_labels, target_faces, metrics = _scene_arrays(
        contract, corpus_root, target_id, vertices_dtype=np.float64
    )
    load_seconds = time.monotonic() - loaded_at

    try:
        import torch
        import nvdiffrast.torch as dr
    except ImportError as exc:
        raise VisibilityRasterError("nvdiffrast/torch is unavailable") from exc
    if not torch.cuda.is_available():
        raise VisibilityRasterError("CUDA is unavailable; refusing CPU fallback")
    try:
        device = torch.device(f"cuda:{int(gpu)}")
    except (TypeError, ValueError) as exc:
        raise VisibilityRasterError(f"invalid CUDA GPU id: {gpu!r}") from exc

    started = time.monotonic()
    instances: list[np.ndarray] = []
    amodals: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    depth_reports = []
    from .canonical_depth import planar_depth, POLICY
    timer = _LockTimer(gpu_lock)
    with torch.inference_mode(), torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats(device)
        with timer.hold():
            context = _cuda_context(int(gpu))
            world = torch.as_tensor(vertices, dtype=torch.float32, device=device)
            scene_triangles = torch.as_tensor(faces, dtype=torch.int32, device=device)
            target_triangles = torch.as_tensor(
                target_faces, dtype=torch.int32, device=device
            )
            labels = torch.as_tensor(triangle_labels, dtype=torch.uint8, device=device)
            torch.cuda.synchronize(device)
        projection_a = -(far_clip + near_clip) / (far_clip - near_clip)
        projection_b = -(2.0 * far_clip * near_clip) / (far_clip - near_clip)
        setup_seconds = time.monotonic() - started
        raster_started = time.monotonic()
        chunk = max(1, int(view_batch_size))
        for start in range(0, len(views), chunk):
            triangle_indices = []
            batch = views[start : start + chunk]
            with timer.hold():
                _final_batch(
                    dr=dr,
                    torch=torch,
                    context=context,
                    device=device,
                    batch=views[start : start + chunk],
                    world=world,
                    scene_triangles=scene_triangles,
                    target_triangles=target_triangles,
                    labels=labels,
                    resolution=resolution,
                    projection_a=projection_a,
                    projection_b=projection_b,
                    instances=instances,
                    amodals=amodals,
                    triangle_indices=triangle_indices,
                )
            # Reconstruct on CPU after releasing the shared GPU raster lock.
            for view, indices in zip(batch, triangle_indices):
                try:
                    depth, report = planar_depth(vertices, faces, indices, view, near_clip, far_clip)
                except ValueError as exc:
                    raise VisibilityRasterError(f'Canonical depth failed: {exc}') from exc
                depths.append(depth)
                depth_reports.append(report)
        torch.cuda.synchronize(device)
        raster_seconds = time.monotonic() - raster_started
        peak_memory = int(torch.cuda.max_memory_allocated(device))

    if not len(instances) == len(amodals) == len(depths) == len(views):
        raise VisibilityRasterError("final raster output count mismatch")
    _finish_metrics(
        metrics,
        candidates=views,
        resolution=resolution,
        batch_size=len(views),
        vertices=vertices,
        faces=faces,
        target_faces=target_faces,
        load_seconds=load_seconds,
        setup_seconds=setup_seconds,
        raster_seconds=raster_seconds,
        device=device,
        peak_memory=peak_memory,
    )
    metrics["backend"] = "nvdiffrast_depth_final"
    metrics["depth_policy"] = POLICY
    metrics["depth_geometry_verification"] = depth_reports
    metrics["gpu_lock_wait_seconds"] = timer.wait_seconds
    metrics["gpu_lock_acquisitions"] = timer.acquisitions
    return instances, amodals, depths, metrics


def _final_batch(
    *,
    dr: Any,
    torch: Any,
    context: Any,
    device: Any,
    batch: list[dict[str, Any]],
    world: Any,
    scene_triangles: Any,
    target_triangles: Any,
    labels: Any,
    resolution: int,
    projection_a: float,
    projection_b: float,
    instances: list[np.ndarray],
    amodals: list[np.ndarray],
    triangle_indices: list[np.ndarray],
) -> None:
    """Rasterize one final-view batch; the caller holds the GPU lock."""

    cam2world = torch.as_tensor(
        np.asarray([row["cam2world"] for row in batch], dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    rotation = cam2world[:, :3, :3]
    translation = cam2world[:, :3, 3]
    camera = torch.matmul(world.unsqueeze(0) - translation.unsqueeze(1), rotation)
    fov = torch.as_tensor(
        [row["fov_degrees"] for row in batch],
        dtype=torch.float32,
        device=device,
    )
    focal_ndc = 1.0 / torch.tan(torch.deg2rad(fov) / 2.0)
    w_clip = -camera[..., 2]
    clip = torch.stack(
        (
            camera[..., 0] * focal_ndc[:, None],
            camera[..., 1] * focal_ndc[:, None],
            projection_a * camera[..., 2] + projection_b,
            w_clip,
        ),
        dim=-1,
    ).contiguous()
    scene_raster, _ = dr.rasterize(
        context,
        clip,
        scene_triangles,
        resolution=(resolution, resolution),
        grad_db=False,
    )
    target_raster, _ = dr.rasterize(
        context,
        clip,
        target_triangles,
        resolution=(resolution, resolution),
        grad_db=False,
    )
    triangle_index = scene_raster[..., 3].to(torch.int64) - 1
    valid = triangle_index >= 0
    instance = torch.zeros_like(triangle_index, dtype=torch.uint8)
    instance[valid] = labels[triangle_index[valid]]
    amodal = target_raster[..., 3] > 0
    # nvdiffrast is OpenGL bottom-up; all stored rasters are top-down.
    instance = torch.flip(instance, dims=(1,)).cpu().numpy()
    amodal = torch.flip(amodal, dims=(1,)).cpu().numpy()
    triangles_cpu = torch.flip(triangle_index, dims=(1,)).cpu().numpy()
    instances.extend(np.asarray(row, dtype=np.uint8) for row in instance)
    amodals.extend(np.asarray(row, dtype=np.bool_) for row in amodal)
    triangle_indices.extend(np.asarray(row, dtype=np.int64) for row in triangles_cpu)
