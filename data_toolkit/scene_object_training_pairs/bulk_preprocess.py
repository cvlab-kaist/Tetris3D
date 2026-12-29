"""CPU-only bulk export of camera-aligned 3D-FRONT object training pairs."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from data_toolkit.object_level_scene_preprocessing.contracts import (
    deterministic_npz_bytes,
)
from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.preoccupied_surface import (
    compute_fused_context_surface as _compute_fused_context_surface_shared,
)
from pixal3d.utils.storage_guard import (
    SpatialControlStorageError,
    ensure_min_free_space,
)


BULK_RUN_SCHEMA = "3dfront-camera-r16-bulk-run-v1"
BULK_ROOM_SCHEMA = "3dfront-scene-objects-data-room-v1"
BULK_OBJECT_SCHEMA = "3dfront-camera-r16-object-v1"
BULK_PAIR_SCHEMA = "3dfront-camera-r16-pair-v1"
CENTERED_POST_SCALE_POLICY = (
    "center-preserving-target-containment-ladder-v1"
)
ABSENT_BY_CONTRACT = (
    "scene_dino_map",
    "crop_global_dino",
    "r64_coordinates",
    "x0",
)
PAIR_ARRAY_NAMES = (
    "crop_box_pixel_edges",
    "depth_delta_cells",
    "depth_surface_valid_mask",
    "feature_queries_ndc",
    "full_to_crop",
    "in_camera_mask",
    "intrinsics_crop",
    "local_to_world",
    "preoccupied_distance_cells",
    "preoccupied_instance_id",
    "preoccupied_mask",
    "preoccupied_normal_local",
    "preoccupied_normal_valid",
    "sampled_surface_depth",
)


class BulkPreprocessError(RuntimeError):
    """Stable error for a bulk run or one unsafe source room."""


class PairRejected(BulkPreprocessError):
    """Expected data-dependent rejection that does not abort a room."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = dict(details or {})


@dataclass(frozen=True)
class MeshArrays:
    """One decoded world-frame mesh cached for every view in a room."""

    instance_id: int
    object_name: str
    vertices_world: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class RoomTask:
    dataset_root: str
    output_root: str
    room_id: str
    split: str
    excluded_objects: tuple[str, ...]
    clipped_pairs: tuple[tuple[str, int], ...]
    min_free_space_gib: float
    maximum_runtime_load: float


@dataclass(frozen=True)
class RoomResult:
    room_id: str
    split: str
    status: str
    object_count: int
    pair_count: int
    skipped_pair_count: int
    skip_counts: Mapping[str, int]
    elapsed_seconds: float
    output_bytes: int
    error: str | None = None


_CONTRACT: Any = None


def _worker_initialize() -> None:
    """Pin nested math libraries and yield CPU priority to owner workloads."""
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


def _contract() -> Any:
    global _CONTRACT
    if _CONTRACT is None:
        from pixal3d.utils.camera_aligned_scene_conditioning_contract import (
            CameraAlignedVisibleClampedAdaptiveSceneRunContract,
        )

        _CONTRACT = CameraAlignedVisibleClampedAdaptiveSceneRunContract(
            scene_image_height=768,
            scene_image_width=768,
            crop_image_size=512,
            crop_margin_fraction_per_side=0.10,
            minimum_roi_valid_support=64,
            minimum_post_filter_support=64,
            minimum_containment_inliers=32,
            roi_side_multiplier=1.25,
            min_roi_side_world=0.05,
            max_roi_side_world=10.0,
            depth_band_radius=2,
            min_free_space_gib=20.0,
        )
    return _CONTRACT


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_bytes(path, canonical_json_bytes(dict(value)) + b"\n")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(dict(value)) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _webp_bytes(rgb8: np.ndarray) -> bytes:
    rgb = np.asarray(rgb8)
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("crop must be uint8 [512,512,3]")
    output = io.BytesIO()
    Image.fromarray(rgb).save(
        output,
        format="WEBP",
        quality=95,
        method=6,
        exact=True,
    )
    return output.getvalue()


def _decode_rgba(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.format != "WEBP" or image.mode != "RGBA":
            raise BulkPreprocessError(f"expected RGBA WEBP: {path}")
        result = np.asarray(image, dtype=np.uint8).copy()
    if result.shape != (768, 768, 4):
        raise BulkPreprocessError(f"unexpected RGBA shape: {path}: {result.shape}")
    return np.ascontiguousarray(result)


def _decode_instance(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L":
            raise BulkPreprocessError(f"expected grayscale PNG: {path}")
        result = np.asarray(image, dtype=np.uint8).copy()
    if result.shape != (768, 768):
        raise BulkPreprocessError(f"unexpected instance shape: {path}")
    return np.ascontiguousarray(result)


def _decode_depth(path: Path) -> np.ndarray:
    try:
        import OpenEXR
    except ImportError as exc:
        raise BulkPreprocessError("OpenEXR is required in pixal4d") from exc
    if getattr(OpenEXR, "__version__", None) != "3.4.13":
        raise BulkPreprocessError(
            f"expected OpenEXR 3.4.13, got {getattr(OpenEXR, '__version__', None)}"
        )
    try:
        image = OpenEXR.File(str(path))
        channels = image.channels()
        rgb = np.asarray(channels["RGB"].pixels).copy()
    except Exception as exc:
        raise BulkPreprocessError(f"failed to decode depth: {path}") from exc
    if rgb.dtype != np.float32 or rgb.shape != (768, 768, 3):
        raise BulkPreprocessError(f"unexpected EXR array: {path}: {rgb.shape}/{rgb.dtype}")
    if not np.array_equal(rgb[..., 0], rgb[..., 1]) or not np.array_equal(
        rgb[..., 0], rgb[..., 2]
    ):
        raise BulkPreprocessError(f"depth RGB channels differ: {path}")
    return np.ascontiguousarray(rgb[..., 0])


def _load_mesh(path: Path, *, instance_id: int, object_name: str) -> MeshArrays:
    try:
        import trimesh

        decoded = trimesh.load(
            str(path), file_type="glb", force="mesh", process=False
        )
    except Exception as exc:
        raise BulkPreprocessError(f"failed to decode mesh: {path}") from exc
    vertices = np.ascontiguousarray(np.asarray(decoded.vertices), dtype="<f8")
    faces = np.ascontiguousarray(np.asarray(decoded.faces), dtype="<i8")
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) == 0
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or len(faces) == 0
        or (faces < 0).any()
        or (faces >= len(vertices)).any()
    ):
        raise BulkPreprocessError(f"invalid mesh geometry: {path}")
    return MeshArrays(instance_id, object_name, vertices, faces)


def compute_fused_context_surface(
    meshes: Sequence[MeshArrays],
    *,
    target_instance_id: int,
    world_to_local: np.ndarray,
    local_to_world: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fuse surfaces through the shared training/live-inference implementation."""
    return _compute_fused_context_surface_shared(
        meshes,
        target_instance_id=target_instance_id,
        world_to_local=world_to_local,
        local_to_world=local_to_world,
    )


def _target_containment(
    mesh: MeshArrays, world_to_local: np.ndarray
) -> tuple[bool, dict[str, Any]]:
    vertices = mesh.vertices_world
    vertex_h = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)], axis=1
    )
    local = (vertex_h @ world_to_local.T)[:, :3]
    max_abs = np.abs(local).max(axis=1)
    outside = max_abs > 0.50001
    contact = (~outside) & (max_abs >= 0.49999)
    audit = {
        "vertex_count": int(len(vertices)),
        "outside_count": int(outside.sum()),
        "contact_count": int(contact.sum()),
        "max_abs_local": float(max_abs.max()),
    }
    return not outside.any() and not contact.any(), audit


def _build_pair(
    *,
    rgba: np.ndarray,
    scene_depth: np.ndarray,
    instance_map: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    target_mesh: MeshArrays,
    meshes: Sequence[MeshArrays],
    centered_post_scales: Sequence[float] = (1.0,),
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    import torch

    from pixal3d.modules.spatial_control import (
        AdaptiveSceneGeometryError,
        compute_adaptive_scene_geometry,
        compute_depth_aware_field,
    )
    from pixal3d.modules.spatial_control.visible_clamped_scene_cube import (
        VisibleClampedSceneCubeError,
    )
    from pixal3d.utils.adaptive_scene_preprocessing import square_crop_from_mask
    from pixal3d.utils.scene_roi_image_preprocessing import warp_scene_roi_rgb8

    scales = tuple(centered_post_scales)
    if (
        not scales
        or any(
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not np.isfinite(value)
            or value < 1.0
            for value in scales
        )
        or any(right <= left for left, right in zip(scales, scales[1:]))
    ):
        raise ValueError(
            "centered_post_scales must be finite, >= 1, and strictly increasing"
        )
    scales = tuple(float(value) for value in scales)
    uses_centered_post_scale_policy = scales != (1.0,)

    contract = _contract()
    target_mask = np.ascontiguousarray(rgba[..., 3] > 127)
    if not target_mask.any():
        raise PairRejected("empty_amodal_mask", "target amodal mask is empty")
    target_rgb = np.ascontiguousarray(rgba[..., :3].copy())
    target_rgb[~target_mask] = 0
    crop_box, full_to_crop = square_crop_from_mask(
        target_mask,
        margin_fraction_per_side=contract.crop_margin_fraction_per_side,
        output_size=contract.crop_image_size,
    )
    crop_rgb = warp_scene_roi_rgb8(target_rgb, full_to_crop, 512)

    raw_target_pixels = instance_map == target_mesh.instance_id
    scene_depth_valid = (
        np.isfinite(scene_depth) & (scene_depth > 0.0) & (scene_depth < 1e4)
    )
    target_pixels = raw_target_pixels & scene_depth_valid
    dropped_invalid_depth_pixels = int((raw_target_pixels & ~scene_depth_valid).sum())
    rows, columns = np.nonzero(target_pixels)
    if len(rows) < contract.minimum_roi_valid_support:
        raise PairRejected(
            "insufficient_visible_support",
            f"only {len(rows)} target-visible pixels",
        )
    depth = scene_depth[rows, columns]
    z = depth.astype(np.float64)
    x = (columns.astype(np.float64) + 0.5 - intrinsics[0, 2]) / intrinsics[
        0, 0
    ] * z
    y = (rows.astype(np.float64) + 0.5 - intrinsics[1, 2]) / intrinsics[
        1, 1
    ] * z
    camera_points = np.stack([x, -y, -z], axis=1)
    points_world = camera_points @ cam2world[:3, :3].T + cam2world[:3, 3]
    pixels = np.stack([columns + 0.5, rows + 0.5], axis=1).astype(np.float64)
    stable_ids = (rows.astype(np.int64) * 768 + columns).astype(np.int64)
    target_winners = np.ones(len(rows), dtype=np.bool_)
    roi_valid = np.ascontiguousarray(target_mask[rows, columns])
    if int(roi_valid.sum()) < contract.minimum_roi_valid_support:
        raise PairRejected(
            "insufficient_masked_visible_support",
            f"only {int(roi_valid.sum())} visible pixels lie in amodal mask",
        )

    scale_attempts: list[dict[str, Any]] = []
    geometry = None
    local_to_world = world_to_local = None
    containment: dict[str, Any] | None = None
    selected_scale: float | None = None
    for centered_post_scale in scales:
        try:
            candidate = compute_adaptive_scene_geometry(
                intrinsics=intrinsics,
                cam2world=cam2world,
                scene_grid_to_world=cam2world,
                crop_box_full=crop_box,
                image_resolution=(768, 768),
                visible_points_world=points_world,
                source_pixel_uv=pixels,
                stable_point_id=stable_ids,
                target_winners=target_winners,
                roi_valid_support=roi_valid,
                roi_side_multiplier=contract.roi_side_multiplier,
                min_roi_side_world=contract.min_roi_side_world,
                max_roi_side_world=contract.max_roi_side_world,
                outlier_filter_mode=contract.outlier_filter_mode,
                outlier_mad_threshold=contract.outlier_mad_threshold,
                z_start_quantile=contract.z_start_quantile,
                quantile_method=contract.quantile_method,
                minimum_roi_valid_support=contract.minimum_roi_valid_support,
                minimum_post_filter_support=contract.minimum_post_filter_support,
                minimum_containment_inliers=contract.minimum_containment_inliers,
                visible_point_containment_tolerance=(
                    contract.visible_point_containment_tolerance
                ),
                frustum_audit_epsilon_world=contract.frustum_audit_epsilon_world,
                frustum_audit_epsilon_pixels=contract.frustum_audit_epsilon_pixels,
                visible_support_padding_cells=(
                    contract.visible_support_padding_cells
                ),
                side_tolerance_world=contract.side_tolerance_world,
                front_tolerance_world=contract.front_tolerance_world,
                centered_post_scale=centered_post_scale,
            )
        except AdaptiveSceneGeometryError as exc:
            raise PairRejected(f"geometry_{exc.code}", str(exc)) from exc
        except VisibleClampedSceneCubeError as exc:
            raise PairRejected("visible_clamped_cube_failed", str(exc)) from exc

        candidate_local_to_world = candidate.local_to_world.numpy().astype(
            np.float64
        )
        candidate_world_to_local = candidate.world_to_local.numpy().astype(
            np.float64
        )
        containment_passed, candidate_containment = _target_containment(
            target_mesh, candidate_world_to_local
        )
        scale_attempts.append(
            {
                "centered_post_scale": centered_post_scale,
                "accepted": containment_passed,
                **candidate_containment,
            }
        )
        if containment_passed:
            geometry = candidate
            local_to_world = candidate_local_to_world
            world_to_local = candidate_world_to_local
            containment = candidate_containment
            selected_scale = centered_post_scale
            break

    if geometry is None or containment is None or selected_scale is None:
        last = scale_attempts[-1]
        raise PairRejected(
            "target_containment_failed",
            "outside="
            f"{last['outside_count']} contact={last['contact_count']} "
            f"centered_post_scales={list(scales)}",
            details={
                "r16_centered_post_scale_policy": CENTERED_POST_SCALE_POLICY,
                "r16_centered_post_scale_candidates": list(scales),
                "r16_centered_post_scale_attempts": scale_attempts,
            },
        )

    depth_image = np.zeros((768, 768), dtype=np.float32)
    valid_rows = rows[roi_valid]
    valid_columns = columns[roi_valid]
    depth_image[valid_rows, valid_columns] = scene_depth[
        valid_rows, valid_columns
    ]
    field = compute_depth_aware_field(
        torch.from_numpy(depth_image)[None, None],
        geometry.projection,
        depth_band_radius=contract.depth_band_radius,
        boundary_tolerance=contract.depth_boundary_tolerance,
        cosine_epsilon=contract.cosine_epsilon,
    )
    assert local_to_world is not None and world_to_local is not None
    context = compute_fused_context_surface(
        meshes,
        target_instance_id=target_mesh.instance_id,
        world_to_local=world_to_local,
        local_to_world=local_to_world,
    )
    sampled_depth = field.sampled_depth[0].numpy().astype(np.float32)
    arrays = {
        "crop_box_pixel_edges": np.asarray(crop_box, dtype="<f8"),
        "full_to_crop": np.asarray(full_to_crop, dtype="<f8"),
        "intrinsics_crop": np.asarray(full_to_crop @ intrinsics, dtype="<f8"),
        "local_to_world": np.asarray(local_to_world, dtype="<f8"),
        "feature_queries_ndc": np.asarray(
            geometry.projection.feature_queries_ndc[0].numpy(), dtype="<f4"
        ),
        "in_camera_mask": np.asarray(
            geometry.projection.in_camera[0].numpy(), dtype=np.uint8
        ),
        "sampled_surface_depth": sampled_depth,
        "depth_surface_valid_mask": np.asarray(sampled_depth > 0, dtype=np.uint8),
        "depth_delta_cells": np.asarray(
            field.delta_cells[0].numpy(), dtype="<f4"
        ),
        **context,
    }
    if tuple(sorted(arrays)) != PAIR_ARRAY_NAMES:
        raise RuntimeError("pair array schema drift")
    metadata = {
        "schema_version": BULK_PAIR_SCHEMA,
        "visible_support_count": int(roi_valid.sum()),
        "dropped_instance_pixels_without_depth": dropped_invalid_depth_pixels,
        "depth_band_radius_at_export": int(contract.depth_band_radius),
        "preoccupied_voxel_count": int(context["preoccupied_mask"].sum()),
        "target_containment": containment,
    }
    if uses_centered_post_scale_policy:
        metadata.update(
            {
                "r16_centered_post_scale_policy": CENTERED_POST_SCALE_POLICY,
                "r16_centered_post_scale_candidates": list(scales),
                "r16_centered_post_scale": selected_scale,
                "r16_centered_post_scale_attempts": scale_attempts,
            }
        )
    return crop_rgb, arrays, metadata


def _validate_camera_metadata(value: Mapping[str, Any]) -> tuple[np.ndarray, list[np.ndarray], tuple[str, ...]]:
    if value.get("resolution") != [768, 768]:
        raise BulkPreprocessError("camera resolution must be 768x768")
    objects = value.get("objects_rendered")
    if not isinstance(objects, list) or not objects or len(set(objects)) != len(objects):
        raise BulkPreprocessError("objects_rendered is invalid")
    if any(not isinstance(name, str) or not name or "/" in name for name in objects):
        raise BulkPreprocessError("unsafe object name")
    intrinsics = np.asarray(value.get("intrinsics_K"), dtype=np.float64)
    views = value.get("views")
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise BulkPreprocessError("intrinsics are invalid")
    if not isinstance(views, list) or len(views) != 8:
        raise BulkPreprocessError("exactly eight camera views are required")
    transforms = [np.asarray(row.get("cam2world"), dtype=np.float64) for row in views]
    if any(matrix.shape != (4, 4) or not np.isfinite(matrix).all() for matrix in transforms):
        raise BulkPreprocessError("cam2world is invalid")
    return intrinsics, transforms, tuple(objects)


def _wait_for_runtime_load(maximum: float, stop_path: Path) -> None:
    while os.getloadavg()[0] > maximum:
        if stop_path.exists():
            raise BulkPreprocessError("stop requested")
        time.sleep(15.0)


def _directory_size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _room_is_complete(path: Path) -> bool:
    manifest = path / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return value.get("schema_version") == BULK_ROOM_SCHEMA and value.get("complete") is True


def process_room(task: RoomTask) -> RoomResult:
    """Process and atomically publish one room; safe to retry after interruption."""
    started = time.perf_counter()
    dataset_root = Path(task.dataset_root)
    output_root = Path(task.output_root)
    room_source = dataset_root.joinpath(*Path(task.room_id).parts)
    scene_uuid, room_name = Path(task.room_id).parts
    destination = output_root / scene_uuid / room_name
    stop_path = output_root / "STOP_REQUESTED"
    if _room_is_complete(destination):
        manifest = json.loads((destination / "manifest.json").read_text())
        return RoomResult(
            task.room_id,
            task.split,
            "already_complete",
            int(manifest["object_count"]),
            int(manifest["pair_count"]),
            int(manifest["skipped_pair_count"]),
            dict(manifest["skip_counts"]),
            time.perf_counter() - started,
            int(manifest["output_bytes_before_manifest"]),
        )
    if destination.exists() or destination.is_symlink():
        raise BulkPreprocessError(f"incomplete destination already exists: {destination}")
    _wait_for_runtime_load(task.maximum_runtime_load, stop_path)
    if stop_path.exists():
        raise BulkPreprocessError("stop requested")
    ensure_min_free_space(
        output_root,
        estimated_write_bytes=64 * 1024 ** 2,
        min_free_space_gib=task.min_free_space_gib,
    )
    staging_root = output_root / "._staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(
            prefix=f"{scene_uuid}--{room_name}--", dir=staging_root
        )
    )
    try:
        camera_payload = (room_source / "cameras.json").read_bytes()
        camera_metadata = json.loads(camera_payload.decode("utf-8"))
        intrinsics, cam2worlds, object_names = _validate_camera_metadata(
            camera_metadata
        )
        excluded = set(task.excluded_objects)
        clipped = set(task.clipped_pairs)
        target_names = [name for name in object_names if name not in excluded]
        meshes = [
            _load_mesh(
                room_source / "objects" / name / "mesh.glb",
                instance_id=index + 1,
                object_name=name,
            )
            for index, name in enumerate(object_names)
        ]
        mesh_by_name = {mesh.object_name: mesh for mesh in meshes}
        room_scene = stage / "scene"
        _write_bytes(room_scene / "cameras.json", camera_payload)
        for view_index, cam2world in enumerate(cam2worlds):
            shared = deterministic_npz_bytes(
                {
                    "cam2world": np.asarray(cam2world, dtype="<f8"),
                    "intrinsics": np.asarray(intrinsics, dtype="<f8"),
                    "scene_grid_to_world": np.asarray(cam2world, dtype="<f8"),
                }
            )
            _write_bytes(room_scene / "views" / f"{view_index:04d}.npz", shared)

        object_records: dict[str, dict[str, Any]] = {
            name: {
                "schema_version": BULK_OBJECT_SCHEMA,
                "object_id": name,
                "instance_label": int(mesh_by_name[name].instance_id),
                "source_mesh": f"{task.room_id}/objects/{name}/mesh.glb",
                "successful_views": [],
                "skipped_views": {},
                "pairs": {},
            }
            for name in target_names
        }
        pair_count = 0
        skipped_pair_count = 0
        skip_counts: dict[str, int] = {}
        for view_index, cam2world in enumerate(cam2worlds):
            _wait_for_runtime_load(task.maximum_runtime_load, stop_path)
            if stop_path.exists():
                raise BulkPreprocessError("stop requested")
            scene_depth = _decode_depth(
                room_source / "scene" / f"depth_{view_index:04d}.exr"
            )
            instance_map = _decode_instance(
                room_source / "scene" / f"instance_{view_index:04d}.png"
            )
            for target_name in target_names:
                record = object_records[target_name]
                if (target_name, view_index) in clipped:
                    code = "clipped_view"
                    record["skipped_views"][str(view_index)] = code
                    skipped_pair_count += 1
                    skip_counts[code] = skip_counts.get(code, 0) + 1
                    continue
                try:
                    rgba = _decode_rgba(
                        room_source
                        / "objects"
                        / target_name
                        / f"rgb_{view_index:04d}.webp"
                    )
                    crop_rgb, arrays, pair_metadata = _build_pair(
                        rgba=rgba,
                        scene_depth=scene_depth,
                        instance_map=instance_map,
                        intrinsics=intrinsics,
                        cam2world=cam2world,
                        target_mesh=mesh_by_name[target_name],
                        meshes=meshes,
                    )
                except PairRejected as exc:
                    record["skipped_views"][str(view_index)] = exc.code
                    skipped_pair_count += 1
                    skip_counts[exc.code] = skip_counts.get(exc.code, 0) + 1
                    continue
                data_root = stage / "objects" / target_name / "data"
                crop_payload = _webp_bytes(crop_rgb)
                condition_payload = deterministic_npz_bytes(arrays)
                _write_bytes(data_root / f"{view_index:04d}.webp", crop_payload)
                _write_bytes(data_root / f"{view_index:04d}.npz", condition_payload)
                record["successful_views"].append(view_index)
                record["pairs"][str(view_index)] = {
                    **pair_metadata,
                    "crop_sha256": _sha256(crop_payload),
                    "condition_sha256": _sha256(condition_payload),
                    "condition_size_bytes": len(condition_payload),
                    "crop_size_bytes": len(crop_payload),
                }
                pair_count += 1
                if pair_count % 16 == 0:
                    ensure_min_free_space(
                        output_root,
                        estimated_write_bytes=64 * 1024 ** 2,
                        min_free_space_gib=task.min_free_space_gib,
                    )

        for target_name in target_names:
            _write_json(
                stage / "objects" / target_name / "object.json",
                object_records[target_name],
            )
        output_bytes = _directory_size(stage)
        manifest = {
            "schema_version": BULK_ROOM_SCHEMA,
            "complete": True,
            "scene_id": task.room_id,
            "split": task.split,
            "object_count": len(target_names),
            "pair_count": pair_count,
            "skipped_pair_count": skipped_pair_count,
            "skip_counts": dict(sorted(skip_counts.items())),
            "source_object_count": len(object_names),
            "excluded_target_count": len(excluded.intersection(object_names)),
            "output_bytes_before_manifest": output_bytes,
            "absent_by_contract": list(ABSENT_BY_CONTRACT),
        }
        _write_json(stage / "manifest.json", manifest)
        ensure_min_free_space(
            output_root,
            estimated_write_bytes=0,
            min_free_space_gib=task.min_free_space_gib,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, destination)
        return RoomResult(
            task.room_id,
            task.split,
            "completed",
            len(target_names),
            pair_count,
            skipped_pair_count,
            dict(sorted(skip_counts.items())),
            time.perf_counter() - started,
            output_bytes,
        )
    except SpatialControlStorageError:
        try:
            stop_path.touch(exist_ok=True)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        raise
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def _read_filter_maps(dataset_root: Path) -> tuple[dict[str, set[str]], dict[str, set[tuple[str, int]]], set[str]]:
    rendering_root = dataset_root.parent
    exclusions = json.loads(
        (rendering_root / "dataset_v1_exclude.json").read_text(encoding="utf-8")
    )
    clipped_value = json.loads(
        (rendering_root / "dataset_v1_clipped_views.json").read_text(encoding="utf-8")
    )
    midi = json.loads(
        (dataset_root.parent.parent / "midi_room_ids.json").read_text(
            encoding="utf-8"
        )
    )
    excluded: dict[str, set[str]] = {}
    for row in exclusions["exclude_objects"]["objects"]:
        excluded.setdefault(str(row["room_id"]), set()).add(str(row["object"]))
    clipped: dict[str, set[tuple[str, int]]] = {}
    for row in clipped_value["items"]:
        clipped.setdefault(str(row["room_id"]), set()).add(
            (str(row["object"]), int(row["view"]))
        )
    if not isinstance(midi, list) or len(midi) < 1000:
        raise BulkPreprocessError("midi_room_ids.json is invalid")
    return excluded, clipped, set(str(value) for value in midi[-1000:])


def enumerate_room_tasks(
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    include_evaluation: bool,
    min_free_space_gib: float,
    maximum_runtime_load: float,
    maximum_rooms: int | None = None,
) -> list[RoomTask]:
    root = Path(dataset_root).expanduser().resolve()
    if root.name != "dataset_v1" or not root.is_dir():
        raise BulkPreprocessError("dataset_root must be dataset_v1")
    output = Path(output_root).expanduser().resolve()
    excluded, clipped, evaluation_rooms = _read_filter_maps(root)
    tasks: list[RoomTask] = []
    for camera_path in sorted(root.glob("*/*/cameras.json")):
        room_path = camera_path.parent
        room_id = f"{room_path.parent.name}/{room_path.name}"
        split = "evaluation" if room_id in evaluation_rooms else "train"
        if split == "evaluation" and not include_evaluation:
            continue
        tasks.append(
            RoomTask(
                dataset_root=str(root),
                output_root=str(output),
                room_id=room_id,
                split=split,
                excluded_objects=tuple(sorted(excluded.get(room_id, set()))),
                clipped_pairs=tuple(sorted(clipped.get(room_id, set()))),
                min_free_space_gib=float(min_free_space_gib),
                maximum_runtime_load=float(maximum_runtime_load),
            )
        )
        if maximum_rooms is not None and len(tasks) >= maximum_rooms:
            break
    return tasks


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    payload = canonical_json_bytes(dict(value)) + b"\n"
    with path.open("ab") as handle:
        handle.write(payload)
        handle.flush()


def _result_mapping(result: RoomResult) -> dict[str, Any]:
    return {
        "room_id": result.room_id,
        "split": result.split,
        "status": result.status,
        "object_count": result.object_count,
        "pair_count": result.pair_count,
        "skipped_pair_count": result.skipped_pair_count,
        "skip_counts": dict(result.skip_counts),
        "elapsed_seconds": result.elapsed_seconds,
        "output_bytes": result.output_bytes,
        "error": result.error,
    }


def wait_for_start_load(
    *,
    output_root: Path,
    maximum_start_load: float,
    poll_seconds: float,
) -> None:
    while True:
        load = float(os.getloadavg()[0])
        if load <= maximum_start_load:
            return
        _atomic_json(
            output_root / "status.json",
            {
                "schema_version": BULK_RUN_SCHEMA,
                "state": "waiting_for_cpu_load",
                "current_load_1m": load,
                "maximum_start_load": maximum_start_load,
                "updated_unix": time.time(),
            },
        )
        time.sleep(poll_seconds)


def run_bulk_preprocessing(
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    workers: int,
    include_evaluation: bool = True,
    min_free_space_gib: float = 20.0,
    maximum_start_load: float = 24.0,
    maximum_runtime_load: float = 72.0,
    load_poll_seconds: float = 30.0,
    maximum_rooms: int | None = None,
) -> Path:
    """Run or resume the room-atomic bulk preprocessing job."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers > 40:
        raise ValueError("workers must be at most 40")
    root = Path(dataset_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    stop_path = output / "STOP_REQUESTED"
    if stop_path.exists():
        raise BulkPreprocessError(f"remove or inspect explicit stop sentinel: {stop_path}")
    tasks = enumerate_room_tasks(
        dataset_root=root,
        output_root=output,
        include_evaluation=include_evaluation,
        min_free_space_gib=min_free_space_gib,
        maximum_runtime_load=maximum_runtime_load,
        maximum_rooms=maximum_rooms,
    )
    config = {
        "schema_version": BULK_RUN_SCHEMA,
        "dataset_root": str(root),
        "output_root": str(output),
        "room_count": len(tasks),
        "workers": workers,
        "include_evaluation": bool(include_evaluation),
        "min_free_space_gib": float(min_free_space_gib),
        "maximum_start_load": float(maximum_start_load),
        "maximum_runtime_load": float(maximum_runtime_load),
        "pair_array_names": list(PAIR_ARRAY_NAMES),
        "absent_by_contract": list(ABSENT_BY_CONTRACT),
        "room_publication": "same-filesystem-room-directory-atomic-rename-v1",
        "resume_policy": "skip-only-complete-room-manifest-v1",
        "evaluation_policy": "preserved-and-labeled-never-mixed-with-train-v1",
    }
    config_path = output / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise BulkPreprocessError("resume run_config.json differs from request")
    else:
        _write_json(config_path, config)
    wait_for_start_load(
        output_root=output,
        maximum_start_load=maximum_start_load,
        poll_seconds=load_poll_seconds,
    )
    started = time.time()
    completed = 0
    failed = 0
    pairs = 0
    objects = 0
    skipped_pairs = 0
    output_bytes = 0
    results_path = output / "room_results.jsonl"
    errors_path = output / "room_errors.jsonl"
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_initialize,
    ) as executor:
        future_to_task = {
            executor.submit(process_room, task): task for task in tasks
        }
        for future in concurrent.futures.as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
            except SpatialControlStorageError as exc:
                stop_path.touch(exist_ok=True)
                for pending in future_to_task:
                    pending.cancel()
                raise
            except Exception as exc:
                failed += 1
                _append_jsonl(
                    errors_path,
                    {
                        "room_id": task.room_id,
                        "split": task.split,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:2000],
                        "traceback": "".join(
                            traceback.format_exception(type(exc), exc, exc.__traceback__)
                        )[-8000:],
                    },
                )
                if failed >= 20 and failed / max(1, completed + failed) > 0.02:
                    stop_path.touch(exist_ok=True)
                    for pending in future_to_task:
                        pending.cancel()
                    raise BulkPreprocessError(
                        "room failure circuit breaker opened: "
                        f"failed={failed} completed={completed}"
                    ) from exc
                continue
            completed += 1
            pairs += result.pair_count
            objects += result.object_count
            skipped_pairs += result.skipped_pair_count
            output_bytes += result.output_bytes
            _append_jsonl(results_path, _result_mapping(result))
            if completed % 8 == 0 or completed == len(tasks):
                elapsed = time.time() - started
                _atomic_json(
                    output / "status.json",
                    {
                        "schema_version": BULK_RUN_SCHEMA,
                        "state": "running",
                        "completed_rooms": completed,
                        "failed_rooms": failed,
                        "total_rooms": len(tasks),
                        "objects": objects,
                        "pairs": pairs,
                        "skipped_pairs": skipped_pairs,
                        "output_bytes": output_bytes,
                        "elapsed_seconds": elapsed,
                        "rooms_per_hour": completed / max(elapsed, 1.0) * 3600.0,
                        "updated_unix": time.time(),
                    },
                )
    final_manifest = {
        **config,
        "complete": failed == 0 and completed == len(tasks),
        "completed_rooms": completed,
        "failed_rooms": failed,
        "object_count": objects,
        "pair_count": pairs,
        "skipped_pair_count": skipped_pairs,
        "output_bytes_before_manifest": output_bytes,
        "elapsed_seconds": time.time() - started,
    }
    _atomic_json(output / "manifest.json", final_manifest)
    _atomic_json(
        output / "status.json",
        {
            "schema_version": BULK_RUN_SCHEMA,
            "state": "complete" if final_manifest["complete"] else "incomplete",
            "completed_rooms": completed,
            "failed_rooms": failed,
            "total_rooms": len(tasks),
            "pairs": pairs,
            "updated_unix": time.time(),
        },
    )
    if not final_manifest["complete"]:
        raise BulkPreprocessError(
            f"bulk run incomplete: completed={completed} failed={failed} total={len(tasks)}"
        )
    return output


__all__ = [
    "ABSENT_BY_CONTRACT",
    "BULK_PAIR_SCHEMA",
    "BULK_ROOM_SCHEMA",
    "BULK_RUN_SCHEMA",
    "CENTERED_POST_SCALE_POLICY",
    "MeshArrays",
    "PAIR_ARRAY_NAMES",
    "RoomResult",
    "RoomTask",
    "compute_fused_context_surface",
    "enumerate_room_tasks",
    "process_room",
    "run_bulk_preprocessing",
]
