"""Original-camera geometry for an integer R16 crop of a scene lattice.

The model-facing tensor always contains ``local_grid_resolution ** 3`` tokens.
``scene_grid_resolution`` only defines the higher-resolution, target-independent
scene lattice from which consecutive nodes are selected.  DINO channel volumes
at scene resolution are deliberately never materialized.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np
import torch

from .projection_geometry import ProjectionGeometry


ImageResolution = Union[int, Sequence[int]]
SCENE_ROI_ALGORITHM_VERSION = "scene-roi-r16-integer-v1"


class SceneRoiSelectionError(ValueError):
    """Fail-closed ROI selection error with a stable rejection code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class SceneRoiSelection:
    """Deterministic integer window selected without target GT geometry."""

    roi_start_ijk: np.ndarray
    support_point_count: int
    support_node_min_xyz: np.ndarray
    support_node_max_xyz: np.ndarray
    visible_scene_min_xyz: np.ndarray
    visible_scene_max_xyz: np.ndarray


@dataclass(frozen=True)
class SceneRoiGeometry:
    """R16 projection plus explicit intermediates used for cache/debug audit."""

    projection: ProjectionGeometry
    scene_indices_xyz: torch.Tensor
    scene_points: torch.Tensor
    world_points: torch.Tensor
    camera_points: torch.Tensor
    original_pixels_uv: torch.Tensor
    local_to_world: torch.Tensor
    world_to_local: torch.Tensor


def _disabled_autocast(device: torch.device):
    if device.type in {"cpu", "cuda"}:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _image_size(value: ImageResolution) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("image_resolution must be a positive int or (H, W)")
    if isinstance(value, int):
        height = width = value
    elif isinstance(value, Sequence) and len(value) == 2:
        height, width = value
    else:
        raise ValueError("image_resolution must be a positive int or (H, W)")
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
    ):
        raise ValueError("image_resolution must contain positive integers")
    return height, width


def _as_batched_matrix(
    value,
    *,
    name: str,
    shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3 or tuple(tensor.shape[-2:]) != shape:
        raise ValueError(f"{name} must have shape {shape} or [B, {shape[0]}, {shape[1]}]")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


def _expand_batch(tensor: torch.Tensor, batch_size: int, name: str) -> torch.Tensor:
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    raise ValueError(f"{name} batch size does not match")


def _validate_resolutions(
    scene_grid_resolution: int,
    local_grid_resolution: int,
) -> None:
    for name, value in (
        ("scene_grid_resolution", scene_grid_resolution),
        ("local_grid_resolution", local_grid_resolution),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer of at least two")
    if local_grid_resolution > scene_grid_resolution:
        raise ValueError("local grid cannot exceed the scene grid")


def scene_roi_indices(
    roi_start_ijk,
    *,
    scene_grid_resolution: int = 128,
    local_grid_resolution: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return consecutive scene indices in canonical x-major/y/z order."""
    _validate_resolutions(scene_grid_resolution, local_grid_resolution)
    start = torch.as_tensor(roi_start_ijk, device=device)
    if start.ndim == 1:
        start = start.unsqueeze(0)
    if start.ndim != 2 or start.shape[1] != 3:
        raise ValueError("roi_start_ijk must have shape [3] or [B, 3]")
    if torch.is_floating_point(start) or start.dtype == torch.bool:
        raise TypeError("roi_start_ijk must use an integer dtype")
    start = start.to(dtype=torch.int64)
    maximum = scene_grid_resolution - local_grid_resolution
    if bool(((start < 0) | (start > maximum)).any()):
        raise ValueError(
            f"roi_start_ijk must lie in [0, {maximum}] on every axis"
        )

    offset = torch.arange(
        local_grid_resolution, device=start.device, dtype=torch.int64
    )
    x, y, z = torch.meshgrid(offset, offset, offset, indexing="ij")
    local = torch.stack((x, y, z), dim=-1).reshape(1, -1, 3)
    return start[:, None, :] + local


def local_to_scene_matrix(
    roi_start_ijk,
    *,
    scene_grid_resolution: int = 128,
    local_grid_resolution: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Map local ``[-.5,.5]^3`` endpoints to selected scene lattice nodes."""
    indices = scene_roi_indices(
        roi_start_ijk,
        scene_grid_resolution=scene_grid_resolution,
        local_grid_resolution=local_grid_resolution,
        device=device,
    )
    start = indices[:, 0].float()
    end = indices[:, -1].float()
    scene_min = -0.5 + start / float(scene_grid_resolution - 1)
    scene_max = -0.5 + end / float(scene_grid_resolution - 1)
    center = (scene_min + scene_max) / 2.0
    side = float(local_grid_resolution - 1) / float(
        scene_grid_resolution - 1
    )
    matrix = torch.eye(4, device=indices.device, dtype=torch.float32)
    matrix = matrix.unsqueeze(0).repeat(indices.shape[0], 1, 1)
    matrix[:, :3, :3] *= side
    matrix[:, :3, 3] = center
    return matrix


def _validate_uniform_scene_transform(
    scene_grid_to_world: torch.Tensor,
    *,
    tolerance: float = 1e-4,
) -> torch.Tensor:
    """Return world-unit scene side while rejecting shear/nonuniform scale."""
    expected_bottom = torch.tensor(
        [0.0, 0.0, 0.0, 1.0],
        device=scene_grid_to_world.device,
        dtype=scene_grid_to_world.dtype,
    )
    if not torch.allclose(
        scene_grid_to_world[:, 3],
        expected_bottom.expand(scene_grid_to_world.shape[0], -1),
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError("scene_grid_to_world must be an affine transform")
    linear = scene_grid_to_world[:, :3, :3]
    lengths = torch.linalg.vector_norm(linear, dim=1)
    if not torch.isfinite(lengths).all() or not bool((lengths > 0).all()):
        raise ValueError("scene_grid_to_world must have positive finite scale")
    normalized = linear / lengths[:, None, :]
    gram = torch.bmm(normalized.transpose(1, 2), normalized)
    identity = torch.eye(3, device=gram.device, dtype=gram.dtype).expand_as(gram)
    if not torch.allclose(gram, identity, atol=tolerance, rtol=tolerance):
        raise ValueError("scene_grid_to_world must be rigid with no shear")
    reference = lengths[:, :1]
    if not torch.allclose(
        lengths, reference.expand_as(lengths), atol=tolerance, rtol=tolerance
    ):
        raise ValueError("scene_grid_to_world must use uniform scale")
    determinant = torch.linalg.det(linear)
    if not torch.isfinite(determinant).all() or bool((determinant <= 1e-8).any()):
        raise ValueError(
            "scene_grid_to_world must be right-handed and invertible"
        )
    return lengths.mean(dim=1)


def _validate_intrinsics(intrinsics: torch.Tensor) -> None:
    expected_bottom = torch.tensor(
        [0.0, 0.0, 1.0],
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    if not torch.allclose(
        intrinsics[:, 2],
        expected_bottom.expand(intrinsics.shape[0], -1),
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError("intrinsics must use calibrated bottom row [0,0,1]")
    if bool((intrinsics[:, 0, 0] <= 0).any()) or bool(
        (intrinsics[:, 1, 1] <= 0).any()
    ):
        raise ValueError("intrinsics focal lengths must be positive")
    if not torch.allclose(
        intrinsics[:, 1, 0],
        torch.zeros_like(intrinsics[:, 1, 0]),
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError("intrinsics must use upper-triangular calibrated form")


def _validate_rigid_cam2world(camera: torch.Tensor) -> None:
    expected_bottom = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], device=camera.device, dtype=camera.dtype
    )
    if not torch.allclose(
        camera[:, 3],
        expected_bottom.expand(camera.shape[0], -1),
        atol=1e-5,
        rtol=0.0,
    ):
        raise ValueError("cam2world must be an affine transform")
    rotation = camera[:, :3, :3]
    gram = torch.bmm(rotation.transpose(1, 2), rotation)
    identity = torch.eye(3, device=camera.device, dtype=camera.dtype).expand_as(gram)
    if not torch.allclose(gram, identity, atol=1e-5, rtol=1e-5):
        raise ValueError("cam2world rotation must be orthonormal (no scale/shear)")
    determinant = torch.linalg.det(rotation)
    if not torch.allclose(
        determinant,
        torch.ones_like(determinant),
        atol=1e-5,
        rtol=1e-5,
    ):
        raise ValueError("cam2world rotation must be right-handed with det=+1")


def compute_scene_roi_geometry(
    *,
    intrinsics,
    cam2world,
    scene_grid_to_world,
    roi_start_ijk,
    image_resolution: ImageResolution,
    scene_grid_resolution: int = 128,
    local_grid_resolution: int = 16,
) -> SceneRoiGeometry:
    """Project one integer R16 scene window through the original full camera.

    Feature queries intentionally retain the released projector's ``+0.5``
    normalization. Depth/mask queries use pixel-edge coordinates so nearest
    sampling lands on the original array element that produced the ray.
    """
    _validate_resolutions(scene_grid_resolution, local_grid_resolution)
    height, width = _image_size(image_resolution)
    tensors = [
        value
        for value in (
            intrinsics,
            cam2world,
            scene_grid_to_world,
            roi_start_ijk,
        )
        if isinstance(value, torch.Tensor)
    ]
    device = tensors[0].device if tensors else torch.device("cpu")
    k = _as_batched_matrix(
        intrinsics, name="intrinsics", shape=(3, 3), device=device
    )
    camera = _as_batched_matrix(
        cam2world, name="cam2world", shape=(4, 4), device=device
    )
    scene_to_world = _as_batched_matrix(
        scene_grid_to_world,
        name="scene_grid_to_world",
        shape=(4, 4),
        device=device,
    )
    start = torch.as_tensor(roi_start_ijk, device=device)
    if start.ndim == 1:
        start = start.unsqueeze(0)
    batch_size = max(
        k.shape[0], camera.shape[0], scene_to_world.shape[0], start.shape[0]
    )
    k = _expand_batch(k, batch_size, "intrinsics")
    camera = _expand_batch(camera, batch_size, "cam2world")
    scene_to_world = _expand_batch(
        scene_to_world, batch_size, "scene_grid_to_world"
    )
    if start.shape[0] == 1:
        start = start.expand(batch_size, -1)
    elif start.shape[0] != batch_size:
        raise ValueError("roi_start_ijk batch size does not match")

    with _disabled_autocast(device):
        _validate_rigid_cam2world(camera)
        _validate_intrinsics(k)
        indices = scene_roi_indices(
            start,
            scene_grid_resolution=scene_grid_resolution,
            local_grid_resolution=local_grid_resolution,
            device=device,
        )
        scene_points = -0.5 + indices.float() / float(scene_grid_resolution - 1)
        ones = torch.ones(
            batch_size,
            scene_points.shape[1],
            1,
            device=device,
            dtype=torch.float32,
        )
        scene_h = torch.cat((scene_points, ones), dim=-1)
        world_h = torch.bmm(scene_h, scene_to_world.transpose(1, 2))
        world_points = world_h[..., :3] / world_h[..., 3:4]
        world_to_camera = torch.linalg.inv(camera.float())
        camera_h = torch.bmm(world_h, world_to_camera.transpose(1, 2))
        camera_points = camera_h[..., :3] / camera_h[..., 3:4]
        depth = -camera_points[..., 2]

        camera_cv = torch.stack(
            (camera_points[..., 0], -camera_points[..., 1], depth), dim=-1
        )
        pixel_h = torch.bmm(camera_cv, k.transpose(1, 2))
        denominator = pixel_h[..., 2]
        safe_denominator = torch.where(
            denominator.abs() > 1e-12,
            denominator,
            torch.ones_like(denominator),
        )
        pixels = pixel_h[..., :2] / safe_denominator[..., None]
        u, v = pixels.unbind(dim=-1)
        in_camera = (
            (depth > 0)
            & (denominator.abs() > 1e-12)
            & (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )
        size = torch.tensor(
            [width, height], device=device, dtype=torch.float32
        )
        feature_queries = 2.0 * (pixels + 0.5) / size - 1.0
        depth_queries = 2.0 * pixels / size - 1.0

        world_scene_side = _validate_uniform_scene_transform(scene_to_world)
        cell_size = (
            world_scene_side / float(scene_grid_resolution - 1)
        ).reshape(batch_size, 1)
        local_to_scene = local_to_scene_matrix(
            start,
            scene_grid_resolution=scene_grid_resolution,
            local_grid_resolution=local_grid_resolution,
            device=device,
        )
        local_to_world = torch.bmm(scene_to_world, local_to_scene)
        world_to_local = torch.linalg.inv(local_to_world.float())

    projection = ProjectionGeometry(
        feature_queries_ndc=feature_queries.float(),
        depth_queries_ndc=depth_queries.float(),
        grid_depth=depth.float(),
        in_camera=in_camera.bool(),
        cell_size=cell_size.float(),
        grid_resolution=local_grid_resolution,
    )
    return SceneRoiGeometry(
        projection=projection,
        scene_indices_xyz=indices,
        scene_points=scene_points.float(),
        world_points=world_points.float(),
        camera_points=camera_points.float(),
        original_pixels_uv=pixels.float(),
        local_to_world=local_to_world.float(),
        world_to_local=world_to_local.float(),
    )


def select_scene_roi_from_depth(
    depth: np.ndarray,
    target_visible_support: np.ndarray,
    depth_estimator_valid_support: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    scene_grid_to_world: np.ndarray,
    *,
    scene_grid_resolution: int = 128,
    local_grid_resolution: int = 16,
    margin_nodes: int = 1,
    minimum_points: int = 64,
) -> SceneRoiSelection:
    """Select the v1 integer window from target-visible metric depth only."""
    _validate_resolutions(scene_grid_resolution, local_grid_resolution)
    if (
        isinstance(margin_nodes, bool)
        or not isinstance(margin_nodes, int)
        or margin_nodes < 0
    ):
        raise ValueError("margin_nodes must be a non-negative integer")
    if (
        isinstance(minimum_points, bool)
        or not isinstance(minimum_points, int)
        or minimum_points < 1
    ):
        raise ValueError("minimum_points must be a positive integer")
    depth_array = np.asarray(depth)
    visible = np.asarray(target_visible_support)
    estimator_valid = np.asarray(depth_estimator_valid_support)
    if depth_array.ndim != 2:
        raise ValueError("depth must have shape [H, W]")
    if visible.shape != depth_array.shape or estimator_valid.shape != depth_array.shape:
        raise ValueError("depth support masks must match depth shape")
    if visible.dtype != np.bool_ or estimator_valid.dtype != np.bool_:
        raise TypeError("depth support masks must be bool")
    support = visible & estimator_valid
    rows, columns = np.nonzero(support)
    if len(rows) < minimum_points:
        raise SceneRoiSelectionError(
            "insufficient_roi_support",
            f"found {len(rows)} points; require at least {minimum_points}",
        )
    values = depth_array[rows, columns].astype(np.float64, copy=False)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise SceneRoiSelectionError(
            "invalid_metric_depth",
            "ROI support contains non-finite or non-positive depth",
        )

    k = np.asarray(intrinsics, dtype=np.float64)
    camera = np.asarray(cam2world, dtype=np.float64)
    scene_to_world = np.asarray(scene_grid_to_world, dtype=np.float64)
    if k.shape != (3, 3) or camera.shape != (4, 4) or scene_to_world.shape != (4, 4):
        raise ValueError("K must be [3,3] and transforms must be [4,4]")
    if not all(np.isfinite(value).all() for value in (k, camera, scene_to_world)):
        raise ValueError("camera and scene transforms must be finite")
    _validate_intrinsics(torch.from_numpy(k.astype(np.float32))[None])
    _validate_rigid_cam2world(torch.from_numpy(camera.astype(np.float32))[None])
    _validate_uniform_scene_transform(
        torch.from_numpy(scene_to_world.astype(np.float32))[None]
    )
    try:
        inverse_k = np.linalg.inv(k)
        world_to_scene = np.linalg.inv(scene_to_world)
    except np.linalg.LinAlgError as exc:
        raise ValueError("camera and scene matrices must be invertible") from exc

    pixel_h = np.stack(
        (
            columns.astype(np.float64) + 0.5,
            rows.astype(np.float64) + 0.5,
            np.ones(len(rows), dtype=np.float64),
        ),
        axis=1,
    )
    direction_cv = pixel_h @ inverse_k.T
    if (np.abs(direction_cv[:, 2]) <= 1e-12).any():
        raise SceneRoiSelectionError(
            "invalid_backprojection_ray", "K produced a zero-z camera ray"
        )
    direction_cv /= direction_cv[:, 2:3]
    camera_points = np.stack(
        (
            direction_cv[:, 0] * values,
            -direction_cv[:, 1] * values,
            -values,
        ),
        axis=1,
    )
    camera_h = np.concatenate(
        (camera_points, np.ones((len(rows), 1), dtype=np.float64)), axis=1
    )
    world_h = camera_h @ camera.T
    scene_h = world_h @ world_to_scene.T
    scene_points = scene_h[:, :3] / scene_h[:, 3:4]
    if not np.isfinite(scene_points).all():
        raise SceneRoiSelectionError(
            "nonfinite_scene_points", "backprojection produced non-finite points"
        )
    if ((scene_points < -0.5) | (scene_points > 0.5)).any():
        raise SceneRoiSelectionError(
            "support_outside_scene_lattice",
            "at least one selected depth point lies outside [-0.5, 0.5]^3",
        )

    node = (scene_points + 0.5) * float(scene_grid_resolution - 1)
    minimum = np.floor(node.min(axis=0)).astype(np.int64) - margin_nodes
    maximum = np.ceil(node.max(axis=0)).astype(np.int64) + margin_nodes
    span = maximum - minimum + 1
    if (span > local_grid_resolution).any():
        raise SceneRoiSelectionError(
            "visible_span_exceeds_r16",
            f"support spans {span.tolist()} nodes including margin",
        )
    ideal = (minimum + maximum - (local_grid_resolution - 1)) / 2.0
    start = np.floor(ideal).astype(np.int64)
    if (
        (start < 0).any()
        or (start + local_grid_resolution - 1 >= scene_grid_resolution).any()
    ):
        raise SceneRoiSelectionError(
            "roi_crosses_scene_boundary",
            f"unclamped start {start.tolist()} is outside the scene lattice",
        )
    if (start > minimum).any() or (
        start + local_grid_resolution - 1 < maximum
    ).any():
        raise AssertionError("centered ROI does not contain its support bounds")
    return SceneRoiSelection(
        roi_start_ijk=start.astype(np.int32),
        support_point_count=int(len(rows)),
        support_node_min_xyz=minimum.astype(np.int32),
        support_node_max_xyz=maximum.astype(np.int32),
        visible_scene_min_xyz=scene_points.min(axis=0),
        visible_scene_max_xyz=scene_points.max(axis=0),
    )
