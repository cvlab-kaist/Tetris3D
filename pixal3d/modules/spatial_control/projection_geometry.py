"""Stateless FP32 projection geometry for the spatial-control path."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch


ImageResolution = Union[int, Sequence[int]]


@dataclass(frozen=True)
class ProjectionGeometry:
    """Geometry shared by image-feature and observed-depth sampling."""

    feature_queries_ndc: torch.Tensor
    depth_queries_ndc: torch.Tensor
    grid_depth: torch.Tensor
    in_camera: torch.Tensor
    cell_size: torch.Tensor
    grid_resolution: int
    depth_distance_mode: str = "planar_camera_z_v1"
    ray_forward_cosine: Optional[torch.Tensor] = None

    @property
    def batch_size(self) -> int:
        return int(self.grid_depth.shape[0])

    @property
    def token_count(self) -> int:
        return int(self.grid_depth.shape[1])


def _disabled_autocast(device: torch.device):
    if device.type in {"cpu", "cuda"}:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _image_size(value: ImageResolution) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("image_resolution must be a positive int or (height, width)")
    if isinstance(value, int):
        height = width = value
    elif isinstance(value, Sequence) and len(value) == 2:
        height, width = value
    else:
        raise ValueError("image_resolution must be a positive int or (height, width)")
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


def _parameter_length(value) -> int:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim == 0:
        return 1
    if tensor.ndim == 1 and tensor.numel() >= 1:
        return int(tensor.numel())
    raise ValueError("camera parameters must be scalar, [1], or [B]")


def _infer_batch_size(grid_points: torch.Tensor, *parameters) -> int:
    if grid_points.ndim == 3:
        batch_size = int(grid_points.shape[0])
    elif grid_points.ndim == 2:
        batch_size = 1
    else:
        raise ValueError("grid_points must have shape [N, 3] or [B, N, 3]")

    lengths = [_parameter_length(value) for value in parameters]
    non_singleton = {length for length in lengths if length != 1}
    if len(non_singleton) > 1:
        raise ValueError("camera parameter batch sizes do not match")
    if non_singleton:
        parameter_batch = non_singleton.pop()
        if grid_points.ndim == 3 and parameter_batch != batch_size:
            raise ValueError("grid_points and camera parameter batch sizes do not match")
        batch_size = parameter_batch
    return batch_size


def _broadcast_parameter(
    value,
    *,
    name: str,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    if tensor.ndim != 1 or tensor.numel() not in {1, batch_size}:
        raise ValueError(f"{name} must be scalar, [1], or [{batch_size}]")
    if tensor.numel() == 1:
        tensor = tensor.expand(batch_size)
    return tensor


def compute_projection_geometry(
    grid_points: torch.Tensor,
    front_view_transform_matrix: torch.Tensor,
    *,
    camera_angle_x,
    distance,
    mesh_scale,
    image_resolution: ImageResolution,
    grid_resolution: int,
) -> ProjectionGeometry:
    """Project the fixed-front model grid with deterministic FP32 math.

    `grid_points` is the existing rotated ProjGrid buffer. The function never
    mutates it or `front_view_transform_matrix`, so repeated camera calls cannot
    corrupt registered state.
    """
    if isinstance(grid_resolution, bool) or not isinstance(grid_resolution, int):
        raise ValueError("grid_resolution must be an integer")
    if grid_resolution < 2:
        raise ValueError("grid_resolution must be at least 2")
    if not isinstance(grid_points, torch.Tensor):
        raise TypeError("grid_points must be a torch.Tensor")
    if grid_points.shape[-1:] != (3,):
        raise ValueError("grid_points must end with three coordinates")
    expected_tokens = grid_resolution ** 3
    if grid_points.shape[-2] != expected_tokens:
        raise ValueError(
            f"grid_points has {grid_points.shape[-2]} tokens; expected {expected_tokens}"
        )
    if not isinstance(front_view_transform_matrix, torch.Tensor):
        raise TypeError("front_view_transform_matrix must be a torch.Tensor")
    if tuple(front_view_transform_matrix.shape) != (4, 4):
        raise ValueError("front_view_transform_matrix must have shape [4, 4]")

    height, width = _image_size(image_resolution)
    device = grid_points.device
    batch_size = _infer_batch_size(
        grid_points, camera_angle_x, distance, mesh_scale
    )

    with _disabled_autocast(device):
        fov = _broadcast_parameter(
            camera_angle_x,
            name="camera_angle_x",
            batch_size=batch_size,
            device=device,
        )
        camera_distance = _broadcast_parameter(
            distance,
            name="distance",
            batch_size=batch_size,
            device=device,
        )
        scale = _broadcast_parameter(
            mesh_scale,
            name="mesh_scale",
            batch_size=batch_size,
            device=device,
        )
        if not torch.isfinite(fov).all() or not ((fov > 0) & (fov < torch.pi)).all():
            raise ValueError("camera_angle_x must be finite and in (0, pi)")
        if not torch.isfinite(camera_distance).all() or not (camera_distance > 0).all():
            raise ValueError("distance must be finite and positive")
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("mesh_scale must be finite and positive")

        points = grid_points.float()
        if not torch.isfinite(points).all():
            raise ValueError("grid_points must be finite")
        if points.ndim == 2:
            points = points.unsqueeze(0).expand(batch_size, -1, -1)
        elif points.shape[0] != batch_size:
            raise ValueError("grid_points batch size does not match camera parameters")
        points = points / scale[:, None, None] / 2.0

        camera_to_world = front_view_transform_matrix.to(
            device=device, dtype=torch.float32
        ).unsqueeze(0).expand(batch_size, -1, -1).clone()
        if not torch.isfinite(camera_to_world).all():
            raise ValueError("front_view_transform_matrix must be finite")
        camera_to_world[:, 1, 3] = -camera_distance

        ones = torch.ones(
            batch_size,
            expected_tokens,
            1,
            device=device,
            dtype=torch.float32,
        )
        homogeneous = torch.cat([points, ones], dim=-1)
        try:
            world_to_camera = torch.linalg.inv(camera_to_world)
        except RuntimeError as exc:
            raise ValueError("front_view_transform_matrix must be invertible") from exc
        camera_points = torch.bmm(
            homogeneous, world_to_camera.transpose(-2, -1)
        )[..., :3]

        x_camera = camera_points[..., 0]
        y_camera = camera_points[..., 1]
        z_camera = camera_points[..., 2]
        grid_depth = -z_camera

        focal_pixels = (width / 2.0) / torch.tan(fov / 2.0)
        x_pixel = focal_pixels[:, None] * x_camera / (-z_camera + 1e-8)
        y_pixel = focal_pixels[:, None] * y_camera / (-z_camera + 1e-8)
        x_pixel = x_pixel + width / 2.0
        y_pixel = -y_pixel + height / 2.0
        image_points = torch.stack([x_pixel, y_pixel], dim=-1)

        in_camera = (
            (x_pixel >= 0)
            & (x_pixel < width)
            & (y_pixel >= 0)
            & (y_pixel < height)
            & (grid_depth > 0)
        )
        size_xy = torch.tensor(
            [width, height], device=device, dtype=torch.float32
        )
        feature_queries = 2.0 * (image_points + 0.5) / size_xy - 1.0
        depth_queries = 2.0 * image_points / size_xy - 1.0
        cell_size = 1.0 / ((grid_resolution - 1) * scale[:, None])

    return ProjectionGeometry(
        feature_queries_ndc=feature_queries.float(),
        depth_queries_ndc=depth_queries.float(),
        grid_depth=grid_depth.float(),
        in_camera=in_camera.bool(),
        cell_size=cell_size.float(),
        grid_resolution=grid_resolution,
    )
