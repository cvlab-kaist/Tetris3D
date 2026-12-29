from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from .storage_guard import (
    MIN_FREE_SPACE_BYTES,
    MIN_FREE_SPACE_GIB,
    SpatialControlStorageError,
    ensure_min_free_space,
)


@dataclass(frozen=True)
class SpatialControlDebugConfig:
    enabled: bool = False
    mode: str = "full"
    output_root: str = "debugging_zzamtong"
    family: str = "depth-aware-spatial-control"
    run_name: str = "spatial-control"
    block_indices: Any = ("first", "middle", "last")
    interval: Optional[int] = None
    max_exports: Optional[int] = None
    min_free_space_gib: float = MIN_FREE_SPACE_GIB
    sample_index: int = 0
    overwrite: bool = False

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, Any]]):
        if value is None:
            return cls()
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                "Unknown spatial-control debug fields: " + ", ".join(sorted(unknown))
            )
        config = cls(**dict(value))
        if not isinstance(config.enabled, bool) or not isinstance(config.overwrite, bool):
            raise ValueError("debug enabled/overwrite fields must be bool")
        if config.mode not in {"summary", "full"}:
            raise ValueError("debug mode must be 'summary' or 'full'")
        if config.interval is not None and (
            isinstance(config.interval, bool)
            or not isinstance(config.interval, int)
            or config.interval <= 0
        ):
            raise ValueError("debug interval must be null or a positive integer")
        if config.max_exports is not None and (
            isinstance(config.max_exports, bool)
            or not isinstance(config.max_exports, int)
            or config.max_exports <= 0
        ):
            raise ValueError("debug max_exports must be null or a positive integer")
        if (
            not isinstance(config.min_free_space_gib, (float, int))
            or isinstance(config.min_free_space_gib, bool)
            or not math.isfinite(float(config.min_free_space_gib))
            or config.min_free_space_gib < MIN_FREE_SPACE_GIB
        ):
            raise ValueError("debug min_free_space_gib cannot be below 20 GiB")
        if (
            isinstance(config.sample_index, bool)
            or not isinstance(config.sample_index, int)
            or config.sample_index < 0
        ):
            raise ValueError("debug sample_index must be a non-negative integer")
        if config.overwrite:
            raise ValueError("Spatial-control debug runs never overwrite existing artifacts")
        if (
            not isinstance(config.family, str)
            or not config.family
            or any(character in config.family for character in "/\\")
        ):
            raise ValueError("debug family must be one non-empty path component")
        return config


def _default_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _sanitize_run_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-_")
    return value or "spatial-control"


def _tensor_bytes(value: torch.Tensor) -> int:
    return int(value.numel() * value.element_size())


def collect_code_identity(repository_root: Optional[os.PathLike[str] | str] = None) -> dict[str, Any]:
    """Collect a bounded git revision/diff identity without mutating the tree."""
    root = Path(repository_root or Path.cwd()).expanduser().resolve()

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            timeout=10,
        ).stdout

    try:
        top_level = Path(git("rev-parse", "--show-toplevel").decode().strip())
        root = top_level
        revision = git("rev-parse", "HEAD").decode().strip()
        status = git("status", "--porcelain=v1", "--untracked-files=all")
        diff = git("diff", "--binary", "HEAD")
        untracked_paths = [
            path
            for path in git(
                "ls-files", "--others", "--exclude-standard", "-z"
            ).split(b"\0")
            if path
        ]
        untracked_manifest = hashlib.sha256()
        large_file_limit = 64 * 1024 ** 2
        for encoded_path in sorted(untracked_paths):
            relative_path = encoded_path.decode("utf-8", errors="surrogateescape")
            file_path = root / relative_path
            untracked_manifest.update(encoded_path + b"\0")
            if not file_path.is_file():
                untracked_manifest.update(b"non-regular\0")
                continue
            size = file_path.stat().st_size
            untracked_manifest.update(str(size).encode("ascii") + b"\0")
            if size > large_file_limit:
                untracked_manifest.update(b"content-hash-skipped-large\0")
                continue
            file_digest = hashlib.sha256()
            with file_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 ** 2), b""):
                    file_digest.update(chunk)
            untracked_manifest.update(file_digest.digest())
        diff_digest = hashlib.sha256(diff).hexdigest()
        untracked_digest = untracked_manifest.hexdigest()
        working_tree_digest = hashlib.sha256(
            (revision + diff_digest + untracked_digest).encode("ascii")
        ).hexdigest()
        return {
            "repository_root": str(root),
            "revision": revision,
            "dirty": bool(status.strip()),
            "status_sha256": hashlib.sha256(status).hexdigest(),
            "tracked_diff_sha256": diff_digest,
            "untracked_file_count": len(untracked_paths),
            "untracked_manifest_sha256": untracked_digest,
            "working_tree_identity_sha256": working_tree_digest,
        }
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        return {"unavailable": f"{type(exc).__name__}: {str(exc)[:300]}"}


class SpatialControlDebugSink:
    """Capture explicitly requested fields without retaining autograd graphs."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        rank_provider: Callable[[], int] = _default_rank,
        disk_usage_provider: Callable[[str], Any] = shutil.disk_usage,
        now_provider: Callable[[], datetime] = datetime.now,
    ):
        self.config = SpatialControlDebugConfig.from_mapping(config)
        self._rank_provider = rank_provider
        self._disk_usage_provider = disk_usage_provider
        self._now_provider = now_provider
        self._requested = False
        self._run_dir: Optional[Path] = None
        self._metadata: dict[str, Any] = {}
        self._captured_blocks: set[int] = set()
        self._export_count = 0
        self._condition_captured = False
        self._pending_error: Optional[dict[str, str]] = None

    @property
    def enabled(self) -> bool:
        """Whether this process is the sole artifact-writing rank."""
        return self.config.enabled and self._rank_provider() == 0

    @property
    def configured(self) -> bool:
        """Whether trainer-level rendezvous should poll this opt-in sink."""
        return self.config.enabled

    @property
    def run_dir(self) -> Optional[Path]:
        return self._run_dir

    def request_capture(self, metadata: Optional[Mapping[str, Any]] = None) -> bool:
        """Arm one explicit capture; no directory is created at this point."""
        if not self.enabled:
            return False
        if self._pending_error is not None:
            return False
        if self._requested:
            return False
        if self.config.max_exports is not None and self._export_count >= self.config.max_exports:
            return False
        self._requested = True
        self._run_dir = None
        self._metadata = dict(metadata or {})
        self._captured_blocks.clear()
        self._condition_captured = False
        return True

    def maybe_request_for_step(
        self,
        step: int,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        if self.config.interval is None or step % self.config.interval != 0:
            return False
        return self.request_capture(metadata)

    def _check_storage(self, path: Path, estimated_write_bytes: int = 0) -> None:
        ensure_min_free_space(
            path,
            estimated_write_bytes=estimated_write_bytes,
            min_free_space_gib=self.config.min_free_space_gib,
            disk_usage_provider=self._disk_usage_provider,
        )

    def _ensure_run_dir(self) -> Path:
        if self._run_dir is not None:
            return self._run_dir
        root = Path(self.config.output_root).expanduser().resolve()
        family = root / _sanitize_run_name(self.config.family)
        timestamp = self._now_provider().strftime("%Y%m%d-%H%M%S")
        stem = f"{_sanitize_run_name(self.config.run_name)}_{timestamp}"
        candidate = family / stem
        collision = 0
        while candidate.exists():
            collision += 1
            candidate = family / f"{stem}_{collision:03d}"
        self._check_storage(candidate)
        for child in (
            "00_manifest",
            "01_inputs",
            "02_projection",
            "03_depth_field",
            "04_features",
            "05_occupancy",
            "06_cfg",
            "99_summary",
        ):
            (candidate / child).mkdir(parents=True, exist_ok=False)
        self._run_dir = candidate
        return candidate

    @staticmethod
    def _distributed() -> bool:
        return (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )

    def _defer_or_raise(self, exc: Exception) -> None:
        """Keep rank-local forwards moving; trainer rendezvous raises on all ranks."""
        self._requested = False
        if not self._distributed():
            raise exc
        if self._pending_error is None:
            self._pending_error = {
                "type": type(exc).__name__,
                "message": str(exc)[:1000],
            }

    def raise_pending_error(self) -> None:
        """Raise and clear the rank-zero export error at a safe rendezvous."""
        error = self._pending_error
        self._pending_error = None
        if error is None:
            return
        message = (
            "spatial-control debug export failed: "
            f"{error['type']}: {error['message']}"
        )
        if error["type"] == SpatialControlStorageError.__name__:
            raise SpatialControlStorageError(message)
        raise RuntimeError(message)

    @staticmethod
    def _slice_record(path: str, axis: int, resolution: int) -> dict[str, Any]:
        labels = ("x", "y", "z")
        directions = (
            "increasing local ROI x index in scene_grid frame",
            "increasing local ROI y index in scene_grid frame",
            "increasing local ROI z index in scene_grid frame",
        )
        return {
            "path": path,
            "axis": labels[axis],
            "axis_dimension": axis,
            "slice_index": resolution // 2,
            "index_increase_direction": directions[axis],
        }

    @classmethod
    def _condition_slice_map(cls, resolution: int) -> list[dict[str, Any]]:
        records = []
        for axis, label in enumerate(("x", "y", "z")):
            for relative_path in (
                f"03_depth_field/depth_valid_slice_{label}.png",
                f"03_depth_field/ray_valid_slice_{label}.png",
                f"03_depth_field/delta_cells_slice_{label}.png",
                f"05_occupancy/occupancy_slice_{label}.png",
                f"05_occupancy/surface_normal_slice_{label}.png",
            ):
                records.append(cls._slice_record(relative_path, axis, resolution))
        return records

    def _write_json(self, path: Path, value: Mapping[str, Any]) -> None:
        payload = json.dumps(value, indent=2, sort_keys=True, default=str).encode("utf-8")
        self._check_storage(path, len(payload))
        path.write_bytes(payload)

    def _write_npz(self, path: Path, **arrays) -> None:
        estimate = sum(np.asarray(value).nbytes for value in arrays.values())
        self._check_storage(path, estimate)
        np.savez_compressed(path, **arrays)

    def _write_tensor_bundle(self, path: Path, tensors: Mapping[str, torch.Tensor]) -> None:
        detached = {name: value.detach().float().cpu() for name, value in tensors.items()}
        self._check_storage(path, sum(_tensor_bytes(value) for value in detached.values()))
        torch.save(detached, path)

    def _write_slice_png(self, path: Path, volume: torch.Tensor, *, axis: int = 2) -> None:
        array = volume.detach().float().cpu().numpy()
        index = array.shape[axis] // 2
        image = np.take(array, index, axis=axis)
        finite = np.isfinite(image)
        if finite.any():
            low = float(image[finite].min())
            high = float(image[finite].max())
            if high > low:
                image = (image - low) / (high - low)
            else:
                image = np.zeros_like(image)
        image = np.where(finite, image, 0.0)
        pixels = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        self._check_storage(path, pixels.nbytes)
        Image.fromarray(pixels).save(path)

    def _write_rgb_png(self, path: Path, image: torch.Tensor) -> None:
        array = image.detach().float().cpu().permute(1, 2, 0).numpy()
        array = np.clip(array[..., :3], 0.0, 1.0)
        pixels = (array * 255.0).round().astype(np.uint8)
        self._check_storage(path, pixels.nbytes)
        Image.fromarray(pixels).save(path)

    def _write_mask_png(self, path: Path, mask: torch.Tensor) -> None:
        array = mask.detach().bool().cpu().numpy()
        if array.ndim != 2:
            raise ValueError("debug mask image must be two-dimensional")
        pixels = array.astype(np.uint8) * 255
        self._check_storage(path, pixels.nbytes)
        Image.fromarray(pixels, mode="L").save(path)

    def _write_normal_slice_png(
        self,
        path: Path,
        normal_volume: torch.Tensor,
        *,
        axis: int,
    ) -> None:
        """Write canonical xyz normals as RGB, keeping invalid cells black."""
        array = normal_volume.detach().float().cpu().numpy()
        if array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError("normal volume must have shape [R, R, R, 3]")
        image = np.take(array, array.shape[axis] // 2, axis=axis)
        valid = np.linalg.norm(image, axis=-1) > 1e-6
        pixels = np.clip((image * 0.5 + 0.5) * 255.0, 0, 255).astype(
            np.uint8
        )
        pixels[~valid] = 0
        self._check_storage(path, pixels.nbytes)
        Image.fromarray(pixels, mode="RGB").save(path)

    def _write_projection_overlay(
        self,
        path: Path,
        image: torch.Tensor,
        *,
        feature_queries: torch.Tensor,
        depth_queries: torch.Tensor,
        in_camera: torch.Tensor,
    ) -> None:
        array = image.detach().float().cpu().permute(1, 2, 0).numpy()
        pixels = (np.clip(array[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        canvas = Image.fromarray(pixels)
        draw = ImageDraw.Draw(canvas)
        height, width = pixels.shape[:2]
        feature = feature_queries.detach().float().cpu()
        depth = depth_queries.detach().float().cpu()
        valid = in_camera.detach().bool().cpu()
        feature_xy = (feature + 1.0) * torch.tensor([width, height]) / 2.0 - 0.5
        depth_xy = (depth + 1.0) * torch.tensor([width, height]) / 2.0
        for feature_point, depth_point in zip(feature_xy[valid], depth_xy[valid]):
            fx, fy = feature_point.tolist()
            dx, dy = depth_point.tolist()
            draw.point((fx, fy), fill=(0, 128, 255))
            draw.point((dx, dy), fill=(255, 64, 0))
        self._check_storage(path, pixels.nbytes)
        canvas.save(path)

    def _write_occupancy_ply(
        self,
        path: Path,
        depth_mask: torch.Tensor,
        ray_mask: torch.Tensor,
        occupied_mask: torch.Tensor,
    ) -> None:
        depth = depth_mask.detach().bool().cpu()
        ray = ray_mask.detach().bool().cpu()
        occupied = occupied_mask.detach().bool().cpu()
        active = depth | ray | occupied
        coords = torch.nonzero(active, as_tuple=False)
        lines = [
            "ply",
            "format ascii 1.0",
            f"element vertex {coords.shape[0]}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
        for x, y, z in coords.tolist():
            is_depth = bool(depth[x, y, z])
            is_ray = bool(ray[x, y, z])
            is_occupied = bool(occupied[x, y, z])
            if is_depth and is_ray and is_occupied:
                color = (255, 255, 255)
            elif is_depth and is_ray:
                color = (0, 255, 255)
            elif is_depth and is_occupied:
                color = (255, 0, 255)
            elif is_ray and is_occupied:
                color = (255, 255, 0)
            elif is_depth:
                color = (0, 128, 255)
            elif is_ray:
                color = (0, 200, 96)
            else:
                color = (255, 128, 0)
            lines.append(f"{x} {y} {z} {color[0]} {color[1]} {color[2]}")
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        self._check_storage(path, len(payload))
        path.write_bytes(payload)

    def capture_condition(
        self,
        **kwargs,
    ) -> None:
        """Capture condition artifacts on rank zero without model collectives."""
        if not self.enabled or not self._requested:
            return
        try:
            result = self._capture_condition_local(**kwargs)
        except Exception as exc:
            self._defer_or_raise(exc)
            return
        if result is not None:
            self._condition_captured = bool(result["condition_captured"])
            self._run_dir = Path(result["run_dir"])

    def _capture_condition_local(
        self,
        *,
        image: Optional[torch.Tensor] = None,
        projection_image: Optional[torch.Tensor] = None,
        target_support_mask: Optional[torch.Tensor] = None,
        depth_estimator_valid_mask: Optional[torch.Tensor] = None,
        depth: Optional[torch.Tensor],
        geometry,
        field,
        cond: Mapping[str, torch.Tensor],
        neg_cond: Mapping[str, torch.Tensor],
        canonical_spec: Mapping[str, Any],
        camera_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Mapping[str, Any]:
        if not self.enabled or not self._requested:
            return {"condition_captured": False, "run_dir": str(self._run_dir or "")}
        run_dir = self._ensure_run_dir()
        sample = self.config.sample_index
        batch_size = int(geometry.batch_size)
        if sample >= batch_size:
            raise ValueError("debug sample_index exceeds the current batch size")
        resolution = geometry.grid_resolution

        depth_flat = cond["depth_valid_mask"][sample, :, 0].bool()
        ray_flat = cond["ray_valid_mask"][sample, :, 0].bool()
        occupied_flat = cond["preoccupied_mask"][sample, :, 0].bool()
        occupied_normal_flat = cond["preoccupied_surface_normal"][sample]
        occupied_normal_norm = torch.linalg.vector_norm(
            occupied_normal_flat.float(), dim=-1
        )
        spatial_mask_counts = {
            "depth": int(torch.count_nonzero(depth_flat)),
            "ray": int(torch.count_nonzero(ray_flat)),
            "occupied": int(torch.count_nonzero(occupied_flat)),
            "occupied_normal_valid": int(
                torch.count_nonzero(occupied_normal_norm > 1e-6)
            ),
            "depth_ray_occupied": int(
                torch.count_nonzero(depth_flat & ray_flat & occupied_flat)
            ),
        }

        manifest = {
            **self._metadata,
            "canonical_conditioning": dict(canonical_spec),
            "camera": dict(camera_metadata or {}),
            "sample_index": sample,
            "grid_resolution": resolution,
            "condition_keys": list(cond.keys()),
            "tensor_shapes": {key: list(value.shape) for key, value in cond.items()},
            "tensor_dtypes": {key: str(value.dtype) for key, value in cond.items()},
            "spatial_mask_counts": spatial_mask_counts,
            "feature_query": "2 * ((u,v) + 0.5) / (W,H) - 1",
            "depth_query": "2 * (u,v) / (W,H) - 1",
            "axes": {
                "x": "local ROI x axis expressed in scene_grid frame",
                "y": "local ROI y axis expressed in scene_grid frame",
                "z": "local ROI z axis expressed in scene_grid frame",
                "camera_depth": "separate scalar -z_camera; not a grid axis label",
            },
            "precision_policy": self._metadata.get(
                "precision_policy",
                {
                    "spatial_geometry": "FP32 with ambient autocast disabled",
                    "control_masks": "torch.bool",
                },
            ),
            "slice_map": self._condition_slice_map(resolution),
        }
        self._write_json(run_dir / "00_manifest" / "manifest.json", manifest)

        if isinstance(depth, torch.Tensor):
            depth_cpu = depth[sample, 0].detach().float().cpu().numpy()
            self._write_npz(
                run_dir / "01_inputs" / "planar_depth.npz", depth=depth_cpu
            )
            self._write_slice_png(
                run_dir / "01_inputs" / "planar_depth.png",
                depth[sample, 0].unsqueeze(-1),
                axis=2,
            )
        if isinstance(image, torch.Tensor):
            if image.ndim != 4 or sample >= image.shape[0]:
                raise ValueError("debug image must have shape [B, C, H, W]")
            self._write_rgb_png(
                run_dir / "01_inputs" / "condition_rgb.png", image[sample]
            )
        overlay_image = projection_image if projection_image is not None else image
        if isinstance(projection_image, torch.Tensor):
            if projection_image.ndim != 4 or sample >= projection_image.shape[0]:
                raise ValueError(
                    "debug projection_image must have shape [B, C, H, W]"
                )
            self._write_rgb_png(
                run_dir / "01_inputs" / "original_scene_rgb.png",
                projection_image[sample],
            )
        if isinstance(depth_estimator_valid_mask, torch.Tensor):
            if (
                depth_estimator_valid_mask.ndim != 3
                or sample >= depth_estimator_valid_mask.shape[0]
            ):
                raise ValueError(
                    "depth_estimator_valid_mask must have shape [B,H,W]"
                )
            estimator_mask = depth_estimator_valid_mask[sample]
            self._write_npz(
                run_dir / "01_inputs" / "depth_estimator_valid_mask.npz",
                depth_estimator_valid_mask=estimator_mask.detach().cpu().numpy(),
            )
            self._write_mask_png(
                run_dir / "01_inputs" / "depth_estimator_valid_mask.png",
                estimator_mask,
            )
        if isinstance(overlay_image, torch.Tensor):
            self._write_projection_overlay(
                run_dir / "02_projection" / "dual_query_overlay.png",
                overlay_image[sample],
                feature_queries=geometry.feature_queries_ndc[sample],
                depth_queries=geometry.depth_queries_ndc[sample],
                in_camera=geometry.in_camera[sample],
            )
        projection_arrays = {
            "feature_queries_ndc": geometry.feature_queries_ndc[sample]
            .detach()
            .cpu()
            .numpy(),
            "depth_queries_ndc": geometry.depth_queries_ndc[sample]
            .detach()
            .cpu()
            .numpy(),
            "grid_depth": geometry.grid_depth[sample].detach().cpu().numpy(),
            "in_camera": geometry.in_camera[sample].detach().cpu().numpy(),
            "cell_size": geometry.cell_size[sample].detach().cpu().numpy(),
        }
        if isinstance(target_support_mask, torch.Tensor):
            if tuple(target_support_mask.shape) != (
                batch_size,
                resolution ** 3,
            ) or target_support_mask.dtype != torch.bool:
                raise ValueError("target_support_mask must be bool [B,R^3]")
            projection_arrays["target_support_mask"] = (
                target_support_mask[sample].detach().cpu().numpy()
            )
        self._write_npz(
            run_dir / "02_projection" / "geometry.npz",
            **projection_arrays,
        )

        depth_valid = field.depth_valid_mask[sample, :, 0].reshape(
            resolution, resolution, resolution
        )
        ray_valid = cond["ray_valid_mask"][sample, :, 0].reshape(
            resolution, resolution, resolution
        )
        occupied = cond["preoccupied_mask"][sample, :, 0].reshape(
            resolution, resolution, resolution
        )
        occupied_normal = cond["preoccupied_surface_normal"][sample].reshape(
            resolution, resolution, resolution, 3
        )
        delta = field.delta_cells[sample].reshape(resolution, resolution, resolution)
        sampled = field.sampled_depth[sample].reshape(resolution, resolution, resolution)
        target_support_volume = (
            target_support_mask[sample].reshape(
                resolution, resolution, resolution
            )
            if isinstance(target_support_mask, torch.Tensor)
            else None
        )
        self._write_npz(
            run_dir / "03_depth_field" / "depth_field.npz",
            depth_valid_mask=depth_valid.detach().cpu().numpy(),
            ray_valid_mask=ray_valid.detach().cpu().numpy(),
            sampled_depth=sampled.detach().cpu().numpy(),
            delta_cells=delta.detach().cpu().numpy(),
            **(
                {
                    "target_support_mask": target_support_volume
                    .detach()
                    .cpu()
                    .numpy()
                }
                if target_support_volume is not None
                else {}
            ),
        )
        for axis, label in enumerate(("x", "y", "z")):
            self._write_slice_png(
                run_dir / "03_depth_field" / f"depth_valid_slice_{label}.png",
                depth_valid,
                axis=axis,
            )
            self._write_slice_png(
                run_dir / "03_depth_field" / f"ray_valid_slice_{label}.png",
                ray_valid,
                axis=axis,
            )
            self._write_slice_png(
                run_dir / "03_depth_field" / f"delta_cells_slice_{label}.png",
                delta,
                axis=axis,
            )
            if target_support_volume is not None:
                self._write_slice_png(
                    run_dir
                    / "03_depth_field"
                    / f"target_support_slice_{label}.png",
                    target_support_volume,
                    axis=axis,
                )
        self._write_npz(
            run_dir / "05_occupancy" / "occupancy_categories.npz",
            depth_only=(depth_valid & ~ray_valid & ~occupied).detach().cpu().numpy(),
            ray_only=(ray_valid & ~depth_valid & ~occupied).detach().cpu().numpy(),
            occupied_only=(occupied & ~depth_valid & ~ray_valid).detach().cpu().numpy(),
            depth_ray=(depth_valid & ray_valid & ~occupied).detach().cpu().numpy(),
            depth_occupied=(depth_valid & occupied & ~ray_valid).detach().cpu().numpy(),
            ray_occupied=(ray_valid & occupied & ~depth_valid).detach().cpu().numpy(),
            depth_ray_occupied=(depth_valid & ray_valid & occupied).detach().cpu().numpy(),
            preoccupied_surface_normal=(
                occupied_normal.detach().float().cpu().numpy()
            ),
            preoccupied_normal_magnitude=(
                torch.linalg.vector_norm(occupied_normal.float(), dim=-1)
                .detach()
                .cpu()
                .numpy()
            ),
        )
        category = (
            depth_valid.to(torch.uint8)
            + 2 * ray_valid.to(torch.uint8)
            + 4 * occupied.to(torch.uint8)
        )
        for axis, label in enumerate(("x", "y", "z")):
            self._write_slice_png(
                run_dir / "05_occupancy" / f"occupancy_slice_{label}.png",
                category,
                axis=axis,
            )
            self._write_normal_slice_png(
                run_dir
                / "05_occupancy"
                / f"surface_normal_slice_{label}.png",
                occupied_normal,
                axis=axis,
            )
        self._write_occupancy_ply(
            run_dir / "05_occupancy" / "occupancy_categories.ply",
            depth_valid,
            ray_valid,
            occupied,
        )
        self._write_json(
            run_dir / "06_cfg" / "keep_control.json",
            {
                "positive_negative_depth_mask_equal": bool(
                    torch.equal(cond["depth_valid_mask"], neg_cond["depth_valid_mask"])
                ),
                "positive_negative_ray_mask_equal": bool(
                    torch.equal(cond["ray_valid_mask"], neg_cond["ray_valid_mask"])
                ),
                "positive_negative_occupancy_mask_equal": bool(
                    torch.equal(cond["preoccupied_mask"], neg_cond["preoccupied_mask"])
                ),
                "positive_negative_surface_normal_equal": bool(
                    torch.equal(
                        cond["preoccupied_surface_normal"],
                        neg_cond["preoccupied_surface_normal"],
                    )
                ),
                "negative_global_nonzero": int(torch.count_nonzero(neg_cond["global"])),
                "negative_proj_nonzero": int(torch.count_nonzero(neg_cond["proj"])),
                "negative_mapped_projection_may_include_bias": True,
            },
        )
        self._condition_captured = True
        return {"condition_captured": True, "run_dir": str(run_dir)}

    def _selected_blocks(self, num_blocks: int) -> set[int]:
        value = self.config.block_indices
        if value == "all":
            return set(range(num_blocks))
        if not isinstance(value, Sequence) or isinstance(value, str):
            value = [value]
        result = set()
        for item in value:
            if item == "first":
                result.add(0)
            elif item == "middle":
                result.add(num_blocks // 2)
            elif item == "last":
                result.add(num_blocks - 1)
            elif isinstance(item, int) and not isinstance(item, bool) and 0 <= item < num_blocks:
                result.add(item)
            else:
                raise ValueError(f"Invalid debug block selector: {item!r}")
        return result

    def should_capture_block(self, block_index: int, num_blocks: int) -> bool:
        """Cheap guard used before materializing debug-only tensors."""
        return (
            self.enabled
            and self._requested
            and block_index in self._selected_blocks(num_blocks)
            and block_index not in self._captured_blocks
        )

    def capture_block(
        self,
        **kwargs,
    ) -> None:
        """Capture one selected block locally; defer distributed failures."""
        block_index = int(kwargs["block_index"])
        num_blocks = int(kwargs["num_blocks"])
        if not self.should_capture_block(block_index, num_blocks):
            return
        try:
            result = self._capture_block_local(**kwargs)
        except Exception as exc:
            self._defer_or_raise(exc)
            return
        if result is None:
            return
        self._captured_blocks = set(result["captured_blocks"])
        self._requested = bool(result["requested"])
        self._export_count = int(result["export_count"])
        self._run_dir = Path(result["run_dir"])

    @staticmethod
    def _deterministic_pca(value: torch.Tensor, components: int = 3) -> dict[str, np.ndarray]:
        """Compute fixed-seed CPU PCA while preserving the training RNG stream."""
        matrix = value.detach().float().cpu()[0].reshape(-1, value.shape[-1])
        finite_rows = torch.isfinite(matrix).all(dim=1)
        clean = matrix[finite_rows]
        if clean.numel() == 0:
            return {
                "scores": np.empty((matrix.shape[0], 0), dtype=np.float32),
                "components": np.empty((0, matrix.shape[1]), dtype=np.float32),
                "mean": np.zeros((matrix.shape[1],), dtype=np.float32),
                "explained_variance": np.empty((0,), dtype=np.float32),
                "explained_variance_ratio": np.empty((0,), dtype=np.float32),
                "finite_rows": finite_rows.numpy(),
            }
        mean = clean.mean(dim=0)
        centered = clean - mean
        component_count = min(int(components), clean.shape[0], clean.shape[1])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            _, singular_values, vectors = torch.pca_lowrank(
                centered,
                q=component_count,
                center=False,
                niter=4,
            )
        for index in range(component_count):
            pivot = int(vectors[:, index].abs().argmax())
            if vectors[pivot, index] < 0:
                vectors[:, index].neg_()
        finite_scores = centered @ vectors
        scores = torch.full(
            (matrix.shape[0], component_count),
            float("nan"),
            dtype=torch.float32,
        )
        scores[finite_rows] = finite_scores
        explained = singular_values.square() / max(clean.shape[0] - 1, 1)
        total = explained.sum()
        ratio = explained / total if total > 0 else torch.zeros_like(explained)
        return {
            "scores": scores.numpy(),
            "components": vectors.T.numpy(),
            "mean": mean.numpy(),
            "explained_variance": explained.numpy(),
            "explained_variance_ratio": ratio.numpy(),
            "finite_rows": finite_rows.numpy(),
        }

    def _capture_block_local(
        self,
        *,
        block_index: int,
        num_blocks: int,
        tensors: Mapping[str, torch.Tensor],
    ) -> Mapping[str, Any]:
        if not self.enabled or not self._requested:
            return {
                "captured_blocks": sorted(self._captured_blocks),
                "requested": self._requested,
                "export_count": self._export_count,
                "run_dir": str(self._run_dir or ""),
            }
        selected = self._selected_blocks(num_blocks)
        if block_index not in selected or block_index in self._captured_blocks:
            return {
                "captured_blocks": sorted(self._captured_blocks),
                "requested": self._requested,
                "export_count": self._export_count,
                "run_dir": str(self._run_dir or ""),
            }
        run_dir = self._ensure_run_dir()
        block_dir = run_dir / "04_features" / f"block_{block_index:02d}"
        self._check_storage(block_dir)
        block_dir.mkdir(parents=True, exist_ok=False)
        sample = self.config.sample_index
        selected_tensors = {
            name: value[sample : sample + 1] for name, value in tensors.items()
        }
        stats = {}
        for name, value in selected_tensors.items():
            detached = value.detach().float()
            finite = torch.isfinite(detached)
            finite_values = detached[finite]
            stats[name] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "nan": int(torch.isnan(detached).sum()),
                "inf": int(torch.isinf(detached).sum()),
                "min": float(finite_values.min()) if finite_values.numel() else None,
                "max": float(finite_values.max()) if finite_values.numel() else None,
                "mean": float(finite_values.mean()) if finite_values.numel() else None,
                "norm_mean": float(detached.norm(dim=-1).mean()),
                "histogram": torch.histc(
                    finite_values.cpu(), bins=16
                ).to(torch.int64).tolist() if finite_values.numel() else [],
            }
        self._write_json(block_dir / "stats.json", stats)
        token_count = next(iter(selected_tensors.values())).shape[1]
        resolution = round(token_count ** (1.0 / 3.0))
        if resolution ** 3 == token_count:
            norm_arrays = {}
            slice_map = []
            for name, value in selected_tensors.items():
                norm = value.detach().float().norm(dim=-1)[0].reshape(
                    resolution, resolution, resolution
                )
                norm_arrays[name] = norm.cpu().numpy()
                for axis, label in enumerate(("x", "y", "z")):
                    relative_path = f"{name}_norm_slice_{label}.png"
                    self._write_slice_png(
                        block_dir / relative_path,
                        norm,
                        axis=axis,
                    )
                    slice_map.append(
                        self._slice_record(relative_path, axis, resolution)
                    )
            self._write_npz(block_dir / "feature_norms.npz", **norm_arrays)
            for name, value in selected_tensors.items():
                pca = self._deterministic_pca(value)
                safe_name = _sanitize_run_name(name)
                self._write_npz(block_dir / f"{safe_name}_pca.npz", **pca)
                scores = torch.from_numpy(pca["scores"])
                if scores.shape[0] == token_count:
                    for component in range(scores.shape[1]):
                        volume = torch.nan_to_num(scores[:, component]).reshape(
                            resolution, resolution, resolution
                        )
                        for axis, label in enumerate(("x", "y", "z")):
                            relative_path = (
                                f"{safe_name}_pca{component + 1}_slice_{label}.png"
                            )
                            self._write_slice_png(
                                block_dir / relative_path,
                                volume,
                                axis=axis,
                            )
                            slice_map.append(
                                self._slice_record(relative_path, axis, resolution)
                            )
            self._write_json(block_dir / "slice_map.json", {"slices": slice_map})
        if self.config.mode == "full":
            self._write_tensor_bundle(block_dir / "raw_features.pt", selected_tensors)
        self._captured_blocks.add(block_index)

        if self._captured_blocks >= selected:
            self._write_json(
                run_dir / "99_summary" / "summary.json",
                {
                    "captured_blocks": sorted(self._captured_blocks),
                    "mode": self.config.mode,
                    "status": "complete",
                },
            )
            self._requested = False
            self._export_count += 1
        return {
            "captured_blocks": sorted(self._captured_blocks),
            "requested": self._requested,
            "export_count": self._export_count,
            "run_dir": str(run_dir),
        }
