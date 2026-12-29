"""Transactional debug artifacts and true 3D spatial visualizations."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import shutil
import socket
import stat
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .atomic_io import fsync_directory, rename_noreplace


MIN_FREE_SPACE_BYTES = 20 * 1024 ** 3


class InferenceArtifactError(RuntimeError):
    """Raised when a guarded artifact transaction cannot be published."""


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8") + b"\n"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _shared_reservation_paths(root: Path) -> tuple[Path, Path]:
    device = int(root.stat().st_dev)
    registry = (
        Path(tempfile.gettempdir()).resolve()
        / f"pixal3d-spatial-control-reservations-{os.getuid()}"
    )
    try:
        registry.mkdir(mode=0o700, exist_ok=True)
    except OSError as exc:
        raise InferenceArtifactError(
            "cannot create the filesystem reservation registry"
        ) from exc
    registry_stat = os.lstat(registry)
    if (
        stat.S_ISLNK(registry_stat.st_mode)
        or not stat.S_ISDIR(registry_stat.st_mode)
        or registry_stat.st_uid != os.getuid()
        or stat.S_IMODE(registry_stat.st_mode) & 0o077
    ):
        raise InferenceArtifactError(
            "filesystem reservation registry is not a private owned directory"
        )
    stem = f"device-{device}"
    return registry / f"{stem}.lock", registry / f"{stem}.json"


class ArtifactTransaction:
    """Collision-safe, manifest-last writer with a shared reservation ledger."""

    def __init__(
        self,
        output_root: str | Path,
        *,
        family: str,
        estimated_write_bytes: int = 64 * 1024 ** 2,
    ) -> None:
        if estimated_write_bytes <= 0:
            raise ValueError("estimated_write_bytes must be positive")
        root = Path(output_root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.estimate = int(estimated_write_bytes)
        self.owner = (
            f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
        )
        self.lock_path, self.ledger_path = _shared_reservation_paths(root)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe_family = "".join(
            character if character.isalnum() or character in "-_" else "-"
            for character in family
        ).strip("-")
        base = f"{safe_family}_{timestamp}"
        suffix = 0
        while True:
            name = base if suffix == 0 else f"{base}-{suffix:02d}"
            final = root / name
            stage = root / f".{name}.staging-{os.getpid()}"
            claim = root / f".{name}.claim"
            try:
                claim_descriptor = os.open(
                    claim,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except FileExistsError:
                suffix += 1
                continue
            try:
                os.write(claim_descriptor, (self.owner + "\n").encode("utf-8"))
                os.fsync(claim_descriptor)
            finally:
                os.close(claim_descriptor)
            try:
                if final.exists():
                    claim.unlink()
                    suffix += 1
                    continue
                stage.mkdir(mode=0o700)
                break
            except FileExistsError:
                claim.unlink(missing_ok=True)
                suffix += 1
        self.final_path = final
        self.stage_path = stage
        self.claim_path = claim
        self.artifacts: dict[str, dict[str, object]] = {}
        self._materialized_bytes = 0
        self._closed = False
        self.reservation_path = self.stage_path / ".reservation"
        try:
            self._reserve()
        except BaseException:
            try:
                self._release_ledger()
            finally:
                if self.stage_path.exists():
                    shutil.rmtree(self.stage_path)
                self.claim_path.unlink(missing_ok=True)
            raise

    def _locked_ledger(self):
        flags = (
            os.O_CREAT
            | os.O_RDWR
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        descriptor = os.open(self.lock_path, flags, 0o600)
        lock_stat = os.fstat(descriptor)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != os.getuid():
            os.close(descriptor)
            raise InferenceArtifactError("reservation lock is not a private regular file")
        handle = os.fdopen(descriptor, "r+")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return handle

    def _read_ledger(self) -> dict[str, int]:
        if not self.ledger_path.exists():
            return {}
        try:
            value = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InferenceArtifactError("reservation ledger is unreadable") from exc
        if not isinstance(value, dict) or any(
            not isinstance(key, str)
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            for key, size in value.items()
        ):
            raise InferenceArtifactError("reservation ledger schema is invalid")
        return value

    def _write_ledger(self, value: Mapping[str, int]) -> None:
        temporary = self.ledger_path.with_name(
            f".{self.ledger_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        payload = _json_bytes(dict(value))
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.ledger_path)
        fsync_directory(self.ledger_path.parent)

    def _reserve(self) -> None:
        lock = self._locked_ledger()
        try:
            ledger = self._read_ledger()
            free = shutil.disk_usage(self.root).free
            if free - sum(ledger.values()) - self.estimate < MIN_FREE_SPACE_BYTES:
                raise InferenceArtifactError(
                    "artifact reservation would cross the 20 GiB free-space floor"
                )
            ledger[self.owner] = self.estimate
            self._write_ledger(ledger)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        descriptor = os.open(
            self.reservation_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
        try:
            os.posix_fallocate(descriptor, 0, self.estimate)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _safe_relative(relative: str) -> Path:
        path = Path(relative)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.name == "manifest.json"
            or not path.parts
        ):
            raise ValueError(
                "artifact path must be safe and cannot be manifest.json"
            )
        return path

    def _guard_material_write(self, estimated_bytes: int) -> None:
        if estimated_bytes < 0:
            raise ValueError("estimated artifact size cannot be negative")
        if self._materialized_bytes + estimated_bytes > self.estimate:
            raise InferenceArtifactError(
                "artifacts exceed this transaction's reserved byte budget"
            )
        if (
            shutil.disk_usage(self.root).free - estimated_bytes
            < MIN_FREE_SPACE_BYTES
        ):
            raise InferenceArtifactError(
                "artifact write would cross the 20 GiB free-space floor"
            )

    def _release_ledger(self) -> None:
        lock = self._locked_ledger()
        try:
            ledger = self._read_ledger()
            ledger.pop(self.owner, None)
            self._write_ledger(ledger)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def write_bytes(self, relative: str, payload: bytes) -> Path:
        if self._closed:
            raise InferenceArtifactError("transaction is closed")
        path = self._safe_relative(relative)
        self._guard_material_write(len(payload))
        destination = self.stage_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        self.artifacts[path.as_posix()] = {
            "size_bytes": len(payload),
            "sha256": _sha256(payload),
        }
        self._materialized_bytes += len(payload)
        return destination

    def write_json(self, relative: str, value: object) -> Path:
        return self.write_bytes(relative, _json_bytes(value))

    def external_artifact_path(
        self,
        relative: str,
        *,
        estimated_bytes: int,
    ) -> Path:
        """Return a new staging path for a library that writes by filename.

        The caller must invoke :meth:`register_external_artifact` immediately
        after the library closes the file.  This is used for GLB exporters so
        multi-hundred-MiB payloads never need to be duplicated in Python RAM.
        """
        if self._closed:
            raise InferenceArtifactError("transaction is closed")
        path = self._safe_relative(relative)
        self._guard_material_write(estimated_bytes)
        destination = self.stage_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"artifact already exists: {path.as_posix()}")
        return destination

    def register_external_artifact(self, relative: str) -> Path:
        """fsync, hash, and register a file materialized inside staging."""
        if self._closed:
            raise InferenceArtifactError("transaction is closed")
        path = self._safe_relative(relative)
        if path.as_posix() in self.artifacts:
            raise InferenceArtifactError(
                f"external artifact is already registered: {path.as_posix()}"
            )
        destination = self.stage_path / path
        if not destination.is_file() or destination.is_symlink():
            raise InferenceArtifactError(
                f"external artifact is not a regular file: {path.as_posix()}"
            )
        resolved = destination.resolve(strict=True)
        if resolved.parent != destination.parent.resolve(strict=True):
            raise InferenceArtifactError("external artifact escaped staging")
        size = destination.stat().st_size
        self._guard_material_write(size)
        digest = hashlib.sha256()
        with destination.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 ** 2), b""):
                digest.update(chunk)
            os.fsync(handle.fileno())
        if shutil.disk_usage(self.root).free < MIN_FREE_SPACE_BYTES:
            raise InferenceArtifactError(
                "free space crossed 20 GiB after external artifact write"
            )
        self.artifacts[path.as_posix()] = {
            "size_bytes": size,
            "sha256": digest.hexdigest(),
        }
        self._materialized_bytes += size
        return destination

    def commit(self, manifest: Mapping[str, object]) -> Path:
        if self._closed:
            raise InferenceArtifactError("transaction is closed")
        free = shutil.disk_usage(self.root).free
        if free < MIN_FREE_SPACE_BYTES:
            raise InferenceArtifactError("free space crossed 20 GiB before commit")
        value = {**dict(manifest), "artifacts": dict(sorted(self.artifacts.items()))}
        manifest_payload = _json_bytes(value)
        manifest_path = self.stage_path / "manifest.json"
        with manifest_path.open("xb") as handle:
            handle.write(manifest_payload)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(self.stage_path)

        self.reservation_path.unlink()
        if shutil.disk_usage(self.root).free < MIN_FREE_SPACE_BYTES:
            raise InferenceArtifactError(
                "free space crossed 20 GiB before publication"
            )
        self._release_ledger()
        rename_noreplace(self.stage_path, self.final_path)
        try:
            fsync_directory(self.root)
            if shutil.disk_usage(self.root).free < MIN_FREE_SPACE_BYTES:
                raise InferenceArtifactError(
                    "free space crossed 20 GiB after publication"
                )
            self.claim_path.unlink()
            fsync_directory(self.root)
        except BaseException:
            try:
                if self.final_path.is_dir() and not self.stage_path.exists():
                    rename_noreplace(
                        self.final_path, self.stage_path
                    )
                    fsync_directory(self.root)
            except BaseException as rollback_error:
                self._closed = True
                raise InferenceArtifactError(
                    "publication failed and its task-owned rename could not "
                    "be rolled back"
                ) from rollback_error
            raise
        self._closed = True
        return self.final_path

    def abort(self, exc: BaseException) -> None:
        if self._closed:
            return
        marker = self.stage_path / "_INCOMPLETE.json"
        try:
            if self.stage_path.is_dir():
                if self.reservation_path.exists():
                    self.reservation_path.unlink()
                with marker.open("xb") as handle:
                    handle.write(
                        _json_bytes(
                            {
                                "owner": self.owner,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:2000],
                            }
                        )
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
        finally:
            self.claim_path.unlink(missing_ok=True)
            self._release_ledger()
            self._closed = True


def _png_bytes(array: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return output.getvalue()


def _depth_rgb(depth: np.ndarray) -> np.ndarray:
    valid = depth > 0
    normalized = np.zeros_like(depth, dtype=np.float32)
    if valid.any():
        lo, hi = np.quantile(depth[valid], [0.01, 0.99])
        span = max(float(hi - lo), 1e-8)
        normalized[valid] = np.clip((depth[valid] - lo) / span, 0.0, 1.0)
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.round(255 * normalized).astype(np.uint8)
    rgb[..., 1] = np.round(255 * (1 - np.abs(2 * normalized - 1))).astype(np.uint8)
    rgb[..., 2] = np.round(255 * (1 - normalized)).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def _panel(images: Sequence[tuple[str, np.ndarray]]) -> np.ndarray:
    tile_size = 384
    canvas = Image.new("RGB", (tile_size * len(images), tile_size + 28), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, array) in enumerate(images):
        tile = Image.fromarray(array).resize(
            (tile_size, tile_size), Image.Resampling.LANCZOS
        )
        canvas.paste(tile, (index * tile_size, 28))
        draw.text((index * tile_size + 8, 7), label, fill="black")
    return np.asarray(canvas, dtype=np.uint8)


def colored_point_ply_bytes(
    points: np.ndarray,
    colors: np.ndarray,
) -> bytes:
    """Encode real xyz points, not a 2D projection, as binary little-endian PLY."""
    xyz = np.asarray(points, dtype="<f4")
    rgb = np.asarray(colors, dtype=np.uint8)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
        raise ValueError("PLY points/colors must both be [N,3]")
    if not np.isfinite(xyz).all():
        raise ValueError("PLY points must be finite")
    record = np.empty(
        len(xyz),
        dtype=np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        ),
    )
    record["x"], record["y"], record["z"] = xyz.T
    record["red"], record["green"], record["blue"] = rgb.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(record)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    return header + record.tobytes(order="C")


def sparse_structure_voxel_glb_bytes(
    coords_r32: np.ndarray,
    local_to_world: np.ndarray,
) -> bytes:
    """Encode occupied R32 nodes as world-space voxel cubes in a GLB."""
    coordinates = np.asarray(coords_r32)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 4
        or len(coordinates) == 0
    ):
        raise ValueError("R32 coordinates must be non-empty [N,4]")
    if coordinates.dtype.kind not in "iu" or bool((coordinates[:, 0] != 0).any()):
        raise ValueError("R32 coordinates must be integer coordinates in batch zero")
    xyz = np.ascontiguousarray(coordinates[:, 1:], dtype=np.int32)
    if bool(((xyz < 0) | (xyz >= 32)).any()):
        raise ValueError("R32 xyz coordinates must be in [0,31]")
    if len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("R32 xyz coordinates must be unique")

    matrix = np.asarray(local_to_world, dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])
    ):
        raise ValueError(
            "local_to_world must be a finite column-affine [4,4] matrix"
        )

    mesh = trimesh.voxel.ops.multibox(
        xyz.astype(np.float64),
        pitch=1.0,
        colors=np.asarray([190, 70, 240, 255], dtype=np.uint8),
        remove_internal_faces=True,
    )
    grid_to_local = np.eye(4, dtype=np.float64)
    grid_to_local[:3, :3] /= 31.0
    grid_to_local[:3, 3] = -0.5
    mesh.apply_transform(matrix @ grid_to_local)

    scene = trimesh.Scene(base_frame="world")
    scene.add_geometry(
        mesh,
        node_name="generated_r32_occupancy_world",
        geom_name="generated_r32_occupancy_world",
    )
    payload = scene.export(file_type="glb")
    if not isinstance(payload, bytes) or not payload.startswith(b"glTF"):
        raise InferenceArtifactError("trimesh did not encode a binary GLB")
    return payload


def _prefixed_artifact_path(prefix: str, relative: str) -> str:
    """Join an optional object namespace without weakening path confinement."""
    if not prefix:
        return relative
    namespace = Path(prefix)
    if namespace.is_absolute() or ".." in namespace.parts:
        raise ValueError("artifact prefix must be a confined relative path")
    return (namespace / relative).as_posix()


def export_preparation_debug(
    transaction: ArtifactTransaction,
    condition,
    *,
    artifact_prefix: str = "",
) -> None:
    """Export 2D synchronization evidence and color-coded world-space 3D PLY."""
    relative = lambda path: _prefixed_artifact_path(artifact_prefix, path)
    prepared = condition.prepared
    rgba = prepared.request.target_amodal_rgba
    amodal = rgba[..., :3].copy()
    amodal[rgba[..., 3] <= 127] = 0
    panel = _panel(
        [
            ("scene RGB", prepared.request.scene_rgb),
            ("target amodal", amodal),
            ("decoded crop (DINO input)", prepared.crop_rgb_512),
            ("target-visible metric depth", _depth_rgb(prepared.canonical_depth)),
        ]
    )
    transaction.write_bytes(relative("visualization/01_input_sync_panel.png"), _png_bytes(panel))
    transaction.write_bytes(relative("inputs/target_crop_decoded.png"), _png_bytes(prepared.crop_rgb_512))
    transaction.write_bytes(relative("inputs/scene_dino_1024.png"), _png_bytes(prepared.scene_rgb_1024))
    transaction.write_bytes(relative("inputs/target_visible_depth.png"), _png_bytes(_depth_rgb(prepared.canonical_depth)))

    world_nodes = prepared.geometry.world_points.numpy()
    ray = condition.cond["ray_valid_mask"][0, :, 0].cpu().numpy()
    depth = condition.cond["depth_valid_mask"][0, :, 0].cpu().numpy()
    occupied = condition.cond["preoccupied_mask"][0, :, 0].cpu().numpy()
    occupied_normal = condition.cond[
        "preoccupied_surface_normal"
    ][0].float().cpu().numpy()
    colors = np.full((len(world_nodes), 3), [100, 100, 100], dtype=np.uint8)
    colors[ray] = [45, 110, 255]
    colors[depth] = [255, 65, 35]
    colors[occupied] = [220, 45, 220]
    colors[depth & occupied] = [255, 210, 25]
    visible = prepared.visible_points_world
    visible_colors = np.full((len(visible), 3), [35, 220, 75], dtype=np.uint8)
    points = np.concatenate([world_nodes, visible], axis=0)
    point_colors = np.concatenate([colors, visible_colors], axis=0)
    transaction.write_bytes(
        relative("visualization/02_world_r16_ray_depth_visible.ply"),
        colored_point_ply_bytes(points, point_colors),
    )
    legend = {
        "gray": "R16 node outside original camera",
        "blue": "ray_valid_mask: in original-camera rayfill",
        "red": "depth_valid_mask radius=1 (overrides blue)",
        "magenta": "preoccupied_mask: non-target reference surface",
        "yellow": "depth_valid_mask and preoccupied_mask overlap",
        "green": "target-visible metric-depth point cloud",
        "coordinate_frame": "world, exact local_to_world/cam2world; not projection",
        "runtime_condition_flags": condition.audit.get(
            "runtime_condition_flags"
        ),
    }
    transaction.write_json(relative("visualization/02_world_r16_legend.json"), legend)

    normal_valid = occupied & (
        np.linalg.norm(occupied_normal, axis=1) > 1e-8
    )
    occupied_nodes = world_nodes[occupied]
    local_to_world = prepared.geometry.local_to_world.numpy()
    normal_world = occupied_normal[normal_valid] @ local_to_world[:3, :3].T
    normal_length = np.linalg.norm(normal_world, axis=1)
    normal_world = normal_world / normal_length[:, None]
    cell_world = float(np.linalg.norm(local_to_world[:3, 0])) / 15.0
    normal_endpoints = world_nodes[normal_valid] + normal_world * (0.65 * cell_world)
    occupancy_points = np.concatenate(
        [occupied_nodes, normal_endpoints], axis=0
    )
    occupancy_colors = np.concatenate(
        [
            np.full((len(occupied_nodes), 3), [220, 45, 220], dtype=np.uint8),
            np.full((len(normal_endpoints), 3), [30, 225, 235], dtype=np.uint8),
        ],
        axis=0,
    )
    transaction.write_bytes(
        relative("visualization/02b_world_r16_preoccupied_normals.ply"),
        colored_point_ply_bytes(occupancy_points, occupancy_colors),
    )
    transaction.write_json(
        relative("visualization/02b_world_r16_preoccupied_normals_legend.json"),
        {
            "magenta": "preoccupied R16 surface node",
            "cyan": "normal endpoint (0.65 R16 cell from its source node)",
            "preoccupied_voxel_count": int(occupied.sum()),
            "normal_valid_voxel_count": int(normal_valid.sum()),
            "normal_source_frame": "target adaptive R16 local xyz",
            "display_frame": "scene world",
            "runtime_condition_flags": condition.audit.get(
                "runtime_condition_flags"
            ),
        },
    )
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        local_to_world=prepared.geometry.local_to_world.numpy(),
        world_r16_nodes=world_nodes,
        ray_valid_mask=ray,
        depth_valid_mask=depth,
        preoccupied_mask=occupied,
        preoccupied_surface_normal=occupied_normal,
        visible_points_world=visible,
        feature_queries_ndc=prepared.geometry.projection.feature_queries_ndc.numpy(),
        grid_indices_xyz=prepared.geometry.grid_indices_xyz.numpy(),
    )
    transaction.write_bytes(relative("tensors/preparation_debug.npz"), buffer.getvalue())


def export_ss_debug(
    transaction: ArtifactTransaction,
    generation,
    *,
    artifact_prefix: str = "",
) -> None:
    """Export generated R32 occupancy in both local and actual world frames."""
    relative = lambda path: _prefixed_artifact_path(artifact_prefix, path)
    coords = generation.coords_r32[:, 1:].float().cpu().numpy()
    local = coords / 31.0 - 0.5
    homogeneous = np.concatenate(
        [local.astype(np.float64), np.ones((len(local), 1), dtype=np.float64)],
        axis=1,
    )
    local_to_world = generation.condition.prepared.geometry.local_to_world.numpy()
    world = (homogeneous @ local_to_world.T)[:, :3]
    color = np.full((len(world), 3), [190, 70, 240], dtype=np.uint8)
    transaction.write_bytes(
        relative("visualization/03_generated_r32_occupancy_world.ply"),
        colored_point_ply_bytes(world, color),
    )
    transaction.write_bytes(
        relative("visualization/03_generated_r32_occupancy_world.glb"),
        sparse_structure_voxel_glb_bytes(
            generation.coords_r32.cpu().numpy(), local_to_world
        ),
    )
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        initial_noise=generation.initial_noise.float().cpu().numpy(),
        latent_r16=generation.latent_r16.float().cpu().numpy(),
        occupancy_r64=generation.occupancy_r64.cpu().numpy(),
        occupancy_r32=generation.occupancy_r32.cpu().numpy(),
        coords_r32=generation.coords_r32.cpu().numpy(),
        coords_r32_world=world,
    )
    transaction.write_bytes(relative("tensors/ss_generation.npz"), buffer.getvalue())
    transaction.write_json(relative("audits/ss_generation.json"), generation.audit)


__all__ = [
    "ArtifactTransaction",
    "MIN_FREE_SPACE_BYTES",
    "InferenceArtifactError",
    "colored_point_ply_bytes",
    "sparse_structure_voxel_glb_bytes",
    "export_preparation_debug",
    "export_ss_debug",
]
