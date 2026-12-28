#!/usr/bin/env python3
"""GPU-pinned, resumable COMOB target renderer and raw-contract validator."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from comob_rendering.view_selection import (  # noqa: E402
    select_diverse_views,
    visibility_percent_classification,
)
from comob_rendering.gpu_visibility import (  # noqa: E402
    VisibilityRasterError,
    rasterize_final_views,
    rasterize_visibility,
)
from comob_rendering.view_safety import select_safe_views, context_report  # noqa: E402
from comob_rendering.camera_policy import closer_scene_candidates  # noqa: E402


DEFAULT_BLENDER = Path(
    os.environ.get(
        "BLENDER_BIN",
        "blender",
    )
)
BLENDER_SCRIPT = WORKSPACE / "comob_rendering" / "blender_render_target.py"
BLENDER_WORKER_SCRIPT = WORKSPACE / "comob_rendering" / "blender_worker.py"
GPU_VISIBILITY_SCRIPT = WORKSPACE / "comob_rendering" / "gpu_visibility.py"
VIEW_SAFETY_SCRIPT = WORKSPACE / "comob_rendering" / "view_safety.py"
ORCHESTRATOR_SCRIPT = Path(__file__).resolve()
PIPELINES = ("blender_cycles_v1", "fast_raster_v1")
_GEOMETRY_SIZE_CACHE: dict[str, int] = {}


class _RenderProgress:
    """Single-line render progress with a live rate and ETA.

    A production run covers hundreds of thousands of targets, so the previous
    one-line-per-target output was unreadable and carried no rate or estimate.
    Repaints on a timer as well as on completions: targets vary by orders of
    magnitude, so one slow scene must not make a live run look stalled. Falls
    back to periodic plain lines when stderr is not a tty (nohup, CI).
    """

    def __init__(self, total: int, *, enabled: bool = True, width: int = 32) -> None:
        self.total = max(int(total), 1)
        self.width = width
        self.started = time.monotonic()
        self.enabled = enabled
        self.tty = sys.stderr.isatty()
        self.accepted = 0
        self.rejected = 0
        self.failed = 0
        self._last_emit = 0.0
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._beat: threading.Thread | None = None
        if self.enabled:
            self._beat = threading.Thread(target=self._heartbeat, daemon=True)
            self._beat.start()

    def _heartbeat(self) -> None:
        period = 1.0 if self.tty else 30.0
        while not self._done.wait(period):
            self._emit(forced=True)

    def update(self, *, accepted: int = 0, rejected: int = 0, failed: int = 0) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.accepted += accepted
            self.rejected += rejected
            self.failed += failed
            done = self.accepted + self.rejected
        self._emit(forced=done >= self.total)

    def _emit(self, *, forced: bool) -> None:
        now = time.monotonic()
        interval = 0.5 if self.tty else 30.0
        with self._lock:
            if not forced and now - self._last_emit < interval:
                return
            self._last_emit = now
            done = self.accepted + self.rejected
            rejected = self.rejected
            failed = self.failed
        elapsed = max(now - self.started, 1.0e-9)
        rate = done / elapsed
        remaining = (self.total - done) / rate if rate > 0 else float("inf")
        filled = int(self.width * min(done, self.total) / self.total)
        bar = "[" + "#" * filled + "-" * (self.width - filled) + "]"
        line = (
            f"[render] {bar} {done:,}/{self.total:,} ({done / self.total * 100:5.1f}%) "
            f"{rate:6.2f} tgt/s  elapsed {self._clock(elapsed)}  eta {self._clock(remaining)}"
            f"  rejected {rejected:,}  retrying {failed:,}"
        )
        if self.tty:
            sys.stderr.write("\r\x1b[2K" + line)
            sys.stderr.flush()
        else:
            print(line, flush=True)

    def close(self) -> None:
        self._done.set()
        if self._beat is not None:
            self._beat.join(timeout=2.0)
        if self.enabled and self.tty:
            sys.stderr.write("\n")
            sys.stderr.flush()

    @staticmethod
    def _clock(seconds: float) -> str:
        if seconds != seconds or seconds in (float("inf"), float("-inf")):
            return "--:--:--"
        seconds = int(max(seconds, 0))
        return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
TERMINAL_SOURCE_FAILURE_MARKERS = (
    "appearance/cache alignment failed",
    "appearance/cache coordinate alignment has no exact signed-axis solution",
    "cannot map Blender mesh to one static GLB node",
    "appearance archive member is absent",
)


class RenderError(RuntimeError):
    """Raised when one target cannot be safely published."""


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RenderError(f"JSON root is not an object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_scalar(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RenderError(f"cannot read scalar raster: {path}")
    if image.ndim == 3:
        image = image[..., 0]
    if image.ndim != 2 or not np.isfinite(image).all():
        raise RenderError(f"file is not a finite scalar raster: {path}")
    return np.asarray(image, dtype=np.float32)


def _read_amodal(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise RenderError(f"amodal image is not RGBA: {path}")
    return image[..., 3] > 127


def _instance_from_exr(path: Path, *, maximum_label: int) -> np.ndarray:
    values = _read_scalar(path)
    rounded = np.rint(values)
    error = float(np.max(np.abs(values - rounded)))
    if error > 1.0e-4:
        raise RenderError(f"instance pass is not integral ({error:.6g}): {path}")
    if rounded.min() < 0 or rounded.max() > maximum_label:
        raise RenderError(f"instance label is outside [0,{maximum_label}]: {path}")
    return rounded.astype(np.uint8)


def _blender_command(
    *,
    blender: Path,
    config: Path,
    scene_contract: Path,
    target_id: str,
    views_json: Path,
    output_dir: Path,
    mode: str,
    threads: int,
) -> list[str]:
    command = [str(blender), "--background"]
    if threads > 0:
        command.extend(("--threads", str(threads)))
    command.extend(
        (
            "--python",
            str(BLENDER_SCRIPT),
            "--",
            "--mode",
            mode,
            "--scene-contract",
            str(scene_contract),
            "--target-id",
            target_id,
            "--views-json",
            str(views_json),
            "--output-dir",
            str(output_dir),
            "--config",
            str(config),
        )
    )
    return command


def _run_blender(command: list[str], *, gpu: str, log_path: Path) -> float:
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = gpu
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OPENIMAGEIO_THREADS",
    ):
        environment[variable] = "1"
    started = time.monotonic()
    result = subprocess.run(
        command,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        result.stdout + "\n=== STDERR ===\n" + result.stderr,
        encoding="utf-8",
    )
    if result.returncode != 0 or "[comob-render] DONE" not in result.stdout:
        raise RenderError(
            f"Blender failed with exit {result.returncode}; see {log_path}"
        )
    return elapsed


DEFAULT_CONTAINER_MOUNTS = (str(WORKSPACE.parent),)


def _docker() -> str:
    return os.environ.get("DOCKER_BIN", "docker")


def start_gpu_containers(image: str, gpus: list[str], run_tag: str) -> dict[str, str]:
    """Start one long-lived container per GPU; return {gpu: container name}.

    The container is what pins EEVEE: its NVIDIA runtime exposes exactly one
    device, so the EGL default becomes that GPU. Measured on this host, a single
    container holding several GPUs puts *every* Blender process on the first one,
    which is why the grouping is per GPU rather than one for the whole run.
    Workers attach with ``docker exec``, so one container serves every render
    slot on its GPU and they share a single CPU quota.
    """

    mounts = [
        path
        for path in os.environ.get("BLENDER_CONTAINER_MOUNTS", "").split(os.pathsep)
        if path
    ] or list(DEFAULT_CONTAINER_MOUNTS)
    cpus = os.environ.get("BLENDER_CONTAINER_CPUS", "").strip()
    names: dict[str, str] = {}
    for gpu in gpus:
        name = f"comob-render-{run_tag}-gpu{gpu}"
        subprocess.run([_docker(), "rm", "-f", name], capture_output=True, text=True, check=False)
        command = [
            _docker(), "run", "-d", "--name", name,
            "--gpus", f"device={gpu}",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
            "-e", "HOME=/tmp",
        ]
        if cpus:
            # --threads bounds only Blender's render threads; asset import and
            # depsgraph evaluation still fan out over every core. Capping the
            # per-GPU group gives its slots one shared, predictable CPU budget.
            command.extend(("--cpus", cpus))
        for path in mounts:
            if Path(path).exists():
                command.extend(("-v", f"{path}:{path}"))
        command.extend(("-v", "/tmp:/tmp"))
        command.extend((image, "sleep", "infinity"))
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            stop_gpu_containers(list(names.values()))
            raise RenderError(
                f"could not start the render container for GPU {gpu}: "
                f"{result.stderr.strip()[:400]}"
            )
        names[gpu] = name
    return names


def stop_gpu_containers(names: list[str]) -> None:
    for name in names:
        subprocess.run([_docker(), "rm", "-f", name], capture_output=True, text=True, check=False)


def _container_command(container: str, inner: list[str]) -> list[str]:
    """Attach one worker to its GPU's container over the job protocol.

    ``-i`` keeps the stdin/stdout protocol intact. Containers inherit the docker
    daemon's priority rather than the launcher's, so niceness is applied here
    instead of relying on ``nice ./script/renderer.sh``.
    """

    command = [_docker(), "exec", "-i"]
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        command.extend(("-e", f"{variable}=1"))
    for variable in ("COMOB_BAKE_PYTHON", "COMOB_V2_SRC", "COMOB_V3_SRC", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"):
        if variable in os.environ:
            command.extend(("-e", f"{variable}={os.environ[variable]}"))
    command.append(container)
    niceness = os.environ.get("BLENDER_CONTAINER_NICE", "").strip()
    if niceness:
        command.extend(("/usr/bin/nice", "-n", niceness))
    command.extend(inner)
    return command


class BlenderWorkerClient:
    """One persistent Blender EEVEE process serving many render jobs."""

    _READY = "[comob-worker] READY "
    _RESULT = "[comob-worker] RESULT "

    def __init__(
        self,
        *,
        blender: Path,
        config_path: Path,
        gpu: str,
        threads: int,
        log_path: Path,
        container: str | None = None,
    ) -> None:
        self.log_path = log_path
        self._recent: deque[str] = deque(maxlen=500)
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = gpu
        for variable in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OPENIMAGEIO_THREADS",
        ):
            environment[variable] = "1"
        blender_command = [str(blender), "--background"]
        if threads > 0:
            blender_command.extend(("--threads", str(threads)))
        blender_command.extend(
            ("--python", str(BLENDER_WORKER_SCRIPT), "--", "--config", str(config_path))
        )
        if container:
            # EEVEE always renders on the EGL default device and no environment
            # variable moves it. Attaching to a container whose NVIDIA runtime
            # exposes only this GPU makes that default the GPU we want, which is
            # the only way to keep the RGB stage off GPU 0 without falling back
            # to the much slower Cycles path.
            command = _container_command(container, blender_command)
            environment.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            command = blender_command
        self.process = subprocess.Popen(
            command,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._read_until(self._READY)

    def _read_until(self, marker: str) -> str:
        assert self.process.stdout is not None
        while True:
            line = self.process.stdout.readline()
            if not line:
                self._dump_log()
                raise RenderError(
                    f"Blender worker exited (code={self.process.poll()}); "
                    f"see {self.log_path}"
                )
            self._recent.append(line.rstrip("\n"))
            if line.startswith(marker):
                return line[len(marker) :].strip()

    def _dump_log(self) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("\n".join(self._recent) + "\n", encoding="utf-8")
        except OSError:
            pass

    def request(self, job: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin is not None
        if self.process.poll() is not None:
            self._dump_log()
            raise RenderError(f"Blender worker is dead; see {self.log_path}")
        self.process.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        payload = json.loads(self._read_until(self._RESULT))
        if not payload.get("ok"):
            self._dump_log()
            raise RenderError(
                f"Blender worker job failed: {payload.get('error_type')}: "
                f"{payload.get('error')}"
            )
        return payload

    def close(self) -> None:
        try:
            if self.process.poll() is None and self.process.stdin is not None:
                self.process.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                self.process.stdin.flush()
                self.process.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)


def _prepass_selection(
    *,
    target_dir: Path,
    candidates: dict[str, Any],
    target_label: int,
    maximum_label: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    preview_dir = target_dir / "_prepass"
    instances = []
    amodals = []
    for candidate in candidates["candidates"]:
        index = int(candidate["candidate_index"])
        instances.append(
            _instance_from_exr(
                preview_dir / f"instance_{index:04d}.exr",
                maximum_label=maximum_label,
            )
        )
        amodals.append(_read_amodal(preview_dir / f"amodal_{index:04d}.png"))
    result = select_diverse_views(
        candidates=candidates["candidates"],
        instance_masks=instances,
        amodal_masks=amodals,
        target_instance_label=target_label,
        policy=config["view_selection"],
        candidate_policy=config["camera_policy"],
    )
    result.update(
        {
            "schema": "comob-target-view-selection-v1",
            "target_object_id": candidates["target_object_id"],
            "candidate_seed": candidates["seed"],
            "preview_resolution": config["camera_policy"][
                "candidate_preview_resolution"
            ],
        }
    )
    return result


def _mask_selection(
    *,
    candidates: dict[str, Any],
    instances: list[np.ndarray],
    amodals: list[np.ndarray],
    target_label: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    result = select_diverse_views(
        candidates=candidates["candidates"],
        instance_masks=instances,
        amodal_masks=amodals,
        target_instance_label=target_label,
        policy=config["view_selection"],
        candidate_policy=config["camera_policy"],
    )
    result.update(
        {
            "schema": "comob-target-view-selection-v1",
            "target_object_id": candidates["target_object_id"],
            "candidate_seed": candidates["seed"],
            "preview_resolution": config["camera_policy"][
                "candidate_preview_resolution"
            ],
            "prepass_backend": "nvdiffrast_depth",
        }
    )
    return result


def _camera_contract(
    *,
    selection: dict[str, Any],
    scene: dict[str, Any],
    target_id: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    objects = scene["objects"]
    return {
        "schema": "comob-target-cameras-v1",
        "scene_id": scene["scene_id"],
        "target_object_id": target_id,
        "resolution": [int(config["resolution"]), int(config["resolution"])],
        "view_count": len(selection["selected"]),
        "camera_convention": "cam2world OpenGL/Blender: -Z forward, +Y up",
        "projection_model": "perspective-pinhole-no-distortion",
        "intrinsics_scope": "per-view (FoV/K are independently sampled)",
        "pixel_grid_convention": {
            "array_origin": "top-left",
            "array_axes": "+column right, +row down",
            "continuous_coordinate_origin": "top-left image edge",
            "pixel_center": "(column + 0.5, row + 0.5)",
            "principal_point": "(width / 2, height / 2) in edge-origin coordinates",
        },
        "distortion": {"model": "none", "coefficients": []},
        "clip_convention": {
            "near": float(config["camera_policy"]["near_clip"]),
            "far": float(config["camera_policy"]["far_clip"]),
            "unit": "normalized-scene unit",
        },
        "depth_convention": (
            "camera planar-z (-p_camera.z), float32 RGB identical, "
            f"background={float(config['rendering']['depth_background'])}"
        ),
        "mesh_frame": "normalized render world, Z-up",
        "mesh_unit": "normalized-scene unit",
        "objects_rendered": [row["object_id"] for row in objects],
        "instance_labels": {
            row["object_id"]: int(row["instance_label"]) for row in objects
        },
        "views": selection["selected"],
    }


def _postprocess_depth(
    raw_path: Path,
    output_path: Path,
    *,
    background: float,
    resolution: int,
) -> dict[str, Any]:
    image = _read_scalar(raw_path)
    if image.ndim == 2:
        planar = np.asarray(image, dtype=np.float32)
    elif image.ndim == 3:
        planar = np.asarray(image[..., 0], dtype=np.float32)
    else:
        raise RenderError(f"invalid depth rank: {raw_path}")
    return _write_depth_rgb_exr(
        planar, output_path, background=background, resolution=resolution
    )


def _write_depth_rgb_exr(
    planar: np.ndarray,
    output_path: Path,
    *,
    background: float,
    resolution: int,
) -> dict[str, Any]:
    planar = np.asarray(planar, dtype=np.float32)
    if planar.shape != (resolution, resolution):
        raise RenderError(f"depth resolution mismatch {planar.shape}: {output_path}")
    foreground = np.isfinite(planar) & (planar > 0.0) & (planar < 1.0e9)
    planar = np.nan_to_num(planar, nan=background, posinf=background, neginf=background)
    planar[~foreground] = background
    rgb = np.repeat(planar[..., None], 3, axis=2).astype(np.float32)
    if not cv2.imwrite(
        str(output_path),
        rgb,
        [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT],
    ):
        raise RenderError(f"failed to write depth: {output_path}")
    reread = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    if (
        reread is None
        or reread.dtype != np.float32
        or reread.shape != (resolution, resolution, 3)
        or not np.array_equal(reread[..., 0], reread[..., 1])
        or not np.array_equal(reread[..., 0], reread[..., 2])
    ):
        raise RenderError(f"depth RGB channels are not bitwise identical: {output_path}")
    return {
        "foreground_pixels": int(np.count_nonzero(foreground)),
        "minimum_foreground": float(planar[foreground].min()) if foreground.any() else None,
        "maximum_foreground": float(planar[foreground].max()) if foreground.any() else None,
        "background_pixels": int(planar.size - np.count_nonzero(foreground)),
    }


def _validate_rgba(path: Path, *, resolution: int, allow_opaque: bool = False) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    # WebP legitimately omits an all-255 alpha channel for an opaque scene.
    # Target images still require explicit alpha; their silhouette is audited.
    if allow_opaque and image is not None and image.shape == (resolution, resolution, 3):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    if image is None or image.shape != (resolution, resolution, 4):
        raise RenderError(f"image is not {resolution}x{resolution} RGBA: {path}")
    return image


def _validate_camera(view: dict[str, Any], *, resolution: int) -> dict[str, float]:
    camera = np.asarray(view["cam2world"], dtype=np.float64)
    intrinsics = np.asarray(view["intrinsics_K"], dtype=np.float64)
    if camera.shape != (4, 4) or intrinsics.shape != (3, 3):
        raise RenderError("camera matrix shape is invalid")
    rotation = camera[:3, :3]
    rigid_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    determinant_error = abs(float(np.linalg.det(rotation)) - 1.0)
    bottom_error = float(np.max(np.abs(camera[3] - np.asarray((0, 0, 0, 1)))))
    fov = float(view["fov_degrees"])
    expected_focal = (resolution / 2.0) / np.tan(np.radians(fov) / 2.0)
    intrinsic_error = float(
        np.max(
            np.abs(
                intrinsics
                - np.asarray(
                    (
                        (expected_focal, 0.0, resolution / 2.0),
                        (0.0, expected_focal, resolution / 2.0),
                        (0.0, 0.0, 1.0),
                    )
                )
            )
        )
    )
    if max(rigid_error, determinant_error, bottom_error, intrinsic_error) > 1.0e-8:
        raise RenderError("camera rigid/FoV-K synchronization check failed")
    return {
        "rigid_error": rigid_error,
        "determinant_error": determinant_error,
        "bottom_row_error": bottom_error,
        "fov_intrinsics_error": intrinsic_error,
    }


def _postprocess_final(
    *,
    target_dir: Path,
    selection: dict[str, Any],
    target_label: int,
    maximum_label: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    resolution = int(config["resolution"])
    background = float(config["rendering"]["depth_background"])
    visible_range = config["view_selection"]["visible_fraction_range"]
    percent_bins = int(config["view_selection"].get("visibility_percent_bins", 100))
    maximum_outside = int(
        config["view_selection"]["maximum_visible_outside_amodal_pixels_final"]
    )
    views = []
    final_failures = []
    for view in selection["selected"]:
        index = int(view["view_index"])
        scene_dir = target_dir / "scene"
        target_image_path = target_dir / "target" / f"rgb_{index:04d}.webp"
        scene_image = _validate_rgba(scene_dir / f"rgb_{index:04d}.webp", resolution=resolution, allow_opaque=True)
        target_image = _validate_rgba(target_image_path, resolution=resolution)
        instance = _instance_from_exr(
            scene_dir / f"instance_raw_{index:04d}.exr",
            maximum_label=maximum_label,
        )
        instance_path = scene_dir / f"instance_{index:04d}.png"
        if not cv2.imwrite(str(instance_path), instance):
            raise RenderError(f"failed to write instance PNG: {instance_path}")
        reread_instance = cv2.imread(str(instance_path), cv2.IMREAD_UNCHANGED)
        if reread_instance is None or reread_instance.dtype != np.uint8 or reread_instance.ndim != 2:
            raise RenderError(f"instance PNG is not grayscale uint8: {instance_path}")
        amodal = target_image[..., 3] > 127
        visible = instance == target_label
        outside = int(np.count_nonzero(visible & ~amodal))
        amodal_pixels = int(np.count_nonzero(amodal))
        visible_pixels = int(np.count_nonzero(visible))
        fraction = float(visible_pixels / amodal_pixels) if amodal_pixels else 0.0
        visibility = visibility_percent_classification(
            visible_pixels=visible_pixels,
            amodal_pixels=amodal_pixels,
            visible_range=visible_range,
            percent_bins=percent_bins,
        )
        reasons = []
        if not amodal_pixels:
            reasons.append("empty_amodal")
        if config.get('view_safety'):
            safety = view.get('view_safety', {})
            if not safety.get('eligible') or safety.get('policy') != config['view_safety']:
                reasons.append('missing_full_resolution_view_safety')
            if amodal[0].any() or amodal[-1].any() or amodal[:, 0].any() or amodal[:, -1].any():
                reasons.append('target_border_touch')
        # Candidate selection first prefers 10%..90%, then explicitly falls
        # back to >90% only when the primary set is empty. At full resolution
        # the accepted union is therefore [10%,100%]; the prepass selection_mode
        # records which ordered tier admitted the target.
        if not visibility["lower_pass"]:
            reasons.append("visible_fraction")
        if outside > maximum_outside:
            reasons.append("visible_not_subset_of_amodal")
        if np.any(target_image[..., 3] != scene_image[..., 3]) and not amodal_pixels:
            reasons.append("invalid_scene_target_alpha")
        if reasons:
            final_failures.append({"view_index": index, "reasons": reasons})
        camera_errors = _validate_camera(view, resolution=resolution)
        depth = _postprocess_depth(
            scene_dir / f"depth_raw_{index:04d}.exr",
            scene_dir / f"depth_{index:04d}.exr",
            background=background,
            resolution=resolution,
        )
        views.append(
            {
                "view_index": index,
                "amodal_pixels": amodal_pixels,
                "visible_pixels": visible_pixels,
                "visible_fraction": fraction,
                "visibility_percent": visibility,
                "visible_outside_amodal_pixels": outside,
                "instance_labels_present": sorted(int(value) for value in np.unique(instance)),
                "view_safety": view.get('view_safety'),
                "camera_errors": camera_errors,
                "depth": depth,
            }
        )
    return {
        "complete": not final_failures and bool(views),
        "selection_mode": selection.get("selection_mode"),
        "view_count": len(views),
        "views": views,
        "final_failures": final_failures,
    }


def _postprocess_final_fast(
    *,
    target_dir: Path,
    selection: dict[str, Any],
    target_label: int,
    instances: list[np.ndarray],
    raster_amodals: list[np.ndarray],
    depths: list[np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Validate and publish one target from same-camera raster arrays.

    RGB comes from the persistent EEVEE worker; instance, depth, and the
    amodal mask come from one nvdiffrast z-buffer.  The published target WEBP
    carries the exact raster amodal as its alpha channel, so the contract
    ``amodal = target_alpha > 127`` and the visible/instance join are
    consistent by construction (``visible ⊂ amodal`` exactly).  The EEVEE
    coverage alpha is recorded as a cross-renderer monitoring metric only.
    """

    resolution = int(config["resolution"])
    background = float(config["rendering"]["depth_background"])
    webp_quality = int(config["appearance"]["webp_quality"])
    visible_range = config["view_selection"]["visible_fraction_range"]
    percent_bins = int(config["view_selection"].get("visibility_percent_bins", 100))
    maximum_outside = int(
        config["view_selection"]["maximum_visible_outside_amodal_pixels_final"]
    )
    views = []
    final_failures = []
    for position, view in enumerate(selection["selected"]):
        index = int(view["view_index"])
        scene_dir = target_dir / "scene"
        _validate_rgba(scene_dir / f"rgb_{index:04d}.webp", resolution=resolution, allow_opaque=True)
        raw_target_path = target_dir / "target" / f"raw_rgba_{index:04d}.png"
        target_image = _validate_rgba(raw_target_path, resolution=resolution)
        instance = np.asarray(instances[position], dtype=np.uint8)
        raster_amodal = np.asarray(raster_amodals[position], dtype=np.bool_)
        if instance.shape != (resolution, resolution):
            raise RenderError(f"raster instance resolution mismatch: {instance.shape}")
        if raster_amodal.shape != (resolution, resolution):
            raise RenderError(f"raster amodal resolution mismatch: {raster_amodal.shape}")
        instance_path = scene_dir / f"instance_{index:04d}.png"
        if not cv2.imwrite(str(instance_path), instance):
            raise RenderError(f"failed to write instance PNG: {instance_path}")
        reread_instance = cv2.imread(str(instance_path), cv2.IMREAD_UNCHANGED)
        if (
            reread_instance is None
            or reread_instance.dtype != np.uint8
            or reread_instance.ndim != 2
            or not np.array_equal(reread_instance, instance)
        ):
            raise RenderError(f"instance PNG round-trip failed: {instance_path}")
        eevee_alpha = target_image[..., 3] > 127
        published = target_image.copy()
        published[..., 3] = np.where(raster_amodal, 255, 0).astype(np.uint8)
        published_path = target_dir / "target" / f"rgb_{index:04d}.webp"
        if not cv2.imwrite(
            str(published_path),
            published,
            [cv2.IMWRITE_WEBP_QUALITY, webp_quality],
        ):
            raise RenderError(f"failed to write target WEBP: {published_path}")
        reread_target = cv2.imread(str(published_path), cv2.IMREAD_UNCHANGED)
        if (
            reread_target is None
            or reread_target.shape != (resolution, resolution, 4)
            or not np.array_equal(reread_target[..., 3] > 127, raster_amodal)
        ):
            raise RenderError(
                f"published target alpha does not round-trip the amodal mask: {published_path}"
            )
        raw_target_path.unlink()
        amodal = raster_amodal
        visible = instance == target_label
        outside = int(np.count_nonzero(visible & ~amodal))
        eevee_alpha_disagreement = int(np.count_nonzero(eevee_alpha != raster_amodal))
        amodal_pixels = int(np.count_nonzero(amodal))
        visible_pixels = int(np.count_nonzero(visible))
        fraction = float(visible_pixels / amodal_pixels) if amodal_pixels else 0.0
        visibility = visibility_percent_classification(
            visible_pixels=visible_pixels,
            amodal_pixels=amodal_pixels,
            visible_range=visible_range,
            percent_bins=percent_bins,
        )
        reasons = []
        if not amodal_pixels:
            reasons.append("empty_amodal")
        if config.get('view_safety'):
            safety = view.get('view_safety', {})
            if not safety.get('eligible') or safety.get('policy') != config['view_safety']:
                reasons.append('missing_full_resolution_view_safety')
            if amodal[0].any() or amodal[-1].any() or amodal[:, 0].any() or amodal[:, -1].any():
                reasons.append('target_border_touch')
            with np.load(target_dir/'context_amodals.npz', allow_pickle=False) as context_masks:
                checked = {}
                for key, previous in safety.get('context_objects', {}).items():
                    checked[key] = context_report(instance, context_masks[f'{index:04d}_{key}'],
                        int(previous['instance_label']), config['view_safety'])
                if sum(row['passes'] for row in checked.values()) < safety.get('required_context_objects', 1):
                    reasons.append('context_hidden_in_final_instance_mask')
        # Same ordered-fallback union as the Cycles pipeline: [10%, 100%].
        if not visibility["lower_pass"]:
            reasons.append("visible_fraction")
        if outside > maximum_outside:
            reasons.append("visible_not_subset_of_amodal")
        if reasons:
            final_failures.append({"view_index": index, "reasons": reasons})
        camera_errors = _validate_camera(view, resolution=resolution)
        depth_stats = _write_depth_rgb_exr(
            depths[position],
            scene_dir / f"depth_{index:04d}.exr",
            background=background,
            resolution=resolution,
        )
        views.append(
            {
                "view_index": index,
                "amodal_pixels": amodal_pixels,
                "visible_pixels": visible_pixels,
                "visible_fraction": fraction,
                "visibility_percent": visibility,
                "visible_outside_amodal_pixels": outside,
                "eevee_alpha_vs_raster_amodal_pixels": eevee_alpha_disagreement,
                "instance_labels_present": sorted(int(value) for value in np.unique(instance)),
                "view_safety": view.get('view_safety'),
                "camera_errors": camera_errors,
                "depth": depth_stats,
            }
        )
    return {
        "complete": not final_failures and bool(views),
        "selection_mode": selection.get("selection_mode"),
        "target_alpha_source": "raster_amodal",
        "view_count": len(views),
        "views": views,
        "final_failures": final_failures,
    }


def _finish_target_fast(
    *,
    done_base: dict[str, Any],
    done_path: Path,
    target_dir: Path,
    selection: dict[str, Any],
    target_label: int,
    instances: list[np.ndarray],
    raster_amodals: list[np.ndarray],
    depths: list[np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Validate, publish, and seal one fast-pipeline target (pool-safe)."""

    postprocess_started = time.monotonic()
    validation = _postprocess_final_fast(
        target_dir=target_dir,
        selection=selection,
        target_label=target_label,
        instances=instances,
        raster_amodals=raster_amodals,
        depths=depths,
        config=config,
    )
    done = dict(done_base)
    done["timings"] = dict(done_base.get("timings") or {})
    done["timings"]["postprocess_seconds"] = time.monotonic() - postprocess_started
    done["complete"] = bool(validation["complete"])
    done["status"] = (
        "complete" if validation["complete"] else "final_validation_failed"
    )
    done["validation"] = validation
    _write_json(done_path, done)
    return done


def _renderer_sha(pipeline: str) -> str:
    if pipeline == "blender_cycles_v1":
        combined = _sha256(ORCHESTRATOR_SCRIPT) + _sha256(BLENDER_SCRIPT)
        return hashlib.sha256(combined.encode("ascii")).hexdigest()
    combined = (
        _sha256(ORCHESTRATOR_SCRIPT)
        + _sha256(BLENDER_SCRIPT)
        + _sha256(BLENDER_WORKER_SCRIPT)
        + _sha256(GPU_VISIBILITY_SCRIPT)
        + _sha256(WORKSPACE / 'comob_rendering' / 'canonical_depth.py')
        + _sha256(VIEW_SAFETY_SCRIPT)
        + _sha256(WORKSPACE / 'comob_rendering' / 'view_selection.py')
        + _sha256(WORKSPACE / 'comob_rendering' / 'camera_policy.py')
    )
    return hashlib.sha256(combined.encode("ascii")).hexdigest()


def _valid_camera_refinement(target_dir: Path, record: dict[str, Any]) -> bool:
    """Bind resumable selection to immutable prepared and effective candidates."""
    try:
        if record['effective_candidates_path'] != 'effective_candidates.json':
            return False
        original = target_dir / 'candidates.json'
        effective = target_dir / 'effective_candidates.json'
        selected_path = target_dir / 'selected_views.json'
        if (_sha256(original) != record['base_candidates_sha256']
                or _sha256(effective) != record['effective_candidates_sha256']
                or _sha256(selected_path) != record['selected_views_sha256']):
            return False
        selected = _json(selected_path)
        expected = {k: v for k, v in record.items() if k != 'selected_views_sha256'}
        if selected.get('camera_refinement') != expected:
            return False
        document = _json(effective)
        original_document = _json(original)
        count = len(original_document['candidates'])
        if document['candidates'][:count] != original_document['candidates']:
            return False
        views = {v['candidate_index']: v for v in document['candidates']}
        if len(views) != len(document['candidates']):
            return False
        for view in selected['selected']:
            source = views[view['candidate_index']]
            if any(view[key] != source[key] for key in ['cam2world', 'intrinsics_K']):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _refine_camera_selection(*, candidates, selection, instances, amodals,
                             scene, corpus_root, target_id, target_label,
                             config, gpu, gpu_lock, target_dir):
    """Try closer cameras only after ordinary selection has no accepted view."""
    if config['view_safety']['frustum_scope'] != 'complete_scene':
        raise RenderError('Camera refinement requires the complete-scene safety policy')
    refined = closer_scene_candidates(candidates, scene, config)
    base_count = len(candidates['candidates'])
    extra = [dict(view, candidate_index=base_count+i)
             for i, view in enumerate(refined['candidates'])]
    effective = dict(candidates)
    effective['candidates'] = candidates['candidates'] + extra
    effective['candidate_count'] = len(effective['candidates'])
    effective['sampling'] = 'original-candidates-plus-constrained-dolly'
    if 'low_elevation_candidate_count' in effective:
        effective['base_low_elevation_candidate_count'] = candidates['low_elevation_candidate_count']
        effective['low_elevation_candidate_count'] = sum(
            v.get('elevation_component') == 'low' for v in effective['candidates'])
    effective['framing_fallback'] = dict(refined['framing_fallback'],
        policy_version='complete-scene-forward-camera-v1', base_candidate_count=base_count,
        added_candidate_count=len(extra))
    metrics = {'candidate_count': 0}
    if extra:
        more_instances, more_amodals, metrics = rasterize_visibility(
            contract=scene, corpus_root=corpus_root, target_id=target_id,
            candidates=extra,
            resolution=int(config['camera_policy']['candidate_preview_resolution']),
            near_clip=float(config['camera_policy']['near_clip']),
            far_clip=float(config['camera_policy']['far_clip']), gpu=gpu,
            batch_size=int(config['rendering']['candidate_prepass_batch_size']),
            gpu_lock=gpu_lock)
        selection = select_safe_views(select_fn=_mask_selection, candidates=effective,
            instances=instances+more_instances, amodals=amodals+more_amodals,
            target_label=target_label, config=config, scene=scene,
            corpus_root=corpus_root, target_id=target_id, gpu=gpu,
            gpu_lock=gpu_lock, target_dir=target_dir)
    _write_json(target_dir/'effective_candidates.json', effective)
    provenance = {
        'policy_version': 'complete-scene-forward-camera-v1',
        'base_candidates_sha256': _sha256(target_dir/'candidates.json'),
        'effective_candidates_path': 'effective_candidates.json',
        'effective_candidates_sha256': _sha256(target_dir/'effective_candidates.json'),
        'base_candidate_count': base_count, 'added_candidate_count': len(extra),
        'quality_gates_unchanged': True,
    }
    selection['camera_refinement'] = provenance
    return selection, effective, provenance, metrics


def _target_job(
    *,
    corpus_root: Path,
    dataset_name: str,
    scene_id: str,
    target_id: str,
    config_path: Path,
    config: dict[str, Any],
    blender: Path,
    gpu: str,
    force: bool,
    prepass_semaphore: threading.Semaphore,
    pipeline: str = "blender_cycles_v1",
    worker: "BlenderWorkerClient | None" = None,
    pool: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    scene_dir = corpus_root / "rendering" / dataset_name / scene_id
    target_dir = scene_dir / "targets" / target_id
    done_path = target_dir / "done.json"
    config_sha = _sha256(config_path)
    renderer_sha = _renderer_sha(pipeline)
    if done_path.exists() and not force:
        done = _json(done_path)
        if done.get("complete"):
            if (
                done.get("config_sha256") != config_sha
                or done.get("renderer_sha256") != renderer_sha
            ):
                raise RenderError(
                    "complete output belongs to another config/renderer; "
                    "use a new RUN_TAG (preferred) or --force"
                )
            if done.get('camera_refinement') and not _valid_camera_refinement(
                    target_dir, done['camera_refinement']):
                raise RenderError('Complete output has inconsistent camera refinement provenance')
            return {
                "status": "skipped",
                "scene_id": scene_id,
                "target_id": target_id,
            }
    scene = _json(scene_dir / "mesh_instances.json")
    candidates_path = target_dir / "candidates.json"
    candidates = _json(candidates_path)
    object_rows = {row["object_id"]: row for row in scene["objects"]}
    target_label = int(object_rows[target_id]["instance_label"])
    maximum_label = max(int(row["instance_label"]) for row in scene["objects"])
    threads = int(config["rendering"]["blender_cpu_threads_per_process"])
    prepass_backend = str(
        config["rendering"].get("candidate_prepass_backend", "blender_eevee")
    )
    if prepass_backend not in {"blender_eevee", "nvdiffrast_depth"}:
        raise RenderError(f"unsupported candidate prepass backend: {prepass_backend!r}")
    timings: dict[str, float] = {}
    prepass_metrics: dict[str, Any] | None = None

    prepass_dir = target_dir / "_prepass"
    prepass_done = prepass_dir / "receipt.json"
    selection_path = target_dir / "selected_views.json"
    candidates_sha = _sha256(candidates_path)
    prepass_identity = {
        "config_sha256": config_sha,
        "renderer_sha256": renderer_sha,
        "candidates_sha256": candidates_sha,
        "prepass_backend": prepass_backend,
        "prepass_implementation_sha256": (
            _sha256(GPU_VISIBILITY_SCRIPT)
            if prepass_backend == "nvdiffrast_depth"
            else renderer_sha
        ),
    }
    reusable_prepass = False
    camera_refinement = None
    if prepass_done.exists() and not force:
        previous = _json(prepass_done)
        reusable_prepass = previous.get("complete") and all(
            previous.get(key) == value for key, value in prepass_identity.items()
        )
    if reusable_prepass and prepass_backend == "nvdiffrast_depth":
        reusable_prepass = selection_path.is_file()
        if reusable_prepass:
            try:
                stored_selection = _json(selection_path)
            except (OSError, ValueError):
                stored_selection = None
            if not isinstance(stored_selection, dict):
                reusable_prepass = False
                stored_selection = {}
            stored_refinement = previous.get('camera_refinement')
            if bool(stored_refinement) != bool(stored_selection.get('camera_refinement')):
                reusable_prepass = False
            elif stored_refinement:
                reusable_prepass = _valid_camera_refinement(target_dir, stored_refinement)
                if reusable_prepass:
                    camera_refinement = stored_refinement
                    candidates = _json(target_dir/'effective_candidates.json')
    if not reusable_prepass and prepass_backend == "blender_eevee":
        command = _blender_command(
            blender=blender,
            config=config_path,
            scene_contract=scene_dir / "mesh_instances.json",
            target_id=target_id,
            views_json=candidates_path,
            output_dir=prepass_dir,
            mode="prepass",
            threads=threads,
        )
        timings["prepass_seconds"] = _run_blender(
            command,
            gpu=gpu,
            log_path=target_dir / "logs" / "prepass.log",
        )
        _write_json(
            prepass_done,
            {
                "complete": True,
                "candidate_count": candidates["candidate_count"],
                "gpu": gpu,
                "elapsed_seconds": timings["prepass_seconds"],
                **prepass_identity,
            },
        )
    if reusable_prepass and prepass_backend == "nvdiffrast_depth":
        selection = _json(selection_path)
        timings["prepass_seconds"] = 0.0
    elif prepass_backend == "nvdiffrast_depth":
        try:
            # The GPU lock is taken per batch inside the rasterizer, so a
            # million-triangle scene yields the device between batches instead
            # of stalling every other worker sharing it.
            instances, amodals, prepass_metrics = rasterize_visibility(
                contract=scene,
                corpus_root=corpus_root,
                target_id=target_id,
                candidates=candidates["candidates"],
                resolution=int(
                    config["camera_policy"]["candidate_preview_resolution"]
                ),
                near_clip=float(config["camera_policy"]["near_clip"]),
                far_clip=float(config["camera_policy"]["far_clip"]),
                gpu=gpu,
                batch_size=int(
                    config["rendering"]["candidate_prepass_batch_size"]
                ),
                gpu_lock=prepass_semaphore,
            )
        except VisibilityRasterError as exc:
            raise RenderError(f"GPU visibility prepass failed: {exc}") from exc
        prepass_wait_seconds = float(prepass_metrics.get("gpu_lock_wait_seconds", 0.0))
        timings["prepass_wait_seconds"] = prepass_wait_seconds
        prepass_metrics["queue_wait_seconds"] = prepass_wait_seconds
        timings["prepass_seconds"] = float(prepass_metrics["total_seconds"])
        selection_started = time.monotonic()
        # The mask-metric loop is pure numpy; running it in the shared process
        # pool keeps 10+ worker threads from serializing on the GIL.
        if config.get('view_safety'):
            selection = select_safe_views(
                select_fn=_mask_selection, candidates=candidates,
                instances=instances, amodals=amodals, target_label=target_label,
                config=config, scene=scene, corpus_root=corpus_root,
                target_id=target_id, gpu=gpu, gpu_lock=prepass_semaphore,
                target_dir=target_dir,
            )
        elif pool is not None:
            selection = pool.submit(
                _mask_selection,
                candidates=candidates,
                instances=instances,
                amodals=amodals,
                target_label=target_label,
                config=config,
            ).result()
        else:
            selection = _mask_selection(
                candidates=candidates,
                instances=instances,
                amodals=amodals,
                target_label=target_label,
                config=config,
            )
        timings["selection_seconds"] = time.monotonic() - selection_started
        if (not selection['complete'] and config.get('view_safety')
                and config['rendering'].get('tight_framing_fallback', {}).get('enabled', False)):
            refinement_started = time.monotonic()
            selection, candidates, camera_refinement, refinement_metrics = _refine_camera_selection(
                candidates=candidates, selection=selection, instances=instances, amodals=amodals,
                scene=scene, corpus_root=corpus_root, target_id=target_id,
                target_label=target_label, config=config, gpu=gpu,
                gpu_lock=prepass_semaphore, target_dir=target_dir)
            timings['camera_refinement_seconds'] = time.monotonic() - refinement_started
            prepass_metrics['camera_refinement'] = refinement_metrics
        _write_json(selection_path, selection)
        if camera_refinement is not None:
            camera_refinement = dict(camera_refinement, selected_views_sha256=_sha256(selection_path))
        _write_json(
            prepass_done,
            {
                "complete": True,
                "candidate_count": candidates["candidate_count"],
                "gpu": gpu,
                "elapsed_seconds": timings["prepass_seconds"],
                "metrics": prepass_metrics,
                **prepass_identity,
                **({'camera_refinement': camera_refinement} if camera_refinement else {}),
            },
        )
    else:
        selection = _prepass_selection(
            target_dir=target_dir,
            candidates=candidates,
            target_label=target_label,
            maximum_label=maximum_label,
            config=config,
        )
        selection["prepass_backend"] = "blender_eevee"
        _write_json(selection_path, selection)
    if not selection["complete"]:
        rejected = {
            "schema": "comob-target-render-done-v1",
            "complete": False,
            "status": "rejected_after_candidate_budget",
            "scene_id": scene_id,
            "target_object_id": target_id,
            "gpu": gpu,
            "config_sha256": config_sha,
            "renderer_sha256": renderer_sha,
            "candidates_sha256": candidates_sha,
            "selection": selection,
            "timings": timings,
            "prepass_metrics": prepass_metrics,
            **({'camera_refinement': camera_refinement} if camera_refinement else {}),
        }
        _write_json(target_dir / "rejected.json", rejected)
        return {
            "status": "rejected",
            "scene_id": scene_id,
            "target_id": target_id,
            "timings": timings,
        }

    cameras = _camera_contract(
        selection=selection,
        scene=scene,
        target_id=target_id,
        config=config,
    )
    _write_json(target_dir / "cameras.json", cameras)
    final_raster_metrics: dict[str, Any] | None = None
    if pipeline == "fast_raster_v1":
        if worker is None:
            raise RenderError("fast_raster_v1 needs a persistent Blender worker")
        rgb_result = worker.request(
            {
                "op": "render_views",
                "scene_contract": str(scene_dir / "mesh_instances.json"),
                "target_id": target_id,
                "views_json": str(selection_path),
                "output_dir": str(target_dir),
            }
        )
        timings["final_rgb_seconds"] = float(rgb_result["render_seconds"])
        timings["scene_build_seconds"] = float(rgb_result["scene_build_seconds"])
        try:
            instances, raster_amodals, depths, final_raster_metrics = (
                rasterize_final_views(
                    contract=scene,
                    corpus_root=corpus_root,
                    target_id=target_id,
                    views=selection["selected"],
                    resolution=int(config["resolution"]),
                    near_clip=float(config["camera_policy"]["near_clip"]),
                    far_clip=float(config["camera_policy"]["far_clip"]),
                    gpu=gpu,
                    gpu_lock=prepass_semaphore,
                )
            )
        except VisibilityRasterError as exc:
            raise RenderError(f"final GPU raster failed: {exc}") from exc
        timings["final_raster_wait_seconds"] = float(
            final_raster_metrics.get("gpu_lock_wait_seconds", 0.0)
        )
        timings["final_raster_seconds"] = float(final_raster_metrics["total_seconds"])
        timings["final_seconds"] = (
            timings["final_rgb_seconds"]
            + timings["scene_build_seconds"]
            + timings["final_raster_seconds"]
        )
        done_base = {
            "schema": "comob-target-render-done-v1",
            "scene_id": scene_id,
            "target_object_id": target_id,
            "pipeline": pipeline,
            "gpu": gpu,
            "config_sha256": config_sha,
            "renderer_sha256": renderer_sha,
            "candidate_count": candidates["candidate_count"],
            "selected_view_count": selection["selected_count"],
            "timings": timings,
            "prepass_metrics": prepass_metrics,
            "final_raster_metrics": final_raster_metrics,
            **({'camera_refinement': camera_refinement} if camera_refinement else {}),
        }
        finish_kwargs = dict(
            done_base=done_base,
            done_path=done_path,
            target_dir=target_dir,
            selection=selection,
            target_label=target_label,
            instances=instances,
            raster_amodals=raster_amodals,
            depths=depths,
            config=config,
        )
        if pool is not None:
            # Post-processing runs in the pool while this thread moves on to
            # the next target's renders; the worker loop drains the future.
            return {
                "status": "finishing",
                "scene_id": scene_id,
                "target_id": target_id,
                "selected_view_count": selection["selected_count"],
                "timings": timings,
                "future": pool.submit(_finish_target_fast, **finish_kwargs),
            }
        done = _finish_target_fast(**finish_kwargs)
        if not done["complete"]:
            raise RenderError(f"final validation failed: {scene_id}/{target_id}")
        return {
            "status": "complete",
            "scene_id": scene_id,
            "target_id": target_id,
            "selected_view_count": selection["selected_count"],
            "timings": timings,
        }
    else:
        command = _blender_command(
            blender=blender,
            config=config_path,
            scene_contract=scene_dir / "mesh_instances.json",
            target_id=target_id,
            views_json=selection_path,
            output_dir=target_dir,
            mode="final",
            threads=threads,
        )
        timings["final_seconds"] = _run_blender(
            command,
            gpu=gpu,
            log_path=target_dir / "logs" / "final.log",
        )
        validation = _postprocess_final(
            target_dir=target_dir,
            selection=selection,
            target_label=target_label,
            maximum_label=maximum_label,
            config=config,
        )
    done = {
        "schema": "comob-target-render-done-v1",
        "complete": bool(validation["complete"]),
        "status": "complete" if validation["complete"] else "final_validation_failed",
        "scene_id": scene_id,
        "target_object_id": target_id,
        "pipeline": pipeline,
        "gpu": gpu,
        "config_sha256": config_sha,
        "renderer_sha256": renderer_sha,
        "candidate_count": candidates["candidate_count"],
        "selected_view_count": selection["selected_count"],
        "timings": timings,
        "prepass_metrics": prepass_metrics,
        "final_raster_metrics": final_raster_metrics,
        "validation": validation,
    }
    _write_json(done_path, done)
    if not validation["complete"]:
        raise RenderError(f"final validation failed: {scene_id}/{target_id}")
    return {
        "status": "complete",
        "scene_id": scene_id,
        "target_id": target_id,
        "selected_view_count": selection["selected_count"],
        "timings": timings,
    }


def _target_status(target_dir: Path) -> str:
    done_path = target_dir / "done.json"
    if done_path.is_file():
        try:
            if _json(done_path).get("complete") is True:
                return "accepted"
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, RenderError):
            pass
    if (target_dir / "rejected.json").is_file():
        return "rejected"
    return "pending"


def _target_inventory(
    corpus_root: Path,
    dataset_name: str,
    *,
    prepared_scene_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Stable target inventory with terminal state derived from commit files."""

    rendering = corpus_root / "rendering" / dataset_name
    rows: list[dict[str, Any]] = []
    for scene_contract in sorted(rendering.glob("*/mesh_instances.json")):
        if (
            prepared_scene_ids is not None
            and scene_contract.parent.name not in prepared_scene_ids
        ):
            continue
        scene = _json(scene_contract)
        scene_id = str(scene["scene_id"])
        for target in sorted(str(value) for value in scene["target_object_ids"]):
            target_dir = scene_contract.parent / "targets" / target
            rows.append(
                {
                    "scene_id": scene_id,
                    "target_id": target,
                    "interaction": str(scene.get("interaction", "unknown")),
                    "target_dir": target_dir,
                    "status": _target_status(target_dir),
                    "has_retryable_failure": (target_dir / "last_failure.json").is_file(),
                    "geometry_bytes": _scene_geometry_bytes(scene),
                }
            )
    return rows


def _scene_geometry_bytes(scene: dict[str, Any]) -> int:
    """Cheap scene-size proxy: total bytes of the referenced geometry arrays.

    Rendering cost is dominated by triangle count, which the contract does not
    record; the shared NPZ payload size tracks it closely and costs one stat
    per distinct asset.
    """

    total = 0
    for row in scene.get("objects", ()):
        path = str((row.get("geometry") or {}).get("path") or "")
        if not path:
            continue
        size = _GEOMETRY_SIZE_CACHE.get(path)
        if size is None:
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0
            _GEOMETRY_SIZE_CACHE[path] = size
        total += size
    return total


def _jobs(
    rows: list[dict[str, Any]], *, force: bool
) -> list[tuple[str, list[str]]]:
    """Group unfinished targets by scene; terminal targets are resume-skipped.

    Order is smallest-geometry-first by default (RENDER_ORDER=heavy-first for the
    old behaviour). Longest-processing-time-first is the better makespan
    heuristic and is what this used to do, but it front-loads the multi-minute
    million-triangle scenes: the first hours produce almost nothing, so a
    time-boxed or interrupted run keeps very little. Smallest-first inverts that
    -- the bulk of the corpus lands early -- at the cost of a straggler tail,
    since the heavy scenes then finish alone while other workers idle.
    """

    # Fresh work goes first. A transiently failed scene must not monopolize a
    # small RUN_SCENE_LIMIT on every resume; retries are drained after all
    # never-attempted pending scenes.
    heavy_first = os.environ.get("RENDER_ORDER", "light-first") == "heavy-first"
    sign = -1 if heavy_first else 1
    ordered = sorted(
        rows,
        key=lambda row: (
            1 if row.get("has_retryable_failure", False) else 0,
            sign * int(row.get("geometry_bytes", 0)),
            str(row["scene_id"]),
            str(row["target_id"]),
        ),
    )
    grouped: dict[str, list[str]] = {}
    for row in ordered:
        if not force and row["status"] in {"accepted", "rejected"}:
            continue
        grouped.setdefault(str(row["scene_id"]), []).append(str(row["target_id"]))
    return list(grouped.items())


def _failure_record(target_dir: Path, failure: dict[str, Any]) -> None:
    path = target_dir / "last_failure.json"
    attempt_count = 0
    if path.is_file():
        try:
            attempt_count = int(_json(path).get("attempt_count", 0))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, RenderError):
            attempt_count = 0
    _write_json(
        path,
        {
            "schema": "comob-render-retryable-failure-v1",
            "terminal": False,
            "attempt_count": attempt_count + 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **failure,
        },
    )


def _sample_record(corpus_root: Path, row: dict[str, Any]) -> dict[str, Any] | None:
    if row["status"] != "accepted":
        return None
    target_dir = Path(row["target_dir"])
    try:
        done = _json(target_dir / "done.json")
        cameras = _json(target_dir / "cameras.json")
        views = list(cameras["views"])
        if not views:
            return None
        index = int(views[0]["view_index"])
        validation = {
            int(value["view_index"]): value
            for value in done.get("validation", {}).get("views", [])
        }.get(index, {})
        relative = target_dir.relative_to(corpus_root)
        qa = Path("qa") / str(row["scene_id"]) / str(row["target_id"])
        return {
            "scene_id": row["scene_id"],
            "target_id": row["target_id"],
            "interaction": row["interaction"],
            "view_index": index,
            "visible_fraction": validation.get("visible_fraction"),
            "scene_rgb": (relative / "scene" / f"rgb_{index:04d}.webp").as_posix(),
            "target_rgba": (relative / "target" / f"rgb_{index:04d}.webp").as_posix(),
            "instance": (relative / "scene" / f"instance_{index:04d}.png").as_posix(),
            "contact_sheet": (qa / "contact_sheet.jpg").as_posix(),
            "viewer": (qa / "viewer.html").as_posix(),
        }
    except (OSError, KeyError, ValueError, TypeError, RenderError):
        return None


def _worker_schedule(gpus, per_gpu, worker_counts_json=None):
    """Validate counts and retain the original round-robin worker ordering."""
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("GPU ids must be nonempty and unique")
    if type(per_gpu) is not int or per_gpu < 1:
        raise ValueError("--per-gpu must be positive")
    counts = {gpu: per_gpu for gpu in gpus}
    if worker_counts_json is not None:
        counts = json.loads(worker_counts_json)
        if not isinstance(counts, dict) or set(counts) != set(gpus):
            raise ValueError("worker-count keys must exactly match --gpus")
        if any(type(count) is not int or not 1 <= count <= per_gpu for count in counts.values()):
            raise ValueError("worker counts must be positive integers bounded by --per-gpu")
    assignments = [gpu for slot in range(max(counts.values())) for gpu in gpus if slot < counts[gpu]]
    return counts, assignments


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    parser.add_argument("--gpus", default=None, help="comma-separated physical GPU ids")
    parser.add_argument("--per-gpu", type=int, default=None)
    parser.add_argument("--worker-counts", default=None,
                        help='JSON worker counts keyed by physical GPU id, e.g. {"0":1,"1":1,"2":2}')
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=0,
        help="maximum unfinished scene groups to process this invocation; 0 means all",
    )
    parser.add_argument(
        "--dashboard-samples",
        type=int,
        default=6,
        help="number of completed cases exposed in render_progress.json",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=2.0,
        help="minimum seconds between atomic render_progress.json updates",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = _json(config_path)
    corpus_root = args.corpus_root.resolve()
    dataset_name = str(config["dataset_name"])
    run_path = corpus_root / "run_config.json"
    if not run_path.is_file():
        parser.error(f"preparation receipt is missing: {run_path}")
    run = _json(run_path)
    prepared_scene_ids = {
        str(row["scene_id"]) for row in run.get("receipts", [])
    }
    pipeline = str(config["rendering"].get("pipeline", "blender_cycles_v1"))
    if pipeline not in PIPELINES:
        parser.error(f"unsupported rendering pipeline: {pipeline!r}")
    if args.max_scenes < 0:
        parser.error("--max-scenes must be non-negative")
    if args.dashboard_samples < 0:
        parser.error("--dashboard-samples must be non-negative")
    if args.progress_interval <= 0:
        parser.error("--progress-interval must be positive")
    inventory_rows = _target_inventory(
        corpus_root,
        dataset_name,
        prepared_scene_ids=prepared_scene_ids,
    )
    selected_target_count = int(run.get("selected_target_count", len(inventory_rows)))
    prepare_rejected_target_count = int(run.get("rejected_target_count", 0))
    unprepared_target_count = max(
        selected_target_count
        - len(inventory_rows)
        - prepare_rejected_target_count,
        0,
    )
    unprepared_scene_count = int(run.get("pending_scene_count", 0))
    prepare_rejected_scene_count = int(run.get("rejected_scene_count", 0))
    preparation_complete = bool(run.get("preparation_complete", run.get("complete")))
    expected_config_sha = _sha256(config_path)
    expected_renderer_sha = _renderer_sha(pipeline)
    for row in inventory_rows:
        if row["status"] not in {"accepted", "rejected"}:
            continue
        marker_name = "done.json" if row["status"] == "accepted" else "rejected.json"
        marker = _json(Path(row["target_dir"]) / marker_name)
        if (
            marker.get("config_sha256") != expected_config_sha
            or marker.get("renderer_sha256") != expected_renderer_sha
        ):
            parser.error(
                "terminal output identity differs from the current config/renderer: "
                f"{row['scene_id']}/{row['target_id']}; use the original code/settings "
                "or a new RUN_TAG"
            )
    all_jobs = _jobs(inventory_rows, force=args.force)
    jobs = all_jobs[: args.max_scenes] if args.max_scenes else all_jobs
    target_count = sum(len(targets) for _, targets in jobs)
    configured_gpus = [str(value) for value in config["rendering"]["gpus"]]
    gpus = [part.strip() for part in args.gpus.split(",")] if args.gpus else configured_gpus
    if not gpus or any(not value for value in gpus):
        parser.error("at least one GPU is required")
    per_gpu = args.per_gpu if args.per_gpu is not None else int(config["rendering"]["processes_per_gpu"])
    try:
        worker_counts, worker_gpus = _worker_schedule(gpus, per_gpu, args.worker_counts)
    except ValueError as error:
        parser.error(str(error))
    prepass_per_gpu = int(
        config["rendering"].get("candidate_prepass_processes_per_gpu", 1)
    )
    if prepass_per_gpu < 1:
        parser.error("candidate_prepass_processes_per_gpu must be positive")
    container_image = os.environ.get("BLENDER_CONTAINER_IMAGE", "").strip()
    gpu_containers: dict[str, str] = {}
    if container_image and pipeline == "fast_raster_v1":
        gpu_containers = start_gpu_containers(
            container_image, gpus, corpus_root.parent.name + '-' + hashlib.sha256(str(corpus_root).encode()).hexdigest()[:10]
        )
        print(
            f"[batch] render containers: "
            + ", ".join(f"gpu{gpu}={name}" for gpu, name in gpu_containers.items()),
            flush=True,
        )

    prepass_semaphores = {
        gpu: threading.Semaphore(prepass_per_gpu) for gpu in gpus
    }

    summary = {
        "planned_target_count": selected_target_count,
        "prepared_target_count": len(inventory_rows),
        "unprepared_target_count": unprepared_target_count,
        "pending_target_count_before_invocation": sum(
            row["status"] == "pending" for row in inventory_rows
        )
        + unprepared_target_count,
        "pending_scene_count_before_invocation": len(all_jobs),
        "scheduled_target_count": target_count,
        "scheduled_scene_count": len(jobs),
        "max_scenes_this_invocation": args.max_scenes,
        "pipeline": pipeline,
        "gpus": gpus,
        "workers": len(worker_gpus),
        "workers_by_gpu": worker_counts,
        "scheduled_jobs": [
            {"scene_id": scene, "target_id": target}
            for scene, targets in jobs
            for target in targets
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    if not args.blender.is_file():
        parser.error(f"Blender not found: {args.blender}")

    work: queue.Queue[tuple[str, list[str]]] = queue.Queue()
    for job in jobs:
        work.put(job)
    lock = threading.Lock()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.monotonic()
    status_by_key = {
        (str(row["scene_id"]), str(row["target_id"])): str(row["status"])
        for row in inventory_rows
    }
    row_by_key = {
        (str(row["scene_id"]), str(row["target_id"])): row
        for row in inventory_rows
    }
    status_counts = Counter(status_by_key.values())
    scene_pending_counts: Counter[str] = Counter()
    scene_target_counts: Counter[str] = Counter()
    for (scene_id, _), status in status_by_key.items():
        scene_target_counts[scene_id] += 1
        if status == "pending":
            scene_pending_counts[scene_id] += 1
    completed_scene_count = sum(
        scene_pending_counts[scene_id] == 0 for scene_id in scene_target_counts
    )
    retryable_failure_keys = {
        (str(row["scene_id"]), str(row["target_id"]))
        for row in inventory_rows
        if row["status"] == "pending" and row["has_retryable_failure"]
    }
    running_keys: set[tuple[str, str]] = set()
    newly_terminal_keys: set[tuple[str, str]] = set()
    recent_outcomes: deque[dict[str, Any]] = deque(maxlen=50)
    sample_cases: list[dict[str, Any]] = []
    sample_keys: set[tuple[str, str]] = set()
    for row in inventory_rows:
        if len(sample_cases) >= args.dashboard_samples:
            break
        sample = _sample_record(corpus_root, row)
        if sample is not None:
            sample_cases.append(sample)
            sample_keys.add((str(row["scene_id"]), str(row["target_id"])))
    last_progress_write = 0.0

    def set_terminal_status(key: tuple[str, str], new_status: str) -> None:
        nonlocal completed_scene_count
        old_status = status_by_key[key]
        if old_status == new_status:
            return
        status_counts[old_status] -= 1
        status_counts[new_status] += 1
        status_by_key[key] = new_status
        if old_status == "pending" and new_status in {"accepted", "rejected"}:
            scene_id = key[0]
            scene_pending_counts[scene_id] -= 1
            if scene_pending_counts[scene_id] == 0:
                completed_scene_count += 1
            newly_terminal_keys.add(key)

    def maybe_add_sample(key: tuple[str, str]) -> None:
        if len(sample_cases) >= args.dashboard_samples or key in sample_keys:
            return
        row = dict(row_by_key[key])
        row["status"] = status_by_key[key]
        sample = _sample_record(corpus_root, row)
        if sample is not None:
            sample_cases.append(sample)
            sample_keys.add(key)

    def publish_progress(*, force: bool = False) -> None:
        nonlocal last_progress_write
        now = time.monotonic()
        if not force and now - last_progress_write < args.progress_interval:
            return
        last_progress_write = now
        elapsed = max(now - started, 1.0e-9)
        accepted = int(status_counts["accepted"])
        rejected = int(status_counts["rejected"])
        pending = int(status_counts["pending"])
        overall_pending = pending + unprepared_target_count
        terminal_rate = len(newly_terminal_keys) / elapsed
        attempt_rate = (len(results) + len(failures)) / elapsed
        eta = (
            overall_pending / terminal_rate
            if overall_pending and terminal_rate > 0
            else None
        )
        payload = {
            "schema": "comob-render-progress-v1",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "corpus_root": str(corpus_root),
            "dataset_name": dataset_name,
            "pipeline": pipeline,
            "corpus_complete": preparation_complete and overall_pending == 0,
            "planned": {
                "prepared_scene_count": len(scene_target_counts),
                "selected_scene_count": int(
                    run.get("selected_scene_count", len(scene_target_counts))
                ),
                "unprepared_scene_count": unprepared_scene_count,
                "prepare_rejected_scene_count": prepare_rejected_scene_count,
                "prepared_target_count": len(status_by_key),
                "target_count": selected_target_count,
            },
            "status_counts": {
                "accepted_targets": accepted,
                "rejected_targets": rejected,
                "pending_targets": overall_pending,
                "unprepared_targets": unprepared_target_count,
                "retryable_failed_targets": len(retryable_failure_keys),
                "running_targets": len(running_keys),
                "completed_scenes": completed_scene_count
                + prepare_rejected_scene_count,
                "pending_scenes": len(scene_target_counts)
                - completed_scene_count
                + unprepared_scene_count,
                "unprepared_scenes": unprepared_scene_count,
                "prepare_rejected_scenes": prepare_rejected_scene_count,
            },
            "progress_fraction": (
                accepted + rejected + prepare_rejected_target_count
            )
            / max(selected_target_count, 1),
            "invocation": {
                "max_scenes": args.max_scenes,
                "scheduled_scene_count": len(jobs),
                "scheduled_target_count": target_count,
                "finished_attempt_count": len(results) + len(failures),
                "successful_attempt_count": len(results),
                "failed_attempt_count": len(failures),
                "newly_terminal_target_count": len(newly_terminal_keys),
                "elapsed_seconds": elapsed,
                "gpu_ids": gpus,
                "worker_count": len(worker_gpus),
                "workers_by_gpu": worker_counts,
            },
            "throughput": {
                "attempted_targets_per_hour": attempt_rate * 3600.0,
                "newly_terminal_targets_per_hour": terminal_rate * 3600.0,
                "estimated_seconds_to_finish_all_pending": eta,
            },
            "recent_outcomes": list(recent_outcomes),
            "sample_cases": sample_cases,
            "dashboard": {"path": "dashboard/index.html", "refresh_seconds": 10},
        }
        _write_json(corpus_root / "render_progress.json", payload)

    publish_progress(force=True)
    progress = _RenderProgress(target_count, enabled=not args.dry_run)

    def record_result(record: dict[str, Any]) -> None:
        key = (str(record["scene_id"]), str(record["target_id"]))
        running_keys.discard(key)
        status = str(record["status"])
        if status == "complete":
            set_terminal_status(key, "accepted")
            retryable_failure_keys.discard(key)
            maybe_add_sample(key)
        elif status == "rejected":
            set_terminal_status(key, "rejected")
            retryable_failure_keys.discard(key)
        results.append(record)
        recent_outcomes.appendleft(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "scene_id": key[0],
                "target_id": key[1],
                "status": status,
                "gpu": record.get("gpu"),
                "job_seconds": record.get("job_seconds"),
                "selected_view_count": record.get("selected_view_count"),
            }
        )
        publish_progress()

    def record_failure(failure: dict[str, Any]) -> bool:
        """Record an exception; return True when it is a terminal rejection."""
        key = (str(failure["scene_id"]), str(failure["target_id"]))
        running_keys.discard(key)
        error_text = str(failure.get("error", ""))
        if any(marker in error_text for marker in TERMINAL_SOURCE_FAILURE_MARKERS):
            target_dir = Path(row_by_key[key]["target_dir"])
            _write_json(
                target_dir / "rejected.json",
                {
                    "schema": "comob-target-render-done-v1",
                    "complete": False,
                    "status": "rejected_source_contract",
                    "terminal": True,
                    "scene_id": key[0],
                    "target_object_id": key[1],
                    "config_sha256": expected_config_sha,
                    "renderer_sha256": expected_renderer_sha,
                    "error_type": failure.get("error_type"),
                    "error": error_text,
                    "gpu": failure.get("gpu"),
                    "job_seconds": failure.get("job_seconds"),
                },
            )
            set_terminal_status(key, "rejected")
            retryable_failure_keys.discard(key)
            terminal = {
                "scene_id": key[0],
                "target_id": key[1],
                "status": "rejected",
                "rejection_kind": "source_contract",
                "gpu": failure.get("gpu"),
                "job_seconds": failure.get("job_seconds"),
                "error_type": failure.get("error_type"),
                "error": error_text,
            }
            results.append(terminal)
            recent_outcomes.appendleft(
                {
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    **terminal,
                }
            )
            publish_progress()
            return True
        retryable_failure_keys.add(key)
        _failure_record(Path(row_by_key[key]["target_dir"]), failure)
        failures.append(failure)
        recent_outcomes.appendleft(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "scene_id": key[0],
                "target_id": key[1],
                "status": "retryable_failure",
                "gpu": failure.get("gpu"),
                "job_seconds": failure.get("job_seconds"),
                "error_type": failure.get("error_type"),
                "error": failure.get("error"),
            }
        )
        publish_progress()
        return False
    # CPU-heavy selection/postprocess runs in spawned processes so the GIL
    # does not serialize the render worker threads. Spawn (not fork) keeps
    # the children free of the parent's CUDA state.
    pool: ProcessPoolExecutor | None = None
    if pipeline == "fast_raster_v1":
        pool = ProcessPoolExecutor(
            max_workers=min(16, max(4, (os.cpu_count() or 8) // 4)),
            mp_context=multiprocessing.get_context("spawn"),
        )

    def worker(worker_index: int, gpu: str) -> None:
        client: BlenderWorkerClient | None = None
        pending: list[dict[str, Any]] = []

        def ensure_client() -> BlenderWorkerClient:
            nonlocal client
            if client is None:
                client = BlenderWorkerClient(
                    blender=args.blender.resolve(),
                    config_path=config_path,
                    gpu=gpu,
                    threads=int(config["rendering"]["blender_cpu_threads_per_process"]),
                    log_path=corpus_root / "logs" / f"worker-{worker_index:02d}.log",
                    container=gpu_containers.get(gpu),
                )
            return client

        def drain_one() -> None:
            # Take a future that has already finished when there is one. Jobs
            # are dispatched largest-geometry-first, so the oldest entry is
            # usually the slowest; draining strictly in order kept every
            # finished light target invisible until a heavy one ahead of it
            # returned, which showed as 0 completions for minutes while a dozen
            # done.json files already existed on disk. Falls back to the head,
            # which blocks, only when nothing has finished yet.
            index = next(
                (i for i, entry in enumerate(pending) if entry["future"].done()),
                0,
            )
            record = pending.pop(index)
            future = record.pop("future")
            scene_id = record["scene_id"]
            target_id = record["target_id"]
            try:
                done = future.result()
                record["status"] = done["status"]
                if not done["complete"]:
                    raise RenderError(
                        f"final validation failed: {scene_id}/{target_id}"
                    )
                with lock:
                    record_result(record)
                progress.update(
                    accepted=int(record["status"] == "complete"),
                    rejected=int(record["status"] == "rejected"),
                )
            except Exception as exc:
                failure = {
                    "scene_id": scene_id,
                    "target_id": target_id,
                    "gpu": gpu,
                    "job_seconds": record.get("job_seconds"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                with lock:
                    terminal = record_failure(failure)
                # A terminal rejection advances the bar; a retryable failure
                # does not, so it is only counted, and either way the reason is
                # printed -- these are the lines an operator must not miss.
                progress.update(rejected=int(terminal), failed=int(not terminal))
                label = "REJECTED" if terminal else "FAILED"
                print(
                    f"\n[batch] {label} gpu={gpu} {scene_id}/{target_id}: {exc}",
                    flush=True,
                )

        try:
            while True:
                try:
                    scene_id, target_ids = work.get_nowait()
                except queue.Empty:
                    while pending:
                        drain_one()
                    return
                for target_id in target_ids:
                    with lock:
                        running_keys.add((scene_id, target_id))
                        publish_progress()
                    job_started = time.monotonic()
                    try:
                        result = _target_job(
                            corpus_root=corpus_root,
                            dataset_name=dataset_name,
                            scene_id=scene_id,
                            target_id=target_id,
                            config_path=config_path,
                            config=config,
                            blender=args.blender.resolve(),
                            gpu=gpu,
                            force=args.force,
                            prepass_semaphore=prepass_semaphores[gpu],
                            pipeline=pipeline,
                            worker=(
                                ensure_client()
                                if pipeline == "fast_raster_v1"
                                else None
                            ),
                            pool=pool,
                        )
                        result["gpu"] = gpu
                        result["job_seconds"] = time.monotonic() - job_started
                        if result.get("status") == "finishing":
                            # Bound in-flight raster arrays held by futures.
                            pending.append(result)
                            while len(pending) > 3:
                                drain_one()
                            continue
                        with lock:
                            record_result(result)
                            print(
                                f"[batch] {result['status']} gpu={gpu} {scene_id}/{target_id}",
                                flush=True,
                            )
                    except Exception as exc:
                        failure = {
                            "scene_id": scene_id,
                            "target_id": target_id,
                            "gpu": gpu,
                            "job_seconds": time.monotonic() - job_started,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                        with lock:
                            terminal = record_failure(failure)
                            label = "REJECTED" if terminal else "FAILED"
                            print(
                                f"[batch] {label} gpu={gpu} {scene_id}/{target_id}: {exc}",
                                flush=True,
                            )
                        # A dead worker process must not poison later scenes.
                        if client is not None and client.process.poll() is not None:
                            client = None
                work.task_done()
        finally:
            if client is not None:
                client.close()

    workers = []
    try:
        for index, gpu in enumerate(worker_gpus):
            thread = threading.Thread(
                target=worker,
                args=(index, gpu),
                daemon=True,
            )
            thread.start()
            workers.append(thread)
        for thread in workers:
            thread.join()
    finally:
        progress.close()
        if pool is not None:
            pool.shutdown(wait=True)
        stop_gpu_containers(list(gpu_containers.values()))

    with lock:
        publish_progress(force=True)
    invocation_complete = not failures and len(results) == target_count
    corpus_complete = (
        preparation_complete
        and int(status_counts["pending"]) == 0
        and unprepared_target_count == 0
    )
    receipt = {
        "schema": "comob-render-batch-receipt-v1",
        "scope": "one resumable invocation",
        "complete": invocation_complete,
        "corpus_complete": corpus_complete,
        "max_scenes": args.max_scenes,
        "planned_target_count": selected_target_count,
        "prepared_target_count": len(status_by_key),
        "unprepared_target_count": unprepared_target_count,
        "scheduled_scene_count": len(jobs),
        "scheduled_target_count": target_count,
        "remaining_target_count": int(status_counts["pending"])
        + unprepared_target_count,
        "elapsed_seconds": time.monotonic() - started,
        "pipeline": pipeline,
        "gpu_ids": gpus,
        "worker_count": len(workers),
        "workers_by_gpu": worker_counts,
        "status_counts": dict(Counter(row["status"] for row in results)),
        "results": sorted(results, key=lambda row: (row["scene_id"], row["target_id"])),
        "failures": sorted(failures, key=lambda row: (row["scene_id"], row["target_id"])),
    }
    _write_json(corpus_root / "render_batch_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if invocation_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
