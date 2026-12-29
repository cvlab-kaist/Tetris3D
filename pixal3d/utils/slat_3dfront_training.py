from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import stat
import unicodedata
from typing import Any, Iterable, Mapping, Sequence
import zipfile

import numpy as np

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    fsync_directory,
    read_stable_regular_file,
)


BUNDLE_SCHEMA = "3dfront-slat-training-bundle-v1"
RECORD_SCHEMA = "3dfront-slat-training-record-v1"
EXPECTATION_SCHEMA = "condition_runtime_expectation_v1"
EXECUTION_SPEC_SCHEMA = "condition_execution_spec_v1"
EXECUTION_RECEIPT_SCHEMA = "condition_execution_receipt_v1"
INTEGRATION_SCHEMA = "training_integration_identity_v1"
DATASET_NAME = "3dfront_slat_pilot_r2"
PIPELINE_STAGE_ID = "shape_hr"
GRID_RESOLUTION = 64
IMAGE_SIZE = 1024
CROP_SIZE = 512
MAX_CROP_BOUNDARY_EXCURSION_PX = 1.0
R16_SCENE_TO_CROP_MAX_ABS_ERROR = 1e-5
MIN_FREE_BYTES = 20 * 1024 ** 3
THREE_D_FRONT_GENERIC_INTERACTION_TYPE_ID = 0


class ThreeDFrontSLatContractError(RuntimeError):
    """Raised before mutable training state when an identity contract drifts."""


def validate_three_d_front_generic_interaction_type_id(value: Any) -> int:
    """Require the taxonomy-free 3D-FRONT adapter's exact integer class 0.

    Use ``type(...) is int`` deliberately: Python considers ``False`` and
    ``0.0`` equal to integer zero, but JSON booleans/floats are not valid
    embedding-table IDs.  Dataset and config publication share this validator
    so their type semantics cannot drift apart again.
    """
    if type(value) is not int or value != THREE_D_FRONT_GENERIC_INTERACTION_TYPE_ID:
        raise ThreeDFrontSLatContractError(
            "3D-FRONT generic_interaction_type_id must be exact integer 0"
        )
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Return the one JSON representation used by every identity digest."""
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def require_sha256(value: Any, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ThreeDFrontSLatContractError(f"{label} must be lowercase SHA-256")
    return text


def active_cuda_runtime_version() -> str:
    """Query the loaded CUDA runtime through the public C API.

    PyTorch 2.6 exposes ``torch.cuda.cudart()`` as a module without a
    ``cudaRuntimeGetVersion`` Python attribute.  Calling that attribute made
    the GPU receipt writer silently record ``unavailable`` while the training
    gate raised.  Resolve libcudart directly so receipt creation and launch
    validation share one deterministic implementation.
    """
    discovered = ctypes.util.find_library("cudart")
    candidates = [candidate for candidate in (discovered, "libcudart.so") if candidate]
    errors: list[str] = []
    for candidate in dict.fromkeys(candidates):
        try:
            library = ctypes.CDLL(candidate)
            query = library.cudaRuntimeGetVersion
            query.argtypes = [ctypes.POINTER(ctypes.c_int)]
            query.restype = ctypes.c_int
            encoded = ctypes.c_int()
            status = int(query(ctypes.byref(encoded)))
            if status != 0:
                errors.append(f"{candidate}:status={status}")
                continue
            code = int(encoded.value)
            major = code // 1000
            minor = (code % 1000) // 10
            if major <= 0 or minor < 0:
                errors.append(f"{candidate}:invalid={code}")
                continue
            return f"{major}.{minor}"
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{candidate}:{type(exc).__name__}")
    detail = ", ".join(errors) if errors else "no libcudart candidate"
    raise ThreeDFrontSLatContractError(
        f"cannot query cudaRuntimeGetVersion ({detail})"
    )


def _regular_file_stat(path: Path, label: str) -> os.stat_result:
    try:
        value = os.lstat(path)
    except OSError as exc:
        raise ThreeDFrontSLatContractError(f"cannot stat {label}: {path}") from exc
    if stat.S_ISLNK(value.st_mode) or not stat.S_ISREG(value.st_mode):
        raise ThreeDFrontSLatContractError(
            f"{label} must be a non-symlink regular file: {path}"
        )
    return value


def stable_file_identity(path: str | Path, *, label: str = "artifact") -> dict[str, Any]:
    """Stream-hash one path while detecting replacement during the read."""
    source = Path(path)
    before = _regular_file_stat(source, label)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise ThreeDFrontSLatContractError(f"cannot open {label}: {source}") from exc
    digest = hashlib.sha256()
    try:
        descriptor_before = os.fstat(descriptor)
        while True:
            block = os.read(descriptor, 8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
        descriptor_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    after = _regular_file_stat(source, label)

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (
            int(value.st_dev),
            int(value.st_ino),
            int(value.st_size),
            int(value.st_mtime_ns),
        )

    expected = identity(before)
    if not (
        expected
        == identity(descriptor_before)
        == identity(descriptor_after)
        == identity(after)
    ):
        raise ThreeDFrontSLatContractError(
            f"{label} changed while it was hashed: {source}"
        )
    return {
        "path": str(source.resolve(strict=True)),
        "size_bytes": int(before.st_size),
        "sha256": digest.hexdigest(),
        "st_dev": int(before.st_dev),
    }


def validate_file_identity(value: Mapping[str, Any], *, label: str) -> Path:
    """Re-hash one stored identity and return its resolved path."""
    if not isinstance(value, Mapping) or set(value) != {
        "path", "size_bytes", "sha256", "st_dev"
    }:
        raise ThreeDFrontSLatContractError(f"{label} file identity schema differs")
    current = stable_file_identity(str(value["path"]), label=label)
    if current != dict(value):
        raise ThreeDFrontSLatContractError(f"{label} bytes or inode changed")
    return Path(current["path"])


def array_payload_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for raw in arrays:
        value = np.ascontiguousarray(raw)
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(b"|")
        digest.update(",".join(map(str, value.shape)).encode("ascii"))
        digest.update(b"|")
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def pair_key(scene_id: str, object_id: str, view_index: int) -> str:
    """Build the byte-stable logical pair key used across all sidecars."""
    scene = unicodedata.normalize("NFC", str(scene_id))
    target = unicodedata.normalize("NFC", str(object_id))
    if scene != scene_id or target != object_id:
        raise ThreeDFrontSLatContractError("pair identifiers must already be NFC")
    if not 0 <= int(view_index) <= 9999:
        raise ThreeDFrontSLatContractError("view index must fit four ASCII digits")
    if "\x1f" in scene or "\x1f" in target:
        raise ThreeDFrontSLatContractError("pair identifiers cannot contain U+001F")
    return f"{scene}\x1f{target}\x1f{int(view_index):04d}"


def pair_instance_sha256(value: str) -> str:
    if unicodedata.normalize("NFC", value) != value:
        raise ThreeDFrontSLatContractError("pair key must be NFC")
    return hashlib.sha256(value.encode("utf-8", errors="strict")).hexdigest()


def ordered_string_set_sha256(values: Iterable[str]) -> str:
    ordered = sorted(set(values), key=lambda value: value.encode("utf-8"))
    return hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()


def _matrix(value: Any, shape: tuple[int, int], label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ThreeDFrontSLatContractError(f"{label} must be finite {shape}")
    return np.ascontiguousarray(result)


def project_sparse_coords_original_camera(
    coords: np.ndarray,
    *,
    local_to_world: np.ndarray,
    cam2world: np.ndarray,
    intrinsics: np.ndarray,
    full_to_crop: np.ndarray,
    grid_resolution: int = GRID_RESOLUTION,
    crop_size: int = CROP_SIZE,
) -> dict[str, np.ndarray]:
    """Project endpoint-node Shape-SLat coordinates into the 512 crop.

    Surface-field geometry intentionally uses cell centers elsewhere.  DINO
    projection keeps the released endpoint convention ``coord/(R-1)-0.5``.
    """
    coords_value = np.ascontiguousarray(coords)
    if (
        coords_value.dtype != np.int32
        or coords_value.ndim != 2
        or coords_value.shape[1] != 3
        or np.any(coords_value < 0)
        or np.any(coords_value >= int(grid_resolution))
    ):
        raise ThreeDFrontSLatContractError("projection coords must be int32 [N,3] in R")
    if len(np.unique(coords_value, axis=0)) != len(coords_value):
        raise ThreeDFrontSLatContractError("projection coords contain duplicates")
    local_to_world_value = _matrix(local_to_world, (4, 4), "local_to_world")
    cam2world_value = _matrix(cam2world, (4, 4), "cam2world")
    intrinsics_value = _matrix(intrinsics, (3, 3), "intrinsics")
    affine_value = _matrix(full_to_crop, (3, 3), "full_to_crop")
    if not np.allclose(local_to_world_value[3], [0, 0, 0, 1], atol=0, rtol=0):
        raise ThreeDFrontSLatContractError("local_to_world must be column affine")
    if not np.allclose(cam2world_value[3], [0, 0, 0, 1], atol=0, rtol=0):
        raise ThreeDFrontSLatContractError("cam2world must be column affine")
    try:
        world_to_camera = np.linalg.inv(cam2world_value)
        np.linalg.inv(affine_value)
    except np.linalg.LinAlgError as exc:
        raise ThreeDFrontSLatContractError("camera/crop matrix is singular") from exc

    nodes = coords_value.astype(np.float64) / float(grid_resolution - 1) - 0.5
    homogeneous = np.concatenate(
        [nodes, np.ones((len(nodes), 1), dtype=np.float64)], axis=1
    )
    world = (local_to_world_value @ homogeneous.T).T
    camera = (world_to_camera @ world.T).T
    depth = -camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intrinsics_value[0, 0] * camera[:, 0] / depth + intrinsics_value[0, 2]
        v = -intrinsics_value[1, 1] * camera[:, 1] / depth + intrinsics_value[1, 2]
        full = np.stack([u, v, np.ones_like(u)], axis=1)
        crop_h = (affine_value @ full.T).T
        crop_xy = crop_h[:, :2] / crop_h[:, 2:3]
        queries = 2.0 * (crop_xy + 0.5) / float(crop_size) - 1.0
    finite = np.isfinite(queries).all(axis=1) & np.isfinite(depth)
    in_crop = (
        finite
        & (depth > 0)
        & (crop_xy[:, 0] >= 0)
        & (crop_xy[:, 0] < crop_size)
        & (crop_xy[:, 1] >= 0)
        & (crop_xy[:, 1] < crop_size)
    )
    return {
        "coords": coords_value,
        "feature_queries_ndc": np.ascontiguousarray(queries, dtype=np.float32),
        "camera_depth": np.ascontiguousarray(depth, dtype=np.float32),
        "in_crop_mask": np.ascontiguousarray(in_crop, dtype=np.uint8),
        "crop_pixels": np.ascontiguousarray(crop_xy, dtype=np.float32),
    }


def max_crop_boundary_excursion_px(
    crop_pixels: np.ndarray,
    *,
    crop_size: int = CROP_SIZE,
) -> float:
    """Return the largest distance outside the continuous crop rectangle."""
    pixels = np.asarray(crop_pixels, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ThreeDFrontSLatContractError(
            "crop_pixels must be finite [N,2]"
        )
    if len(pixels) == 0:
        return 0.0
    outside = np.maximum.reduce(
        (
            -pixels[:, 0],
            pixels[:, 0] - float(crop_size),
            -pixels[:, 1],
            pixels[:, 1] - float(crop_size),
            np.zeros(len(pixels), dtype=np.float64),
        )
    )
    return float(outside.max())


def deterministic_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Serialize arrays with sorted names and fixed ZIP metadata."""
    output = io.BytesIO()
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name in sorted(arrays):
            if not name or "/" in name or "\\" in name:
                raise ThreeDFrontSLatContractError("unsafe deterministic NPZ key")
            value = np.ascontiguousarray(arrays[name])
            payload = io.BytesIO()
            np.lib.format.write_array(payload, value, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            info.create_system = 3
            archive.writestr(info, payload.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    return output.getvalue()


def write_deterministic_npz_noreplace(
    path: str | Path, arrays: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    payload = deterministic_npz_bytes(arrays)
    output = Path(path)
    atomic_write_bytes_noreplace(output, payload)
    return stable_file_identity(output, label="deterministic NPZ")


def package_distribution_identity(name: str) -> dict[str, Any]:
    """Seal installed distribution metadata and every declared regular file."""
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise ThreeDFrontSLatContractError(f"missing distribution: {name}") from exc
    record = distribution.read_text("RECORD")
    files = []
    for relative in sorted(distribution.files or [], key=lambda item: str(item)):
        path = Path(distribution.locate_file(relative))
        if path.is_symlink() or not path.is_file():
            continue
        identity = stable_file_identity(path, label=f"{name} distribution file")
        files.append({"relative_path": str(relative), **identity})
    if not files:
        raise ThreeDFrontSLatContractError(f"distribution has no files: {name}")
    return {
        "name": name,
        "version": distribution.version,
        "record_sha256": (
            hashlib.sha256(record.encode("utf-8")).hexdigest()
            if record is not None
            else None
        ),
        "files": files,
    }


def verify_package_distribution_identity(value: Mapping[str, Any]) -> None:
    expected = package_distribution_identity(str(value.get("name", "")))
    if expected != dict(value):
        raise ThreeDFrontSLatContractError(
            f"installed distribution drifted: {value.get('name')}"
        )


def source_closure(root: str | Path, relative_paths: Sequence[str]) -> dict[str, Any]:
    base = Path(root).resolve(strict=True)
    closure = {}
    for relative in sorted(set(relative_paths), key=lambda value: value.encode("utf-8")):
        candidate = (base / relative).resolve(strict=True)
        try:
            candidate.relative_to(base)
        except ValueError as exc:
            raise ThreeDFrontSLatContractError("source closure escaped root") from exc
        closure[relative] = stable_file_identity(candidate, label=f"source {relative}")
    if not closure:
        raise ThreeDFrontSLatContractError("source closure cannot be empty")
    return closure


def validate_source_closure(root: str | Path, value: Mapping[str, Any]) -> None:
    current = source_closure(root, list(value))
    if current != dict(value):
        raise ThreeDFrontSLatContractError("source closure changed")


def storage_floor_receipt(
    targets: Sequence[str | Path], *, estimated_write_bytes: int = 0
) -> dict[str, Any]:
    """Check the 20 GiB floor once per target filesystem."""
    if estimated_write_bytes < 0:
        raise ValueError("estimated_write_bytes cannot be negative")
    by_device: dict[int, dict[str, Any]] = {}
    for raw in targets:
        path = Path(raw).expanduser()
        probe = path
        while not probe.exists():
            if probe.parent == probe:
                raise ThreeDFrontSLatContractError(f"no existing parent for {path}")
            probe = probe.parent
        resolved = probe.resolve(strict=True)
        device = int(resolved.stat().st_dev)
        row = by_device.setdefault(device, {"paths": [], "probe": resolved})
        row["paths"].append(str(path.resolve(strict=False)))
    result = []
    for device, row in sorted(by_device.items()):
        stats = os.statvfs(row["probe"])
        available = int(stats.f_bavail) * int(stats.f_frsize)
        after = available - int(estimated_write_bytes)
        if after < MIN_FREE_BYTES:
            raise ThreeDFrontSLatContractError(
                f"filesystem {device} would cross 20 GiB floor: after={after}"
            )
        result.append(
            {
                "st_dev": device,
                "paths": sorted(row["paths"]),
                "available_bytes": available,
                "estimated_write_bytes": int(estimated_write_bytes),
                "estimated_available_after_bytes": after,
                "floor_bytes": MIN_FREE_BYTES,
            }
        )
    return {"filesystems": result}


def validate_artifact_reference(
    value: Mapping[str, Any], *, expected_schema: str | None = None, label: str
) -> tuple[Path, dict[str, Any]]:
    """Validate a JSON file identity plus its canonical self digest."""
    path = validate_file_identity(value, label=label)
    snapshot = read_stable_regular_file(path)
    if (
        snapshot.sha256 != value["sha256"]
        or snapshot.size_bytes != int(value["size_bytes"])
        or snapshot.device != int(value["st_dev"])
    ):
        raise ThreeDFrontSLatContractError(f"{label} changed during stable read")
    try:
        payload = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise ThreeDFrontSLatContractError(f"cannot parse {label}") from exc
    if expected_schema is not None and payload.get("schema_version") != expected_schema:
        raise ThreeDFrontSLatContractError(f"{label} schema differs")
    claimed = payload.get("identity_sha256")
    if claimed is not None:
        body = dict(payload)
        body.pop("identity_sha256")
        if claimed != canonical_digest(body):
            raise ThreeDFrontSLatContractError(f"{label} identity digest differs")
    return path, payload


def identity_artifact_reference(
    path: str | Path,
    *,
    expected_schema: str | None = None,
) -> dict[str, Any]:
    """Return a non-ambiguous reference to one self-digested JSON artifact."""
    file_identity = stable_file_identity(path, label="identity artifact")
    snapshot = read_stable_regular_file(file_identity["path"])
    if (
        snapshot.sha256 != file_identity["sha256"]
        or snapshot.size_bytes != file_identity["size_bytes"]
        or snapshot.device != file_identity["st_dev"]
    ):
        raise ThreeDFrontSLatContractError(
            "identity artifact changed during stable read"
        )
    try:
        payload = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise ThreeDFrontSLatContractError("identity artifact is not JSON") from exc
    if expected_schema is not None and payload.get("schema_version") != expected_schema:
        raise ThreeDFrontSLatContractError("identity artifact schema differs")
    claimed = require_sha256(
        payload.get("identity_sha256"), "identity artifact digest"
    )
    body = dict(payload)
    body.pop("identity_sha256")
    if canonical_digest(body) != claimed:
        raise ThreeDFrontSLatContractError("identity artifact digest differs")
    return {"file": file_identity, "identity_sha256": claimed}


def validate_identity_artifact_reference(
    value: Mapping[str, Any],
    *,
    expected_schema: str | None = None,
    label: str,
) -> tuple[Path, dict[str, Any]]:
    """Revalidate an identity reference without accepting extra fields."""
    if not isinstance(value, Mapping) or set(value) != {
        "file", "identity_sha256"
    }:
        raise ThreeDFrontSLatContractError(f"{label} reference schema differs")
    path = validate_file_identity(value["file"], label=f"{label} file")
    snapshot = read_stable_regular_file(path)
    file_identity = value["file"]
    if (
        snapshot.sha256 != file_identity["sha256"]
        or snapshot.size_bytes != int(file_identity["size_bytes"])
        or snapshot.device != int(file_identity["st_dev"])
    ):
        raise ThreeDFrontSLatContractError(f"{label} changed during stable read")
    try:
        payload = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise ThreeDFrontSLatContractError(f"cannot parse {label}") from exc
    if expected_schema is not None and payload.get("schema_version") != expected_schema:
        raise ThreeDFrontSLatContractError(f"{label} schema differs")
    claimed = require_sha256(value["identity_sha256"], f"{label} digest")
    if payload.get("identity_sha256") != claimed:
        raise ThreeDFrontSLatContractError(f"{label} referenced digest differs")
    body = dict(payload)
    body.pop("identity_sha256", None)
    if canonical_digest(body) != claimed:
        raise ThreeDFrontSLatContractError(f"{label} content digest differs")
    return path, payload


def validate_relative_bundle_file(
    bundle_root: str | Path,
    value: Mapping[str, Any],
    *,
    label: str,
) -> Path:
    """Resolve and hash one regular file that is sealed relative to a bundle."""
    if not isinstance(value, Mapping) or set(value) != {
        "relative_path", "size_bytes", "sha256"
    }:
        raise ThreeDFrontSLatContractError(f"{label} bundle file schema differs")
    relative = Path(str(value["relative_path"]))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ThreeDFrontSLatContractError(f"{label} relative path is unsafe")
    root = Path(bundle_root).resolve(strict=True)
    raw = root / relative
    if raw.is_symlink():
        raise ThreeDFrontSLatContractError(f"{label} cannot be a symlink")
    path = raw.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ThreeDFrontSLatContractError(f"{label} escaped the bundle") from exc
    identity = stable_file_identity(path, label=label)
    if (
        int(value["size_bytes"]) != identity["size_bytes"]
        or require_sha256(value["sha256"], f"{label} SHA-256")
        != identity["sha256"]
    ):
        raise ThreeDFrontSLatContractError(f"{label} bundle bytes differ")
    return path


def read_relative_bundle_file_snapshot(
    bundle_root: str | Path,
    value: Mapping[str, Any],
    *,
    label: str,
):
    """Return the exact stable bytes authenticated by a bundle file entry."""
    if not isinstance(value, Mapping) or set(value) != {
        "relative_path", "size_bytes", "sha256"
    }:
        raise ThreeDFrontSLatContractError(f"{label} bundle file schema differs")
    relative = Path(str(value["relative_path"]))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ThreeDFrontSLatContractError(f"{label} relative path is unsafe")
    root = Path(bundle_root).resolve(strict=True)
    raw = root / relative
    if raw.is_symlink():
        raise ThreeDFrontSLatContractError(f"{label} cannot be a symlink")
    path = raw.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ThreeDFrontSLatContractError(f"{label} escaped the bundle") from exc
    snapshot = read_stable_regular_file(path)
    if (
        int(value["size_bytes"]) != snapshot.size_bytes
        or require_sha256(value["sha256"], f"{label} SHA-256")
        != snapshot.sha256
    ):
        raise ThreeDFrontSLatContractError(f"{label} bundle bytes differ")
    return path, snapshot


def publish_identity_json_noreplace(
    path: str | Path, body: Mapping[str, Any]
) -> dict[str, Any]:
    value = dict(body)
    if "identity_sha256" in value:
        raise ThreeDFrontSLatContractError("identity body already has a digest")
    value["identity_sha256"] = canonical_digest(value)
    payload = canonical_json_bytes(value)
    atomic_write_bytes_noreplace(path, payload)
    return stable_file_identity(path, label=str(value.get("schema_version", "identity")))


def canonical_relative_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    """Compute the presealed C-order FP64 relative-L2 metric."""
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1, order="C")
    ref = np.asarray(reference, dtype=np.float64).reshape(-1, order="C")
    if cand.shape != ref.shape:
        raise ValueError("relative-L2 arrays must share shape")
    reference_square = math.fsum(float(value * value) for value in ref)
    if reference_square == 0.0:
        return 0.0 if np.array_equal(cand, ref) else math.inf
    difference_square = math.fsum(
        float((left - right) * (left - right))
        for left, right in zip(cand, ref)
    )
    return math.sqrt(difference_square) / max(math.sqrt(reference_square), 1e-30)


def validate_materialized_pilot_config_identity(
    config: Mapping[str, Any], *, data_dir: str | Path
) -> str | None:
    identity = config.get("_pilot_identity")
    if identity is None:
        return None
    expected_keys = {
        "schema_version",
        "materialization_template",
        "integration",
        "expectation",
        "execution_spec",
        "execution_receipt",
        "released_config",
        "released_raw_checkpoint",
        "identity_sha256",
    }
    if not isinstance(identity, Mapping) or set(identity) != expected_keys:
        raise ThreeDFrontSLatContractError(
            "materialized pilot identity schema differs"
        )
    if identity.get("schema_version") != "3dfront-slat-final-config-upstreams-v2":
        raise ThreeDFrontSLatContractError(
            "materialized pilot identity version differs"
        )
    body = dict(identity)
    claimed = require_sha256(
        body.pop("identity_sha256"), "materialized pilot identity SHA-256"
    )
    if canonical_digest(body) != claimed:
        raise ThreeDFrontSLatContractError(
            "materialized pilot identity self digest differs"
        )
    integration_path, integration = validate_identity_artifact_reference(
        identity["integration"],
        expected_schema=INTEGRATION_SCHEMA,
        label="pilot integration",
    )
    expectation_path, expectation = validate_identity_artifact_reference(
        identity["expectation"],
        expected_schema=EXPECTATION_SCHEMA,
        label="pilot expectation",
    )
    spec_path, spec = validate_identity_artifact_reference(
        identity["execution_spec"],
        expected_schema=EXECUTION_SPEC_SCHEMA,
        label="pilot execution spec",
    )
    receipt_path, receipt = validate_identity_artifact_reference(
        identity["execution_receipt"],
        expected_schema=EXECUTION_RECEIPT_SCHEMA,
        label="pilot execution receipt",
    )
    released_config = validate_file_identity(
        identity["released_config"], label="pilot released config"
    )
    released_raw = validate_file_identity(
        identity["released_raw_checkpoint"], label="pilot released RAW checkpoint"
    )
    validate_file_identity(
        identity["materialization_template"], label="pilot materialization template"
    )
    if (
        integration.get("expectation") != identity["expectation"]
        or spec.get("expectation") != identity["expectation"]
        or receipt.get("expectation") != identity["expectation"]
        or receipt.get("execution_spec") != identity["execution_spec"]
        or receipt.get("status") != "PASSED"
    ):
        raise ThreeDFrontSLatContractError(
            "materialized pilot upstream DAG differs"
        )
    if Path(data_dir).resolve(strict=True) != integration_path:
        raise ThreeDFrontSLatContractError(
            "pilot --data_dir does not name the sealed integration"
        )
    try:
        dataset_args = config["dataset"]["args"]
        trainer_args = config["trainer"]["args"]
        conditioner_args = trainer_args["image_cond_model"]["args"]
        migration = trainer_args["surface_field_finetune"]
    except (KeyError, TypeError) as exc:
        raise ThreeDFrontSLatContractError(
            "materialized pilot runtime config shape differs"
        ) from exc
    if (
        dataset_args.get("expected_integration") != identity["integration"]
        or Path(dataset_args.get("condition_execution_spec", "")).resolve(
            strict=True
        )
        != spec_path
        or Path(dataset_args.get("condition_execution_receipt", "")).resolve(
            strict=True
        )
        != receipt_path
        or Path(conditioner_args.get("expectation_path", "")).resolve(
            strict=True
        )
        != expectation_path
        or conditioner_args.get("expected_expectation_identity_sha256")
        != expectation.get("identity_sha256")
        or Path(trainer_args.get("finetune_ckpt", {}).get("denoiser", "")).resolve(
            strict=True
        )
        != released_raw
        or Path(migration.get("source_config_path", "")).resolve(strict=True)
        != released_config
        or migration.get("source_config_sha256")
        != identity["released_config"]["sha256"]
        or migration.get("source_checkpoint_sha256")
        != identity["released_raw_checkpoint"]["sha256"]
    ):
        raise ThreeDFrontSLatContractError(
            "materialized pilot runtime path/digest binding differs"
        )
    return claimed


__all__ = [
    "BUNDLE_SCHEMA",
    "MAX_CROP_BOUNDARY_EXCURSION_PX",
    "R16_SCENE_TO_CROP_MAX_ABS_ERROR",
    "CROP_SIZE",
    "DATASET_NAME",
    "EXECUTION_RECEIPT_SCHEMA",
    "EXECUTION_SPEC_SCHEMA",
    "EXPECTATION_SCHEMA",
    "GRID_RESOLUTION",
    "IMAGE_SIZE",
    "INTEGRATION_SCHEMA",
    "MIN_FREE_BYTES",
    "PIPELINE_STAGE_ID",
    "RECORD_SCHEMA",
    "ThreeDFrontSLatContractError",
    "THREE_D_FRONT_GENERIC_INTERACTION_TYPE_ID",
    "array_payload_sha256",
    "active_cuda_runtime_version",
    "canonical_digest",
    "canonical_json_bytes",
    "canonical_relative_l2",
    "deterministic_npz_bytes",
    "ordered_string_set_sha256",
    "max_crop_boundary_excursion_px",
    "package_distribution_identity",
    "pair_instance_sha256",
    "pair_key",
    "project_sparse_coords_original_camera",
    "publish_identity_json_noreplace",
    "identity_artifact_reference",
    "require_sha256",
    "source_closure",
    "stable_file_identity",
    "storage_floor_receipt",
    "validate_artifact_reference",
    "validate_file_identity",
    "validate_identity_artifact_reference",
    "validate_materialized_pilot_config_identity",
    "validate_relative_bundle_file",
    "read_relative_bundle_file_snapshot",
    "validate_source_closure",
    "validate_three_d_front_generic_interaction_type_id",
    "verify_package_distribution_identity",
    "write_deterministic_npz_noreplace",
]
