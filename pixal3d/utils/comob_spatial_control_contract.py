"""Immutable COMOB data, geometry, and cache contracts for Phase 2.

This module intentionally contains no model code.  The preprocessor, dataset,
tests, and debug exporter all use these functions so coordinate ordering and
manifest verification cannot silently drift apart.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image

from .storage_guard import ensure_min_free_space


SERIALIZER_VERSION = "comob-python-json-v1"
SOURCE_MANIFEST_SCHEMA = "comob-spatial-control-source-manifest-v1"
PROVISIONAL_MANIFEST_SCHEMA = "comob-spatial-control-provisional-manifest-v1"
REJECTION_MANIFEST_SCHEMA = "comob-spatial-control-rejections-v1"
TRAINING_MANIFEST_SCHEMA = "comob-spatial-control-training-manifest-v1"
LATENT_INDEX_SCHEMA = "comob-target-latent-index-v1"
CACHE_SCHEMA = "comob-spatial-control-cache-v1"
TRANSFORM_SCHEMA = "comob-scene-view-transform-v1"
GOLDEN_FIXTURE_SCHEMA = "comob-r16-golden-fixture-v1"
TARGET_GT_SCHEMA = "comob-target-gt-v1"
CONTROL_CACHE_ARRAY_VERSION = "comob-control-arrays-v3"
R16_SURFACE_VERSION = "comob-full-mesh-triangle-surface-r16-v3"
FLAT_INDEX_FORMULA = "(x*R+y)*R+z"
DEFAULT_GRID_RESOLUTION = 16
DEPTH_BACKGROUND_SENTINEL = 65504.0
SURFACE_NORMAL_MIN_NORM = 1e-6
DEFAULT_DEBUG_ROOT = Path("debugging_zzamtong")
CONTROL_SOURCE_NAMES = (
    "mesh",
    "rgb",
    "depth",
    "amodal_mask",
    "modal_mask",
    "occlusion_mask",
)
CONTROL_CONTRACT_FIELDS = (
    "cache_array_version",
    "surface_version",
    "preprocessor_sha256",
    "contract_sha256",
    "depth_reader",
    "mesh_materializer",
    "surface_voxelizer",
    "grid_resolution",
    "flat_index_formula",
)

SERIALIZER_GOLDEN_INPUT = {"z": [True, 3, 1.25], "n": -0.0, "a": "한글"}
SERIALIZER_GOLDEN_TEXT = '{"a":"한글","n":0.0,"z":[true,3,1.25]}'
SERIALIZER_GOLDEN_SHA256 = (
    "2538dbf496462004eddd3668a8f7f66f01a8c088929c2efd135ec16077833b54"
)
SERIALIZER_GOLDEN_JSONL_SHA256 = (
    "9022060831b7bfe9814357536c3102bac6a5fcad168744bcd02ac8bf998334dc"
)


class ComobContractError(RuntimeError):
    """Raised when immutable COMOB input or cache data violates its contract."""


def _plain_json_value(value: Any) -> Any:
    """Normalize a value to the exact JSON domain used by the cache contract."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON does not allow NaN or infinity")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("canonical JSON object keys must be strings")
            result[key] = _plain_json_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_plain_json_value(item) for item in value]
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize without a trailing newline using ``comob-python-json-v1``."""
    normalized = _plain_json_value(value)
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_jsonl_record_bytes(value: Any) -> bytes:
    """Serialize one JSONL record, including its required final LF byte."""
    return canonical_json_bytes(value) + b"\n"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike[str] | str, chunk_size: int = 8 * 1024**2) -> str:
    """Stream a file digest without loading large dataset members into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def serializer_identity() -> dict[str, Any]:
    """Return the runtime identity persisted in every sealed manifest header."""
    return {
        "version": SERIALIZER_VERSION,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "golden_sha256": SERIALIZER_GOLDEN_SHA256,
        "golden_jsonl_sha256": SERIALIZER_GOLDEN_JSONL_SHA256,
    }


def validate_serializer_runtime() -> None:
    """Fail before preprocessing if the pinned canonical-byte oracle drifts."""
    raw = canonical_json_bytes(SERIALIZER_GOLDEN_INPUT)
    if raw.decode("utf-8") != SERIALIZER_GOLDEN_TEXT:
        raise ComobContractError("canonical JSON golden text mismatch")
    if sha256_bytes(raw) != SERIALIZER_GOLDEN_SHA256:
        raise ComobContractError("canonical JSON no-LF digest mismatch")
    if sha256_bytes(raw + b"\n") != SERIALIZER_GOLDEN_JSONL_SHA256:
        raise ComobContractError("canonical JSON JSONL digest mismatch")


def _atomic_write_bytes(
    path: os.PathLike[str] | str,
    data: bytes,
    *,
    overwrite: bool = False,
) -> None:
    """Write bytes on the destination filesystem and atomically publish them."""
    destination = Path(path)
    if destination.exists():
        if destination.read_bytes() == data:
            return
        if not overwrite:
            raise FileExistsError(f"refusing to overwrite different bytes: {destination}")
    ensure_min_free_space(destination, estimated_write_bytes=len(data))
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_sidecar_path(path: os.PathLike[str] | str) -> Path:
    """Return ``<artifact>.sha256`` without replacing the artifact suffix."""
    return Path(f"{Path(path)}.sha256")


def write_sha256_sidecar(
    path: os.PathLike[str] | str,
    digest: str,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist a strict digest-only sidecar with one final LF."""
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("SHA-256 digest must be 64 lowercase hexadecimal characters")
    sidecar = sha256_sidecar_path(path)
    _atomic_write_bytes(sidecar, f"{digest}\n".encode("ascii"), overwrite=overwrite)
    return sidecar


def read_sha256_sidecar(path: os.PathLike[str] | str) -> str:
    """Read and validate the strict digest-only sidecar."""
    sidecar = sha256_sidecar_path(path)
    raw = sidecar.read_bytes()
    if len(raw) != 65 or not raw.endswith(b"\n"):
        raise ComobContractError(f"invalid SHA-256 sidecar bytes: {sidecar}")
    try:
        digest = raw[:-1].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ComobContractError(f"non-ASCII SHA-256 sidecar: {sidecar}") from exc
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ComobContractError(f"invalid SHA-256 sidecar digest: {sidecar}")
    return digest


def verify_sealed_file(path: os.PathLike[str] | str) -> str:
    """Verify an artifact against its adjacent sidecar and return the digest."""
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"sealed artifact not found: {artifact}")
    expected = read_sha256_sidecar(artifact)
    actual = sha256_file(artifact)
    if actual != expected:
        raise ComobContractError(
            f"sealed artifact digest mismatch for {artifact}: {actual} != {expected}"
        )
    return actual


def write_sealed_jsonl(
    path: os.PathLike[str] | str,
    records: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> str:
    """Write canonical JSONL and its digest sidecar as an immutable seal."""
    validate_serializer_runtime()
    raw = b"".join(canonical_jsonl_record_bytes(record) for record in records)
    if not raw:
        raise ValueError("a sealed JSONL file must contain at least one record")
    digest = sha256_bytes(raw)
    _atomic_write_bytes(path, raw, overwrite=overwrite)
    write_sha256_sidecar(path, digest, overwrite=overwrite)
    return digest


def iter_sealed_jsonl(path: os.PathLike[str] | str) -> Iterator[dict[str, Any]]:
    """Verify a JSONL seal before yielding parsed records in file order."""
    verify_sealed_file(path)
    raw = Path(path).read_bytes()
    if not raw.endswith(b"\n"):
        raise ComobContractError(f"sealed JSONL lacks final LF: {path}")
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line:
            raise ComobContractError(f"blank JSONL record at {path}:{line_number}")
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComobContractError(
                f"invalid canonical JSONL record at {path}:{line_number}"
            ) from exc
        if not isinstance(value, dict):
            raise ComobContractError(
                f"JSONL record must be an object at {path}:{line_number}"
            )
        if canonical_json_bytes(value) != line:
            raise ComobContractError(
                f"non-canonical JSONL bytes at {path}:{line_number}"
            )
        yield value


def load_sealed_jsonl(path: os.PathLike[str] | str) -> list[dict[str, Any]]:
    """Load a fully verified sealed JSONL file."""
    return list(iter_sealed_jsonl(path))


def load_canonical_json_object(
    path: os.PathLike[str] | str,
    *,
    require_final_lf: bool = True,
) -> dict[str, Any]:
    """Load one object only when its on-disk bytes are exactly canonical."""
    source = Path(path)
    raw = source.read_bytes()
    payload = raw
    if require_final_lf:
        if not raw.endswith(b"\n") or raw.count(b"\n") != 1:
            raise ComobContractError(
                f"canonical JSON must be one record with final LF: {source}"
            )
        payload = raw[:-1]
    elif raw.endswith(b"\n"):
        raise ComobContractError(f"canonical JSON unexpectedly has final LF: {source}")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComobContractError(f"canonical JSON decode failed: {source}") from exc
    if not isinstance(value, dict):
        raise ComobContractError(f"canonical JSON must be an object: {source}")
    if canonical_json_bytes(value) != payload:
        raise ComobContractError(f"non-canonical JSON bytes: {source}")
    return value


def require_manifest_header(
    records: Sequence[Mapping[str, Any]],
    schema_version: str,
) -> Mapping[str, Any]:
    """Validate the first-record header shared by source/final manifests."""
    if not records:
        raise ComobContractError("manifest is empty")
    header = records[0]
    if header.get("record_type") != "header":
        raise ComobContractError("manifest first record must be a header")
    if header.get("schema_version") != schema_version:
        raise ComobContractError(
            f"manifest schema mismatch: {header.get('schema_version')!r} "
            f"!= {schema_version!r}"
        )
    serializer = header.get("serializer")
    if not isinstance(serializer, Mapping):
        raise ComobContractError("manifest header lacks serializer identity")
    if serializer.get("version") != SERIALIZER_VERSION:
        raise ComobContractError("manifest serializer version mismatch")
    if serializer.get("golden_sha256") != SERIALIZER_GOLDEN_SHA256:
        raise ComobContractError("manifest serializer golden digest mismatch")
    if serializer.get("golden_jsonl_sha256") != SERIALIZER_GOLDEN_JSONL_SHA256:
        raise ComobContractError("manifest serializer JSONL digest mismatch")
    return header


def resolve_artifact_path(
    manifest_path: os.PathLike[str] | str,
    artifact_path: os.PathLike[str] | str,
) -> Path:
    """Resolve relative artifact paths against the owning manifest directory."""
    candidate = Path(artifact_path)
    if not candidate.is_absolute():
        candidate = Path(manifest_path).resolve().parent / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class SceneViewTransform:
    """One shared transform for every object in a COMOB scene/view."""

    cam2world: np.ndarray
    world_to_grid: np.ndarray
    z_center: float
    scale: float

    def __post_init__(self) -> None:
        cam2world = np.asarray(self.cam2world, dtype=np.float64)
        world_to_grid = np.asarray(self.world_to_grid, dtype=np.float64)
        if cam2world.shape != (4, 4) or world_to_grid.shape != (4, 4):
            raise ValueError("scene/view matrices must have shape [4, 4]")
        if not np.isfinite(cam2world).all() or not np.isfinite(world_to_grid).all():
            raise ValueError("scene/view matrices must be finite")
        if not math.isfinite(self.z_center):
            raise ValueError("z_center must be finite")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")
        object.__setattr__(self, "cam2world", cam2world)
        object.__setattr__(self, "world_to_grid", world_to_grid)

    @property
    def camera_distance(self) -> float:
        """Camera distance expected by the existing fixed-front projector."""
        return -float(self.z_center)

    def to_record(self) -> dict[str, Any]:
        """Return the exact manifest representation."""
        return {
            "schema_version": TRANSFORM_SCHEMA,
            "cam2world": self.cam2world.tolist(),
            "world_to_grid": self.world_to_grid.tolist(),
            "z_center": float(self.z_center),
            "scale": float(self.scale),
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "SceneViewTransform":
        """Build from a validated manifest record."""
        if value.get("schema_version") != TRANSFORM_SCHEMA:
            raise ComobContractError("scene/view transform schema mismatch")
        return cls(
            cam2world=np.asarray(value["cam2world"], dtype=np.float64),
            world_to_grid=np.asarray(value["world_to_grid"], dtype=np.float64),
            z_center=float(value["z_center"]),
            scale=float(value["scale"]),
        )


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    homogeneous = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    transformed = homogeneous @ np.asarray(matrix, dtype=np.float64).T
    if not np.isfinite(transformed).all():
        raise ComobContractError("point transform produced non-finite values")
    w = transformed[:, 3:4]
    if not np.allclose(w, 1.0, rtol=0.0, atol=1e-12):
        transformed[:, :3] /= w
    return transformed[:, :3]


def compute_scene_view_transform(
    vertices_by_role: Mapping[str, np.ndarray],
    cam2world: np.ndarray,
) -> SceneViewTransform:
    """Compute a shared scene transform without per-object normalization."""
    if not vertices_by_role:
        raise ValueError("at least one scene object is required")
    arrays = []
    for role, vertices in vertices_by_role.items():
        array = np.asarray(vertices, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
            raise ValueError(f"invalid vertices for role {role!r}")
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite vertices for role {role!r}")
        arrays.append(array)
    scene_vertices = np.concatenate(arrays, axis=0)
    camera = np.asarray(cam2world, dtype=np.float64)
    if camera.shape != (4, 4) or not np.isfinite(camera).all():
        raise ValueError("cam2world must be a finite [4, 4] matrix")
    world_to_camera = np.linalg.inv(camera)
    camera_vertices = _transform_points(scene_vertices, world_to_camera)
    z_center = float(
        (camera_vertices[:, 2].min() + camera_vertices[:, 2].max()) / 2.0
    )
    aligned = camera_vertices.copy()
    aligned[:, 2] -= z_center
    maximum = float(np.abs(aligned).max())
    if not math.isfinite(maximum) or maximum <= 0:
        raise ComobContractError("scene extent must be finite and positive")
    scale = 0.49999 / maximum

    center = np.eye(4, dtype=np.float64)
    center[2, 3] = -z_center
    scale_matrix = np.eye(4, dtype=np.float64)
    scale_matrix[:3, :3] *= scale
    world_to_grid = scale_matrix @ center @ world_to_camera
    return SceneViewTransform(camera, world_to_grid, z_center, scale)


def apply_scene_view_transform(
    world_points: np.ndarray,
    transform: SceneViewTransform,
) -> np.ndarray:
    """Apply an already stored world-to-grid matrix."""
    return _transform_points(world_points, transform.world_to_grid)


@dataclass(frozen=True)
class QuantizedSurface:
    """Discrete R-grid surface plus clipping statistics."""

    cells_xyz: np.ndarray
    valid_point_count: int
    clipped_point_count: int

    @property
    def clipping_ratio(self) -> float:
        total = self.valid_point_count + self.clipped_point_count
        return float(self.clipped_point_count / total) if total else 0.0

    def dense_mask(self, resolution: int) -> np.ndarray:
        mask = np.zeros((resolution, resolution, resolution), dtype=np.bool_)
        if self.cells_xyz.size:
            mask[tuple(self.cells_xyz.T)] = True
        return mask


@dataclass(frozen=True)
class MeshTriangleSurface:
    """Cells intersected by every triangle of one complete object mesh."""

    cells_xyz: np.ndarray
    mean_normals_xyz: np.ndarray
    normal_valid_mask: np.ndarray
    contributing_face_counts: np.ndarray
    vertex_count: int
    triangle_count: int
    degenerate_triangle_count: int

    def dense_mask(self, resolution: int) -> np.ndarray:
        mask = np.zeros((resolution, resolution, resolution), dtype=np.bool_)
        if self.cells_xyz.size:
            mask[tuple(self.cells_xyz.T)] = True
        return mask


def _scanline_lerp(
    start: float,
    stop: float,
    position: float,
    value_start: np.ndarray,
    value_stop: np.ndarray,
) -> np.ndarray:
    """Match O-Voxel's scan-line interpolation, including flat edges."""
    if start == stop:
        return value_start
    alpha = (position - start) / (stop - start)
    return (1.0 - alpha) * value_start + alpha * value_stop


def _o_voxel_triangle_cells(
    triangle: np.ndarray,
    *,
    voxel_size: np.ndarray,
    resolution: int,
) -> set[tuple[int, int, int]]:
    """Reconstruct one triangle's O-Voxel 4-connected scan-line footprint.

    The native API exposes only the final cell union and a distance-weighted
    attribute normal. The contractual arithmetic face mean needs face→cell
    incidence, so this R16 helper mirrors the upstream scan-line traversal.
    Its final union is checked against native O-Voxel before returning data.
    """
    vertices = np.asarray(triangle, dtype=np.float64)
    size = np.asarray(voxel_size, dtype=np.float64)
    cells: set[tuple[int, int, int]] = set()
    for axis_2 in range(3):
        axis_0 = (axis_2 + 1) % 3
        axis_1 = (axis_2 + 2) % 3
        projected = np.asarray(
            [
                [vertex[axis_0], vertex[axis_1], vertex[axis_2]]
                for vertex in vertices
            ],
            dtype=np.float64,
        )
        order = np.lexsort(
            (projected[:, 2], projected[:, 0], projected[:, 1])
        )
        projected = projected[order]

        def grid_index(value: float, axis: int) -> int:
            return int(
                np.clip(
                    int(value / size[axis]),
                    0,
                    resolution - 1,
                )
            )

        row_start = grid_index(float(projected[0, 1]), axis_1)
        row_mid = grid_index(float(projected[1, 1]), axis_1)
        row_stop = grid_index(float(projected[2, 1]), axis_1)

        def scan_half(
            first_row: int,
            final_row: int,
            first: np.ndarray,
            middle: np.ndarray,
            final: np.ndarray,
        ) -> None:
            for row_index in range(first_row, final_row):
                row_position = (row_index + 1) * size[axis_1]
                left = _scanline_lerp(
                    float(first[1]),
                    float(middle[1]),
                    float(row_position),
                    first[[0, 2]],
                    middle[[0, 2]],
                )
                right = _scanline_lerp(
                    float(first[1]),
                    float(final[1]),
                    float(row_position),
                    first[[0, 2]],
                    final[[0, 2]],
                )
                if left[0] > right[0]:
                    left, right = right, left
                column_start = grid_index(float(left[0]), axis_0)
                column_stop = grid_index(float(right[0]), axis_0)
                for column_index in range(column_start, column_stop):
                    column_position = (column_index + 1) * size[axis_0]
                    depth = _scanline_lerp(
                        float(left[0]),
                        float(right[0]),
                        float(column_position),
                        np.asarray(left[1]),
                        np.asarray(right[1]),
                    )
                    depth_index = int(float(depth) / size[axis_2])
                    if not 0 <= depth_index < resolution:
                        continue
                    for delta_column in range(2):
                        for delta_row in range(2):
                            cell = [0, 0, 0]
                            cell[axis_0] = column_index + delta_column
                            cell[axis_1] = row_index + delta_row
                            cell[axis_2] = depth_index
                            if all(0 <= value < resolution for value in cell):
                                cells.add(tuple(cell))

        scan_half(
            row_start,
            row_mid,
            projected[0],
            projected[1],
            projected[2],
        )
        scan_half(
            row_mid,
            row_stop,
            projected[2],
            projected[1],
            projected[0],
        )
    return cells


@dataclass(frozen=True)
class AggregatedContextSurface:
    """Role-preserving union of complete non-target mesh surfaces.

    ``cell_role_count`` is intentionally kept as a derived audit tensor rather
    than persisted in the training cache. Values above one identify coarse
    cells shared by multiple complete context objects.
    """

    context_role_offsets: np.ndarray
    context_cells_xyz: np.ndarray
    context_surface_normals: np.ndarray
    occupied_cells_xyz: np.ndarray
    preoccupied_mask: np.ndarray
    preoccupied_surface_normal: np.ndarray
    preoccupied_normal_valid_mask: np.ndarray
    cell_role_count: np.ndarray


def voxelize_mesh_triangle_surface(
    vertices_grid: np.ndarray,
    faces: np.ndarray,
    *,
    resolution: int = DEFAULT_GRID_RESOLUTION,
) -> MeshTriangleSurface:
    """Voxelize a complete mesh surface without requiring a watertight solid.

    Grid token ``i`` represents the center ``-0.5 + i / (R - 1)``.  O-Voxel
    consumes cell boundaries, so its AABB is expanded by half a token pitch.
    The returned cells are the exact triangle-intersected surface cells; mesh
    interiors are deliberately not flood-filled.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2")
    vertices = np.asarray(vertices_grid, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("vertices_grid must have non-empty shape [V, 3]")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        raise ValueError("faces must have non-empty triangle shape [F, 3]")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices_grid must be finite")
    if (triangles < 0).any() or (triangles >= len(vertices)).any():
        raise ValueError("faces contains an out-of-range vertex index")
    if ((vertices < -0.5) | (vertices > 0.5)).any():
        raise ComobContractError(
            "full mesh surface has vertices outside the shared canonical grid"
        )

    try:
        import o_voxel
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "o_voxel and torch are required for full-mesh surface voxelization"
        ) from exc

    pitch = 1.0 / float(resolution - 1)
    boundary = 0.5 + pitch / 2.0
    aabb = np.asarray(
        [[-boundary, -boundary, -boundary], [boundary, boundary, boundary]],
        dtype=np.float32,
    )
    try:
        aabb_tensor = torch.from_numpy(aabb)
        grid_size = torch.full((3,), resolution, dtype=torch.int32)
        voxel_size = (aabb_tensor[1] - aabb_tensor[0]) / grid_size
        grid_range = torch.stack(
            [torch.zeros_like(grid_size), grid_size], dim=0
        )
        triangle_tensor = torch.from_numpy(
            np.ascontiguousarray(vertices[triangles], dtype=np.float32)
        )
        triangle_tensor = triangle_tensor - aabb_tensor[0].reshape(1, 1, 3)
        cross = torch.linalg.cross(
            triangle_tensor[:, 1] - triangle_tensor[:, 0],
            triangle_tensor[:, 2] - triangle_tensor[:, 0],
        )
        cross_norm = torch.linalg.vector_norm(cross, dim=1, keepdim=True)
        face_normals = cross / cross_norm.clamp_min(1e-12)
        corner_normals = (
            face_normals[:, None, :].expand(-1, 3, -1).contiguous()
        )
        triangle_count = len(triangles)
        empty = torch.tensor([], dtype=torch.float32)
        result = o_voxel._C.textured_mesh_to_volumetric_attr_cpu(
            voxel_size,
            grid_range,
            triangle_tensor,
            corner_normals,
            torch.zeros((triangle_count, 3, 2), dtype=torch.float32),
            torch.zeros(triangle_count, dtype=torch.int32),
            [torch.ones(3, dtype=torch.float32)],
            [empty],
            [1],
            [0],
            [1.0],
            [empty],
            [1],
            [0],
            [1.0],
            [empty],
            [1],
            [0],
            [torch.zeros(3, dtype=torch.float32)],
            [empty],
            [1],
            [0],
            [0],
            [0.5],
            [1.0],
            [empty],
            [1],
            [0],
            [empty],
            [1],
            [0],
            0.0,
            False,
        )
    except (AssertionError, RuntimeError, ValueError) as exc:
        raise ComobContractError("full mesh triangle voxelization failed") from exc
    if not isinstance(result, tuple) or len(result) != 7:
        raise ComobContractError("O-Voxel returned an unexpected surface result")

    cells = result[0].detach().cpu().numpy().astype(np.int64, copy=False)
    if (
        cells.ndim != 2
        or cells.shape[1:] != (3,)
        or (cells < 0).any()
        or (cells >= resolution).any()
    ):
        raise ComobContractError("O-Voxel returned invalid surface cell indices")
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    cells = np.ascontiguousarray(cells[order], dtype=np.int64)
    if len(cells) != len(np.unique(cells, axis=0)):
        raise ComobContractError("O-Voxel returned duplicate surface cells")

    triangles_local = triangle_tensor.detach().cpu().numpy()
    voxel_size_numpy = voxel_size.detach().cpu().numpy()
    occupied_set = set(map(tuple, cells.tolist()))
    scanned_union: set[tuple[int, int, int]] = set()
    contributors: dict[tuple[int, int, int], list[int]] = {
        cell: [] for cell in occupied_set
    }
    cross_norm_numpy = cross_norm.detach().cpu().numpy().reshape(-1)
    face_normals_numpy = (
        face_normals.detach().cpu().numpy().astype(np.float32, copy=False)
    )
    for face_index, triangle in enumerate(triangles_local):
        face_cells = _o_voxel_triangle_cells(
            triangle,
            voxel_size=voxel_size_numpy,
            resolution=resolution,
        )
        scanned_union.update(face_cells)
        if cross_norm_numpy[face_index] <= 1e-12:
            continue
        for cell in face_cells:
            if cell in contributors:
                contributors[cell].append(face_index)
    if scanned_union != occupied_set:
        missing = len(occupied_set - scanned_union)
        extra = len(scanned_union - occupied_set)
        raise ComobContractError(
            "face-to-cell scan-line reconstruction disagrees with O-Voxel "
            f"occupancy: missing={missing}, extra={extra}"
        )

    normals = np.zeros((len(cells), 3), dtype=np.float32)
    contributing_face_counts = np.zeros(len(cells), dtype=np.int32)
    for cell_index, cell_array in enumerate(cells):
        face_indices = contributors[tuple(cell_array.tolist())]
        contributing_face_counts[cell_index] = len(face_indices)
        if not face_indices:
            continue
        face_values = np.asarray(
            face_normals_numpy[face_indices], dtype=np.float64
        )
        normal_order = np.lexsort(
            (face_values[:, 2], face_values[:, 1], face_values[:, 0])
        )
        normals[cell_index] = (
            face_values[normal_order].sum(axis=0, dtype=np.float64)
            / float(len(face_indices))
        ).astype(np.float32)
    normal_norm = np.linalg.norm(normals, axis=1)
    if not np.isfinite(normals).all() or (normal_norm > 1.0001).any():
        raise ComobContractError(
            "arithmetic face-mean surface normals are invalid"
        )
    normal_valid = np.linalg.norm(normals, axis=1) > SURFACE_NORMAL_MIN_NORM
    normals[~normal_valid] = 0
    return MeshTriangleSurface(
        cells_xyz=cells,
        mean_normals_xyz=normals,
        normal_valid_mask=np.ascontiguousarray(normal_valid, dtype=np.bool_),
        contributing_face_counts=contributing_face_counts,
        vertex_count=int(len(vertices)),
        triangle_count=int(len(triangles)),
        degenerate_triangle_count=int(
            np.count_nonzero(cross_norm_numpy <= 1e-12)
        ),
    )


def aggregate_context_mesh_surfaces(
    role_surfaces: Sequence[MeshTriangleSurface],
    *,
    resolution: int = DEFAULT_GRID_RESOLUTION,
) -> AggregatedContextSurface:
    """Build the exact dense union used by COMOB spatial-control caches.

    Every input element represents one complete non-target object. Role
    boundaries remain recoverable through ``context_role_offsets``. When
    several roles occupy the same coarse cell, their face-winding means are
    averaged once per role; opposing directions may therefore cancel while
    the binary occupied flag remains true.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2")
    if not role_surfaces:
        raise ValueError("role_surfaces must contain at least one context role")

    ordered_cells: list[np.ndarray] = []
    ordered_normals: list[np.ndarray] = []
    role_lengths: list[int] = []
    for role_index, surface in enumerate(role_surfaces):
        cells = np.asarray(surface.cells_xyz)
        normals = np.asarray(surface.mean_normals_xyz)
        normal_valid = np.asarray(surface.normal_valid_mask)
        face_counts = np.asarray(surface.contributing_face_counts)
        if (
            cells.ndim != 2
            or cells.shape[1:] != (3,)
            or len(cells) == 0
            or (cells < 0).any()
            or (cells >= resolution).any()
            or not np.array_equal(cells, np.unique(cells, axis=0))
        ):
            raise ComobContractError(
                f"context role {role_index} has invalid surface cells"
            )
        normal_norm = np.linalg.norm(normals, axis=1)
        if (
            normals.shape != cells.shape
            or normal_valid.shape != (len(cells),)
            or normal_valid.dtype != np.bool_
            or not np.isfinite(normals).all()
            or (normal_norm > 1.0001).any()
            or not np.array_equal(
                normal_valid,
                normal_norm > SURFACE_NORMAL_MIN_NORM,
            )
            or np.any(normals[~normal_valid] != 0)
            or face_counts.shape != (len(cells),)
            or face_counts.dtype != np.int32
            or (face_counts < 0).any()
            or np.any(normal_valid & (face_counts == 0))
        ):
            raise ComobContractError(
                f"context role {role_index} has invalid surface normals"
            )
        ordered_cells.append(np.ascontiguousarray(cells, dtype=np.int16))
        ordered_normals.append(
            np.ascontiguousarray(normals, dtype=np.float32)
        )
        role_lengths.append(len(cells))

    total_cells = sum(role_lengths)
    if total_cells > np.iinfo(np.int32).max:
        raise ComobContractError("context role surface index exceeds int32")
    context_role_offsets = np.zeros(len(role_lengths) + 1, dtype=np.int32)
    context_role_offsets[1:] = np.cumsum(role_lengths, dtype=np.int32)
    context_cells = np.concatenate(ordered_cells, axis=0)
    context_normals = np.concatenate(ordered_normals, axis=0)
    occupied_cells = np.unique(context_cells, axis=0)

    preoccupied_mask = np.zeros(
        (resolution, resolution, resolution), dtype=np.bool_
    )
    preoccupied_mask[tuple(occupied_cells.T)] = True
    normal_sum = np.zeros((*preoccupied_mask.shape, 3), dtype=np.float32)
    cell_role_count = np.zeros(preoccupied_mask.shape, dtype=np.int32)
    np.add.at(normal_sum, tuple(context_cells.T), context_normals)
    np.add.at(cell_role_count, tuple(context_cells.T), 1)

    dense_normal = np.zeros_like(normal_sum)
    dense_normal[preoccupied_mask] = (
        normal_sum[preoccupied_mask]
        / cell_role_count[preoccupied_mask][:, None].astype(np.float32)
    )
    normal_valid = preoccupied_mask & (
        np.linalg.norm(dense_normal, axis=-1) > SURFACE_NORMAL_MIN_NORM
    )
    dense_normal[~normal_valid] = 0
    return AggregatedContextSurface(
        context_role_offsets=context_role_offsets,
        context_cells_xyz=np.ascontiguousarray(context_cells),
        context_surface_normals=np.ascontiguousarray(context_normals),
        occupied_cells_xyz=np.ascontiguousarray(occupied_cells),
        preoccupied_mask=preoccupied_mask,
        preoccupied_surface_normal=dense_normal,
        preoccupied_normal_valid_mask=normal_valid,
        cell_role_count=cell_role_count,
    )


def _axis_quantization_choices(q: float) -> tuple[int, ...]:
    lower = math.floor(q)
    tolerance = 8.0 * float(np.spacing(max(1.0, abs(q))))
    if abs((q - lower) - 0.5) <= tolerance:
        return tuple(sorted({lower, math.ceil(q)}))
    return (math.floor(q + 0.5),)


def quantize_grid_surface(
    points_grid: np.ndarray,
    *,
    resolution: int = DEFAULT_GRID_RESOLUTION,
) -> QuantizedSurface:
    """Quantize normalized points with the contractual ULP half-cell policy."""
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2")
    points = np.asarray(points_grid, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_grid must have shape [N, 3]")
    if not np.isfinite(points).all():
        raise ValueError("points_grid must be finite")

    inside = np.all((points >= -0.5) & (points <= 0.5), axis=1)
    clipped = int((~inside).sum())
    points = points[inside]
    cells: set[tuple[int, int, int]] = set()
    for point in points:
        q = (point + 0.5) * (resolution - 1)
        choices = [_axis_quantization_choices(float(axis)) for axis in q]
        for cell in product(*choices):
            if not all(0 <= axis < resolution for axis in cell):
                raise ComobContractError("in-domain point quantized outside the grid")
            cells.add((int(cell[0]), int(cell[1]), int(cell[2])))
    array = np.asarray(sorted(cells), dtype=np.int64).reshape(-1, 3)
    return QuantizedSurface(array, int(inside.sum()), clipped)


def flat_indices_from_xyz(cells_xyz: np.ndarray, resolution: int) -> np.ndarray:
    """Apply the model-consistent ``(x*R+y)*R+z`` flattening formula."""
    cells = np.asarray(cells_xyz, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 3:
        raise ValueError("cells_xyz must have shape [N, 3]")
    if cells.size and ((cells < 0).any() or (cells >= resolution).any()):
        raise ValueError("cells_xyz contains an out-of-range coordinate")
    return (cells[:, 0] * resolution + cells[:, 1]) * resolution + cells[:, 2]


def xyz_from_flat_indices(indices: np.ndarray, resolution: int) -> np.ndarray:
    """Invert the model-consistent flattening formula."""
    flat = np.asarray(indices, dtype=np.int64).reshape(-1)
    if flat.size and ((flat < 0).any() or (flat >= resolution**3).any()):
        raise ValueError("flat index is outside the grid")
    x = flat // (resolution * resolution)
    remainder = flat % (resolution * resolution)
    y = remainder // resolution
    z = remainder % resolution
    return np.stack([x, y, z], axis=1)


def backproject_planar_depth(
    depth: np.ndarray,
    support_mask: np.ndarray,
    intrinsics: np.ndarray,
    transform: SceneViewTransform,
    *,
    pixel_offset: float = 0.5,
) -> np.ndarray:
    """Back-project isolated planar depth directly into the shared grid frame."""
    depth_array = np.asarray(depth)
    mask = np.asarray(support_mask)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if depth_array.ndim != 2 or mask.shape != depth_array.shape:
        raise ValueError("depth and support_mask must have the same [H, W] shape")
    if mask.dtype != np.bool_:
        raise TypeError("support_mask must be bool")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsics must be a finite [3, 3] matrix")
    if not math.isfinite(pixel_offset):
        raise ValueError("pixel_offset must be finite")

    finite_depth = np.isfinite(depth_array)
    valid_depth = finite_depth & (depth_array > 0) & (
        depth_array < DEPTH_BACKGROUND_SENTINEL
    )
    missing = mask & ~valid_depth
    if missing.any():
        first = tuple(int(value) for value in np.argwhere(missing)[0])
        raise ComobContractError(f"mask includes invalid depth at pixel {first}")

    rows, columns = np.nonzero(mask)
    planar = depth_array[rows, columns].astype(np.float64, copy=False)
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError("intrinsics focal lengths must be positive")
    camera_points = np.stack(
        [
            (columns + pixel_offset - cx) * planar / fx,
            -(rows + pixel_offset - cy) * planar / fy,
            -planar,
        ],
        axis=1,
    )
    camera_points[:, 2] -= transform.z_center
    return camera_points * transform.scale


def reproject_camera_points(
    camera_points: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Project camera points to continuous pixel-center coordinates."""
    points = np.asarray(camera_points, dtype=np.float64)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("camera_points must have shape [N, 3]")
    depth = -points[:, 2]
    if (depth <= 0).any():
        raise ValueError("camera points must lie in front of the camera")
    columns = matrix[0, 0] * points[:, 0] / depth + matrix[0, 2]
    rows = -matrix[1, 1] * points[:, 1] / depth + matrix[1, 2]
    return np.stack([columns, rows], axis=1)


def read_binary_mask(path: os.PathLike[str] | str) -> np.ndarray:
    """Read an explicit binary PNG without using soft image alpha."""
    image = Image.open(path)
    if image.format != "PNG":
        raise ComobContractError(f"binary mask must be PNG: {path}")
    values = np.asarray(image.convert("L"), dtype=np.uint8)
    unique = set(int(value) for value in np.unique(values))
    if not unique.issubset({0, 255}):
        raise ComobContractError(f"mask is not binary 0/255: {path} ({unique})")
    return values == 255


def read_srgb_rgb(path: os.PathLike[str] | str) -> np.ndarray:
    """Read only RGB bytes; alpha is deliberately excluded from the contract."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def read_planar_depth_exr(
    path: os.PathLike[str] | str,
    *,
    expected_channel: str = "Y",
) -> np.ndarray:
    """Read one pinned float32 EXR channel with the OpenEXR reference binding."""
    try:
        import OpenEXR
    except ImportError as exc:
        raise RuntimeError(
            "OpenEXR==3.4.13 is required for COMOB planar depth"
        ) from exc
    if getattr(OpenEXR, "__version__", None) != "3.4.13":
        raise ComobContractError(
            "COMOB depth reader requires exact OpenEXR==3.4.13; got "
            f"{getattr(OpenEXR, '__version__', None)!r}"
        )
    with OpenEXR.File(str(path), separate_channels=True) as source:
        channels = source.channels()
        if set(channels) != {expected_channel}:
            raise ComobContractError(
                f"expected only EXR channel {expected_channel!r}, got {sorted(channels)}"
            )
        depth = np.asarray(channels[expected_channel].pixels)
    if depth.ndim != 2 or depth.dtype != np.float32:
        raise ComobContractError(
            f"COMOB depth must be float32 [H, W], got {depth.dtype} {depth.shape}"
        )
    return np.ascontiguousarray(depth)


@dataclass(frozen=True)
class ConditionArrays:
    """Both image regimes and the common visible target depth."""

    amodal_rgb: np.ndarray
    occluded_rgb: np.ndarray
    visible_depth: np.ndarray
    visibility_fraction: float


def build_condition_arrays(
    rgb: np.ndarray,
    depth: np.ndarray,
    amodal_mask: np.ndarray,
    modal_mask: np.ndarray,
    occlusion_mask: np.ndarray,
) -> ConditionArrays:
    """Build both target-only conditions from explicit binary masks."""
    image = np.asarray(rgb)
    depth_array = np.asarray(depth)
    amodal = np.asarray(amodal_mask)
    modal = np.asarray(modal_mask)
    occlusion = np.asarray(occlusion_mask)
    height_width = image.shape[:2]
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("rgb must be uint8 [H, W, 3]")
    for name, mask in (
        ("amodal", amodal),
        ("modal", modal),
        ("occlusion", occlusion),
    ):
        if mask.shape != height_width or mask.dtype != np.bool_:
            raise ValueError(f"{name}_mask must be bool [H, W]")
    if depth_array.shape != height_width or depth_array.dtype != np.float32:
        raise ValueError("depth must be float32 [H, W]")
    if (modal & ~amodal).any():
        raise ComobContractError("modal mask is not a subset of amodal mask")
    if not np.array_equal(occlusion, amodal & ~modal):
        raise ComobContractError("occlusion mask != amodal AND NOT modal")
    valid_source = (
        np.isfinite(depth_array)
        & (depth_array > 0)
        & (depth_array < DEPTH_BACKGROUND_SENTINEL)
    )
    if (modal & ~valid_source).any():
        raise ComobContractError("target modal mask includes invalid source depth")

    amodal_rgb = np.where(amodal[..., None], image, 0).astype(np.uint8)
    occluded_rgb = np.where(modal[..., None], image, 0).astype(np.uint8)
    visible_depth = np.where(modal, depth_array, 0).astype(np.float32)
    if not np.array_equal(visible_depth > 0, modal):
        raise ComobContractError("visible depth support does not equal modal mask")
    amodal_count = int(amodal.sum())
    fraction = float(modal.sum() / amodal_count) if amodal_count else 0.0
    return ConditionArrays(
        np.ascontiguousarray(amodal_rgb),
        np.ascontiguousarray(occluded_rgb),
        np.ascontiguousarray(visible_depth),
        fraction,
    )


def cache_key(metadata: Mapping[str, Any]) -> str:
    """Content-address a cache contract without introducing a final-hash cycle."""
    if metadata.get("schema_version") != CACHE_SCHEMA:
        raise ValueError(f"cache metadata schema must be {CACHE_SCHEMA!r}")
    if "final_manifest_sha256" in metadata:
        raise ComobContractError("cache key must not depend on final manifest hash")
    source_hash = metadata.get("source_manifest_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ComobContractError("cache metadata requires source_manifest_sha256")
    return sha256_bytes(canonical_json_bytes(metadata))


def validate_cache_metadata(
    metadata: Mapping[str, Any],
    *,
    source_manifest_sha256: str,
    logical_key: str,
    expected_cache_key: str,
) -> None:
    """Bind canonical cache metadata to its source, sample, and directory key."""
    if metadata.get("schema_version") != CACHE_SCHEMA:
        raise ComobContractError(f"cache metadata schema mismatch: {logical_key}")
    if metadata.get("source_manifest_sha256") != source_manifest_sha256:
        raise ComobContractError(f"cache source hash mismatch: {logical_key}")
    if metadata.get("logical_key") != logical_key:
        raise ComobContractError(f"cache logical key mismatch: {logical_key}")
    if cache_key(metadata) != expected_cache_key:
        raise ComobContractError(f"cache content key mismatch: {logical_key}")


def _validate_sha256_value(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ComobContractError(f"{label} must be a lowercase SHA-256 digest")
    return value


def control_contract_identity(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the implementation-wide control-cache contract."""
    return {field: metadata.get(field) for field in CONTROL_CONTRACT_FIELDS}


def validate_control_contract_identity(
    identity: Mapping[str, Any],
    *,
    label: str,
) -> None:
    """Validate the shared implementation identity for all control caches."""
    exact_values = {
        "cache_array_version": CONTROL_CACHE_ARRAY_VERSION,
        "surface_version": R16_SURFACE_VERSION,
        "grid_resolution": DEFAULT_GRID_RESOLUTION,
        "flat_index_formula": FLAT_INDEX_FORMULA,
        "depth_reader": {
            "package": "OpenEXR",
            "version": "3.4.13",
            "channel": "Y",
        },
    }
    for field, expected in exact_values.items():
        if identity.get(field) != expected:
            raise ComobContractError(f"{label} {field} mismatch")
    for field in ("preprocessor_sha256", "contract_sha256"):
        _validate_sha256_value(
            identity.get(field),
            label=f"{label} {field}",
        )
    if (
        not isinstance(identity.get("mesh_materializer"), str)
        or not identity["mesh_materializer"]
    ):
        raise ComobContractError(f"{label} lacks mesh_materializer")
    voxelizer = identity.get("surface_voxelizer")
    expected_voxelizer = {
        "method": "o_voxel._C.textured_mesh_to_volumetric_attr_cpu",
        "surface_semantics": "full_mesh_triangle_surface_no_solid_fill",
        "normal_semantics": (
            "symmetric_arithmetic_mean_of_contributing_unit_face_normals"
        ),
        "normal_contribution_rule": (
            "one_unit_face_normal_once_per_o_voxel_scanline_cell"
        ),
        "normal_reduction": (
            "lexicographic_float64_sum_divide_count_cast_float32"
        ),
        "normal_min_norm": SURFACE_NORMAL_MIN_NORM,
        "cell_center_mapping": "center(i)=-0.5+i/(R-1)",
        "cell_aabb_mapping": (
            "[-0.5-pitch/2,0.5+pitch/2],pitch=1/(R-1)"
        ),
        "face_weight": 1.0,
        "boundary_weight": 0.2,
        "regularization_weight": 0.01,
    }
    if not isinstance(voxelizer, Mapping):
        raise ComobContractError(f"{label} lacks surface_voxelizer")
    for field, expected in expected_voxelizer.items():
        if voxelizer.get(field) != expected:
            raise ComobContractError(
                f"{label} surface_voxelizer/{field} mismatch"
            )
    if set(voxelizer) != {*expected_voxelizer, "implementation_files"}:
        raise ComobContractError(
            f"{label} surface_voxelizer fields mismatch"
        )
    _validate_file_identity_map(
        voxelizer.get("implementation_files"),
        label=f"{label} surface_voxelizer implementation_files",
    )


def role_source_sha256_identity(
    source_candidate: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    """Extract the exact per-role source digest map from a sealed candidate."""
    logical_key = source_candidate.get("logical_key", "<unknown>")
    role_sources = source_candidate.get("role_sources")
    if not isinstance(role_sources, Mapping) or not role_sources:
        raise ComobContractError(
            f"source candidate lacks role_sources: {logical_key}"
        )
    result: dict[str, dict[str, str]] = {}
    for role, sources in role_sources.items():
        if (
            not isinstance(role, str)
            or not role
            or not isinstance(sources, Mapping)
            or set(sources) != set(CONTROL_SOURCE_NAMES)
        ):
            raise ComobContractError(
                f"source candidate role identities are invalid: "
                f"{logical_key}/{role}"
            )
        result[role] = {}
        for name in CONTROL_SOURCE_NAMES:
            identity = sources[name]
            if not isinstance(identity, Mapping):
                raise ComobContractError(
                    f"source candidate identity is invalid: "
                    f"{logical_key}/{role}/{name}"
                )
            result[role][name] = _validate_sha256_value(
                identity.get("sha256"),
                label=f"source candidate {logical_key}/{role}/{name}",
            )
    return result


def validate_control_cache_metadata(
    metadata: Mapping[str, Any],
    *,
    source_manifest_sha256: str,
    logical_key: str,
    expected_cache_key: str,
    sample_record: Mapping[str, Any] | None = None,
    expected_role_source_sha256: Mapping[str, Mapping[str, str]] | None = None,
    expected_mesh_geometry_sha256: Mapping[str, str] | None = None,
    expected_control_contract: Mapping[str, Any] | None = None,
) -> None:
    """Validate the persisted meaning of one control cache, not only its hash."""
    validate_cache_metadata(
        metadata,
        source_manifest_sha256=source_manifest_sha256,
        logical_key=logical_key,
        expected_cache_key=expected_cache_key,
    )
    actual_control_contract = control_contract_identity(metadata)
    validate_control_contract_identity(
        actual_control_contract,
        label=f"control metadata contract {logical_key}",
    )
    if (
        expected_control_contract is not None
        and actual_control_contract != expected_control_contract
    ):
        raise ComobContractError(
            f"control metadata implementation contract mismatch: {logical_key}"
        )
    target_role = metadata.get("target_role")
    context_roles = metadata.get("context_roles")
    if (
        not isinstance(target_role, str)
        or not target_role
        or not isinstance(context_roles, list)
        or not context_roles
        or any(not isinstance(role, str) or not role for role in context_roles)
        or len(set(context_roles)) != len(context_roles)
        or target_role in context_roles
    ):
        raise ComobContractError(
            f"control metadata has invalid target/context roles: {logical_key}"
        )
    view_idx = metadata.get("view_idx")
    if isinstance(view_idx, bool) or not isinstance(view_idx, int) or view_idx < 0:
        raise ComobContractError(
            f"control metadata has invalid view_idx: {logical_key}"
        )
    try:
        SceneViewTransform.from_record(metadata["transform"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ComobContractError(
            f"control metadata has invalid transform: {logical_key}"
        ) from exc

    role_sources = metadata.get("role_source_sha256")
    mesh_geometry = metadata.get("mesh_geometry_sha256")
    expected_roles = {target_role, *context_roles}
    if (
        not isinstance(role_sources, Mapping)
        or set(role_sources) != expected_roles
        or not isinstance(mesh_geometry, Mapping)
        or set(mesh_geometry) != expected_roles
    ):
        raise ComobContractError(
            f"control metadata role identities mismatch: {logical_key}"
        )
    for role, sources in role_sources.items():
        if (
            not isinstance(sources, Mapping)
            or set(sources) != set(CONTROL_SOURCE_NAMES)
        ):
            raise ComobContractError(
                f"control metadata source identities are invalid: "
                f"{logical_key}/{role}"
            )
        for name, digest in sources.items():
            if not isinstance(name, str) or not name:
                raise ComobContractError(
                    f"control metadata source name is invalid: {logical_key}"
                )
            _validate_sha256_value(
                digest,
                label=f"control metadata source {logical_key}/{role}/{name}",
            )
        _validate_sha256_value(
            mesh_geometry[role],
            label=f"control metadata geometry {logical_key}/{role}",
        )
    if (
        expected_role_source_sha256 is not None
        and role_sources != expected_role_source_sha256
    ):
        raise ComobContractError(
            f"control metadata/source digest mismatch: {logical_key}"
        )
    if (
        expected_mesh_geometry_sha256 is not None
        and mesh_geometry != expected_mesh_geometry_sha256
    ):
        raise ComobContractError(
            f"control metadata/provisional geometry mismatch: {logical_key}"
        )

    if sample_record is not None:
        matching_fields = (
            "logical_key",
            "sample_key",
            "scene_id",
            "target_role",
            "view_idx",
            "context_roles",
            "transform",
        )
        for field in matching_fields:
            if metadata.get(field) != sample_record.get(field):
                raise ComobContractError(
                    f"control metadata/sample {field} mismatch: {logical_key}"
                )


def validate_control_cache_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    logical_key: str,
    expected_occupied_count: int | None = None,
    expected_context_role_count: int | None = None,
    expected_normal_valid_count: int | None = None,
) -> None:
    """Validate control NPZ tensors before a final manifest can reference them."""
    expected = {
        "cond_amodal": ((512, 512, 3), np.dtype(np.uint8)),
        "cond_occluded": ((512, 512, 3), np.dtype(np.uint8)),
        "visible_depth": ((512, 512), np.dtype(np.float32)),
        "preoccupied_mask": ((16, 16, 16), np.dtype(np.bool_)),
        "preoccupied_surface_normal": (
            (16, 16, 16, 3),
            np.dtype(np.float32),
        ),
        "preoccupied_normal_valid_mask": (
            (16, 16, 16),
            np.dtype(np.bool_),
        ),
    }
    values: dict[str, np.ndarray] = {}
    for name, (shape, dtype) in expected.items():
        if name not in arrays:
            raise ComobContractError(f"control cache lacks {name}: {logical_key}")
        value = np.asarray(arrays[name])
        if value.shape != shape or value.dtype != dtype:
            raise ComobContractError(
                f"control cache {name} mismatch for {logical_key}: "
                f"{value.shape}/{value.dtype}"
            )
        values[name] = value
    depth = values["visible_depth"]
    if (
        not np.isfinite(depth).all()
        or (depth < 0).any()
        or (depth >= DEPTH_BACKGROUND_SENTINEL).any()
        or not bool((depth > 0).any())
    ):
        raise ComobContractError(
            f"control cache visible_depth is invalid: {logical_key}"
        )
    if np.any(values["cond_occluded"][~(depth > 0)] != 0):
        raise ComobContractError(
            f"control cache occluded RGB leaks outside depth: {logical_key}"
        )
    occupied = values["preoccupied_mask"]
    if not bool(occupied.any()):
        raise ComobContractError(
            f"control cache preoccupied_mask is empty: {logical_key}"
        )
    surface_normal = values["preoccupied_surface_normal"]
    normal_valid = values["preoccupied_normal_valid_mask"]
    normal_norm = np.linalg.norm(surface_normal, axis=-1)
    if (
        not np.isfinite(surface_normal).all()
        or (normal_norm > 1.0001).any()
        or np.any(surface_normal[~occupied] != 0)
        or not np.array_equal(
            normal_valid,
            occupied & (normal_norm > SURFACE_NORMAL_MIN_NORM),
        )
        or not bool(normal_valid.any())
    ):
        raise ComobContractError(
            f"control cache preoccupied surface normal is invalid: {logical_key}"
        )
    if (
        expected_normal_valid_count is not None
        and int(normal_valid.sum()) != expected_normal_valid_count
    ):
        raise ComobContractError(
            f"control cache normal-valid count mismatch: {logical_key}"
        )
    if "occupied_cells_xyz" not in arrays:
        raise ComobContractError(
            f"control cache lacks occupied_cells_xyz: {logical_key}"
        )
    cells = np.asarray(arrays["occupied_cells_xyz"])
    if (
        cells.dtype != np.int16
        or cells.ndim != 2
        or cells.shape[1:] != (3,)
        or (cells < 0).any()
        or (cells >= DEFAULT_GRID_RESOLUTION).any()
    ):
        raise ComobContractError(
            f"control cache occupied_cells_xyz is invalid: {logical_key}"
        )
    dense_cells = np.argwhere(occupied).astype(np.int16)
    if not np.array_equal(cells, dense_cells):
        raise ComobContractError(
            f"control cache occupied cells/mask mismatch: {logical_key}"
        )
    if (
        expected_occupied_count is not None
        and len(cells) != expected_occupied_count
    ):
        raise ComobContractError(
            f"control cache occupied count mismatch: {logical_key}"
        )

    if (
        "context_role_offsets" not in arrays
        or "context_cells_xyz" not in arrays
        or "context_surface_normals" not in arrays
    ):
        raise ComobContractError(
            f"control cache lacks per-role occupied cells: {logical_key}"
        )
    offsets = np.asarray(arrays["context_role_offsets"])
    role_cells = np.asarray(arrays["context_cells_xyz"])
    role_normals = np.asarray(arrays["context_surface_normals"])
    if (
        offsets.dtype != np.int32
        or offsets.ndim != 1
        or len(offsets) < 2
        or offsets[0] != 0
        or (np.diff(offsets) <= 0).any()
        or offsets[-1] != len(role_cells)
    ):
        raise ComobContractError(
            f"control cache context_role_offsets is invalid: {logical_key}"
        )
    if (
        role_cells.dtype != np.int16
        or role_cells.ndim != 2
        or role_cells.shape[1:] != (3,)
        or (role_cells < 0).any()
        or (role_cells >= DEFAULT_GRID_RESOLUTION).any()
    ):
        raise ComobContractError(
            f"control cache context_cells_xyz is invalid: {logical_key}"
        )
    if (
        role_normals.dtype != np.float32
        or role_normals.shape != role_cells.shape
    ):
        raise ComobContractError(
            f"control cache context_surface_normals is invalid: {logical_key}"
        )
    role_normal_norm = np.linalg.norm(role_normals, axis=-1)
    if (
        not np.isfinite(role_normals).all()
        or (role_normal_norm > 1.0001).any()
    ):
        raise ComobContractError(
            f"control cache context_surface_normals is invalid: {logical_key}"
        )
    if (
        expected_context_role_count is not None
        and len(offsets) != expected_context_role_count + 1
    ):
        raise ComobContractError(
            f"control cache context role count mismatch: {logical_key}"
        )
    for role_index, (start, stop) in enumerate(
        zip(offsets[:-1], offsets[1:])
    ):
        segment = role_cells[int(start) : int(stop)]
        if not np.array_equal(segment, np.unique(segment, axis=0)):
            raise ComobContractError(
                "control cache context role cells are not sorted/unique: "
                f"{logical_key}/role{role_index}"
            )
        if not bool(
            (
                np.linalg.norm(
                    role_normals[int(start) : int(stop)], axis=-1
                )
                > SURFACE_NORMAL_MIN_NORM
            ).any()
        ):
            raise ComobContractError(
                "control cache context role has no valid surface normal: "
                f"{logical_key}/role{role_index}"
            )
    role_union = np.unique(role_cells, axis=0)
    if not np.array_equal(role_union, cells):
        raise ComobContractError(
            f"control cache per-role/union cells mismatch: {logical_key}"
        )
    reconstructed_sum = np.zeros_like(surface_normal)
    reconstructed_count = np.zeros(occupied.shape, dtype=np.int32)
    np.add.at(
        reconstructed_sum,
        tuple(role_cells.T),
        role_normals,
    )
    np.add.at(reconstructed_count, tuple(role_cells.T), 1)
    reconstructed = np.zeros_like(surface_normal)
    reconstructed[occupied] = (
        reconstructed_sum[occupied]
        / reconstructed_count[occupied][:, None].astype(np.float32)
    )
    reconstructed[
        np.linalg.norm(reconstructed, axis=-1) <= SURFACE_NORMAL_MIN_NORM
    ] = 0
    if not np.allclose(
        reconstructed,
        surface_normal,
        rtol=0.0,
        atol=1e-7,
    ):
        raise ComobContractError(
            f"control cache per-role/union normals mismatch: {logical_key}"
        )


def _validate_file_identity_map(value: Any, *, label: str) -> None:
    if not isinstance(value, Mapping) or not value:
        raise ComobContractError(f"{label} must be a non-empty file identity map")
    for path, digest in value.items():
        if not isinstance(path, str) or not path:
            raise ComobContractError(f"{label} contains an invalid path")
        _validate_sha256_value(digest, label=f"{label} file {path}")


def _validate_encoder_implementation_identity(
    implementation: Mapping[str, Any],
    *,
    logical_key: str,
) -> None:
    """Validate every code/checkpoint pin that defines target x_0 bytes."""
    _validate_sha256_value(
        implementation.get("preprocessor_sha256"),
        label=f"target implementation preprocessor {logical_key}",
    )
    for field in (
        "o_voxel_files",
        "sparse_runtime_files",
        "repository_runtime_files",
        "representation_runtime_files",
        "safetensors_files",
        "torch_native_files",
    ):
        _validate_file_identity_map(
            implementation.get(field),
            label=f"target implementation {field} {logical_key}",
        )
    _validate_sha256_value(
        implementation.get("torch_package_sha256"),
        label=f"target implementation torch package {logical_key}",
    )
    for field in ("torch_version", "cuda_version", "python_version"):
        if not isinstance(implementation.get(field), str) or not implementation[
            field
        ]:
            raise ComobContractError(
                f"target implementation lacks {field}: {logical_key}"
            )
    sparse_backend = implementation.get("sparse_backend")
    if not isinstance(sparse_backend, Mapping):
        raise ComobContractError(
            f"target implementation lacks sparse_backend: {logical_key}"
        )
    for field in ("conv_backend", "attention_backend"):
        if (
            not isinstance(sparse_backend.get(field), str)
            or not sparse_backend[field]
        ):
            raise ComobContractError(
                f"target implementation sparse_backend lacks {field}: "
                f"{logical_key}"
            )
    runtime_files = sparse_backend.get("runtime_files")
    if not isinstance(runtime_files, Mapping):
        raise ComobContractError(
            f"target implementation sparse runtime map is invalid: {logical_key}"
        )
    for runtime_name, files in runtime_files.items():
        if not isinstance(runtime_name, str) or not runtime_name:
            raise ComobContractError(
                f"target implementation sparse runtime name is invalid: "
                f"{logical_key}"
            )
        _validate_file_identity_map(
            files,
            label=(
                f"target implementation sparse_backend/{runtime_name} "
                f"{logical_key}"
            ),
        )
    cuda_runtime = implementation.get("cuda_runtime")
    if not isinstance(cuda_runtime, Mapping) or not cuda_runtime:
        raise ComobContractError(
            f"target implementation lacks cuda_runtime: {logical_key}"
        )
    for distribution_name, distribution in cuda_runtime.items():
        if (
            not isinstance(distribution_name, str)
            or not distribution_name
            or not isinstance(distribution, Mapping)
            or not isinstance(distribution.get("version"), str)
            or not distribution["version"]
        ):
            raise ComobContractError(
                f"target implementation CUDA distribution is invalid: "
                f"{logical_key}"
            )
        _validate_file_identity_map(
            distribution.get("native_files"),
            label=(
                f"target implementation cuda_runtime/{distribution_name} "
                f"{logical_key}"
            ),
        )
    physical_gpu = implementation.get("physical_gpu")
    if (
        isinstance(physical_gpu, bool)
        or not isinstance(physical_gpu, int)
        or physical_gpu not in {4, 5, 6, 7}
    ):
        raise ComobContractError(
            f"target implementation has invalid physical_gpu: {logical_key}"
        )
    for field in ("shape_encoder", "ss_encoder"):
        encoder = implementation.get(field)
        if not isinstance(encoder, Mapping):
            raise ComobContractError(
                f"target implementation lacks {field}: {logical_key}"
            )
        for digest_field in ("config_sha256", "state_sha256"):
            _validate_sha256_value(
                encoder.get(digest_field),
                label=(
                    f"target implementation {field}/{digest_field} "
                    f"{logical_key}"
                ),
            )
        for string_field in ("prefix", "model_name", "model_class"):
            if (
                not isinstance(encoder.get(string_field), str)
                or not encoder[string_field]
            ):
                raise ComobContractError(
                    f"target implementation {field} lacks {string_field}: "
                    f"{logical_key}"
                )
        for files_field in ("model_class_files", "model_loader_files"):
            _validate_file_identity_map(
                encoder.get(files_field),
                label=(
                    f"target implementation {field}/{files_field} "
                    f"{logical_key}"
                ),
            )


def validate_encoder_implementation_identity(
    implementation: Mapping[str, Any],
    *,
    label: str = "encoder implementation",
) -> None:
    """Public strict validator shared by trusted target-latent indices."""
    if not isinstance(implementation, Mapping):
        raise ComobContractError(f"{label} must be a mapping")
    _validate_encoder_implementation_identity(
        implementation,
        logical_key=label,
    )


def validate_target_cache_metadata(
    metadata: Mapping[str, Any],
    *,
    source_manifest_sha256: str,
    logical_key: str,
    expected_cache_key: str,
    expected_implementation: Mapping[str, Any] | None = None,
    sample_record: Mapping[str, Any] | None = None,
) -> None:
    """Validate the raw deterministic target-latent contract."""
    validate_cache_metadata(
        metadata,
        source_manifest_sha256=source_manifest_sha256,
        logical_key=logical_key,
        expected_cache_key=expected_cache_key,
    )
    exact_values = {
        "target_gt_schema": TARGET_GT_SCHEMA,
        "dual_grid": {
            "grid_size": 1024,
            "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            "face_weight": 1.0,
            "boundary_weight": 0.2,
            "regularization_weight": 0.01,
            "offset_quantization": "clamp_0_1_times_255_uint8_truncate",
        },
        "sample_posterior": False,
        "latent_dtype": "float32",
        "latent_shape": [8, 16, 16, 16],
        "latent_domain": "raw",
        "normalization": "none",
    }
    for field, expected in exact_values.items():
        if metadata.get(field) != expected:
            raise ComobContractError(
                f"target metadata {field} mismatch: {logical_key}"
            )
    count = metadata.get("r64_coordinate_count")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ComobContractError(
            f"target metadata has invalid R64 count: {logical_key}"
        )
    _validate_sha256_value(
        metadata.get("r64_coordinate_sha256"),
        label=f"target metadata R64 coordinates {logical_key}",
    )
    target_mesh = metadata.get("target_mesh")
    if not isinstance(target_mesh, Mapping):
        raise ComobContractError(
            f"target metadata lacks target_mesh: {logical_key}"
        )
    if not isinstance(target_mesh.get("path"), str) or not target_mesh["path"]:
        raise ComobContractError(
            f"target metadata mesh path is invalid: {logical_key}"
        )
    for field in ("source_sha256", "geometry_sha256"):
        _validate_sha256_value(
            target_mesh.get(field),
            label=f"target metadata mesh {field} {logical_key}",
        )
    try:
        SceneViewTransform.from_record(metadata["transform"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ComobContractError(
            f"target metadata has invalid transform: {logical_key}"
        ) from exc
    implementation = metadata.get("implementation")
    if not isinstance(implementation, Mapping) or not implementation:
        raise ComobContractError(
            f"target metadata lacks implementation identity: {logical_key}"
        )
    _validate_encoder_implementation_identity(
        implementation,
        logical_key=logical_key,
    )
    if (
        expected_implementation is not None
        and implementation != expected_implementation
    ):
        raise ComobContractError(
            f"target metadata implementation mismatch: {logical_key}"
        )
    if sample_record is not None:
        for field in ("logical_key", "target_mesh", "transform"):
            if metadata.get(field) != sample_record.get(field):
                raise ComobContractError(
                    f"target metadata/sample {field} mismatch: {logical_key}"
                )


def validate_target_cache_arrays(
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    *,
    logical_key: str,
) -> None:
    """Recompute target latent/R64 semantics from the loaded NPZ arrays."""
    if "z" not in arrays or "r64_coords" not in arrays:
        raise ComobContractError(f"target cache arrays are incomplete: {logical_key}")
    latent = np.asarray(arrays["z"])
    coords = np.asarray(arrays["r64_coords"])
    if (
        latent.shape != (8, 16, 16, 16)
        or latent.dtype != np.float32
        or not np.isfinite(latent).all()
    ):
        raise ComobContractError(f"target latent array is invalid: {logical_key}")
    if (
        coords.dtype != np.uint8
        or coords.ndim != 2
        or coords.shape[1:] != (3,)
        or len(coords) == 0
        or (coords >= 64).any()
    ):
        raise ComobContractError(f"target R64 coordinates are invalid: {logical_key}")
    coords_i64 = np.asarray(coords, dtype=np.int64)
    unique_sorted = np.unique(coords_i64, axis=0)
    if not np.array_equal(coords_i64, unique_sorted):
        raise ComobContractError(
            f"target R64 coordinates are not unique/lexicographic: {logical_key}"
        )
    if len(coords) != metadata.get("r64_coordinate_count"):
        raise ComobContractError(
            f"target R64 coordinate count mismatch: {logical_key}"
        )
    coordinate_sha256 = sha256_bytes(
        np.asarray(coords_i64, dtype="<i8", order="C").tobytes(order="C")
    )
    if coordinate_sha256 != metadata.get("r64_coordinate_sha256"):
        raise ComobContractError(
            f"target R64 coordinate digest mismatch: {logical_key}"
        )


def allocate_debug_run(
    *,
    root: os.PathLike[str] | str = DEFAULT_DEBUG_ROOT,
    run_name: str = "comob",
    now: datetime | None = None,
) -> Path:
    """Create a non-overwriting timestamped debug tree with collision suffixes."""
    if not run_name or any(char in run_name for char in "/\\"):
        raise ValueError("run_name must be a non-empty path component")
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    base = Path(root) / "phase2-comob-data"
    ensure_min_free_space(base)
    candidate = base / f"{run_name}_{timestamp}"
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = base / f"{run_name}_{timestamp}_{suffix:03d}"
    for child in (
        "00_manifest",
        "01_source_images",
        "02_visible_depth",
        "03_scene_transform",
        "04_context_surface",
        "05_target_gt",
        "06_batch_contract",
        "07_cache_identity",
    ):
        (candidate / child).mkdir(parents=True, exist_ok=False)
    return candidate


def write_npz_atomic(
    path: os.PathLike[str] | str,
    arrays: Mapping[str, np.ndarray],
    *,
    overwrite: bool = False,
) -> str:
    """Write a compressed NumPy cache atomically and seal it."""
    destination = Path(path)
    if destination.exists() and not overwrite:
        digest = verify_sealed_file(destination)
        return digest
    estimated = sum(int(np.asarray(value).nbytes) for value in arrays.values())
    ensure_min_free_space(destination, estimated_write_bytes=max(estimated, 1))
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".npz",
        dir=str(destination.parent),
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, **arrays)
        digest = sha256_file(temporary)
        if destination.exists() and not overwrite:
            if sha256_file(destination) != digest:
                raise FileExistsError(
                    f"refusing to overwrite different cache bytes: {destination}"
                )
            temporary.unlink()
        else:
            os.replace(temporary, destination)
        write_sha256_sidecar(destination, digest, overwrite=overwrite)
        return digest
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json_atomic(
    path: os.PathLike[str] | str,
    value: Mapping[str, Any],
    *,
    final_lf: bool = True,
    overwrite: bool = False,
) -> str:
    """Write one canonical JSON object and return its byte digest."""
    raw = canonical_json_bytes(value) + (b"\n" if final_lf else b"")
    _atomic_write_bytes(path, raw, overwrite=overwrite)
    return sha256_bytes(raw)
