from __future__ import annotations

import hashlib
import io
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from data_toolkit.object_level_scene_preprocessing.contracts import (
    ArtifactReference,
    TargetContainmentInput,
)
from data_toolkit.object_level_scene_preprocessing.layout import (
    root_confined_path,
)
from pixal3d.utils.adaptive_scene_conditioning_contract import (
    ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA,
    DEVELOPMENT_SOURCE_ARTIFACT_PROFILE,
    canonical_json_bytes,
    canonical_json_sha256,
)
from pixal3d.utils.adaptive_scene_preprocessing import AdaptiveSceneSource


THREE_D_FRONT_ADAPTER_RECEIPT_SCHEMA = "3dfront-object-scene-adapter-receipt-v2"
RAW_DEPTH_CONVENTION = "positive_camera_planar_z_minus_z_v1"
RAW_DEPTH_UNIT = "dataset_normalized_world_unit_v1"
DEPTH_CONVERSION = "identity_v1"
RAW_DEPTH_DECODER = "OpenEXR-3.4.13-same-byte-rgb-f32-v1"
PIXEL_CENTER_CONVENTION = "integer-plus-half-v1"
CAMERA_CONVENTION = "opengl-cam2world-negative-z-forward-v1"
CONDITIONING_FRAME_POLICY = "selected-opengl-camera-frame-v1"
SCENE_GRID_TO_WORLD_POLICY = "exact-selected-cam2world-v1"
MESH_AXIS_POLICY = "decoded-world-z-up-no-axis-conversion-v1"
VALIDITY_RULE = "isfinite(d) and d>0 and d<1e4-v1"
BACKGROUND_VALUE = 65504.0
DEPTH_DISCRIMINATION_RULE = (
    "ray-range-p50>max(1e-3,100*planar-max)-v1"
)
EXPECTED_CAMERA_DESCRIPTION = (
    "cam2world, OpenGL/Blender: camera looks along -Z, +Y up"
)
EXPECTED_WORLD_DESCRIPTION = (
    "blender Z-up; GLB (glTF Y-up) auto-converted on import: "
    "p_blender = (x_glb, -z_glb, y_glb)"
)
EXPECTED_DEPTH_DESCRIPTION = (
    "perpendicular z-depth in world units (float32 EXR, 3 identical channels); "
    "background = 65504.0"
)
EXPECTED_MESH_EXPORT_DESCRIPTION = (
    "objects/<id>/mesh.glb vertices are ALREADY in this world frame (Z-up, "
    "matches cam2world/depth); exported with export_yup=False -- do NOT apply "
    "any Y-up axis conversion when loading"
)


class ThreeDFrontAdapterError(ValueError):
    """Stable fail-closed dataset rejection."""

    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = dict(details)


@dataclass(frozen=True)
class DecodedWorldMesh:
    """One GLB decoded without an axis transform; vertices are already world."""

    instance_id: int
    object_name: str
    vertices_world: np.ndarray
    faces: np.ndarray
    artifact: ArtifactReference
    decoder_identity: Mapping[str, Any]


@dataclass(frozen=True)
class ThreeDFrontAdapterResult:
    """Normalized parent source plus exact raw/audit data for Stage 3."""

    source: AdaptiveSceneSource
    target_containment_input: TargetContainmentInput
    context_meshes: tuple[DecodedWorldMesh, ...]
    target_mesh: DecodedWorldMesh
    scene_rgba8: np.ndarray
    target_amodal_rgba8: np.ndarray
    scene_depth_planar: np.ndarray
    scene_depth_valid_mask: np.ndarray
    instance_map: np.ndarray
    adapter_receipt: Mapping[str, Any]


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(header + b"\0" + array.tobytes(order="C")).hexdigest()


def _snapshot(root: Path, relative: str) -> tuple[Path, bytes, str]:
    path = root_confined_path(root, relative)
    if path.is_symlink() or not path.is_file():
        raise ThreeDFrontAdapterError(
            "missing_or_unsafe_artifact",
            f"artifact is missing or unsafe: {relative}",
        )
    payload = path.read_bytes()
    return path, payload, _sha256(payload)


def _decode_json(payload: bytes, *, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ThreeDFrontAdapterError(
            "invalid_json", f"failed to decode {label}"
        ) from exc
    if not isinstance(value, Mapping):
        raise ThreeDFrontAdapterError("invalid_json", f"{label} must be an object")
    return value


def _decode_rgba(payload: bytes, *, label: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "WEBP" or image.mode != "RGBA":
                raise ThreeDFrontAdapterError(
                    "image_contract_mismatch",
                    f"{label} must be RGBA WEBP, got {image.format}/{image.mode}",
                )
            result = np.asarray(image, dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        if isinstance(exc, ThreeDFrontAdapterError):
            raise
        raise ThreeDFrontAdapterError(
            "image_decode_failed", f"failed to decode {label}"
        ) from exc
    if result.ndim != 3 or result.shape[2] != 4:
        raise ThreeDFrontAdapterError("image_contract_mismatch", label)
    return np.ascontiguousarray(result)


def _decode_instance(payload: bytes, *, resolution: tuple[int, int]) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ThreeDFrontAdapterError(
                    "instance_contract_mismatch",
                    "instance image must be uint8 grayscale PNG",
                )
            result = np.asarray(image, dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        if isinstance(exc, ThreeDFrontAdapterError):
            raise
        raise ThreeDFrontAdapterError(
            "instance_decode_failed", "failed to decode instance PNG"
        ) from exc
    if result.shape != resolution:
        raise ThreeDFrontAdapterError(
            "instance_contract_mismatch", "instance resolution mismatch"
        )
    return np.ascontiguousarray(result)


def _decode_exr_snapshot(
    payload: bytes,
    *,
    resolution: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Decode the already-read bytes via a temporary immutable snapshot."""
    try:
        import OpenEXR
    except ImportError as exc:
        raise ThreeDFrontAdapterError(
            "openexr_unavailable", "OpenEXR 3.4.13 is required"
        ) from exc
    if getattr(OpenEXR, "__version__", None) != "3.4.13":
        raise ThreeDFrontAdapterError(
            "openexr_identity_mismatch",
            f"expected OpenEXR 3.4.13, got {getattr(OpenEXR, '__version__', None)}",
        )
    try:
        with tempfile.NamedTemporaryFile(suffix=".exr") as snapshot:
            snapshot.write(payload)
            snapshot.flush()
            image = OpenEXR.File(snapshot.name)
            channels = image.channels()
            if set(channels) != {"RGB"}:
                raise ThreeDFrontAdapterError(
                    "exr_channel_mismatch", "EXR must expose one RGB channel"
                )
            rgb = np.asarray(channels["RGB"].pixels).copy()
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ThreeDFrontAdapterError):
            raise
        raise ThreeDFrontAdapterError(
            "exr_decode_failed", "failed to decode exact EXR snapshot"
        ) from exc
    if rgb.dtype != np.float32 or rgb.shape != (*resolution, 3):
        raise ThreeDFrontAdapterError(
            "exr_shape_or_dtype_mismatch",
            f"expected float32 {[*resolution, 3]}, got {rgb.dtype} {rgb.shape}",
        )
    if not np.array_equal(rgb[..., 0], rgb[..., 1]) or not np.array_equal(
        rgb[..., 0], rgb[..., 2]
    ):
        raise ThreeDFrontAdapterError(
            "exr_channels_not_identical", "depth RGB channels differ"
        )
    depth = np.ascontiguousarray(rgb[..., 0])
    valid = np.isfinite(depth) & (depth > 0.0) & (depth < 1e4)
    if not valid.any():
        raise ThreeDFrontAdapterError("empty_valid_depth", "EXR has no valid depth")
    if not np.all(depth[~valid] == np.float32(BACKGROUND_VALUE)):
        raise ThreeDFrontAdapterError(
            "depth_background_mismatch",
            "every invalid pixel must use the exact 65504 sentinel",
        )
    if not np.any(depth == np.float32(BACKGROUND_VALUE)):
        raise ThreeDFrontAdapterError(
            "depth_background_missing", "EXR has no declared background sentinel"
        )
    return depth, np.ascontiguousarray(valid)


def _validate_camera(
    cameras: Mapping[str, Any],
    *,
    view_index: int,
) -> tuple[tuple[int, int], np.ndarray, np.ndarray, tuple[str, ...]]:
    if cameras.get("resolution") != [768, 768]:
        raise ThreeDFrontAdapterError(
            "camera_resolution_mismatch", "dataset_v1 requires 768x768"
        )
    if cameras.get("camera_convention") != EXPECTED_CAMERA_DESCRIPTION:
        raise ThreeDFrontAdapterError(
            "camera_convention_mismatch", "unknown camera convention"
        )
    if cameras.get("world_convention") != EXPECTED_WORLD_DESCRIPTION:
        raise ThreeDFrontAdapterError(
            "world_convention_mismatch", "unknown Blender world convention"
        )
    if cameras.get("depth_convention") != EXPECTED_DEPTH_DESCRIPTION:
        raise ThreeDFrontAdapterError(
            "depth_convention_mismatch", "unknown depth convention"
        )
    if cameras.get("mesh_export") != EXPECTED_MESH_EXPORT_DESCRIPTION:
        raise ThreeDFrontAdapterError(
            "mesh_axis_policy_mismatch", "mesh export convention changed"
        )
    objects = cameras.get("objects_rendered")
    if (
        not isinstance(objects, list)
        or not objects
        or any(not isinstance(item, str) or not item for item in objects)
        or len(set(objects)) != len(objects)
    ):
        raise ThreeDFrontAdapterError(
            "object_mapping_invalid", "objects_rendered must be unique strings"
        )
    k = np.asarray(cameras.get("intrinsics_K"), dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ThreeDFrontAdapterError("intrinsics_invalid", "K must be finite [3,3]")
    expected_bottom = np.asarray([0.0, 0.0, 1.0])
    if not np.array_equal(k[2], expected_bottom):
        raise ThreeDFrontAdapterError("intrinsics_invalid", "K bottom row changed")
    if not np.isclose(k[0, 0], k[1, 1], rtol=0.0, atol=1e-12):
        raise ThreeDFrontAdapterError("intrinsics_invalid", "fx/fy differ")
    if not np.array_equal(k[[0, 1], [2, 2]], np.asarray([384.0, 384.0])):
        raise ThreeDFrontAdapterError("intrinsics_invalid", "principal point changed")
    views = cameras.get("views")
    if not isinstance(views, list) or len(views) != 8:
        raise ThreeDFrontAdapterError("camera_views_invalid", "exactly 8 views required")
    if [entry.get("index") for entry in views if isinstance(entry, Mapping)] != list(
        range(8)
    ):
        raise ThreeDFrontAdapterError("camera_views_invalid", "view indices changed")
    if isinstance(view_index, bool) or not isinstance(view_index, int) or not 0 <= view_index < 8:
        raise ThreeDFrontAdapterError("view_index_invalid", "view must be in [0,7]")
    c2w = np.asarray(views[view_index].get("cam2world"), dtype=np.float64)
    if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
        raise ThreeDFrontAdapterError("camera_transform_invalid", "cam2world invalid")
    if not np.array_equal(c2w[3], np.asarray([0.0, 0.0, 0.0, 1.0])):
        raise ThreeDFrontAdapterError("camera_transform_invalid", "cam2world not affine")
    rotation = c2w[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-8):
        raise ThreeDFrontAdapterError("camera_transform_invalid", "rotation not rigid")
    if not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-8):
        raise ThreeDFrontAdapterError("camera_transform_invalid", "camera not right-handed")
    return (768, 768), k, c2w, tuple(objects)


def _validate_split_and_exclusions(
    *,
    dataset_root: Path,
    room_id: str,
    target_object: str,
) -> dict[str, tuple[str, bytes, str]]:
    exclude_path = dataset_root.parent / "dataset_v1_exclude.json"
    midi_path = dataset_root.parent.parent / "midi_room_ids.json"
    artifacts: dict[str, tuple[str, bytes, str]] = {}
    for name, path in (("exclude", exclude_path), ("midi_room_ids", midi_path)):
        if path.is_symlink() or not path.is_file():
            raise ThreeDFrontAdapterError(
                "split_artifact_missing", f"missing {name}: {path}"
            )
        payload = path.read_bytes()
        artifacts[name] = (str(path), payload, _sha256(payload))
    exclude = _decode_json(artifacts["exclude"][1], label="exclude list")
    rooms = exclude.get("exclude_rooms")
    objects = exclude.get("exclude_objects")
    if not isinstance(rooms, Mapping) or not isinstance(objects, Mapping):
        raise ThreeDFrontAdapterError("exclude_schema_invalid", "exclude schema changed")
    room_ids = rooms.get("room_ids")
    object_rows = objects.get("objects")
    if not isinstance(room_ids, list) or rooms.get("count") != len(room_ids):
        raise ThreeDFrontAdapterError("exclude_schema_invalid", "room count mismatch")
    if not isinstance(object_rows, list) or objects.get("count") != len(object_rows):
        raise ThreeDFrontAdapterError("exclude_schema_invalid", "object count mismatch")
    if room_id in set(room_ids):
        raise ThreeDFrontAdapterError("excluded_room", f"room is excluded: {room_id}")
    for row in object_rows:
        if (
            isinstance(row, Mapping)
            and row.get("room_id") == room_id
            and row.get("object") == target_object
        ):
            raise ThreeDFrontAdapterError(
                "excluded_object", f"object is excluded: {target_object}"
            )
    try:
        midi = json.loads(artifacts["midi_room_ids"][1].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ThreeDFrontAdapterError("midi_schema_invalid", "invalid MIDI list") from exc
    if not isinstance(midi, list) or len(midi) < 1000 or any(
        not isinstance(item, str) for item in midi
    ):
        raise ThreeDFrontAdapterError("midi_schema_invalid", "MIDI list changed")
    if room_id in set(midi[-1000:]):
        raise ThreeDFrontAdapterError("evaluation_room", "MIDI test room is read-only")
    return artifacts


def _decode_points_reference(
    payload: bytes,
    *,
    objects_rendered: tuple[str, ...],
) -> Mapping[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if set(archive.files) != {
                "xyz",
                "rgb",
                "obj",
                "view",
                "objects",
                "max_per_object_view",
            }:
                raise ThreeDFrontAdapterError(
                    "points_npz_schema_mismatch", "points.npz keys changed"
                )
            arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    except (OSError, ValueError) as exc:
        if isinstance(exc, ThreeDFrontAdapterError):
            raise
        raise ThreeDFrontAdapterError(
            "points_npz_decode_failed", "allow_pickle=False decode failed"
        ) from exc
    count = len(arrays["xyz"])
    if arrays["xyz"].dtype != np.float32 or arrays["xyz"].shape != (count, 3):
        raise ThreeDFrontAdapterError("points_npz_schema_mismatch", "xyz invalid")
    if arrays["rgb"].dtype != np.uint8 or arrays["rgb"].shape != (count, 3):
        raise ThreeDFrontAdapterError("points_npz_schema_mismatch", "rgb invalid")
    for name in ("obj", "view"):
        if arrays[name].shape != (count,) or not np.issubdtype(
            arrays[name].dtype, np.integer
        ):
            raise ThreeDFrontAdapterError(
                "points_npz_schema_mismatch", f"{name} invalid"
            )
    decoded_objects = tuple(str(item) for item in arrays["objects"].tolist())
    if decoded_objects != objects_rendered or arrays["objects"].dtype.hasobject:
        raise ThreeDFrontAdapterError(
            "points_npz_object_mapping_mismatch", "NPZ/camera object order differs"
        )
    maximum = arrays["max_per_object_view"]
    if maximum.shape != () or not np.issubdtype(maximum.dtype, np.integer):
        raise ThreeDFrontAdapterError(
            "points_npz_schema_mismatch", "max_per_object_view invalid"
        )
    return {name: np.ascontiguousarray(value) for name, value in arrays.items()}


def _camera_points(points_world: np.ndarray, cam2world: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points_world, np.ones((len(points_world), 1), dtype=np.float64)], axis=1
    )
    return (homogeneous @ np.linalg.inv(cam2world).T)[:, :3]


def _unproject_pixels(
    *,
    rows: np.ndarray,
    columns: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    range_hypothesis: bool = False,
) -> np.ndarray:
    x_norm = (columns.astype(np.float64) + 0.5 - intrinsics[0, 2]) / intrinsics[0, 0]
    y_norm = (rows.astype(np.float64) + 0.5 - intrinsics[1, 2]) / intrinsics[1, 1]
    directions = np.stack(
        [x_norm, -y_norm, -np.ones_like(x_norm)], axis=1
    )
    if range_hypothesis:
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    camera = directions * depth.astype(np.float64)[:, None]
    homogeneous = np.concatenate(
        [camera, np.ones((len(camera), 1), dtype=np.float64)], axis=1
    )
    return (homogeneous @ cam2world.T)[:, :3]


def _error_stats(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0 or not np.isfinite(values).all():
        raise ThreeDFrontAdapterError(
            "nonfinite_or_empty_metric", "depth reference metric is invalid"
        )
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def _reference_depth_gate(
    *,
    points: Mapping[str, np.ndarray],
    target_index: int,
    view_index: int,
    intrinsics: np.ndarray,
    cam2world: np.ndarray,
    depth_image: np.ndarray,
    depth_valid: np.ndarray,
    instance_map: np.ndarray,
) -> Mapping[str, Any]:
    candidate_indices = np.flatnonzero(
        (points["obj"].astype(np.int64) == target_index)
        & (points["view"].astype(np.int64) == view_index)
    )
    if len(candidate_indices) == 0:
        raise ThreeDFrontAdapterError(
            "points_reference_empty", "target/view has no NPZ reference points"
        )
    world = points["xyz"][candidate_indices].astype(np.float64)
    camera = _camera_points(world, cam2world)
    planar_depth = -camera[:, 2]
    safe = np.where(planar_depth > 0.0, planar_depth, 1.0)
    projected = np.stack(
        [
            intrinsics[0, 0] * camera[:, 0] / safe + intrinsics[0, 2],
            -intrinsics[1, 1] * camera[:, 1] / safe + intrinsics[1, 2],
        ],
        axis=1,
    )
    columns = np.floor(projected[:, 0]).astype(np.int64)
    rows = np.floor(projected[:, 1]).astype(np.int64)
    centers = np.stack([columns + 0.5, rows + 0.5], axis=1)
    residual = np.linalg.norm(projected - centers, axis=1)
    height, width = depth_image.shape

    rejection_codes = np.full(len(world), "matched", dtype="<U32")
    rejection_codes[planar_depth <= 0.0] = "behind_camera"
    inside = (
        (rows >= 0)
        & (rows < height)
        & (columns >= 0)
        & (columns < width)
    )
    rejection_codes[(rejection_codes == "matched") & ~inside] = "outside_image"
    rejection_codes[
        (rejection_codes == "matched") & (residual > 1e-4)
    ] = "pixel_center_residual"
    safe_rows = np.clip(rows, 0, height - 1)
    safe_columns = np.clip(columns, 0, width - 1)
    rejection_codes[
        (rejection_codes == "matched")
        & (instance_map[safe_rows, safe_columns] != target_index + 1)
    ] = "instance_mismatch"
    rejection_codes[
        (rejection_codes == "matched")
        & ~depth_valid[safe_rows, safe_columns]
    ] = "invalid_depth"
    matched = rejection_codes == "matched"
    rejection_names, rejection_values = np.unique(
        rejection_codes[~matched], return_counts=True
    )
    rejection_counts = {
        str(name): int(value)
        for name, value in zip(rejection_names.tolist(), rejection_values.tolist())
    }
    if int(matched.sum()) < 32:
        raise ThreeDFrontAdapterError(
            "insufficient_points_reference_match",
            "fewer than 32 reference points matched",
            rejection_counts=rejection_counts,
        )
    matched_rows = rows[matched]
    matched_columns = columns[matched]
    raw = depth_image[matched_rows, matched_columns]
    planar_world = _unproject_pixels(
        rows=matched_rows,
        columns=matched_columns,
        depth=raw,
        intrinsics=intrinsics,
        cam2world=cam2world,
    )
    range_world = _unproject_pixels(
        rows=matched_rows,
        columns=matched_columns,
        depth=raw,
        intrinsics=intrinsics,
        cam2world=cam2world,
        range_hypothesis=True,
    )
    oracle = world[matched]
    planar_error = np.linalg.norm(planar_world - oracle, axis=1)
    range_error = np.linalg.norm(range_world - oracle, axis=1)
    pixel_stats = _error_stats(residual[matched])
    planar_stats = _error_stats(planar_error)
    range_stats = _error_stats(range_error)
    if pixel_stats["max"] > 1e-4:
        raise ThreeDFrontAdapterError(
            "points_reference_pixel_residual", "pixel residual exceeds 1e-4"
        )
    if planar_stats["max"] > 1e-6:
        raise ThreeDFrontAdapterError(
            "points_reference_planar_error", "planar world error exceeds 1e-6"
        )
    off_axis = np.linalg.norm(camera[matched, :2] / safe[matched, None], axis=1)
    if not np.any(off_axis > 1e-3):
        raise ThreeDFrontAdapterError(
            "depth_convention_not_discriminated", "reference is center-only"
        )
    discrimination_threshold = max(1e-3, 100.0 * planar_stats["max"])
    discrimination_passed = range_stats["p50"] > discrimination_threshold
    if not discrimination_passed:
        raise ThreeDFrontAdapterError(
            "depth_convention_not_discriminated",
            "planar and ray-range hypotheses are not numerically separated",
            ray_range_error_p50=range_stats["p50"],
            threshold=discrimination_threshold,
        )
    return {
        "candidate_count": int(len(candidate_indices)),
        "matched_count": int(matched.sum()),
        "rejected_count": int((~matched).sum()),
        "rejection_counts": rejection_counts,
        "pixel_residual": pixel_stats,
        "planar_error": planar_stats,
        "ray_range_error": range_stats,
        "discrimination_threshold": discrimination_threshold,
        "discrimination_passed": discrimination_passed,
    }


def _decode_mesh(
    payload: bytes,
    *,
    instance_id: int,
    object_name: str,
    artifact: ArtifactReference,
) -> DecodedWorldMesh:
    try:
        import trimesh

        decoded = trimesh.load(
            io.BytesIO(payload),
            file_type="glb",
            force="mesh",
            process=False,
        )
    except Exception as exc:
        raise ThreeDFrontAdapterError(
            "mesh_decode_failed", f"failed to decode {object_name}"
        ) from exc
    vertices = np.asarray(decoded.vertices, dtype="<f8")
    faces = np.asarray(decoded.faces, dtype="<i8")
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
        raise ThreeDFrontAdapterError(
            "mesh_geometry_invalid", f"decoded mesh is invalid: {object_name}"
        )
    identity = {
        "decoder": "trimesh-glb-force-mesh-process-false-v1",
        "trimesh_version": str(trimesh.__version__),
        "axis_conversion": "none-mesh-already-world-z-up-v1",
        "source_sha256": artifact.sha256,
    }
    return DecodedWorldMesh(
        instance_id=instance_id,
        object_name=object_name,
        vertices_world=np.ascontiguousarray(vertices),
        faces=np.ascontiguousarray(faces),
        artifact=artifact,
        decoder_identity=identity,
    )


_ADAPTER_RECEIPT_KEYS = {
    "schema_version",
    "dataset_id",
    "room_id",
    "target_object",
    "target_instance_label",
    "view_index",
    "development_only",
    "runnable",
    "raw_artifacts",
    "raw_depth_artifact_sha256",
    "raw_depth_decoder",
    "raw_depth_convention",
    "raw_depth_unit",
    "canonical_output_depth_convention",
    "depth_conversion",
    "background_value",
    "validity_rule",
    "pixel_center_convention",
    "camera_convention",
    "conditioning_frame_policy",
    "scene_grid_to_world_policy",
    "cam2world_sha256",
    "scene_grid_to_world_sha256",
    "world_convention",
    "mesh_axis_policy",
    "points_npz_allow_pickle",
    "points_reference_artifact_sha256",
    "points_reference_candidate_count",
    "points_reference_match_count",
    "points_reference_rejected_count",
    "points_reference_rejection_counts",
    "points_reference_pixel_residual_max",
    "points_reference_planar_error_p50",
    "points_reference_planar_error_p95",
    "points_reference_planar_error_max",
    "points_reference_ray_range_error_p50",
    "points_reference_ray_range_error_p95",
    "points_reference_ray_range_error_max",
    "depth_discrimination_rule",
    "depth_discrimination_threshold",
    "depth_discrimination_passed",
    "dense_valid_point_count",
    "dense_target_point_count",
    "instance_mapping",
    "source_provenance_sha256",
    "receipt_sha256",
}


def validate_adapter_receipt(
    value: Mapping[str, Any],
    *,
    expected_raw_depth_sha256: str | None = None,
    expected_points_reference_sha256: str | None = None,
) -> Mapping[str, Any]:
    """Validate exact fields, identities, finite metrics, and the self-hash."""
    if not isinstance(value, Mapping) or set(value) != _ADAPTER_RECEIPT_KEYS:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_schema_mismatch", "adapter receipt keys changed"
        )
    receipt = dict(value)
    exact = {
        "schema_version": THREE_D_FRONT_ADAPTER_RECEIPT_SCHEMA,
        "development_only": True,
        "runnable": False,
        "raw_depth_decoder": RAW_DEPTH_DECODER,
        "raw_depth_convention": RAW_DEPTH_CONVENTION,
        "raw_depth_unit": RAW_DEPTH_UNIT,
        "canonical_output_depth_convention": RAW_DEPTH_CONVENTION,
        "depth_conversion": DEPTH_CONVERSION,
        "background_value": BACKGROUND_VALUE,
        "validity_rule": VALIDITY_RULE,
        "pixel_center_convention": PIXEL_CENTER_CONVENTION,
        "camera_convention": CAMERA_CONVENTION,
        "conditioning_frame_policy": CONDITIONING_FRAME_POLICY,
        "scene_grid_to_world_policy": SCENE_GRID_TO_WORLD_POLICY,
        "world_convention": EXPECTED_WORLD_DESCRIPTION,
        "mesh_axis_policy": MESH_AXIS_POLICY,
        "points_npz_allow_pickle": False,
        "depth_discrimination_rule": DEPTH_DISCRIMINATION_RULE,
        "depth_discrimination_passed": True,
    }
    for name, expected in exact.items():
        if receipt[name] != expected:
            raise ThreeDFrontAdapterError(
                "adapter_receipt_identity_mismatch", f"{name} changed"
            )
    for name in ("raw_depth_artifact_sha256", "points_reference_artifact_sha256"):
        digest = receipt[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ThreeDFrontAdapterError(
                "adapter_receipt_sha_invalid", f"{name} invalid"
            )
    for name in (
        "cam2world_sha256",
        "scene_grid_to_world_sha256",
        "source_provenance_sha256",
        "receipt_sha256",
    ):
        digest = receipt[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ThreeDFrontAdapterError(
                "adapter_receipt_sha_invalid", f"{name} invalid"
            )
    if receipt["cam2world_sha256"] != receipt["scene_grid_to_world_sha256"]:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_frame_mismatch",
            "high-resolution scene grid is not the selected camera frame",
        )
    if (
        expected_raw_depth_sha256 is not None
        and receipt["raw_depth_artifact_sha256"] != expected_raw_depth_sha256
    ):
        raise ThreeDFrontAdapterError(
            "adapter_receipt_raw_sha_mismatch", "depth SHA mismatch"
        )
    if (
        expected_points_reference_sha256 is not None
        and receipt["points_reference_artifact_sha256"]
        != expected_points_reference_sha256
    ):
        raise ThreeDFrontAdapterError(
            "adapter_receipt_raw_sha_mismatch", "points SHA mismatch"
        )
    numeric_names = [
        name
        for name in _ADAPTER_RECEIPT_KEYS
        if name.startswith("points_reference_")
        and name.endswith(("_p50", "_p95", "_max"))
    ] + ["depth_discrimination_threshold"]
    if any(
        isinstance(receipt[name], bool)
        or not isinstance(receipt[name], (int, float))
        or not np.isfinite(receipt[name])
        or receipt[name] < 0.0
        for name in numeric_names
    ):
        raise ThreeDFrontAdapterError(
            "adapter_receipt_metric_invalid", "metric is non-finite or negative"
        )
    if receipt["points_reference_match_count"] < 32:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_metric_invalid", "match count is below 32"
        )
    if receipt["points_reference_pixel_residual_max"] > 1e-4:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_metric_invalid", "pixel residual exceeds threshold"
        )
    if receipt["points_reference_planar_error_max"] > 1e-6:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_metric_invalid", "planar error exceeds threshold"
        )
    count_names = (
        "points_reference_candidate_count",
        "points_reference_match_count",
        "points_reference_rejected_count",
        "dense_valid_point_count",
        "dense_target_point_count",
    )
    for name in count_names:
        if (
            isinstance(receipt[name], bool)
            or not isinstance(receipt[name], int)
            or receipt[name] < 0
        ):
            raise ThreeDFrontAdapterError(
                "adapter_receipt_count_invalid", f"{name} invalid"
            )
    if receipt["points_reference_candidate_count"] != (
        receipt["points_reference_match_count"]
        + receipt["points_reference_rejected_count"]
    ):
        raise ThreeDFrontAdapterError(
            "adapter_receipt_count_invalid", "reference counts do not partition"
        )
    rejection_counts = receipt["points_reference_rejection_counts"]
    allowed_rejections = {
        "behind_camera",
        "outside_image",
        "pixel_center_residual",
        "instance_mismatch",
        "invalid_depth",
    }
    if (
        not isinstance(rejection_counts, Mapping)
        or not set(rejection_counts).issubset(allowed_rejections)
        or any(
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
            for count in rejection_counts.values()
        )
        or sum(rejection_counts.values())
        != receipt["points_reference_rejected_count"]
    ):
        raise ThreeDFrontAdapterError(
            "adapter_receipt_count_invalid", "rejection counts are inconsistent"
        )
    if receipt["dense_target_point_count"] > receipt["dense_valid_point_count"]:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_count_invalid", "target count exceeds dense count"
        )
    for prefix in (
        "points_reference_planar_error",
        "points_reference_ray_range_error",
    ):
        if not (
            receipt[f"{prefix}_p50"]
            <= receipt[f"{prefix}_p95"]
            <= receipt[f"{prefix}_max"]
        ):
            raise ThreeDFrontAdapterError(
                "adapter_receipt_metric_invalid", f"{prefix} quantiles are unordered"
            )
    expected_discrimination = max(
        1e-3, 100.0 * receipt["points_reference_planar_error_max"]
    )
    if (
        receipt["depth_discrimination_threshold"] != expected_discrimination
        or receipt["points_reference_ray_range_error_p50"]
        <= expected_discrimination
    ):
        raise ThreeDFrontAdapterError(
            "adapter_receipt_metric_invalid", "depth discrimination rule failed"
        )
    raw_artifacts = receipt["raw_artifacts"]
    if not isinstance(raw_artifacts, Mapping) or not raw_artifacts:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_artifact_invalid", "raw artifact table is empty"
        )
    depth_join = 0
    points_join = 0
    for relative, descriptor in raw_artifacts.items():
        if (
            not isinstance(relative, str)
            or not relative
            or not isinstance(descriptor, Mapping)
            or set(descriptor) != {"path", "sha256", "size_bytes"}
            or not isinstance(descriptor["path"], str)
            or not descriptor["path"]
            or isinstance(descriptor["size_bytes"], bool)
            or not isinstance(descriptor["size_bytes"], int)
            or descriptor["size_bytes"] < 1
        ):
            raise ThreeDFrontAdapterError(
                "adapter_receipt_artifact_invalid", f"invalid artifact {relative}"
            )
        digest = descriptor["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ThreeDFrontAdapterError(
                "adapter_receipt_artifact_invalid", f"invalid SHA {relative}"
            )
        if relative == f"scene/depth_{receipt['view_index']:04d}.exr":
            depth_join += int(digest == receipt["raw_depth_artifact_sha256"])
        if relative == "points.npz":
            points_join += int(
                digest == receipt["points_reference_artifact_sha256"]
            )
    if depth_join != 1 or points_join != 1:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_artifact_invalid", "depth/points raw SHA join failed"
        )
    unsigned = dict(receipt)
    declared_hash = unsigned.pop("receipt_sha256")
    if canonical_json_sha256(unsigned) != declared_hash:
        raise ThreeDFrontAdapterError(
            "adapter_receipt_self_hash_mismatch", "receipt self-hash mismatch"
        )
    return receipt


def load_3dfront_development_pair(
    *,
    dataset_root: str | Path,
    room_id: str,
    target_object: str,
    view_index: int,
) -> ThreeDFrontAdapterResult:
    """Load and verify one non-evaluation object/view pair from dataset_v1."""
    root = Path(dataset_root).expanduser().resolve()
    if root.name != "dataset_v1" or not root.is_dir() or root.is_symlink():
        raise ThreeDFrontAdapterError(
            "dataset_root_invalid", "dataset root must be the real dataset_v1 directory"
        )
    room_parts = Path(room_id).parts
    if len(room_parts) != 2 or any(part in {"", ".", ".."} for part in room_parts):
        raise ThreeDFrontAdapterError(
            "room_id_invalid", "room_id must be <scene-uuid>/<Room-id>"
        )
    room = root_confined_path(root, room_id)
    if room.is_symlink() or not room.is_dir():
        raise ThreeDFrontAdapterError("room_missing", f"room not found: {room_id}")
    split_artifacts = _validate_split_and_exclusions(
        dataset_root=root,
        room_id=room_id,
        target_object=target_object,
    )

    raw_artifacts: dict[str, dict[str, Any]] = {}

    def read(relative_to_room: str) -> tuple[bytes, str]:
        _, payload, digest = _snapshot(room, relative_to_room)
        raw_artifacts[relative_to_room] = {
            "path": f"{room_id}/{relative_to_room}",
            "sha256": digest,
            "size_bytes": len(payload),
        }
        return payload, digest

    cameras_payload, cameras_sha = read("cameras.json")
    done_payload, _ = read("done.json")
    cameras = _decode_json(cameras_payload, label="cameras.json")
    done = _decode_json(done_payload, label="done.json")
    resolution, intrinsics, cam2world, object_names = _validate_camera(
        cameras, view_index=view_index
    )
    if done.get("objects") != list(object_names) or done.get("views") != 8:
        raise ThreeDFrontAdapterError(
            "done_camera_mapping_mismatch", "done.json and cameras.json disagree"
        )
    if target_object not in object_names:
        raise ThreeDFrontAdapterError(
            "target_object_missing", f"target not rendered: {target_object}"
        )
    target_index = object_names.index(target_object)
    target_instance_label = target_index + 1

    scene_rgba_payload, scene_rgba_sha = read(f"scene/rgb_{view_index:04d}.webp")
    depth_payload, depth_sha = read(f"scene/depth_{view_index:04d}.exr")
    instance_payload, instance_sha = read(f"scene/instance_{view_index:04d}.png")
    points_payload, points_sha = read("points.npz")
    scene_rgba = _decode_rgba(scene_rgba_payload, label="scene RGB")
    if scene_rgba.shape[:2] != resolution:
        raise ThreeDFrontAdapterError(
            "image_resolution_mismatch", "scene RGB resolution changed"
        )
    depth, depth_valid = _decode_exr_snapshot(
        depth_payload, resolution=resolution
    )
    instance = _decode_instance(instance_payload, resolution=resolution)
    if int(instance.max()) > len(object_names):
        raise ThreeDFrontAdapterError(
            "instance_label_out_of_range", "instance map references unknown object"
        )
    if ((instance > 0) & ~depth_valid).any():
        raise ThreeDFrontAdapterError(
            "instance_without_valid_depth", "object pixel lacks valid scene depth"
        )
    points_reference = _decode_points_reference(
        points_payload, objects_rendered=object_names
    )
    reference = _reference_depth_gate(
        points=points_reference,
        target_index=target_index,
        view_index=view_index,
        intrinsics=intrinsics,
        cam2world=cam2world,
        depth_image=depth,
        depth_valid=depth_valid,
        instance_map=instance,
    )

    amodal_rgb: list[np.ndarray] = []
    amodal_rgba: list[np.ndarray] = []
    amodal_masks: list[np.ndarray] = []
    meshes: list[DecodedWorldMesh] = []
    mask_sha_by_object: dict[str, str] = {}
    for instance_id, object_name in enumerate(object_names, start=1):
        rgba_payload, rgba_sha = read(
            f"objects/{object_name}/rgb_{view_index:04d}.webp"
        )
        rgba = _decode_rgba(rgba_payload, label=f"amodal/{object_name}")
        if rgba.shape[:2] != resolution:
            raise ThreeDFrontAdapterError(
                "image_resolution_mismatch", f"amodal resolution: {object_name}"
            )
        mask = np.ascontiguousarray(rgba[..., 3] > 127)
        if not mask.any():
            raise ThreeDFrontAdapterError(
                "empty_amodal_mask", f"empty amodal target: {object_name}"
            )
        amodal_rgb.append(np.ascontiguousarray(rgba[..., :3]))
        amodal_rgba.append(rgba)
        amodal_masks.append(mask)
        mask_sha_by_object[object_name] = _array_sha256(mask)
        mesh_payload, mesh_sha = read(f"objects/{object_name}/mesh.glb")
        mesh_reference = ArtifactReference(
            path=f"{room_id}/objects/{object_name}/mesh.glb",
            sha256=mesh_sha,
        )
        meshes.append(
            _decode_mesh(
                mesh_payload,
                instance_id=instance_id,
                object_name=object_name,
                artifact=mesh_reference,
            )
        )

    rows, columns = np.nonzero(depth_valid & (instance > 0))
    dense_depth = depth[rows, columns]
    dense_world = _unproject_pixels(
        rows=rows,
        columns=columns,
        depth=dense_depth,
        intrinsics=intrinsics,
        cam2world=cam2world,
    )
    dense_pixels = np.stack([columns + 0.5, rows + 0.5], axis=1).astype(np.float64)
    dense_labels = instance[rows, columns].astype(np.int64)
    dense_ids = (rows.astype(np.int64) * resolution[1] + columns).astype(np.int64)
    if len(np.unique(dense_ids)) != len(dense_ids):
        raise RuntimeError("flattened pixel stable IDs collided")

    identity = np.eye(4, dtype=np.float64)
    point_source_sha = hashlib.sha256(
        canonical_json_bytes(
            {"scene_depth_sha256": depth_sha, "instance_sha256": instance_sha}
        )
    ).hexdigest()
    amodal_artifacts = []
    mesh_artifacts = []
    for instance_id, (object_name, mesh) in enumerate(
        zip(object_names, meshes), start=1
    ):
        amodal_relative = f"objects/{object_name}/rgb_{view_index:04d}.webp"
        amodal_artifacts.append(
            {
                "instance_id": instance_id,
                "rgb": {
                    "uri": f"synthetic://3dfront/{room_id}/{amodal_relative}",
                    "sha256": raw_artifacts[amodal_relative]["sha256"],
                },
                "mask": {
                    "uri": f"synthetic://3dfront-derived-mask/{room_id}/{object_name}/{view_index}",
                    "sha256": mask_sha_by_object[object_name],
                },
            }
        )
        mesh_artifacts.append(
            {
                "instance_id": instance_id,
                "mesh": {
                    "uri": f"synthetic://3dfront/{mesh.artifact.path}",
                    "sha256": mesh.artifact.sha256,
                },
                "object_to_world": {
                    "uri": f"synthetic://3dfront-identity-transform/{room_id}/{object_name}",
                    "sha256": _array_sha256(identity),
                },
                "semantic_role": "object",
                "included_in_scene_bounds": True,
            }
        )
    provenance = {
        "schema_version": ADAPTIVE_SCENE_SOURCE_PROVENANCE_SCHEMA,
        "source_artifact_profile": DEVELOPMENT_SOURCE_ARTIFACT_PROFILE,
        "camera_artifact": {
            "uri": f"synthetic://3dfront/{room_id}/cameras.json",
            "sha256": cameras_sha,
        },
        "camera_convention": CAMERA_CONVENTION,
        "distortion_model": "none-undistorted-v1",
        "distortion_artifact": {
            "uri": "synthetic://3dfront/distortion/none",
            "sha256": _sha256(b"none-undistorted-v1"),
        },
        "point_artifact": {
            "uri": f"synthetic://3dfront-derived-dense-points/{room_id}/{view_index}",
            "sha256": point_source_sha,
        },
        "point_provider_identity": (
            "3dfront-scene-depth-planar-z-dense-unprojection-v1"
        ),
        "point_frame": "world",
        "point_unit_to_world_scale": 1.0,
        "points_to_world_sha256": _array_sha256(identity),
        "scene_normalization_artifact": {
            "uri": (
                f"synthetic://3dfront-selected-camera-frame/"
                f"{room_id}/{view_index}"
            ),
            "sha256": _array_sha256(cam2world),
        },
        "scene_bounds_membership_policy": "objects-rendered-all-included-v1",
        "supplied_scene_rgb_artifact": {
            "uri": f"synthetic://3dfront/{room_id}/scene/rgb_{view_index:04d}.webp",
            "sha256": scene_rgba_sha,
        },
        "amodal_artifacts": amodal_artifacts,
        "mesh_artifacts": mesh_artifacts,
    }
    target_mesh = meshes[target_index]
    source = AdaptiveSceneSource(
        scene_id=room_id,
        view_id=f"view-{view_index:04d}",
        target_instance_id=target_instance_label,
        instance_ids=np.arange(1, len(object_names) + 1, dtype=np.int64),
        per_object_amodal_rgb8=np.ascontiguousarray(np.stack(amodal_rgb)),
        per_object_amodal_mask=np.ascontiguousarray(np.stack(amodal_masks)),
        intrinsics_source=intrinsics,
        cam2world=cam2world,
        scene_grid_to_world=np.ascontiguousarray(cam2world.copy()),
        visible_points_xyz=np.ascontiguousarray(dense_world),
        points_to_world=identity,
        visible_point_instance_id=np.ascontiguousarray(dense_labels),
        source_pixel_uv=np.ascontiguousarray(dense_pixels),
        provider_valid_mask=np.ones(len(dense_world), dtype=np.bool_),
        stable_point_id=np.ascontiguousarray(dense_ids),
        source_provenance=provenance,
        supplied_scene_rgb8=np.ascontiguousarray(scene_rgba[..., :3]),
        zbuffer_winner_provenance=np.ones(len(dense_world), dtype=np.bool_),
        target_mesh_vertices_world=target_mesh.vertices_world,
        inference_matched=True,
    )

    for name, (absolute, payload, digest) in split_artifacts.items():
        raw_artifacts[f"external/{name}"] = {
            "path": absolute,
            "sha256": digest,
            "size_bytes": len(payload),
        }
    receipt: dict[str, Any] = {
        "schema_version": THREE_D_FRONT_ADAPTER_RECEIPT_SCHEMA,
        "dataset_id": "3dfront-rendering-dataset-v1",
        "room_id": room_id,
        "target_object": target_object,
        "target_instance_label": target_instance_label,
        "view_index": view_index,
        "development_only": True,
        "runnable": False,
        "raw_artifacts": dict(sorted(raw_artifacts.items())),
        "raw_depth_artifact_sha256": depth_sha,
        "raw_depth_decoder": RAW_DEPTH_DECODER,
        "raw_depth_convention": RAW_DEPTH_CONVENTION,
        "raw_depth_unit": RAW_DEPTH_UNIT,
        "canonical_output_depth_convention": RAW_DEPTH_CONVENTION,
        "depth_conversion": DEPTH_CONVERSION,
        "background_value": BACKGROUND_VALUE,
        "validity_rule": VALIDITY_RULE,
        "pixel_center_convention": PIXEL_CENTER_CONVENTION,
        "camera_convention": CAMERA_CONVENTION,
        "conditioning_frame_policy": CONDITIONING_FRAME_POLICY,
        "scene_grid_to_world_policy": SCENE_GRID_TO_WORLD_POLICY,
        "cam2world_sha256": _array_sha256(cam2world),
        "scene_grid_to_world_sha256": _array_sha256(cam2world),
        "world_convention": str(cameras.get("world_convention")),
        "mesh_axis_policy": MESH_AXIS_POLICY,
        "points_npz_allow_pickle": False,
        "points_reference_artifact_sha256": points_sha,
        "points_reference_candidate_count": reference["candidate_count"],
        "points_reference_match_count": reference["matched_count"],
        "points_reference_rejected_count": reference["rejected_count"],
        "points_reference_rejection_counts": reference["rejection_counts"],
        "points_reference_pixel_residual_max": reference["pixel_residual"]["max"],
        "points_reference_planar_error_p50": reference["planar_error"]["p50"],
        "points_reference_planar_error_p95": reference["planar_error"]["p95"],
        "points_reference_planar_error_max": reference["planar_error"]["max"],
        "points_reference_ray_range_error_p50": reference["ray_range_error"]["p50"],
        "points_reference_ray_range_error_p95": reference["ray_range_error"]["p95"],
        "points_reference_ray_range_error_max": reference["ray_range_error"]["max"],
        "depth_discrimination_rule": DEPTH_DISCRIMINATION_RULE,
        "depth_discrimination_threshold": reference["discrimination_threshold"],
        "depth_discrimination_passed": reference["discrimination_passed"],
        "dense_valid_point_count": int(len(dense_world)),
        "dense_target_point_count": int((dense_labels == target_instance_label).sum()),
        "instance_mapping": [
            {"instance_label": index + 1, "object": name}
            for index, name in enumerate(object_names)
        ],
        "source_provenance_sha256": canonical_json_sha256(provenance),
    }
    receipt["receipt_sha256"] = canonical_json_sha256(receipt)
    validated_receipt = validate_adapter_receipt(
        receipt,
        expected_raw_depth_sha256=depth_sha,
        expected_points_reference_sha256=points_sha,
    )
    containment = TargetContainmentInput(
        vertices_object=target_mesh.vertices_world,
        faces=target_mesh.faces,
        object_to_world=identity,
        source_mesh_artifact=target_mesh.artifact,
        decoder_identity=target_mesh.decoder_identity,
    )
    return ThreeDFrontAdapterResult(
        source=source,
        target_containment_input=containment,
        context_meshes=tuple(
            mesh for mesh in meshes if mesh.instance_id != target_instance_label
        ),
        target_mesh=target_mesh,
        scene_rgba8=scene_rgba,
        target_amodal_rgba8=amodal_rgba[target_index],
        scene_depth_planar=depth,
        scene_depth_valid_mask=depth_valid,
        instance_map=instance,
        adapter_receipt=validated_receipt,
    )


__all__ = [
    "BACKGROUND_VALUE",
    "CAMERA_CONVENTION",
    "DEPTH_CONVERSION",
    "DEPTH_DISCRIMINATION_RULE",
    "MESH_AXIS_POLICY",
    "PIXEL_CENTER_CONVENTION",
    "RAW_DEPTH_CONVENTION",
    "RAW_DEPTH_DECODER",
    "RAW_DEPTH_UNIT",
    "THREE_D_FRONT_ADAPTER_RECEIPT_SCHEMA",
    "DecodedWorldMesh",
    "ThreeDFrontAdapterError",
    "ThreeDFrontAdapterResult",
    "load_3dfront_development_pair",
    "validate_adapter_receipt",
]
