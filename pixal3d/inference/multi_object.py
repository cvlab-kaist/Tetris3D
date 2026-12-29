"""GPU-independent contracts and composition helpers for multi-object scenes."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import trimesh

from .atomic_io import read_stable_regular_file
from .output import colored_point_ply_bytes


MULTI_OBJECT_REQUEST_SCHEMA = "live-spatial-multi-object-file-request-v1"
INDEPENDENT_CONTEXT_POLICY = "independent_v1"
REFERENCE_NON_TARGET_CONTEXT_POLICY = "reference_non_target_preoccupied_v1"
COMPOSITION_SCHEMA = "live-spatial-multi-object-composition-v1"

_ARTIFACT_STEM = re.compile(r"[^A-Za-z0-9._-]+")
_PALETTE = np.asarray(
    [
        [230, 57, 70],
        [50, 130, 255],
        [46, 190, 100],
        [255, 165, 35],
        [165, 80, 230],
        [0, 185, 190],
        [245, 90, 170],
        [145, 120, 70],
    ],
    dtype=np.uint8,
)


class MultiObjectInferenceError(ValueError):
    """Stable fail-closed error for malformed scene requests/compositions."""


def _require_relative_path(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MultiObjectInferenceError(f"{label} must be a non-empty path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise MultiObjectInferenceError(f"{label} must stay under input_root")
    return path.as_posix()


def _require_non_negative_int(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MultiObjectInferenceError(f"{label} must be a non-negative integer")
    return int(value)


def object_artifact_key(index: int, object_id: str) -> str:
    """Return an order-stable, collision-resistant, path-safe object key."""
    stem = _ARTIFACT_STEM.sub("-", object_id).strip("-._")[:72] or "object"
    digest = hashlib.sha256(object_id.encode("utf-8")).hexdigest()[:10]
    return f"{index:03d}_{stem}_{digest}"


@dataclass(frozen=True)
class MultiObjectTarget:
    """One target object sharing the parent scene/camera/depth payload."""

    object_id: str
    artifact_key: str
    target_amodal_rgba: str
    target_instance_label: int
    seed: int | None
    reference_mesh: str | None


@dataclass(frozen=True)
class MultiObjectFileRequest:
    """Validated common-scene file request with ordered object targets."""

    input_root: Path
    scene_rgb: str
    depth: str
    camera_json: str
    view_index: int
    instance_map: str
    context_policy: str
    objects: tuple[MultiObjectTarget, ...]
    metadata: Mapping[str, object]
    source_path: Path
    source_sha256: str
    source_bytes: bytes

    def seed_for(self, index: int, *, seed_base: int) -> int:
        target = self.objects[index]
        return target.seed if target.seed is not None else seed_base + index


def load_multi_object_file_request(path: str | Path) -> MultiObjectFileRequest:
    """Stable-read and strictly validate one multi-object request JSON."""
    source = Path(path).expanduser().resolve(strict=True)
    snapshot = read_stable_regular_file(source)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MultiObjectInferenceError("request is not UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise MultiObjectInferenceError("request root must be an object")
    required = {
        "schema_version",
        "input_root",
        "scene_rgb",
        "depth",
        "camera_json",
        "view_index",
        "instance_map",
        "context_policy",
        "objects",
    }
    optional = {"metadata"}
    missing = required - set(value)
    unexpected = set(value) - required - optional
    if missing or unexpected:
        raise MultiObjectInferenceError(
            f"request keys mismatch: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    if value["schema_version"] != MULTI_OBJECT_REQUEST_SCHEMA:
        raise MultiObjectInferenceError("request schema_version mismatch")
    supported_context_policies = {
        INDEPENDENT_CONTEXT_POLICY,
        REFERENCE_NON_TARGET_CONTEXT_POLICY,
    }
    if value["context_policy"] not in supported_context_policies:
        raise MultiObjectInferenceError(
            "unsupported context_policy; expected independent_v1 or "
            "reference_non_target_preoccupied_v1"
        )
    input_root_value = value["input_root"]
    if not isinstance(input_root_value, str) or not input_root_value:
        raise MultiObjectInferenceError("input_root must be a non-empty string")
    input_root = Path(input_root_value).expanduser().resolve(strict=True)
    if not input_root.is_dir():
        raise MultiObjectInferenceError("input_root must be a directory")
    view_index = _require_non_negative_int(value["view_index"], label="view_index")
    metadata = value.get("metadata", {})
    if not isinstance(metadata, dict):
        raise MultiObjectInferenceError("metadata must be an object")
    rows = value["objects"]
    if not isinstance(rows, list) or not 2 <= len(rows) <= 64:
        raise MultiObjectInferenceError("objects must contain 2..64 targets")

    targets = []
    object_ids: set[str] = set()
    instance_labels: set[int] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise MultiObjectInferenceError(f"objects[{index}] must be an object")
        required_object = {
            "object_id",
            "target_amodal_rgba",
            "target_instance_label",
        }
        optional_object = {"seed", "reference_mesh"}
        missing_object = required_object - set(row)
        unexpected_object = set(row) - required_object - optional_object
        if missing_object or unexpected_object:
            raise MultiObjectInferenceError(
                f"objects[{index}] keys mismatch: missing={sorted(missing_object)}, "
                f"unexpected={sorted(unexpected_object)}"
            )
        object_id = row["object_id"]
        if not isinstance(object_id, str) or not object_id.strip():
            raise MultiObjectInferenceError(f"objects[{index}].object_id is empty")
        if object_id in object_ids:
            raise MultiObjectInferenceError(f"duplicate object_id: {object_id}")
        label = _require_non_negative_int(
            row["target_instance_label"],
            label=f"objects[{index}].target_instance_label",
        )
        if not 1 <= label <= 255:
            raise MultiObjectInferenceError("instance labels must be in [1,255]")
        if label in instance_labels:
            raise MultiObjectInferenceError(f"duplicate instance label: {label}")
        seed_value = row.get("seed")
        seed = (
            None
            if seed_value is None
            else _require_non_negative_int(seed_value, label=f"objects[{index}].seed")
        )
        reference_value = row.get("reference_mesh")
        reference = (
            None
            if reference_value is None
            else _require_relative_path(
                reference_value, label=f"objects[{index}].reference_mesh"
            )
        )
        targets.append(
            MultiObjectTarget(
                object_id=object_id,
                artifact_key=object_artifact_key(index, object_id),
                target_amodal_rgba=_require_relative_path(
                    row["target_amodal_rgba"],
                    label=f"objects[{index}].target_amodal_rgba",
                ),
                target_instance_label=label,
                seed=seed,
                reference_mesh=reference,
            )
        )
        object_ids.add(object_id)
        instance_labels.add(label)
    if value["context_policy"] == REFERENCE_NON_TARGET_CONTEXT_POLICY and any(
        target.reference_mesh is None for target in targets
    ):
        raise MultiObjectInferenceError(
            "reference_non_target_preoccupied_v1 requires reference_mesh "
            "for every object"
        )
    return MultiObjectFileRequest(
        input_root=input_root,
        scene_rgb=_require_relative_path(value["scene_rgb"], label="scene_rgb"),
        depth=_require_relative_path(value["depth"], label="depth"),
        camera_json=_require_relative_path(value["camera_json"], label="camera_json"),
        view_index=view_index,
        instance_map=_require_relative_path(
            value["instance_map"], label="instance_map"
        ),
        context_policy=value["context_policy"],
        objects=tuple(targets),
        metadata=dict(metadata),
        source_path=source,
        source_sha256=snapshot.sha256,
        source_bytes=snapshot.payload,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scene_summary(scene: trimesh.Scene) -> dict[str, object]:
    if not scene.geometry:
        raise MultiObjectInferenceError("GLB scene has no geometry")
    bounds = np.asarray(scene.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise MultiObjectInferenceError("GLB scene bounds are invalid")
    return {
        "geometry_count": len(scene.geometry),
        "vertex_count": sum(len(geometry.vertices) for geometry in scene.geometry.values()),
        "face_count": sum(len(geometry.faces) for geometry in scene.geometry.values()),
        "bounds_world": bounds.tolist(),
    }


def compose_glb_scenes(
    sources: Sequence[tuple[str, Path]],
    destination: str | Path,
) -> dict[str, object]:
    """Merge world-frame GLB scenes while preserving each full node transform."""
    if len(sources) < 2:
        raise MultiObjectInferenceError("composition requires at least two GLBs")
    output = Path(destination)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    composite = trimesh.Scene(base_frame="world")
    source_audits = []
    for source_index, (object_id, path_value) in enumerate(sources):
        path = Path(path_value).resolve(strict=True)
        source_scene = trimesh.load(path, force="scene", process=False)
        source_summary = _scene_summary(source_scene)
        source_audits.append(
            {
                "object_id": object_id,
                "path": str(path),
                "sha256": _sha256_file(path),
                **source_summary,
            }
        )
        for node_index, node_name in enumerate(sorted(source_scene.graph.nodes_geometry)):
            transform, geometry_name = source_scene.graph[node_name]
            geometry = source_scene.geometry[geometry_name].copy()
            unique = f"object-{source_index:03d}-node-{node_index:03d}"
            composite.add_geometry(
                geometry,
                node_name=unique,
                geom_name=unique,
                transform=np.asarray(transform, dtype=np.float64),
            )
    composite.export(file_obj=str(output), file_type="glb")
    if not output.is_file() or output.is_symlink():
        raise MultiObjectInferenceError("trimesh did not write a regular GLB")
    replay = trimesh.load(output, force="scene", process=False)
    replay_summary = _scene_summary(replay)
    return {
        "schema_version": COMPOSITION_SCHEMA,
        "coordinate_frame": "shared scene world; source node transforms preserved",
        "sources": source_audits,
        "output_sha256": _sha256_file(output),
        "output_size_bytes": output.stat().st_size,
        "output": replay_summary,
    }


def colored_object_r32_ply(
    rows: Sequence[tuple[str, np.ndarray]],
) -> tuple[bytes, dict[str, object]]:
    """Encode object-separated world R32 points plus a stable color legend."""
    if len(rows) < 2:
        raise MultiObjectInferenceError("combined R32 PLY needs multiple objects")
    points = []
    colors = []
    legend = []
    for index, (object_id, values) in enumerate(rows):
        xyz = np.asarray(values, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise MultiObjectInferenceError("world R32 points must be finite [N,3]")
        color = _PALETTE[index % len(_PALETTE)]
        points.append(xyz)
        colors.append(np.broadcast_to(color, xyz.shape).copy())
        legend.append(
            {
                "object_id": object_id,
                "rgb": color.tolist(),
                "point_count": int(len(xyz)),
            }
        )
    return (
        colored_point_ply_bytes(np.concatenate(points), np.concatenate(colors)),
        {
            "schema_version": "multi-object-world-r32-legend-v1",
            "coordinate_frame": "scene world",
            "objects": legend,
        },
    )


__all__ = [
    "COMPOSITION_SCHEMA",
    "INDEPENDENT_CONTEXT_POLICY",
    "REFERENCE_NON_TARGET_CONTEXT_POLICY",
    "MULTI_OBJECT_REQUEST_SCHEMA",
    "MultiObjectFileRequest",
    "MultiObjectInferenceError",
    "MultiObjectTarget",
    "colored_object_r32_ply",
    "compose_glb_scenes",
    "load_multi_object_file_request",
    "object_artifact_key",
]
