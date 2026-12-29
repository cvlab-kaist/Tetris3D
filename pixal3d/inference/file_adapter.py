"""Root-confined file adapter for the raw live inference contract."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image

from .atomic_io import StableFileSnapshot, read_stable_regular_file

from .contracts import (
    PRODUCER_IDENTITY_SCHEMA,
    DepthCameraSemantics,
    ProducerIdentity,
    SceneSpatialControlRequest,
    canonical_array_sha256,
    canonical_json_bytes,
    create_content_bound_request,
)
from .runtime_identity import current_decoder_runtime_identity


@dataclass(frozen=True)
class FileInputBundle:
    """Decoded values plus immutable encoded/decoded provenance."""

    scene_rgb: np.ndarray
    target_amodal_rgba: np.ndarray
    target_visible_depth: np.ndarray
    K: np.ndarray
    cam2world: np.ndarray
    semantics: DepthCameraSemantics
    manifest: dict[str, object]
    manifest_bytes: bytes
    manifest_sha256: str


def _confined(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("input paths must be root-relative without traversal")
    resolved = (root / candidate).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("input symlink escapes the trusted root")
    if not resolved.is_file():
        raise ValueError("input artifact must be a regular file")
    return resolved


def _artifact(
    path: Path,
    root: Path,
    role: str,
    snapshot: StableFileSnapshot,
) -> dict[str, object]:
    """Describe the exact encoded snapshot that was also decoded below."""
    return {
        "semantic_role": role,
        "path": path.relative_to(root).as_posix(),
        "size_bytes": snapshot.size_bytes,
        "sha256": snapshot.sha256,
    }


def _image_decoder_runtime() -> dict[str, str]:
    runtime = current_decoder_runtime_identity()
    return {"pillow": runtime["pillow"], "libwebp": runtime["libwebp"]}


def _array_decoder_runtime() -> dict[str, str]:
    runtime = current_decoder_runtime_identity()
    return {"numpy": runtime["numpy"], "openexr": runtime["openexr"]}


def _decode_scene_rgb(payload: bytes) -> tuple[np.ndarray, dict[str, object]]:
    with Image.open(io.BytesIO(payload)) as image:
        encoded_format = image.format
        source_mode = image.mode
        value = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    if value.shape != (768, 768, 3):
        raise ValueError("scene RGB must decode to uint8 [768,768,3]")
    return np.ascontiguousarray(value), {
        "decoder": "PIL.Image.open-convert-RGB-v1",
        "encoded_format": encoded_format,
        "source_mode": source_mode,
        "runtime": _image_decoder_runtime(),
    }


def _decode_amodal_rgba(payload: bytes) -> tuple[np.ndarray, dict[str, object]]:
    with Image.open(io.BytesIO(payload)) as image:
        encoded_format = image.format
        source_mode = image.mode
        if image.mode != "RGBA":
            raise ValueError("target amodal image must carry an RGBA alpha channel")
        value = np.asarray(image, dtype=np.uint8).copy()
    if value.shape != (768, 768, 4):
        raise ValueError("amodal RGBA must decode to uint8 [768,768,4]")
    return np.ascontiguousarray(value), {
        "decoder": "PIL.Image.open-preserve-RGBA-v1",
        "encoded_format": encoded_format,
        "source_mode": source_mode,
        "runtime": _image_decoder_runtime(),
    }


def _decode_depth(
    payload: bytes,
    *,
    suffix: str,
) -> tuple[np.ndarray, dict[str, object]]:
    suffix = suffix.lower()
    if suffix == ".npy":
        value = np.load(io.BytesIO(payload), allow_pickle=False)
        decoder = "numpy.load-npy-allow_pickle_false-v1"
    elif suffix == ".npz":
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if set(archive.files) != {"target_visible_depth"}:
                raise ValueError(
                    "depth NPZ must contain only target_visible_depth"
                )
            value = np.asarray(archive["target_visible_depth"])
        decoder = "numpy.load-npz-target_visible_depth-v1"
    elif suffix == ".exr":
        try:
            import OpenEXR
        except ImportError as exc:
            raise RuntimeError("OpenEXR is required for EXR depth") from exc
        required = (
            "memfd_create",
            "MFD_ALLOW_SEALING",
        )
        if any(not hasattr(os, name) for name in required) or any(
            not hasattr(fcntl, name)
            for name in (
                "F_ADD_SEALS",
                "F_SEAL_GROW",
                "F_SEAL_SHRINK",
                "F_SEAL_WRITE",
                "F_SEAL_SEAL",
            )
        ):
            raise RuntimeError("sealed Linux memfd support is required for EXR depth")
        descriptor = os.memfd_create(
            "pixal3d-live-depth",
            flags=(
                getattr(os, "MFD_CLOEXEC", 0)
                | getattr(os, "MFD_ALLOW_SEALING")
            ),
        )
        try:
            offset = 0
            while offset < len(payload):
                offset += os.write(descriptor, payload[offset:])
            os.lseek(descriptor, 0, os.SEEK_SET)
            fcntl.fcntl(
                descriptor,
                fcntl.F_ADD_SEALS,
                fcntl.F_SEAL_GROW
                | fcntl.F_SEAL_SHRINK
                | fcntl.F_SEAL_WRITE
                | fcntl.F_SEAL_SEAL,
            )
            image = OpenEXR.File(f"/proc/self/fd/{descriptor}")
            rgb = np.asarray(image.channels()["RGB"].pixels).copy()
        finally:
            os.close(descriptor)
        if rgb.shape != (768, 768, 3) or rgb.dtype != np.float32:
            raise ValueError("EXR depth must be float32 RGB [768,768,3]")
        if not np.array_equal(rgb[..., 0], rgb[..., 1]) or not np.array_equal(
            rgb[..., 0], rgb[..., 2]
        ):
            raise ValueError("EXR depth RGB channels differ")
        value = rgb[..., 0]
        decoder = f"OpenEXR-{getattr(OpenEXR, '__version__', 'unknown')}-RGB-v1"
    else:
        raise ValueError("depth must be .npy, .npz, or .exr")
    if value.shape != (768, 768) or value.dtype != np.float32:
        raise ValueError("depth must decode to float32 [768,768]")
    return np.ascontiguousarray(value), {
        "decoder": decoder,
        "runtime": _array_decoder_runtime(),
    }


def _decode_instance(payload: bytes) -> tuple[np.ndarray, dict[str, object]]:
    with Image.open(io.BytesIO(payload)) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError("instance map must be grayscale PNG")
        value = np.asarray(image, dtype=np.uint8).copy()
    if value.shape != (768, 768):
        raise ValueError("instance map must be uint8 [768,768]")
    return np.ascontiguousarray(value), {
        "decoder": "PIL.Image.open-PNG-L-v1",
        "runtime": _image_decoder_runtime(),
    }


def load_file_input_bundle(
    *,
    input_root: str | Path,
    scene_rgb_path: str,
    target_amodal_rgba_path: str,
    target_visible_depth_path: str,
    camera_json_path: str,
    view_index: int,
    instance_map_path: str | None = None,
    target_instance_label: int | None = None,
    semantics: DepthCameraSemantics | None = None,
) -> FileInputBundle:
    """Decode exact files and optionally derive target-visible depth by label."""
    root = Path(input_root).expanduser().resolve(strict=True)
    paths = {
        "scene_rgb": _confined(root, scene_rgb_path),
        "target_amodal_rgba": _confined(root, target_amodal_rgba_path),
        "target_visible_depth": _confined(root, target_visible_depth_path),
        "camera": _confined(root, camera_json_path),
    }
    if (instance_map_path is None) != (target_instance_label is None):
        raise ValueError(
            "instance_map_path and target_instance_label must be supplied together"
        )
    if instance_map_path is not None:
        paths["instance_map"] = _confined(root, instance_map_path)

    snapshots = {
        role: read_stable_regular_file(path) for role, path in paths.items()
    }
    scene, scene_decoder = _decode_scene_rgb(snapshots["scene_rgb"].payload)
    rgba, amodal_decoder = _decode_amodal_rgba(
        snapshots["target_amodal_rgba"].payload
    )
    depth, depth_decoder = _decode_depth(
        snapshots["target_visible_depth"].payload,
        suffix=paths["target_visible_depth"].suffix,
    )
    instance_decoder = None
    if instance_map_path is not None:
        instance, instance_decoder = _decode_instance(
            snapshots["instance_map"].payload
        )
        valid = (
            (instance == int(target_instance_label))
            & np.isfinite(depth)
            & (depth > 0)
            & (rgba[..., 3] > 127)
        )
        depth = np.ascontiguousarray(
            np.where(valid, depth, np.float32(0.0)), dtype=np.float32
        )

    try:
        camera_payload = json.loads(snapshots["camera"].payload.decode("utf-8"))
        K = np.asarray(camera_payload["intrinsics_K"], dtype=np.float64)
        views = camera_payload["views"]
        if views[view_index].get("index", view_index) != view_index:
            raise ValueError("camera view index mismatch")
        cam2world = np.asarray(views[view_index]["cam2world"], dtype=np.float64)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("camera JSON does not match the 3D-FRONT camera schema") from exc
    K = np.ascontiguousarray(K, dtype=np.float64)
    cam2world = np.ascontiguousarray(cam2world, dtype=np.float64)

    artifacts = {
        role: _artifact(path, root, role, snapshots[role])
        for role, path in paths.items()
    }
    decoder_runtime = current_decoder_runtime_identity()
    decoders: dict[str, object] = {
        "scene_rgb": scene_decoder,
        "target_amodal_rgba": amodal_decoder,
        "target_visible_depth": depth_decoder,
        "camera": {
            "decoder": "json.loads-utf8-3dfront-camera-v1",
            "runtime": {"python": decoder_runtime["python"]},
        },
    }
    if instance_decoder is not None:
        decoders["instance_map"] = instance_decoder
    resolved_semantics = semantics or DepthCameraSemantics()
    manifest = {
        "schema_version": "live-spatial-file-input-manifest-v2",
        "input_root": str(root),
        "view_index": int(view_index),
        "target_instance_label": target_instance_label,
        "artifacts": artifacts,
        "decoders": decoders,
        "decoder_runtime": decoder_runtime,
        "depth_derivation": (
            "scene-depth-and-instance-and-amodal-alpha-v1"
            if instance_map_path is not None
            else "caller-supplied-target-visible-depth-v1"
        ),
        "depth_camera_semantics": {
            "schema_version": resolved_semantics.schema_version,
            "depth_scope": resolved_semantics.depth_scope,
            "depth_distance_mode": resolved_semantics.depth_distance_mode,
            "camera_convention": resolved_semantics.camera_convention,
            "depth_unit_identity": resolved_semantics.depth_unit_identity,
            "world_unit_identity": resolved_semantics.world_unit_identity,
            "depth_unit_to_world": resolved_semantics.depth_unit_to_world,
        },
        "decoded_array_sha256": {
            "scene_rgb": canonical_array_sha256(
                scene, dtype=np.uint8, shape=(768, 768, 3)
            ),
            "target_amodal_rgba": canonical_array_sha256(
                rgba, dtype=np.uint8, shape=(768, 768, 4)
            ),
            "target_visible_depth": canonical_array_sha256(
                depth, dtype=np.float32, shape=(768, 768)
            ),
            "K": canonical_array_sha256(K, dtype=np.float64, shape=(3, 3)),
            "cam2world": canonical_array_sha256(
                cam2world, dtype=np.float64, shape=(4, 4)
            ),
        },
    }
    payload = canonical_json_bytes(manifest) + b"\n"
    return FileInputBundle(
        scene_rgb=scene,
        target_amodal_rgba=rgba,
        target_visible_depth=depth,
        K=K,
        cam2world=cam2world,
        semantics=resolved_semantics,
        manifest=manifest,
        manifest_bytes=payload,
        manifest_sha256=hashlib.sha256(payload).hexdigest(),
    )


def request_from_file_bundle(
    bundle: FileInputBundle,
    *,
    published_manifest_path: str | Path,
    logical_run_id: str,
    producer_name: str = "pixal3d-live-file-adapter",
    revision: str = "v1",
    semantics: DepthCameraSemantics | None = None,
) -> SceneSpatialControlRequest:
    """Bind decoded arrays to the manifest that a transaction will publish."""
    resolved_semantics = semantics or bundle.semantics
    if resolved_semantics != bundle.semantics:
        raise ValueError("request semantics differ from the published input manifest")
    producer = ProducerIdentity(
        schema_version=PRODUCER_IDENTITY_SCHEMA,
        logical_run_id=logical_run_id,
        producer_name=producer_name,
        revision=revision,
        run_manifest_path=str(Path(published_manifest_path).absolute()),
        run_manifest_sha256=bundle.manifest_sha256,
    )
    return create_content_bound_request(
        scene_rgb=bundle.scene_rgb,
        target_amodal_rgba=bundle.target_amodal_rgba,
        target_visible_depth=bundle.target_visible_depth,
        K=bundle.K,
        cam2world=bundle.cam2world,
        producer=producer,
        semantics=resolved_semantics,
    )


def publish_file_input_manifest(
    bundle: FileInputBundle,
    *,
    output_root: str | Path,
    family: str,
) -> Path:
    """Publish one immutable producer manifest before constructing a request.

    The producer gets its own manifest-last directory transaction.  Inference
    may subsequently fail without turning a nonexistent future output path into
    purported provenance; the small producer record remains independently
    hash-verifiable.
    """
    from .output import ArtifactTransaction

    transaction = ArtifactTransaction(
        output_root,
        family=family,
        estimated_write_bytes=4 * 1024 ** 2,
    )
    relative = "input_manifest.json"
    try:
        transaction.write_bytes(relative, bundle.manifest_bytes)
        output = transaction.commit(
            {
                "schema_version": "live-spatial-input-producer-output-v1",
                "complete": True,
                "input_manifest_sha256": bundle.manifest_sha256,
            }
        )
    except BaseException as exc:
        transaction.abort(exc)
        raise
    return output / relative


__all__ = [
    "FileInputBundle",
    "load_file_input_bundle",
    "publish_file_input_manifest",
    "request_from_file_bundle",
]
