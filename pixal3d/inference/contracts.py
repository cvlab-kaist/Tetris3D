"""Content-bound input contracts for live scene spatial control."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .atomic_io import StableFileReadError, read_stable_regular_file
from .runtime_identity import (
    RuntimeIdentityError,
    validate_decoder_runtime_identity,
)


REQUEST_SCHEMA = "live-scene-spatial-control-request-v1"
ARRAY_IDENTITY_SCHEMA = "canonical-array-identity-v1"
PRODUCER_IDENTITY_SCHEMA = "content-bound-producer-identity-v1"
DEPTH_SEMANTICS_SCHEMA = "target-visible-planar-depth-semantics-v1"
SPATIAL_INFERENCE_SPEC_SCHEMA = "scene-rayfill-adaptive-r16-spec-v1"

_ARRAY_SCHEMA = {
    "scene_rgb": (np.dtype(np.uint8), (768, 768, 3)),
    "target_amodal_rgba": (np.dtype(np.uint8), (768, 768, 4)),
    "target_visible_depth": (np.dtype(np.float32), (768, 768)),
    "K": (np.dtype(np.float64), (3, 3)),
    "cam2world": (np.dtype(np.float64), (4, 4)),
}


class SceneSpatialControlContractError(ValueError):
    """Stable fail-closed error for malformed live inference requests."""


def _read_content_bound_manifest(
    path_value: str,
    expected_sha256: str,
) -> tuple[dict[str, Any], bytes]:
    """Read one stable, regular, canonical manifest and verify its own bytes."""
    path = Path(path_value)
    if not path.is_absolute():
        raise SceneSpatialControlContractError(
            "producer manifest path must be absolute"
        )
    expected = _require_sha256(expected_sha256, label="run_manifest_sha256")
    try:
        snapshot = read_stable_regular_file(path)
    except StableFileReadError as exc:
        raise SceneSpatialControlContractError(
            f"producer manifest is not an existing regular file: {path}"
        ) from exc
    payload = snapshot.payload
    if snapshot.sha256 != expected:
        raise SceneSpatialControlContractError(
            "producer manifest content hash mismatch"
        )
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SceneSpatialControlContractError(
            "producer manifest is not canonical UTF-8 JSON"
        ) from exc
    if not isinstance(value, dict) or canonical_json_bytes(value) + b"\n" != payload:
        raise SceneSpatialControlContractError(
            "producer manifest bytes are not canonical JSON plus newline"
        )
    return value, payload


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _require_sha256(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise SceneSpatialControlContractError(
            f"{label} must be a lowercase SHA-256"
        )
    return value


def canonical_array(
    value: object,
    *,
    dtype: np.dtype,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Require an exact dtype/shape and return canonical little-endian bytes."""
    array = np.asarray(value)
    if array.dtype != dtype or tuple(array.shape) != shape:
        raise SceneSpatialControlContractError(
            f"array must be {dtype.name} {shape}; got {array.dtype} {array.shape}"
        )
    little = dtype.newbyteorder("<")
    return np.ascontiguousarray(array, dtype=little)


def canonical_array_sha256(
    value: object,
    *,
    dtype: np.dtype | str,
    shape: tuple[int, ...],
) -> str:
    array = canonical_array(value, dtype=np.dtype(dtype), shape=shape)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


@dataclass(frozen=True)
class CanonicalArrayIdentity:
    schema_version: str
    dtype: str
    shape: tuple[int, ...]
    canonical_sha256: str

    @classmethod
    def from_array(cls, name: str, value: object) -> "CanonicalArrayIdentity":
        if name not in _ARRAY_SCHEMA:
            raise SceneSpatialControlContractError(f"unknown payload: {name}")
        dtype, shape = _ARRAY_SCHEMA[name]
        digest = canonical_array_sha256(value, dtype=dtype, shape=shape)
        return cls(ARRAY_IDENTITY_SCHEMA, dtype.name, shape, digest)

    def validate(self, name: str, value: object) -> np.ndarray:
        if self.schema_version != ARRAY_IDENTITY_SCHEMA:
            raise SceneSpatialControlContractError(
                f"{name} array identity schema mismatch"
            )
        if name not in _ARRAY_SCHEMA:
            raise SceneSpatialControlContractError(f"unknown payload: {name}")
        dtype, shape = _ARRAY_SCHEMA[name]
        if self.dtype != dtype.name or tuple(self.shape) != shape:
            raise SceneSpatialControlContractError(
                f"{name} identity dtype/shape mismatch"
            )
        array = canonical_array(value, dtype=dtype, shape=shape)
        actual = hashlib.sha256(array.tobytes(order="C")).hexdigest()
        if actual != _require_sha256(
            self.canonical_sha256, label=f"{name}.canonical_sha256"
        ):
            raise SceneSpatialControlContractError(
                f"{name} canonical content hash mismatch"
            )
        return array

    def to_dict(self) -> dict[str, object]:
        value = dataclasses.asdict(self)
        value["shape"] = list(self.shape)
        return value


@dataclass(frozen=True)
class ProducerIdentity:
    schema_version: str
    logical_run_id: str
    producer_name: str
    revision: str
    run_manifest_path: str
    run_manifest_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != PRODUCER_IDENTITY_SCHEMA:
            raise SceneSpatialControlContractError("producer identity schema mismatch")
        for name in (
            "logical_run_id",
            "producer_name",
            "revision",
            "run_manifest_path",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise SceneSpatialControlContractError(f"{name} must be non-empty")
        _read_content_bound_manifest(
            self.run_manifest_path,
            self.run_manifest_sha256,
        )


@dataclass(frozen=True)
class DepthCameraSemantics:
    schema_version: str = DEPTH_SEMANTICS_SCHEMA
    depth_scope: str = "target_visible_only_v1"
    depth_distance_mode: str = "planar_camera_z_v1"
    camera_convention: str = "opengl_right_handed_forward_minus_z_v1"
    depth_unit_identity: str = "meter_v1"
    world_unit_identity: str = "meter_v1"
    depth_unit_to_world: float = 1.0

    def __post_init__(self) -> None:
        exact = {
            "schema_version": DEPTH_SEMANTICS_SCHEMA,
            "depth_scope": "target_visible_only_v1",
            "depth_distance_mode": "planar_camera_z_v1",
            "camera_convention": "opengl_right_handed_forward_minus_z_v1",
        }
        for name, expected in exact.items():
            if getattr(self, name) != expected:
                raise SceneSpatialControlContractError(
                    f"unsupported {name}: {getattr(self, name)!r}"
                )
        for name in ("depth_unit_identity", "world_unit_identity"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise SceneSpatialControlContractError(f"{name} must be concrete")
        scale = self.depth_unit_to_world
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (float, int))
            or not math.isfinite(float(scale))
            or float(scale) <= 0
        ):
            raise SceneSpatialControlContractError(
                "depth_unit_to_world must be finite and positive"
            )
        if (
            self.depth_unit_identity == self.world_unit_identity
            and np.float64(scale).tobytes() != np.float64(1.0).tobytes()
        ):
            raise SceneSpatialControlContractError(
                "equal depth/world units require bitwise float64 1.0 conversion"
            )


@dataclass(frozen=True)
class SpatialInferenceSpec:
    schema_version: str = SPATIAL_INFERENCE_SPEC_SCHEMA
    variant: str = "rayfill_depth_B"
    grid_resolution: int = 16
    depth_band_radius: int = 1
    use_rayfill: bool = True
    use_depth: bool = True
    use_occupancy: bool = False
    depth_feature_mode: str = "embedding"
    occlusion_null_capability: str = "none"
    occlusion_feature_mode: str = "off"

    def __post_init__(self) -> None:
        if self.schema_version != SPATIAL_INFERENCE_SPEC_SCHEMA:
            raise SceneSpatialControlContractError("inference spec schema mismatch")
        supported = {
            "rayfill_A": (False, False),
            "rayfill_depth_B": (True, False),
            "rayfill_depth_occupancy_O1": (True, True),
        }
        if self.variant not in supported:
            raise SceneSpatialControlContractError(
                "variant must be rayfill_A, rayfill_depth_B, or "
                "rayfill_depth_occupancy_O1"
            )
        if self.grid_resolution != 16 or self.depth_band_radius != 1:
            raise SceneSpatialControlContractError(
                "live inference is sealed to R16 and depth_band_radius=1"
            )
        expected_depth, expected_occupancy = supported[self.variant]
        if (
            self.use_rayfill is not True
            or self.use_depth is not expected_depth
            or self.use_occupancy is not expected_occupancy
            or self.depth_feature_mode != "embedding"
        ):
            raise SceneSpatialControlContractError(
                "variant topology differs from its sealed training contract"
            )
        if self.occlusion_null_capability not in {
            "none",
            "masked_null_mix_v2",
            "masked_null_mix_v3",
        }:
            raise SceneSpatialControlContractError(
                "unsupported occlusion-null checkpoint capability"
            )
        if self.occlusion_feature_mode not in {"off", "masked_null_mix"}:
            raise SceneSpatialControlContractError(
                "occlusion feature mode must be off or masked_null_mix"
            )
        if (
            self.occlusion_feature_mode == "masked_null_mix"
            and self.occlusion_null_capability
            not in {"masked_null_mix_v2", "masked_null_mix_v3"}
        ):
            raise SceneSpatialControlContractError(
                "masked_null_mix mode requires masked_null_mix_v2|v3 capability"
            )
        if (
            self.occlusion_feature_mode == "masked_null_mix"
            and not self.use_rayfill
        ):
            raise SceneSpatialControlContractError(
                "masked_null_mix mode requires rayfill"
            )

    def spatial_control_mapping(self) -> dict[str, object]:
        result = {
            "depth_band_radius": self.depth_band_radius,
            "depth_feature_mode": self.depth_feature_mode,
            "use_rayfill": self.use_rayfill,
            "use_depth": self.use_depth,
            "use_occupancy": self.use_occupancy,
        }
        if self.occlusion_null_capability != "none":
            result["occlusion_null_capability"] = (
                self.occlusion_null_capability
            )
            result["occlusion_feature_mode"] = self.occlusion_feature_mode
        return result


@dataclass(frozen=True)
class SceneSpatialControlRequest:
    schema_version: str
    scene_rgb: np.ndarray
    target_amodal_rgba: np.ndarray
    target_visible_depth: np.ndarray
    K: np.ndarray
    cam2world: np.ndarray
    array_identities: Mapping[str, CanonicalArrayIdentity]
    producer: ProducerIdentity
    semantics: DepthCameraSemantics

    def validated_arrays_and_manifest(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Validate numerical payloads and return their exact producer manifest."""
        if self.schema_version != REQUEST_SCHEMA:
            raise SceneSpatialControlContractError("request schema mismatch")
        expected = set(_ARRAY_SCHEMA)
        if set(self.array_identities) != expected:
            raise SceneSpatialControlContractError(
                "request array identity key set mismatch"
            )
        values = {
            "scene_rgb": self.scene_rgb,
            "target_amodal_rgba": self.target_amodal_rgba,
            "target_visible_depth": self.target_visible_depth,
            "K": self.K,
            "cam2world": self.cam2world,
        }
        arrays = {
            name: self.array_identities[name].validate(name, values[name])
            for name in _ARRAY_SCHEMA
        }
        manifest = _validate_producer_manifest_join(
            self.producer, self.semantics, arrays
        )
        return arrays, manifest

    def validated_arrays(self) -> dict[str, np.ndarray]:
        """Backward-compatible array-only view of the complete validation."""
        arrays, _ = self.validated_arrays_and_manifest()
        return arrays


def _validate_decoder_rows(
    decoders: object,
    artifact_names: set[str],
    decoder_runtime: Mapping[str, str],
) -> None:
    if not isinstance(decoders, Mapping) or set(decoders) != artifact_names:
        raise SceneSpatialControlContractError(
            "producer manifest decoder roles do not match artifacts"
        )
    camera = decoders.get("camera")
    if camera != {
        "decoder": "json.loads-utf8-3dfront-camera-v1",
        "runtime": {"python": decoder_runtime["python"]},
    }:
        raise SceneSpatialControlContractError(
            "producer manifest decoder mismatch: camera"
        )
    structured = {
        "scene_rgb": "PIL.Image.open-convert-RGB-v1",
        "target_amodal_rgba": "PIL.Image.open-preserve-RGBA-v1",
    }
    for role, expected in structured.items():
        row = decoders.get(role)
        if (
            not isinstance(row, Mapping)
            or row.get("decoder") != expected
            or not isinstance(row.get("encoded_format"), str)
            or not row.get("encoded_format")
            or not isinstance(row.get("source_mode"), str)
            or not row.get("source_mode")
            or row.get("runtime")
            != {
                "pillow": decoder_runtime["pillow"],
                "libwebp": decoder_runtime["libwebp"],
            }
            or set(row) != {"decoder", "encoded_format", "source_mode", "runtime"}
        ):
            raise SceneSpatialControlContractError(
                f"producer manifest decoder mismatch: {role}"
            )
    depth_row = decoders.get("target_visible_depth")
    if (
        not isinstance(depth_row, Mapping)
        or set(depth_row) != {"decoder", "runtime"}
        or depth_row.get("runtime")
        != {
            "numpy": decoder_runtime["numpy"],
            "openexr": decoder_runtime["openexr"],
        }
        or not isinstance(depth_row.get("decoder"), str)
        or not (
            depth_row["decoder"]
            in {
                "numpy.load-npy-allow_pickle_false-v1",
                "numpy.load-npz-target_visible_depth-v1",
            }
            or (
                depth_row["decoder"].startswith("OpenEXR-")
                and depth_row["decoder"].endswith("-RGB-v1")
            )
        )
    ):
        raise SceneSpatialControlContractError(
            "producer manifest decoder mismatch: target_visible_depth"
        )
    if "instance_map" in artifact_names:
        if decoders.get("instance_map") != {
            "decoder": "PIL.Image.open-PNG-L-v1",
            "runtime": {
                "pillow": decoder_runtime["pillow"],
                "libwebp": decoder_runtime["libwebp"],
            },
        }:
            raise SceneSpatialControlContractError(
                "producer manifest decoder mismatch: instance_map"
            )


def validate_producer_decoder_rows(
    decoders: object,
    artifact_names: set[str],
    decoder_runtime: Mapping[str, str],
) -> None:
    """Public exact decoder-schema gate used by resumable artifact readers."""
    _validate_decoder_rows(decoders, artifact_names, decoder_runtime)


def _validate_producer_manifest_join(
    producer: ProducerIdentity,
    semantics: DepthCameraSemantics,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Join encoded artifacts, decoder semantics, and all five decoded arrays."""
    manifest, _ = _read_content_bound_manifest(
        producer.run_manifest_path,
        producer.run_manifest_sha256,
    )
    required_top_level = {
        "schema_version",
        "input_root",
        "view_index",
        "target_instance_label",
        "artifacts",
        "decoders",
        "decoder_runtime",
        "depth_derivation",
        "depth_camera_semantics",
        "decoded_array_sha256",
    }
    if set(manifest) != required_top_level or manifest.get(
        "schema_version"
    ) != "live-spatial-file-input-manifest-v2":
        raise SceneSpatialControlContractError("producer manifest schema mismatch")
    try:
        decoder_runtime = validate_decoder_runtime_identity(
            manifest.get("decoder_runtime")
        )
    except RuntimeIdentityError as exc:
        raise SceneSpatialControlContractError(
            "producer decoder runtime identity mismatch"
        ) from exc
    root_text = manifest.get("input_root")
    if not isinstance(root_text, str) or not Path(root_text).is_absolute():
        raise SceneSpatialControlContractError("producer input_root is invalid")
    try:
        root = Path(root_text).resolve(strict=True)
    except OSError as exc:
        raise SceneSpatialControlContractError(
            "producer input_root does not exist"
        ) from exc
    artifacts = manifest.get("artifacts")
    base_roles = {
        "scene_rgb",
        "target_amodal_rgba",
        "target_visible_depth",
        "camera",
    }
    if not isinstance(artifacts, Mapping) or frozenset(artifacts) not in {
        frozenset(base_roles),
        frozenset(base_roles | {"instance_map"}),
    }:
        raise SceneSpatialControlContractError(
            "producer manifest artifact roles are invalid"
        )
    artifact_names = set(artifacts)
    for role in sorted(artifacts):
        row = artifacts[role]
        if not isinstance(row, Mapping) or set(row) != {
            "semantic_role",
            "path",
            "size_bytes",
            "sha256",
        }:
            raise SceneSpatialControlContractError(
                f"producer artifact schema mismatch: {role}"
            )
        if row.get("semantic_role") != role:
            raise SceneSpatialControlContractError(
                f"producer artifact semantic role mismatch: {role}"
            )
        relative = row.get("path")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise SceneSpatialControlContractError(
                f"producer artifact path is unsafe: {role}"
            )
        candidate = root / relative
        try:
            artifact = candidate.resolve(strict=True)
            artifact.relative_to(root)
        except (OSError, ValueError) as exc:
            raise SceneSpatialControlContractError(
                f"producer artifact is missing or escaped root: {role}"
            ) from exc
        size = row.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise SceneSpatialControlContractError(
                f"producer artifact size is invalid: {role}"
            )
        try:
            snapshot = read_stable_regular_file(candidate)
        except StableFileReadError as exc:
            raise SceneSpatialControlContractError(
                f"producer artifact is not a stable regular file: {role}"
            ) from exc
        if snapshot.size_bytes != size:
            raise SceneSpatialControlContractError(
                f"producer artifact size mismatch: {role}"
            )
        expected = _require_sha256(row.get("sha256"), label=f"artifact.{role}.sha256")
        if snapshot.sha256 != expected:
            raise SceneSpatialControlContractError(
                f"producer artifact content hash mismatch: {role}"
            )
    validate_producer_decoder_rows(
        manifest.get("decoders"), artifact_names, decoder_runtime
    )

    derivation = manifest.get("depth_derivation")
    if derivation == "scene-depth-and-instance-and-amodal-alpha-v1":
        label = manifest.get("target_instance_label")
        if (
            "instance_map" not in artifact_names
            or isinstance(label, bool)
            or not isinstance(label, int)
            or not 0 <= label <= 255
        ):
            raise SceneSpatialControlContractError(
                "scene-derived target depth lacks a valid instance identity"
            )
    elif derivation == "caller-supplied-target-visible-depth-v1":
        if "instance_map" in artifact_names or manifest.get(
            "target_instance_label"
        ) is not None:
            raise SceneSpatialControlContractError(
                "caller-supplied depth cannot carry an instance derivation"
            )
    else:
        raise SceneSpatialControlContractError(
            "producer depth derivation is unsupported"
        )
    if manifest.get("depth_camera_semantics") != dataclasses.asdict(semantics):
        raise SceneSpatialControlContractError(
            "producer depth/camera semantics do not match the request"
        )

    decoded = manifest.get("decoded_array_sha256")
    if not isinstance(decoded, Mapping) or set(decoded) != set(_ARRAY_SCHEMA):
        raise SceneSpatialControlContractError(
            "producer decoded-array identity schema mismatch"
        )
    for name, (dtype, shape) in _ARRAY_SCHEMA.items():
        expected = _require_sha256(decoded.get(name), label=f"decoded.{name}")
        actual = canonical_array_sha256(arrays[name], dtype=dtype, shape=shape)
        if actual != expected:
            raise SceneSpatialControlContractError(
                f"producer decoded-array hash mismatch: {name}"
            )
    return manifest


def create_content_bound_request(
    *,
    scene_rgb: np.ndarray,
    target_amodal_rgba: np.ndarray,
    target_visible_depth: np.ndarray,
    K: np.ndarray,
    cam2world: np.ndarray,
    producer: ProducerIdentity,
    semantics: DepthCameraSemantics | None = None,
) -> SceneSpatialControlRequest:
    """Create a request whose five payload identities are recomputable."""
    values = {
        "scene_rgb": scene_rgb,
        "target_amodal_rgba": target_amodal_rgba,
        "target_visible_depth": target_visible_depth,
        "K": K,
        "cam2world": cam2world,
    }
    identities = {
        name: CanonicalArrayIdentity.from_array(name, value)
        for name, value in values.items()
    }
    request = SceneSpatialControlRequest(
        schema_version=REQUEST_SCHEMA,
        scene_rgb=scene_rgb,
        target_amodal_rgba=target_amodal_rgba,
        target_visible_depth=target_visible_depth,
        K=K,
        cam2world=cam2world,
        array_identities=identities,
        producer=producer,
        semantics=semantics or DepthCameraSemantics(),
    )
    request.validated_arrays()
    return request


__all__ = [
    "ARRAY_IDENTITY_SCHEMA",
    "CanonicalArrayIdentity",
    "DEPTH_SEMANTICS_SCHEMA",
    "DepthCameraSemantics",
    "PRODUCER_IDENTITY_SCHEMA",
    "ProducerIdentity",
    "REQUEST_SCHEMA",
    "SPATIAL_INFERENCE_SPEC_SCHEMA",
    "SceneSpatialControlContractError",
    "SceneSpatialControlRequest",
    "SpatialInferenceSpec",
    "canonical_array",
    "canonical_array_sha256",
    "canonical_json_bytes",
    "create_content_bound_request",
    "validate_producer_decoder_rows",
]
