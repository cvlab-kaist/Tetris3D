"""Sealed sidecar I/O for row-aligned Shape-SLat surface fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Iterable, Mapping
import unicodedata

import numpy as np

from ..inference.atomic_io import read_stable_regular_file

from ..modules.slat_surface_field.contract import (
    SURFACE_FIELD_WIDTH,
    SurfaceFieldContractError,
    SurfaceFieldSpec,
    validate_surface_field_audit,
    validate_surface_field_descriptor,
)
from ..modules.slat_surface_field.runtime_identity import (
    QueryRuntimeIdentityError,
    query_runtime_identity_digest as compute_query_runtime_identity_digest,
    validate_query_runtime_identity,
)
if TYPE_CHECKING:
    from ..utils.slat_surface_field_geometry import SurfaceFieldBuildResult


SIDECAR_SCHEMA = "pixal3d_slat_surface_field_sidecar_v2"
ROOT_INDEX_SCHEMA = "pixal3d_slat_surface_field_root_index_v1"
SEALED_SOURCE_SIDECAR_SCHEMA = "pixal3d_slat_surface_field_sidecar_v3"
SEALED_SOURCE_ROOT_INDEX_SCHEMA = "pixal3d_slat_surface_field_root_index_v2"
SEALED_SOURCE_INPUT_SCHEMA = "pixal3d_slat_surface_field_source_input_v1"
SEALED_SOURCE_BINDING_SET_SCHEMA = (
    "pixal3d_slat_surface_field_source_binding_set_v1"
)
DATASET_ADAPTER_IDENTITY_SCHEMA = "pixal3d_slat_surface_field_dataset_adapter_v1"
SIDECAR_KEYS = {
    "coords",
    "features",
    "runtime_grid_resolution",
    "source_indices",
    "face_indices",
    "nearest_points",
    "nearest_exists",
    "winner_distance2",
    "winner_offsets",
    "winner_normals",
}


class SLatSurfaceFieldDataError(RuntimeError):
    """Stable fail-closed dataset/cache error; never random-resampled."""


def _require_sha256(value: Any, *, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise SLatSurfaceFieldDataError(f"{label} must be SHA-256 hex")
    try:
        int(text, 16)
    except ValueError as exc:
        raise SLatSurfaceFieldDataError(f"{label} must be SHA-256 hex") from exc
    return text


def validate_dataset_adapter_identity(
    value: Mapping[str, Any],
    *,
    enriched: bool,
) -> dict[str, Any]:
    """Validate the human-readable dataset coordinate/source provenance."""
    if not isinstance(value, Mapping):
        raise SLatSurfaceFieldDataError("dataset adapter identity must be a mapping")
    base_keys = {
        "schema_version",
        "name",
        "version",
        "source_sha256",
        "units",
        "handedness",
        "axes",
        "transform_direction",
    }
    enrichment_keys = {
        "preprocessor_schema",
        "preprocessor_source_sha256",
        "input_manifest_sha256",
    }
    expected = base_keys | enrichment_keys if enriched else base_keys
    if set(value) != expected or value.get("schema_version") != (
        DATASET_ADAPTER_IDENTITY_SCHEMA
    ):
        raise SLatSurfaceFieldDataError("dataset adapter identity schema differs")
    for key in (
        "name", "version", "units", "handedness", "axes", "transform_direction"
    ):
        if not isinstance(value.get(key), str) or not value[key]:
            raise SLatSurfaceFieldDataError(
                f"dataset adapter identity {key} must be non-empty text"
            )
    if value["handedness"] not in {"right", "left"}:
        raise SLatSurfaceFieldDataError("adapter handedness must be right or left")
    if value["transform_direction"] != "local_to_world":
        raise SLatSurfaceFieldDataError(
            "v1 adapter transform_direction must be local_to_world"
        )
    _require_sha256(value["source_sha256"], label="adapter source_sha256")
    if enriched:
        if value["preprocessor_schema"] != (
            "pixal3d_slat_surface_field_preprocess_input_v1"
        ):
            raise SLatSurfaceFieldDataError("adapter preprocessor schema differs")
        _require_sha256(
            value["preprocessor_source_sha256"],
            label="adapter preprocessor_source_sha256",
        )
        _require_sha256(
            value["input_manifest_sha256"],
            label="adapter input_manifest_sha256",
        )
    return json.loads(canonical_json_bytes(dict(value)).decode("utf-8"))


def dataset_adapter_identity_digest(value: Mapping[str, Any]) -> str:
    canonical = validate_dataset_adapter_identity(value, enriched=True)
    return hashlib.sha256(canonical_json_bytes(canonical)).hexdigest()


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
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


def sealed_source_input_sha256(
    *,
    target_id: str,
    target_local_to_world: Any,
    sources: Iterable[Mapping[str, Any]],
) -> str:
    """Hash the exact context-file identities and transforms for one sample.

    The digest deliberately includes absolute file identity (path, byte size,
    SHA-256, filesystem device), target/source IDs, and both transform layers.
    It does not reopen a path; callers must separately stable-read and compare
    the declared identity before decoding the mesh bytes.
    """
    target = str(target_id)
    if (
        not target
        or "\x00" in target
        or unicodedata.normalize("NFC", target) != target
    ):
        raise SLatSurfaceFieldDataError("sealed target_id is invalid")
    target_matrix = np.asarray(target_local_to_world, dtype=np.float64)
    if (
        target_matrix.shape != (4, 4)
        or not np.isfinite(target_matrix).all()
        or not np.array_equal(
            target_matrix[3], np.asarray([0.0, 0.0, 0.0, 1.0])
        )
    ):
        raise SLatSurfaceFieldDataError(
            "sealed target_local_to_world must be finite column-affine [4,4]"
        )
    normalized = []
    for raw in sources:
        if not isinstance(raw, Mapping) or set(raw) != {
            "source_id", "mesh", "local_to_world"
        }:
            raise SLatSurfaceFieldDataError(
                "sealed source requires exactly source_id/mesh/local_to_world"
            )
        source_id = str(raw["source_id"])
        if (
            not source_id
            or "\x00" in source_id
            or unicodedata.normalize("NFC", source_id) != source_id
            or source_id == target
        ):
            raise SLatSurfaceFieldDataError("sealed source_id is invalid")
        mesh = raw["mesh"]
        if not isinstance(mesh, Mapping) or set(mesh) != {
            "path", "size_bytes", "sha256", "st_dev"
        }:
            raise SLatSurfaceFieldDataError("sealed mesh identity schema differs")
        mesh_path = str(mesh["path"])
        if (
            not mesh_path
            or "\x00" in mesh_path
            or not Path(mesh_path).is_absolute()
        ):
            raise SLatSurfaceFieldDataError(
                "sealed mesh identity path must be absolute"
            )
        size_bytes = int(mesh["size_bytes"])
        device = int(mesh["st_dev"])
        if size_bytes <= 0 or device < 0:
            raise SLatSurfaceFieldDataError("sealed mesh identity numbers are invalid")
        mesh_sha = _require_sha256(
            mesh["sha256"], label="sealed mesh identity SHA-256"
        )
        local_matrix = np.asarray(raw["local_to_world"], dtype=np.float64)
        if (
            local_matrix.shape != (4, 4)
            or not np.isfinite(local_matrix).all()
            or not np.array_equal(
                local_matrix[3], np.asarray([0.0, 0.0, 0.0, 1.0])
            )
        ):
            raise SLatSurfaceFieldDataError(
                "sealed source local_to_world must be finite column-affine [4,4]"
            )
        normalized.append(
            {
                "source_id": source_id,
                "mesh": {
                    "path": mesh_path,
                    "size_bytes": size_bytes,
                    "sha256": mesh_sha,
                    "st_dev": device,
                },
                "local_to_world": local_matrix.tolist(),
            }
        )
    normalized.sort(key=lambda row: row["source_id"].encode("utf-8"))
    source_ids = [row["source_id"] for row in normalized]
    if len(source_ids) != len(set(source_ids)):
        raise SLatSurfaceFieldDataError("sealed source IDs contain duplicates")
    payload = {
        "schema_version": SEALED_SOURCE_INPUT_SCHEMA,
        "target_id": target,
        "target_local_to_world": target_matrix.tolist(),
        "sources": normalized,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def source_binding_set_sha256(entries: Iterable[Mapping[str, Any]]) -> str:
    """Hash logical-key to source-input/decoded-payload bindings."""
    normalized = []
    seen: set[SurfaceFieldLogicalKey] = set()
    for raw in entries:
        key = SurfaceFieldLogicalKey.from_mapping(raw["logical_key"])
        if key in seen:
            raise SLatSurfaceFieldDataError("source binding set has duplicate key")
        seen.add(key)
        normalized.append(
            {
                "logical_key": asdict(key),
                "source_input_identity_sha256": _require_sha256(
                    raw["source_input_identity_sha256"],
                    label="source input identity SHA-256",
                ),
                "source_payload_sha256": _require_sha256(
                    raw["source_payload_sha256"],
                    label="decoded source payload SHA-256",
                ),
            }
        )
    normalized.sort(
        key=lambda row: SurfaceFieldLogicalKey.from_mapping(
            row["logical_key"]
        ).canonical_string()
    )
    payload = {
        "schema_version": SEALED_SOURCE_BINDING_SET_SCHEMA,
        "entries": normalized,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_payload_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(b"|")
        digest.update(",".join(map(str, value.shape)).encode("ascii"))
        digest.update(b"|")
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, order=True)
class SurfaceFieldLogicalKey:
    dataset_name: str
    instance_sha: str
    view_idx: int
    pipeline_stage_id: str
    runtime_grid_resolution: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SurfaceFieldLogicalKey":
        unknown = set(value) - {
            "dataset_name",
            "instance_sha",
            "view_idx",
            "pipeline_stage_id",
            "runtime_grid_resolution",
        }
        if unknown:
            raise SLatSurfaceFieldDataError(
                f"unknown logical-key fields: {sorted(unknown)}"
            )
        result = cls(
            dataset_name=str(value["dataset_name"]),
            instance_sha=str(value["instance_sha"]),
            view_idx=int(value["view_idx"]),
            pipeline_stage_id=str(value["pipeline_stage_id"]),
            runtime_grid_resolution=int(value["runtime_grid_resolution"]),
        )
        if (
            not result.dataset_name
            or not result.instance_sha
            or not result.pipeline_stage_id
            or result.view_idx < 0
            or result.runtime_grid_resolution <= 1
        ):
            raise SLatSurfaceFieldDataError("logical key contains invalid values")
        return result

    def canonical_string(self) -> str:
        return json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_temp_noreplace(temp_path: Path, final_path: Path) -> None:
    try:
        os.link(temp_path, final_path)
    except FileExistsError as exc:
        raise SLatSurfaceFieldDataError(
            f"refusing to replace existing artifact: {final_path}"
        ) from exc
    finally:
        if temp_path.exists():
            temp_path.unlink()
    _fsync_directory(final_path.parent)


def _atomic_bytes_noreplace(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _publish_temp_noreplace(temp_path, path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


def write_surface_field_sidecar(
    *,
    output_path: str | os.PathLike[str],
    result: "SurfaceFieldBuildResult",
    spec: SurfaceFieldSpec,
    logical_key: SurfaceFieldLogicalKey,
    latent_coords_sha256: str,
    latent_payload_sha256: str,
    model_nominal_grid_resolution: int,
    model_pe_mode: str,
    dino_projection_grid_resolution: int,
    decoder_output_resolution: int,
    target_id: str,
    target_transform_semantics: Mapping[str, Any],
    source_input_identity_sha256: str | None = None,
) -> tuple[Path, Path]:
    """Write NPZ then receipt without replacing any existing artifact."""
    path = Path(output_path)
    if path.suffix != ".npz":
        raise SLatSurfaceFieldDataError("surface field sidecar must end in .npz")
    if logical_key.runtime_grid_resolution != result.runtime_grid_resolution:
        raise SLatSurfaceFieldDataError("logical key/result runtime R mismatch")
    if not isinstance(spec, SurfaceFieldSpec) or result.contract_digest != (
        spec.digest_hex
    ):
        raise SLatSurfaceFieldDataError(
            "writer surface-field spec/contract digest mismatch"
        )
    if model_pe_mode not in {"ape", "rope"}:
        raise SLatSurfaceFieldDataError("model_pe_mode must be ape or rope")
    if (
        result.runtime_grid_resolution != int(model_nominal_grid_resolution)
        and model_pe_mode != "rope"
    ):
        raise SLatSurfaceFieldDataError("dynamic runtime R requires the actual RoPE mode")
    if int(dino_projection_grid_resolution) != result.runtime_grid_resolution:
        raise SLatSurfaceFieldDataError("DINO projection R must equal stage runtime R")
    try:
        runtime_identity = validate_query_runtime_identity(
            result.query_runtime_identity
        )
        runtime_identity_sha = compute_query_runtime_identity_digest(runtime_identity)
    except QueryRuntimeIdentityError as exc:
        raise SLatSurfaceFieldDataError(
            f"builder query runtime identity is invalid: {exc}"
        ) from exc
    if runtime_identity_sha != result.query_runtime_identity_digest:
        raise SLatSurfaceFieldDataError(
            "builder query runtime identity digest differs from its payload"
        )
    try:
        audit = validate_surface_field_audit(
            source_ids=result.source_ids,
            source_triangle_inventory=result.source_triangle_inventory,
            source_indices=result.source_indices,
            face_indices=result.face_indices,
            nearest_points=result.nearest_points,
            nearest_exists=result.nearest_exists,
            winner_distance2=result.winner_distance2,
            winner_offsets=result.winner_offsets,
            winner_normals=result.winner_normals,
            normal_orientation=spec.normal_orientation,
        )
    except SurfaceFieldContractError as exc:
        raise SLatSurfaceFieldDataError(
            f"builder winner audit is invalid: {exc}"
        ) from exc
    try:
        validate_surface_field_descriptor(
            coords=result.coords,
            features=result.features,
            runtime_grid_resolution=result.runtime_grid_resolution,
            spec=spec,
            audit=audit,
        )
    except SurfaceFieldContractError as exc:
        raise SLatSurfaceFieldDataError(
            f"builder descriptor is invalid: {exc}"
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(
                handle,
                coords=np.ascontiguousarray(result.coords, dtype=np.int32),
                features=np.ascontiguousarray(result.features, dtype=np.float32),
                runtime_grid_resolution=np.asarray(
                    result.runtime_grid_resolution, dtype=np.int32
                ),
                source_indices=audit.source_indices,
                face_indices=audit.face_indices,
                nearest_points=audit.nearest_points,
                nearest_exists=audit.nearest_exists,
                winner_distance2=audit.winner_distance2,
                winner_offsets=audit.winner_offsets,
                winner_normals=audit.winner_normals,
            )
            handle.flush()
            os.fsync(handle.fileno())
        _publish_temp_noreplace(temp_path, path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    receipt_path = path.with_suffix(".receipt.json")
    sealed_source_digest = None
    if source_input_identity_sha256 is not None:
        sealed_source_digest = _require_sha256(
            source_input_identity_sha256,
            label="source input identity SHA-256",
        )
    receipt = {
        "schema_version": (
            SEALED_SOURCE_SIDECAR_SCHEMA
            if sealed_source_digest is not None
            else SIDECAR_SCHEMA
        ),
        "logical_key": asdict(logical_key),
        "npz_path": path.name,
        "npz_sha256": file_sha256(path),
        "arrays": {
            "coords": {"shape": list(result.coords.shape), "dtype": "int32"},
            "features": {
                "shape": list(result.features.shape),
                "dtype": "float32",
            },
            "runtime_grid_resolution": {"shape": [], "dtype": "int32"},
            "source_indices": {
                "shape": list(result.source_indices.shape),
                "dtype": "int32",
            },
            "face_indices": {
                "shape": list(result.face_indices.shape),
                "dtype": "int32",
            },
            "nearest_points": {
                "shape": list(result.nearest_points.shape),
                "dtype": "float32",
            },
            "nearest_exists": {
                "shape": list(result.nearest_exists.shape),
                "dtype": "uint8",
            },
            "winner_distance2": {
                "shape": list(result.winner_distance2.shape),
                "dtype": "float64",
            },
            "winner_offsets": {
                "shape": list(result.winner_offsets.shape),
                "dtype": "float64",
            },
            "winner_normals": {
                "shape": list(result.winner_normals.shape),
                "dtype": "float64",
            },
        },
        "latent_coords_sha256": str(latent_coords_sha256),
        "latent_payload_sha256": str(latent_payload_sha256),
        "pipeline_stage_id": logical_key.pipeline_stage_id,
        "model_nominal_grid_resolution": int(model_nominal_grid_resolution),
        "model_pe_mode": str(model_pe_mode),
        "dino_projection_grid_resolution": int(
            dino_projection_grid_resolution
        ),
        "stage_runtime_grid_resolution": result.runtime_grid_resolution,
        "decoder_output_resolution": int(decoder_output_resolution),
        "field_contract_digest": result.contract_digest,
        "ordered_source_ids": list(audit.source_ids),
        "source_triangle_inventory": list(audit.source_triangle_inventory),
        "source_count": len(audit.source_ids),
        "surface_field_audit_sha256": audit.payload_sha256,
        "source_payload_sha256": result.source_payload_sha256,
        "empty_context": len(audit.source_ids) == 0,
        "target_id": target_id,
        "target_transform_semantics": dict(target_transform_semantics),
        "query_runtime_identity": runtime_identity,
        "query_runtime_identity_digest": runtime_identity_sha,
    }
    if sealed_source_digest is not None:
        receipt["source_input_identity_sha256"] = sealed_source_digest
    _atomic_bytes_noreplace(receipt_path, canonical_json_bytes(receipt))
    return path, receipt_path


def _require_array(
    arrays: Mapping[str, np.ndarray],
    receipt: Mapping[str, Any],
    name: str,
    dtype: np.dtype,
) -> np.ndarray:
    value = np.asarray(arrays[name])
    declared = receipt["arrays"][name]
    if value.dtype != np.dtype(dtype):
        raise SLatSurfaceFieldDataError(
            f"{name} dtype mismatch: {value.dtype} != {np.dtype(dtype)}"
        )
    if list(value.shape) != declared["shape"]:
        raise SLatSurfaceFieldDataError(f"{name} shape differs from receipt")
    if str(np.dtype(dtype)) != declared["dtype"]:
        raise SLatSurfaceFieldDataError(f"{name} receipt dtype is invalid")
    return value.copy() if value.ndim == 0 else np.ascontiguousarray(value)


def load_surface_field_sidecar(
    *,
    sidecar_path: str | os.PathLike[str],
    receipt_path: str | os.PathLike[str],
    expected_logical_key: SurfaceFieldLogicalKey,
    expected_contract_digest: str,
    expected_spec: SurfaceFieldSpec | None = None,
    expected_query_runtime_identity_digest: str,
    expected_model_nominal_grid_resolution: int,
    expected_model_pe_mode: str,
    expected_dino_projection_grid_resolution: int,
    expected_latent_coords_sha256: str,
    expected_latent_payload_sha256: str,
    expected_receipt_sha256: str | None = None,
    expected_source_input_identity_sha256: str | None = None,
    expected_source_payload_sha256: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Verify receipt first, then exact NPZ schema/content and sentinel semantics."""
    sidecar = Path(sidecar_path)
    receipt_file = Path(receipt_path)
    receipt_snapshot = read_stable_regular_file(receipt_file)
    if expected_receipt_sha256 is not None and receipt_snapshot.sha256 != str(
        expected_receipt_sha256
    ):
        raise SLatSurfaceFieldDataError("receipt SHA-256 mismatch")
    try:
        receipt = json.loads(receipt_snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatSurfaceFieldDataError(f"cannot parse receipt: {receipt_file}") from exc
    sealed_source_expected = expected_source_input_identity_sha256 is not None
    required_schema = (
        SEALED_SOURCE_SIDECAR_SCHEMA
        if sealed_source_expected
        else SIDECAR_SCHEMA
    )
    if receipt.get("schema_version") != required_schema:
        raise SLatSurfaceFieldDataError("unknown surface field sidecar schema")
    if SurfaceFieldLogicalKey.from_mapping(receipt["logical_key"]) != expected_logical_key:
        raise SLatSurfaceFieldDataError("sidecar logical key mismatch")
    if receipt.get("field_contract_digest") != expected_contract_digest:
        raise SLatSurfaceFieldDataError("surface field contract digest mismatch")
    if expected_spec is None:
        raise SLatSurfaceFieldDataError(
            "expected surface-field spec is required for descriptor validation"
        )
    if expected_spec.digest_hex != expected_contract_digest:
        raise SLatSurfaceFieldDataError(
            "expected surface-field spec/digest arguments disagree"
        )
    try:
        receipt_runtime_identity = validate_query_runtime_identity(
            receipt.get("query_runtime_identity")
        )
        receipt_runtime_digest = compute_query_runtime_identity_digest(
            receipt_runtime_identity
        )
    except QueryRuntimeIdentityError as exc:
        raise SLatSurfaceFieldDataError(
            f"receipt query runtime identity is invalid: {exc}"
        ) from exc
    expected_runtime_digest = _require_sha256(
        expected_query_runtime_identity_digest,
        label="expected query runtime identity digest",
    )
    if (
        receipt.get("query_runtime_identity_digest") != receipt_runtime_digest
        or receipt_runtime_digest != expected_runtime_digest
    ):
        raise SLatSurfaceFieldDataError("query runtime identity digest mismatch")
    if receipt.get("latent_coords_sha256") != expected_latent_coords_sha256:
        raise SLatSurfaceFieldDataError("latent coords hash mismatch")
    if receipt.get("latent_payload_sha256") != expected_latent_payload_sha256:
        raise SLatSurfaceFieldDataError("latent payload hash mismatch")
    if Path(receipt.get("npz_path", "")).name != sidecar.name:
        raise SLatSurfaceFieldDataError("receipt points to a different NPZ")
    if set(receipt.get("arrays", {})) != SIDECAR_KEYS:
        raise SLatSurfaceFieldDataError("receipt array inventory is not exact")
    if receipt.get("pipeline_stage_id") != expected_logical_key.pipeline_stage_id:
        raise SLatSurfaceFieldDataError("receipt pipeline stage differs")
    runtime_expected = expected_logical_key.runtime_grid_resolution
    if int(receipt.get("stage_runtime_grid_resolution", -1)) != runtime_expected:
        raise SLatSurfaceFieldDataError("receipt runtime R differs")
    if int(receipt.get("decoder_output_resolution", -1)) != 16 * runtime_expected:
        raise SLatSurfaceFieldDataError("receipt decoder resolution differs")
    if int(receipt.get("model_nominal_grid_resolution", -1)) != int(
        expected_model_nominal_grid_resolution
    ):
        raise SLatSurfaceFieldDataError("receipt nominal resolution differs")
    if expected_model_pe_mode not in {"ape", "rope"} or receipt.get(
        "model_pe_mode"
    ) != expected_model_pe_mode:
        raise SLatSurfaceFieldDataError("receipt model PE mode differs")
    if int(receipt.get("dino_projection_grid_resolution", -1)) != int(
        expected_dino_projection_grid_resolution
    ) or int(expected_dino_projection_grid_resolution) != runtime_expected:
        raise SLatSurfaceFieldDataError("receipt/DINO/stage runtime R differs")
    sidecar_snapshot = read_stable_regular_file(sidecar)
    if sidecar_snapshot.sha256 != receipt.get("npz_sha256"):
        raise SLatSurfaceFieldDataError("sidecar NPZ SHA-256 mismatch")
    try:
        with np.load(io.BytesIO(sidecar_snapshot.payload), allow_pickle=False) as archive:
            if set(archive.files) != SIDECAR_KEYS:
                raise SLatSurfaceFieldDataError(
                    f"sidecar keys mismatch: {sorted(archive.files)}"
                )
            raw = {name: archive[name] for name in archive.files}
    except SLatSurfaceFieldDataError:
        raise
    except Exception as exc:
        raise SLatSurfaceFieldDataError(f"cannot load sidecar: {sidecar}") from exc
    coords = _require_array(raw, receipt, "coords", np.int32)
    features = _require_array(raw, receipt, "features", np.float32)
    runtime = _require_array(raw, receipt, "runtime_grid_resolution", np.int32)
    source_indices = _require_array(raw, receipt, "source_indices", np.int32)
    face_indices = _require_array(raw, receipt, "face_indices", np.int32)
    nearest_points = _require_array(raw, receipt, "nearest_points", np.float32)
    nearest_exists = _require_array(raw, receipt, "nearest_exists", np.uint8)
    winner_distance2 = _require_array(
        raw, receipt, "winner_distance2", np.float64
    )
    winner_offsets = _require_array(raw, receipt, "winner_offsets", np.float64)
    winner_normals = _require_array(raw, receipt, "winner_normals", np.float64)
    row_count = coords.shape[0]
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise SLatSurfaceFieldDataError("coords must be [N,3]")
    if features.shape != (row_count, SURFACE_FIELD_WIDTH):
        raise SLatSurfaceFieldDataError("features must be [N,10]")
    if runtime.shape != () or int(runtime) != expected_logical_key.runtime_grid_resolution:
        raise SLatSurfaceFieldDataError("runtime R scalar mismatch")
    if source_indices.shape != (row_count,) or face_indices.shape != (row_count,):
        raise SLatSurfaceFieldDataError("source/face audit shape mismatch")
    if nearest_points.shape != (row_count, 3) or nearest_exists.shape != (row_count,):
        raise SLatSurfaceFieldDataError("nearest audit shape mismatch")
    if (
        winner_distance2.shape != (row_count,)
        or winner_offsets.shape != (row_count, 3)
        or winner_normals.shape != (row_count, 3)
    ):
        raise SLatSurfaceFieldDataError("authoritative winner audit shape mismatch")
    source_count = receipt.get("source_count")
    ordered_source_ids = receipt.get("ordered_source_ids")
    triangle_inventory = receipt.get("source_triangle_inventory")
    empty_context = receipt.get("empty_context")
    if (
        isinstance(source_count, bool)
        or not isinstance(source_count, int)
        or source_count < 0
        or not isinstance(ordered_source_ids, list)
        or len(ordered_source_ids) != source_count
        or not isinstance(triangle_inventory, list)
        or len(triangle_inventory) != source_count
        or not isinstance(empty_context, bool)
        or empty_context is not (source_count == 0)
    ):
        raise SLatSurfaceFieldDataError("receipt source inventory is inconsistent")
    target_id = receipt.get("target_id")
    if (
        not isinstance(target_id, str)
        or not target_id
        or "\x00" in target_id
        or unicodedata.normalize("NFC", target_id) != target_id
        or target_id in ordered_source_ids
    ):
        raise SLatSurfaceFieldDataError("receipt target/source identity is invalid")
    if receipt.get("source_payload_sha256") is None:
        raise SLatSurfaceFieldDataError("receipt lacks source payload SHA-256")
    _require_sha256(
        receipt["source_payload_sha256"], label="source payload SHA-256"
    )
    if sealed_source_expected:
        expected_input_digest = _require_sha256(
            expected_source_input_identity_sha256,
            label="expected source input identity SHA-256",
        )
        if receipt.get("source_input_identity_sha256") != expected_input_digest:
            raise SLatSurfaceFieldDataError(
                "sealed source input identity digest mismatch"
            )
        if expected_source_payload_sha256 is None or receipt.get(
            "source_payload_sha256"
        ) != _require_sha256(
            expected_source_payload_sha256,
            label="expected decoded source payload SHA-256",
        ):
            raise SLatSurfaceFieldDataError(
                "sealed decoded source payload digest mismatch"
            )
    elif "source_input_identity_sha256" in receipt:
        raise SLatSurfaceFieldDataError(
            "sealed-source receipt requires an expected source identity"
        )
    try:
        audit = validate_surface_field_audit(
            source_ids=ordered_source_ids,
            source_triangle_inventory=triangle_inventory,
            source_indices=source_indices,
            face_indices=face_indices,
            nearest_points=nearest_points,
            nearest_exists=nearest_exists,
            winner_distance2=winner_distance2,
            winner_offsets=winner_offsets,
            winner_normals=winner_normals,
            normal_orientation=expected_spec.normal_orientation,
        )
    except SurfaceFieldContractError as exc:
        raise SLatSurfaceFieldDataError(
            f"surface-field winner audit is invalid: {exc}"
        ) from exc
    if receipt.get("surface_field_audit_sha256") != audit.payload_sha256:
        raise SLatSurfaceFieldDataError("surface-field audit digest mismatch")
    try:
        validate_surface_field_descriptor(
            coords=coords,
            features=features,
            runtime_grid_resolution=int(runtime),
            spec=expected_spec,
            audit=audit,
        )
    except SurfaceFieldContractError as exc:
        raise SLatSurfaceFieldDataError(
            f"surface-field descriptor is invalid: {exc}"
        ) from exc
    return {
        "coords": coords,
        "features": features,
        "runtime_grid_resolution": runtime,
        "source_indices": source_indices,
        "face_indices": face_indices,
        "nearest_points": nearest_points,
        "nearest_exists": nearest_exists,
        "winner_distance2": winner_distance2,
        "winner_offsets": winner_offsets,
        "winner_normals": winner_normals,
    }, receipt


class SealedSurfaceFieldIndex:
    """Immutable logical-key index with exact startup coverage validation."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        expected_contract_digest: str,
        expected_query_runtime_identity_digest: str,
        expected_dataset_adapter_identity: Mapping[str, Any],
        expected_dataset_adapter_identity_digest: str,
        expected_model_nominal_grid_resolution: int,
        expected_model_pe_mode: str,
        expected_dino_projection_grid_resolution: int,
        expected_source_binding_set_sha256: str | None = None,
    ) -> None:
        raw_path = Path(path)
        if raw_path.is_symlink():
            raise SLatSurfaceFieldDataError("root index cannot be a symlink")
        self.path = raw_path.resolve(strict=True)
        self.root = self.path.parent
        root_snapshot = read_stable_regular_file(self.path)
        raw = root_snapshot.payload
        self.manifest_sha256 = root_snapshot.sha256
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise SLatSurfaceFieldDataError("cannot parse sealed root index") from exc
        expected_root_keys = {
            "schema_version",
            "field_contract_digest",
            "accepted_rejected_inventory_digest",
            "inventory_path",
            "dataset_adapter_identity",
            "dataset_adapter_identity_digest",
            "query_runtime_identity_digest",
            "model_nominal_grid_resolution",
            "model_pe_mode",
            "dino_projection_grid_resolution",
            "entries",
        }
        sealed_sources = expected_source_binding_set_sha256 is not None
        if sealed_sources:
            expected_root_keys.add("source_binding_set_sha256")
        if (
            payload.get("schema_version") != (
                SEALED_SOURCE_ROOT_INDEX_SCHEMA
                if sealed_sources
                else ROOT_INDEX_SCHEMA
            )
            or set(payload) != expected_root_keys
        ):
            raise SLatSurfaceFieldDataError("unknown root index schema")
        self.source_binding_set_sha256 = None
        if sealed_sources:
            self.source_binding_set_sha256 = _require_sha256(
                payload.get("source_binding_set_sha256"),
                label="root source binding set SHA-256",
            )
            if self.source_binding_set_sha256 != _require_sha256(
                expected_source_binding_set_sha256,
                label="expected source binding set SHA-256",
            ):
                raise SLatSurfaceFieldDataError(
                    "root source binding set digest differs"
                )
        if payload.get("field_contract_digest") != expected_contract_digest:
            raise SLatSurfaceFieldDataError("root index contract digest mismatch")
        self.query_runtime_identity_digest = _require_sha256(
            payload.get("query_runtime_identity_digest"),
            label="root query runtime identity digest",
        )
        if self.query_runtime_identity_digest != _require_sha256(
            expected_query_runtime_identity_digest,
            label="expected query runtime identity digest",
        ):
            raise SLatSurfaceFieldDataError(
                "root query runtime identity differs from the required runtime"
            )
        self.adapter_identity = validate_dataset_adapter_identity(
            payload.get("dataset_adapter_identity"), enriched=True
        )
        self.dataset_adapter_identity_digest = dataset_adapter_identity_digest(
            self.adapter_identity
        )
        if payload.get("dataset_adapter_identity_digest") != (
            self.dataset_adapter_identity_digest
        ):
            raise SLatSurfaceFieldDataError(
                "root dataset adapter payload/digest disagree"
            )
        if self.dataset_adapter_identity_digest != _require_sha256(
            expected_dataset_adapter_identity_digest,
            label="expected dataset adapter identity digest",
        ):
            raise SLatSurfaceFieldDataError("root dataset adapter digest differs")
        expected_adapter = validate_dataset_adapter_identity(
            expected_dataset_adapter_identity, enriched=False
        )
        if any(
            self.adapter_identity[key] != expected_adapter[key]
            for key in expected_adapter
        ):
            raise SLatSurfaceFieldDataError(
                "root dataset adapter semantics differ from expected"
            )
        self.model_nominal_grid_resolution = int(
            payload.get("model_nominal_grid_resolution", -1)
        )
        self.model_pe_mode = str(payload.get("model_pe_mode", ""))
        self.dino_projection_grid_resolution = int(
            payload.get("dino_projection_grid_resolution", -1)
        )
        if self.model_nominal_grid_resolution != int(
            expected_model_nominal_grid_resolution
        ):
            raise SLatSurfaceFieldDataError("root nominal grid resolution differs")
        if self.model_pe_mode != expected_model_pe_mode:
            raise SLatSurfaceFieldDataError("root model PE mode differs")
        if self.dino_projection_grid_resolution != int(
            expected_dino_projection_grid_resolution
        ):
            raise SLatSurfaceFieldDataError("root DINO grid resolution differs")
        self.entries: dict[SurfaceFieldLogicalKey, dict[str, Any]] = {}
        receipt_hashes: list[str] = []
        receipt_runtime_digests: set[str] = set()
        indexed_entry_keys = {
            "logical_key", "sidecar_path", "receipt_path", "receipt_sha256"
        }
        if sealed_sources:
            indexed_entry_keys |= {
                "source_input_identity_sha256", "source_payload_sha256"
            }
        source_bindings = []
        for raw_entry in payload.get("entries", []):
            if not isinstance(raw_entry, Mapping) or set(raw_entry) != (
                indexed_entry_keys
            ):
                raise SLatSurfaceFieldDataError("root index entry schema differs")
            key = SurfaceFieldLogicalKey.from_mapping(raw_entry["logical_key"])
            if key.runtime_grid_resolution != int(
                expected_dino_projection_grid_resolution
            ):
                raise SLatSurfaceFieldDataError(
                    "indexed logical key runtime R differs from DINO grid R"
                )
            if key in self.entries:
                raise SLatSurfaceFieldDataError(
                    f"duplicate root index key: {key.canonical_string()}"
                )
            sidecar_raw = self.root / raw_entry["sidecar_path"]
            receipt_raw = self.root / raw_entry["receipt_path"]
            if sidecar_raw.is_symlink() or receipt_raw.is_symlink():
                raise SLatSurfaceFieldDataError(
                    "indexed sidecar/receipt cannot be a symlink"
                )
            sidecar = sidecar_raw.resolve(strict=True)
            receipt = receipt_raw.resolve(strict=True)
            if self.root not in sidecar.parents or self.root not in receipt.parents:
                raise SLatSurfaceFieldDataError("index artifact escapes manifest root")
            receipt_sha = str(raw_entry["receipt_sha256"])
            receipt_snapshot = read_stable_regular_file(receipt)
            if receipt_snapshot.sha256 != receipt_sha:
                raise SLatSurfaceFieldDataError("indexed receipt hash mismatch")
            try:
                receipt_payload = json.loads(receipt_snapshot.payload.decode("utf-8"))
            except Exception as exc:
                raise SLatSurfaceFieldDataError(
                    f"cannot parse indexed receipt: {receipt}"
                ) from exc
            if receipt_payload.get("schema_version") != (
                SEALED_SOURCE_SIDECAR_SCHEMA
                if sealed_sources
                else SIDECAR_SCHEMA
            ):
                raise SLatSurfaceFieldDataError("indexed receipt schema is invalid")
            if receipt_payload.get("field_contract_digest") != expected_contract_digest:
                raise SLatSurfaceFieldDataError(
                    "indexed receipt field contract differs from root"
                )
            try:
                receipt_identity = validate_query_runtime_identity(
                    receipt_payload.get("query_runtime_identity")
                )
                receipt_runtime_digest = compute_query_runtime_identity_digest(
                    receipt_identity
                )
            except QueryRuntimeIdentityError as exc:
                raise SLatSurfaceFieldDataError(
                    f"indexed receipt runtime identity is invalid: {exc}"
                ) from exc
            if receipt_payload.get(
                "query_runtime_identity_digest"
            ) != receipt_runtime_digest:
                raise SLatSurfaceFieldDataError(
                    "indexed receipt runtime identity digest is invalid"
                )
            receipt_runtime_digests.add(receipt_runtime_digest)
            if int(receipt_payload.get("model_nominal_grid_resolution", -1)) != int(
                expected_model_nominal_grid_resolution
            ) or receipt_payload.get("model_pe_mode") != expected_model_pe_mode:
                raise SLatSurfaceFieldDataError(
                    "indexed receipt model lattice policy differs from root"
                )
            if int(
                receipt_payload.get("dino_projection_grid_resolution", -1)
            ) != int(expected_dino_projection_grid_resolution):
                raise SLatSurfaceFieldDataError(
                    "indexed receipt DINO grid policy differs from root"
                )
            if SurfaceFieldLogicalKey.from_mapping(
                receipt_payload.get("logical_key", {})
            ) != key:
                raise SLatSurfaceFieldDataError(
                    "indexed receipt logical key differs from root index"
                )
            if Path(receipt_payload.get("npz_path", "")).name != sidecar.name:
                raise SLatSurfaceFieldDataError(
                    "indexed receipt and sidecar filename differ"
                )
            sidecar_sha = str(receipt_payload.get("npz_sha256", ""))
            if len(sidecar_sha) != 64:
                raise SLatSurfaceFieldDataError(
                    "indexed receipt lacks sidecar SHA-256"
                )
            if read_stable_regular_file(sidecar).sha256 != sidecar_sha:
                raise SLatSurfaceFieldDataError(
                    "indexed sidecar bytes differ from its receipt"
                )
            entry = {
                "sidecar_path": sidecar,
                "receipt_path": receipt,
                "receipt_sha256": receipt_sha,
                "sidecar_sha256": sidecar_sha,
            }
            if sealed_sources:
                input_digest = _require_sha256(
                    raw_entry["source_input_identity_sha256"],
                    label="indexed source input identity SHA-256",
                )
                payload_digest = _require_sha256(
                    raw_entry["source_payload_sha256"],
                    label="indexed source payload SHA-256",
                )
                if (
                    receipt_payload.get("source_input_identity_sha256")
                    != input_digest
                    or receipt_payload.get("source_payload_sha256")
                    != payload_digest
                ):
                    raise SLatSurfaceFieldDataError(
                        "indexed source binding differs from receipt"
                    )
                entry.update(
                    {
                        "source_input_identity_sha256": input_digest,
                        "source_payload_sha256": payload_digest,
                    }
                )
                source_bindings.append(
                    {
                        "logical_key": asdict(key),
                        "source_input_identity_sha256": input_digest,
                        "source_payload_sha256": payload_digest,
                    }
                )
            self.entries[key] = entry
            receipt_hashes.append(receipt_sha)
        if not self.entries:
            raise SLatSurfaceFieldDataError("sealed root index is empty")
        if receipt_runtime_digests != {self.query_runtime_identity_digest}:
            raise SLatSurfaceFieldDataError(
                "sealed root contains missing or mixed query runtime identities"
            )
        if sealed_sources and source_binding_set_sha256(source_bindings) != (
            self.source_binding_set_sha256
        ):
            raise SLatSurfaceFieldDataError(
                "root source binding payload/digest disagree"
            )
        ordered_keys = [key.canonical_string() for key in sorted(self.entries)]
        self.ordered_logical_key_digest = hashlib.sha256(
            "\n".join(ordered_keys).encode("utf-8")
        ).hexdigest()
        self.sidecar_receipt_set_digest = hashlib.sha256(
            "\n".join(sorted(receipt_hashes)).encode("ascii")
        ).hexdigest()
        self.accepted_rejected_inventory_digest = str(
            payload.get("accepted_rejected_inventory_digest", "")
        )
        if len(self.accepted_rejected_inventory_digest) != 64:
            raise SLatSurfaceFieldDataError(
                "root index lacks accepted/rejected inventory digest"
            )
        inventory_raw = self.root / str(payload.get("inventory_path", ""))
        if inventory_raw.is_symlink():
            raise SLatSurfaceFieldDataError("inventory cannot be a symlink")
        try:
            self.inventory_path = inventory_raw.resolve(strict=True)
        except (FileNotFoundError, RuntimeError) as exc:
            raise SLatSurfaceFieldDataError("root index lacks its inventory") from exc
        inventory_snapshot = read_stable_regular_file(self.inventory_path)
        if self.root not in self.inventory_path.parents or (
            inventory_snapshot.sha256
            != self.accepted_rejected_inventory_digest
        ):
            raise SLatSurfaceFieldDataError("inventory bytes differ from root index")
        try:
            inventory = json.loads(inventory_snapshot.payload.decode("utf-8"))
        except Exception as exc:
            raise SLatSurfaceFieldDataError("cannot parse root inventory") from exc
        if (
            int(inventory.get("accepted_count", -1)) != len(self.entries)
            or int(inventory.get("rejected_count", -1)) != 0
        ):
            raise SLatSurfaceFieldDataError(
                "training index requires complete accepted coverage and zero rejects"
            )

    def validate_current_bytes(self, *, include_sidecars: bool = True) -> dict[str, Any]:
        """Re-hash a sealed corpus before native resume commits live state.

        Dataset construction pins the manifest and receipt inventory.  This
        explicit second pass catches a same-path replacement between startup
        and checkpoint preflight; the optional NPZ pass is intentionally used
        by the strict native-resume route despite its I/O cost.
        """
        if self.path.is_symlink() or self.inventory_path.is_symlink():
            raise SLatSurfaceFieldDataError(
                "sealed root manifest/inventory cannot become symlinks"
            )
        if file_sha256(self.path) != self.manifest_sha256:
            raise SLatSurfaceFieldDataError("root manifest changed after startup")
        if file_sha256(self.inventory_path) != (
            self.accepted_rejected_inventory_digest
        ):
            raise SLatSurfaceFieldDataError("root inventory changed after startup")
        for key in sorted(self.entries):
            entry = self.entries[key]
            if Path(entry["receipt_path"]).is_symlink() or Path(
                entry["sidecar_path"]
            ).is_symlink():
                raise SLatSurfaceFieldDataError(
                    f"sealed corpus forbids symlink artifacts: {key.canonical_string()}"
                )
            if file_sha256(entry["receipt_path"]) != entry["receipt_sha256"]:
                raise SLatSurfaceFieldDataError(
                    f"receipt changed after startup: {key.canonical_string()}"
                )
            if include_sidecars and file_sha256(entry["sidecar_path"]) != entry[
                "sidecar_sha256"
            ]:
                raise SLatSurfaceFieldDataError(
                    f"sidecar changed after startup: {key.canonical_string()}"
                )
        return self.checkpoint_identity()

    def validate_exact_coverage(
        self,
        expected: Iterable[SurfaceFieldLogicalKey],
    ) -> None:
        expected_list = list(expected)
        expected_set = set(expected_list)
        if len(expected_list) != len(expected_set):
            raise SLatSurfaceFieldDataError("expected dataset keys contain duplicates")
        actual_set = set(self.entries)
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        if missing or extra:
            raise SLatSurfaceFieldDataError(
                "sealed root coverage mismatch: "
                f"missing={[key.canonical_string() for key in missing]}, "
                f"extra={[key.canonical_string() for key in extra]}"
            )

    def get(self, key: SurfaceFieldLogicalKey) -> dict[str, Any]:
        try:
            return self.entries[key]
        except KeyError as exc:
            raise SLatSurfaceFieldDataError(
                f"missing surface field key: {key.canonical_string()}"
            ) from exc

    def checkpoint_identity(self) -> dict[str, Any]:
        identity = {
            "root_manifest_sha256": self.manifest_sha256,
            "ordered_logical_key_digest": self.ordered_logical_key_digest,
            "accepted_rejected_inventory_digest": (
                self.accepted_rejected_inventory_digest
            ),
            "sidecar_receipt_set_digest": self.sidecar_receipt_set_digest,
            "dataset_adapter_identity": dict(self.adapter_identity),
            "dataset_adapter_identity_digest": (
                self.dataset_adapter_identity_digest
            ),
            "query_runtime_identity_digest": (
                self.query_runtime_identity_digest
            ),
        }
        if self.source_binding_set_sha256 is not None:
            identity["source_binding_set_sha256"] = (
                self.source_binding_set_sha256
            )
        return identity


def write_surface_field_root_index(
    *,
    output_path: str | os.PathLike[str],
    field_contract_digest: str,
    accepted_rejected_inventory_digest: str,
    dataset_adapter_identity: Mapping[str, Any],
    query_runtime_identity_digest: str,
    model_nominal_grid_resolution: int,
    model_pe_mode: str,
    dino_projection_grid_resolution: int,
    entries: Iterable[Mapping[str, Any]],
    seal_source_identity: bool = False,
) -> tuple[Path, str]:
    """Publish a canonical, collision-safe root index after all sidecars exist."""
    raw_output_path = Path(output_path)
    if raw_output_path.is_symlink():
        raise SLatSurfaceFieldDataError("root index output cannot be a symlink")
    path = raw_output_path.resolve()
    if path.name != "index.json":
        raise SLatSurfaceFieldDataError("root index filename must be index.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    contract_digest = _require_sha256(
        field_contract_digest, label="field contract digest"
    )
    inventory_digest = _require_sha256(
        accepted_rejected_inventory_digest,
        label="accepted/rejected inventory digest",
    )
    runtime_identity_digest = _require_sha256(
        query_runtime_identity_digest,
        label="query runtime identity digest",
    )
    adapter_identity = validate_dataset_adapter_identity(
        dataset_adapter_identity, enriched=True
    )
    adapter_digest = dataset_adapter_identity_digest(adapter_identity)
    nominal_resolution = int(model_nominal_grid_resolution)
    dino_resolution = int(dino_projection_grid_resolution)
    pe_mode = str(model_pe_mode)
    if nominal_resolution <= 1 or dino_resolution <= 1:
        raise SLatSurfaceFieldDataError("model/DINO resolutions must exceed one")
    if pe_mode not in {"ape", "rope"}:
        raise SLatSurfaceFieldDataError("model_pe_mode must be ape or rope")
    if dino_resolution != nominal_resolution and pe_mode != "rope":
        raise SLatSurfaceFieldDataError("dynamic runtime R requires model RoPE")
    normalized = []
    seen: set[SurfaceFieldLogicalKey] = set()
    for raw in entries:
        key = SurfaceFieldLogicalKey.from_mapping(raw["logical_key"])
        if key in seen:
            raise SLatSurfaceFieldDataError(
                f"duplicate root-index entry: {key.canonical_string()}"
            )
        seen.add(key)
        sidecar_raw = Path(raw["sidecar_path"])
        receipt_raw = Path(raw["receipt_path"])
        if sidecar_raw.is_symlink() or receipt_raw.is_symlink():
            raise SLatSurfaceFieldDataError("root-index artifacts cannot be symlinks")
        sidecar = sidecar_raw.resolve(strict=True)
        receipt = receipt_raw.resolve(strict=True)
        if path.parent not in sidecar.parents or path.parent not in receipt.parents:
            raise SLatSurfaceFieldDataError("root-index artifact escapes output root")
        receipt_snapshot = read_stable_regular_file(receipt)
        receipt_sha = receipt_snapshot.sha256
        if receipt_sha != str(raw["receipt_sha256"]):
            raise SLatSurfaceFieldDataError("receipt changed before index publication")
        try:
            receipt_payload = json.loads(receipt_snapshot.payload.decode("utf-8"))
        except Exception as exc:
            raise SLatSurfaceFieldDataError(
                f"cannot parse receipt before index publication: {receipt}"
            ) from exc
        if receipt_payload.get("schema_version") != (
            SEALED_SOURCE_SIDECAR_SCHEMA
            if seal_source_identity
            else SIDECAR_SCHEMA
        ):
            raise SLatSurfaceFieldDataError("receipt schema differs before publication")
        if SurfaceFieldLogicalKey.from_mapping(
            receipt_payload.get("logical_key", {})
        ) != key:
            raise SLatSurfaceFieldDataError("receipt logical key differs from entry")
        if receipt_payload.get("field_contract_digest") != contract_digest:
            raise SLatSurfaceFieldDataError("receipt field contract differs from root")
        try:
            receipt_identity = validate_query_runtime_identity(
                receipt_payload.get("query_runtime_identity")
            )
            receipt_identity_digest = compute_query_runtime_identity_digest(
                receipt_identity
            )
        except QueryRuntimeIdentityError as exc:
            raise SLatSurfaceFieldDataError(
                f"receipt runtime identity is invalid: {exc}"
            ) from exc
        if (
            receipt_payload.get("query_runtime_identity_digest")
            != receipt_identity_digest
            or receipt_identity_digest != runtime_identity_digest
        ):
            raise SLatSurfaceFieldDataError(
                "root index cannot publish mixed query runtime identities"
            )
        if (
            int(receipt_payload.get("model_nominal_grid_resolution", -1))
            != nominal_resolution
            or receipt_payload.get("model_pe_mode") != pe_mode
            or int(
                receipt_payload.get("dino_projection_grid_resolution", -1)
            )
            != dino_resolution
            or key.runtime_grid_resolution != dino_resolution
        ):
            raise SLatSurfaceFieldDataError(
                "receipt model/DINO lattice policy differs from root"
            )
        if Path(receipt_payload.get("npz_path", "")).name != sidecar.name:
            raise SLatSurfaceFieldDataError("receipt points to another sidecar")
        if read_stable_regular_file(sidecar).sha256 != _require_sha256(
            receipt_payload.get("npz_sha256"), label="receipt sidecar digest"
        ):
            raise SLatSurfaceFieldDataError(
                "sidecar changed before root index publication"
            )
        normalized_entry = {
            "logical_key": asdict(key),
            "sidecar_path": sidecar.relative_to(path.parent).as_posix(),
            "receipt_path": receipt.relative_to(path.parent).as_posix(),
            "receipt_sha256": receipt_sha,
        }
        if seal_source_identity:
            input_digest = _require_sha256(
                receipt_payload.get("source_input_identity_sha256"),
                label="receipt source input identity SHA-256",
            )
            payload_digest = _require_sha256(
                receipt_payload.get("source_payload_sha256"),
                label="receipt source payload SHA-256",
            )
            if (
                str(raw.get("source_input_identity_sha256")) != input_digest
                or str(raw.get("source_payload_sha256")) != payload_digest
            ):
                raise SLatSurfaceFieldDataError(
                    "worker source binding differs before root publication"
                )
            normalized_entry.update(
                {
                    "source_input_identity_sha256": input_digest,
                    "source_payload_sha256": payload_digest,
                }
            )
        normalized.append(normalized_entry)
    if not normalized:
        raise SLatSurfaceFieldDataError("cannot publish an empty root index")
    normalized.sort(
        key=lambda row: SurfaceFieldLogicalKey.from_mapping(
            row["logical_key"]
        ).canonical_string()
    )
    inventory = path.parent / "inventory.json"
    if inventory.is_symlink() or not inventory.is_file():
        raise SLatSurfaceFieldDataError(
            "inventory.json is missing or differs from its declared digest"
        )
    inventory_snapshot = read_stable_regular_file(inventory)
    if inventory_snapshot.sha256 != inventory_digest:
        raise SLatSurfaceFieldDataError(
            "inventory.json is missing or differs from its declared digest"
        )
    try:
        inventory_payload = json.loads(inventory_snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise SLatSurfaceFieldDataError("cannot parse inventory.json") from exc
    if (
        int(inventory_payload.get("accepted_count", -1)) != len(normalized)
        or int(inventory_payload.get("rejected_count", -1)) != 0
    ):
        raise SLatSurfaceFieldDataError(
            "root index cannot publish incomplete/rejected inventory"
        )
    index_payload = {
            "schema_version": (
                SEALED_SOURCE_ROOT_INDEX_SCHEMA
                if seal_source_identity
                else ROOT_INDEX_SCHEMA
            ),
            "field_contract_digest": contract_digest,
            "accepted_rejected_inventory_digest": inventory_digest,
            "inventory_path": "inventory.json",
            "dataset_adapter_identity": adapter_identity,
            "dataset_adapter_identity_digest": adapter_digest,
            "query_runtime_identity_digest": runtime_identity_digest,
            "model_nominal_grid_resolution": nominal_resolution,
            "model_pe_mode": pe_mode,
            "dino_projection_grid_resolution": dino_resolution,
            "entries": normalized,
        }
    if seal_source_identity:
        index_payload["source_binding_set_sha256"] = source_binding_set_sha256(
            normalized
        )
    payload = canonical_json_bytes(index_payload)
    _atomic_bytes_noreplace(path, payload)
    return path, hashlib.sha256(payload).hexdigest()


__all__ = [
    "DATASET_ADAPTER_IDENTITY_SCHEMA",
    "ROOT_INDEX_SCHEMA",
    "SEALED_SOURCE_ROOT_INDEX_SCHEMA",
    "SEALED_SOURCE_SIDECAR_SCHEMA",
    "SIDECAR_SCHEMA",
    "SLatSurfaceFieldDataError",
    "SealedSurfaceFieldIndex",
    "SurfaceFieldLogicalKey",
    "array_payload_sha256",
    "canonical_json_bytes",
    "dataset_adapter_identity_digest",
    "file_sha256",
    "load_surface_field_sidecar",
    "sealed_source_input_sha256",
    "source_binding_set_sha256",
    "validate_dataset_adapter_identity",
    "write_surface_field_root_index",
    "write_surface_field_sidecar",
]
