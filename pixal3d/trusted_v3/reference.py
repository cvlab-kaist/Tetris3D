from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Mapping
import zipfile

import numpy as np
import torch
from PIL import UnidentifiedImageError

from ..datasets.fixed_grid_occluded_amodal import (
    FixedGridOccludedAmodalDatasetError,
    _camera_contract,
    _decode_amodal_rgba,
    _decode_instance,
    _decode_rgb,
)
from ..datasets.slat_surface_field_bounded_sidecar import (
    BoundedPairLogicalKey,
    BoundedSurfaceFieldSidecarError,
    load_bounded_pair_from_loaded_scene,
    load_bounded_scene_arrays_for_join,
)
from ..datasets.three_d_front_slat_two_cohort import (
    ThreeDFrontSLatTwoCohortDataset,
)
from ..modules.slat_surface_field import SurfaceFieldSpec
from ..modules.slat_surface_field.bounded_cache import (
    BoundedSurfaceFieldCacheError,
    materialize_bounded_surface_field,
)
from ..utils.slat_3dfront_training import project_sparse_coords_original_camera
from ..utils.slat_occluded_amodal_contract import (
    array_payload_sha256,
    canonical_json_bytes,
    split_pair_key,
    square_crop_affine,
)
from ..utils.slat_occluded_amodal_join import _latent_payload_identities
from ..utils.slat_two_cohort_contract import build_common_controlled_image_pair
from .contract import TrustedV3ContractError, canonical_line
from .inventory import TrustedCandidateInventory
from .path_io import TrustedPathError, read_secure_regular_file
from .probe import (
    FatalTrustedV3Error,
    RecoverableTrustedPairError,
    stable_leaf_probe,
)


NORMALIZATION_EXPECTATION = Path(
    "datasets/3d-front/"
    "shape_latents/condition_runtime_expectation_v1.json"
)
NORMALIZATION_EXPECTATION_SHA256 = (
    "4998847cf652e1903ed7877ae377231767b8a9dc6b583d622e85e6825ebc6206"
)
NORMALIZATION_VALUE_SHA256 = (
    "8c17cb86f22e9cf2d93426fd5f1e5e8578449f01a2bb6da81d97ab2382f0d86f"
)
SURFACE_CONTROL = {
    "tau_cells": 4.0,
    "use_distance": True,
    "use_direction": True,
    "use_normal": True,
    "use_projected_distance": False,
    "normal_orientation": "raw_winding",
    "allowed_runtime_grid_resolutions": [64],
    "allow_runtime_grid_override": False,
}


def load_released_normalization() -> dict[str, list[float]]:
    """Read the released mean/std once through the shared-source trust gate."""
    try:
        snapshot = read_secure_regular_file(NORMALIZATION_EXPECTATION)
    except Exception as exc:
        raise FatalTrustedV3Error(
            "shared normalization expectation cannot be read",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        ) from exc
    if snapshot.sha256 != NORMALIZATION_EXPECTATION_SHA256:
        raise FatalTrustedV3Error(
            "shared normalization expectation changed",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        )
    try:
        document = json.loads(snapshot.payload.decode("utf-8"))
        value = document["released"]["normalization"]["value"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise FatalTrustedV3Error(
            "shared normalization expectation cannot decode",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        ) from exc
    if (
        not isinstance(value, dict)
        or set(value) != {"mean", "std"}
        or any(
            not isinstance(value[name], list) or len(value[name]) != 32
            for name in ("mean", "std")
        )
        or hashlib.sha256(canonical_line(value)).hexdigest()
        != NORMALIZATION_VALUE_SHA256
    ):
        raise FatalTrustedV3Error(
            "shared normalization value differs",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        )
    return {
        "mean": [float(item) for item in value["mean"]],
        "std": [float(item) for item in value["std"]],
    }


def _read_shared_scene_leaf(
    *,
    root: Path,
    relative_path: str,
    size_bytes: int,
    sha256: str,
    st_dev: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Authenticate one scene-wide leaf as fatal shared state, never fallback."""
    try:
        path = _safe_relative_path(root, relative_path)
        snapshot = read_secure_regular_file(path)
    except FatalTrustedV3Error as exc:
        if (str(exc.reason_code), str(exc.stage)) == (
            "FATAL_SHARED_SOURCE",
            "shared_source",
        ):
            raise
        raise FatalTrustedV3Error(
            "shared scene leaf path is unsafe",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        ) from exc
    except Exception as exc:
        raise FatalTrustedV3Error(
            "shared scene leaf cannot be read",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        ) from exc
    if (
        snapshot.size_bytes != int(size_bytes)
        or snapshot.sha256 != str(sha256)
        or (st_dev is not None and snapshot.device != int(st_dev))
    ):
        raise FatalTrustedV3Error(
            "shared scene leaf identity differs",
            reason_code="FATAL_SHARED_SOURCE",
            stage="shared_source",
        )
    return snapshot.payload, {
        "relative_path": relative_path,
        "file": {
            "size_bytes": int(snapshot.size_bytes),
            "sha256": snapshot.sha256,
            "st_dev": int(snapshot.device),
        },
    }


def _safe_relative_path(root: Path, relative_path: str) -> Path:
    """Resolve one already-container-bound leaf without accepting traversal."""
    relative = PurePosixPath(relative_path)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise FatalTrustedV3Error(
            "unsafe pair-local relative path",
            reason_code="FATAL_SYMLINK_RACE",
            stage="leaf_probe",
        )
    target = root.joinpath(*relative.parts)
    cursor = root
    for part in relative.parts[:-1]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise FatalTrustedV3Error(
                "pair-local parent contains a symlink",
                reason_code="FATAL_SYMLINK_RACE",
                stage="leaf_probe",
            )
    return target


def _recoverable(
    *,
    root: Path,
    relative_path: str,
    reason_code: str,
    stage: str,
    observed_exception_class: str | None = None,
) -> None:
    """Confirm the same pair-local failure twice before permitting fallback."""
    try:
        result = stable_leaf_probe(
            root=root,
            relative_path=relative_path,
            reason_code=reason_code,
            stage=stage,
            observed_exception_class=observed_exception_class,
        )
    except FatalTrustedV3Error:
        raise
    except Exception as exc:
        raise FatalTrustedV3Error("pair-local failure was not probe-stable") from exc
    missing = reason_code == "ROW_LOCAL_LEAF_MISSING_STABLE"
    if missing != (result.payload is None):
        raise FatalTrustedV3Error("stable probe result does not match failure kind")
    raise RecoverableTrustedPairError(reason_code, stage, result.observations)


def _read_pair_leaf(
    *,
    root: Path,
    relative_path: str,
    expected: Mapping[str, Any],
    open_stage: str,
    digest_stage: str,
) -> tuple[bytes, dict[str, Any]]:
    """Read and authenticate one retry-eligible final leaf."""
    target = _safe_relative_path(root, relative_path)
    try:
        snapshot = read_secure_regular_file(target, allow_empty=True)
    except (OSError, TrustedPathError):
        _recoverable(
            root=root,
            relative_path=relative_path,
            reason_code="ROW_LOCAL_LEAF_MISSING_STABLE",
            stage=open_stage,
            observed_exception_class="FileNotFoundError",
        )
        raise AssertionError("unreachable")
    observed = {
        "size_bytes": int(snapshot.size_bytes),
        "sha256": snapshot.sha256,
        "st_dev": int(snapshot.device),
    }
    compared = {
        name: expected[name]
        for name in ("size_bytes", "sha256", "st_dev")
        if name in expected
    }
    if any(observed[name] != value for name, value in compared.items()):
        _recoverable(
            root=root,
            relative_path=relative_path,
            reason_code="ROW_LOCAL_DIGEST_MISMATCH_STABLE",
            stage=digest_stage,
        )
    return snapshot.payload, observed


def _decode_npz_payload(
    payload: bytes,
    *,
    expected_names: set[str],
    root: Path,
    relative_path: str,
    decode_stage: str,
    schema_stage: str,
) -> dict[str, np.ndarray]:
    """Decode one NPZ while keeping decode and schema failures disjoint."""
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            names = set(archive.files)
            if names != expected_names:
                _recoverable(
                    root=root,
                    relative_path=relative_path,
                    reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                    stage=schema_stage,
                )
            return {
                name: np.ascontiguousarray(archive[name])
                for name in archive.files
            }
    except RecoverableTrustedPairError:
        raise
    except (ValueError, zipfile.BadZipFile, EOFError) as exc:
        exception_name = (
            "zipfile.BadZipFile"
            if isinstance(exc, zipfile.BadZipFile)
            else type(exc).__name__
        )
        _recoverable(
            root=root,
            relative_path=relative_path,
            reason_code="ROW_LOCAL_DECODE_INVALID_STABLE",
            stage=decode_stage,
            observed_exception_class=exception_name,
        )
    raise AssertionError("unreachable")


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    snapshot = read_secure_regular_file(path)
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise FatalTrustedV3Error(
            "shared file escaped its declared root",
            reason_code="FATAL_SYMLINK_RACE",
            stage="leaf_probe",
        ) from exc
    return {
        "relative_path": relative,
        "file": {
            "size_bytes": int(snapshot.size_bytes),
            "sha256": snapshot.sha256,
            "st_dev": int(snapshot.device),
        },
    }


def _sample_payload_sha256(sample: Mapping[str, Any]) -> str:
    """Hash model-facing values with explicit dtype/shape framing."""
    digest = hashlib.sha256(b"PIXAL3D-TRUSTED-V3-MATERIALIZED-SAMPLE\x00v1\x00")

    def add(name: str, value: Any) -> None:
        digest.update(len(name.encode("utf-8")).to_bytes(4, "big"))
        digest.update(name.encode("utf-8"))
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            array = tensor.numpy()
            header = {
                "kind": "tensor",
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "stride": list(tensor.stride()),
            }
            digest.update(canonical_line(header))
            digest.update(memoryview(array).cast("B"))
        elif isinstance(value, Mapping):
            for child in sorted(value):
                add(f"{name}.{child}", value[child])
        else:
            digest.update(canonical_line({"kind": "scalar", "value": value}))

    for key in sorted(sample):
        if not key.startswith("_"):
            add(key, sample[key])
    return digest.hexdigest()


class LegacyReferenceWrapper:
    """Rebuild exact runtime evidence, then call the frozen v2 ``_load_row``."""

    def __init__(
        self,
        inventory: TrustedCandidateInventory,
        *,
        normalization: Mapping[str, Any] | None = None,
        portable_source_relocation: bool = False,
    ) -> None:
        self.inventory = inventory
        self.portable_source_relocation = bool(portable_source_relocation)
        if self.portable_source_relocation:
            if normalization is None or hashlib.sha256(
                canonical_line(dict(normalization))
            ).hexdigest() != NORMALIZATION_VALUE_SHA256:
                raise FatalTrustedV3Error(
                    "portable normalization value differs",
                    reason_code="FATAL_SHARED_SOURCE",
                    stage="shared_source",
                )
            normalization = dict(normalization)
        else:
            released = load_released_normalization()
            if normalization is not None and dict(normalization) != released:
                raise FatalTrustedV3Error(
                    "configured normalization differs from released source",
                    reason_code="FATAL_SHARED_SOURCE",
                    stage="shared_source",
                )
            normalization = released
        loader = object.__new__(ThreeDFrontSLatTwoCohortDataset)
        loader.source_roots = {
            "raw": inventory.raw_root,
            "geometry": inventory.geometry_root,
            "latent": inventory.latent_root,
            "surface": inventory.surface_payload_root,
        }
        loader.surface_field_spec = SurfaceFieldSpec.from_value(
            SURFACE_CONTROL, nominal_grid_resolution=64
        )
        loader.surface_query_runtime_digest = inventory.surface_root[
            "query_runtime_identity_digest"
        ]
        loader.mean = torch.tensor(
            normalization["mean"], dtype=torch.float32
        ).reshape(1, 32)
        loader.std = torch.tensor(
            normalization["std"], dtype=torch.float32
        ).reshape(1, 32)
        loader._last_debug_sample = None
        loader.generic_interaction_type_id = 0
        loader.allow_portable_source_relocation = (
            self.portable_source_relocation
        )
        self.loader = loader

    def build_legacy_row(self, pair_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Decode one physical pair and seal every value consumed by `_load_row`."""
        inventory = self.inventory
        scene_id, target_id, view_index = split_pair_key(pair_key)
        try:
            scene = inventory.scene_views[(scene_id, view_index)]
            camera_relative = str(scene["camera_relative_path"])
            camera_size = int(scene["camera_size"])
            camera_sha256 = str(scene["camera_sha256"])
            scene_relative = str(scene["scene_rgb_relative_path"])
            scene_size = int(scene["scene_rgb_size"])
            scene_sha256 = str(scene["scene_rgb_sha256"])
            owner_relative = str(scene["instance_relative_path"])
            owner_size = int(scene["instance_size"])
            owner_sha256 = str(scene["instance_sha256"])
        except Exception as exc:
            raise FatalTrustedV3Error(
                "shared scene binding cannot decode",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc
        camera_payload, camera_ref = _read_shared_scene_leaf(
            root=inventory.raw_root,
            relative_path=camera_relative,
            size_bytes=camera_size,
            sha256=camera_sha256,
            st_dev=scene.get("camera_st_dev"),
        )
        scene_payload, scene_ref = _read_shared_scene_leaf(
            root=inventory.raw_root,
            relative_path=scene_relative,
            size_bytes=scene_size,
            sha256=scene_sha256,
            st_dev=scene.get("scene_rgb_st_dev"),
        )
        owner_payload, owner_ref = _read_shared_scene_leaf(
            root=inventory.raw_root,
            relative_path=owner_relative,
            size_bytes=owner_size,
            sha256=owner_sha256,
            st_dev=scene.get("instance_st_dev"),
        )
        try:
            camera, declared_objects = _camera_contract(camera_payload)
            scene_rgb = _decode_rgb(scene_payload)
            owner = _decode_instance(owner_payload)
        except Exception as exc:
            raise FatalTrustedV3Error(
                "shared scene payload cannot decode",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc
        expected_declared = scene.get("declared_instance_ids_sha256")
        if expected_declared is not None and hashlib.sha256(
            canonical_line(list(declared_objects))
        ).hexdigest() != str(expected_declared):
            raise FatalTrustedV3Error(
                "shared camera object declaration differs",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            )

        latent = inventory.latent_rows[pair_key]
        latent_path = (
            Path(latent["object_manifest_path"]).parent / str(latent["latent_path"])
        )
        latent_relative = latent_path.relative_to(inventory.latent_root).as_posix()
        latent_payload, latent_file = _read_pair_leaf(
            root=inventory.latent_root,
            relative_path=latent_relative,
            expected={
                "size_bytes": int(latent["latent_size_bytes"]),
                "sha256": str(latent["latent_sha256"]),
            },
            open_stage="latent_open",
            digest_stage="latent_digest",
        )
        latent_ref = {
            "relative_path": latent_relative,
            "file": latent_file,
        }
        latent_arrays = _decode_npz_payload(
            latent_payload,
            expected_names={"coords", "feats"},
            root=inventory.latent_root,
            relative_path=latent_relative,
            decode_stage="latent_decode",
            schema_stage="latent_schema",
        )
        coords = np.ascontiguousarray(latent_arrays["coords"])
        feats = np.ascontiguousarray(latent_arrays["feats"])
        if (
            coords.dtype != np.int32
            or coords.ndim != 2
            or coords.shape[1] != 3
            or feats.dtype != np.float32
            or feats.shape != (coords.shape[0], 32)
            or coords.shape[0] != int(latent["token_count"])
        ):
            _recoverable(
                root=inventory.latent_root,
                relative_path=latent_relative,
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="latent_schema",
            )
        latent_hashes = _latent_payload_identities(coords, feats)
        if (
            latent_hashes["manifest_coords_raw_sha256"]
            != latent["coords_payload_sha256"]
            or latent_hashes["manifest_payload_raw_sha256"]
            != latent["coords_feats_payload_sha256"]
        ):
            _recoverable(
                root=inventory.latent_root,
                relative_path=latent_relative,
                reason_code="ROW_LOCAL_PREDICATE_INVALID_STABLE",
                stage="latent_pair_identity",
            )

        _, target_relative, target_expected = inventory._target_metadata(pair_key)
        target_payload, target_file = _read_pair_leaf(
            root=inventory.raw_root,
            relative_path=target_relative,
            expected=target_expected,
            open_stage="target_rgba_open",
            digest_stage="target_rgba_digest",
        )
        target_ref = {
            "relative_path": target_relative,
            "file": target_file,
        }
        try:
            target_rgb, target_alpha, amodal = _decode_amodal_rgba(target_payload)
        except FixedGridOccludedAmodalDatasetError as exc:
            cause = exc.__cause__
            if isinstance(cause, UnidentifiedImageError):
                exception_name = "PIL.UnidentifiedImageError"
                reason = "ROW_LOCAL_DECODE_INVALID_STABLE"
                stage = "target_rgba_decode"
            elif type(cause) is ValueError:
                exception_name = "ValueError"
                reason = "ROW_LOCAL_DECODE_INVALID_STABLE"
                stage = "target_rgba_decode"
            elif cause is None:
                exception_name = None
                reason = "ROW_LOCAL_SCHEMA_INVALID_STABLE"
                stage = "target_rgba_schema"
            else:
                raise FatalTrustedV3Error(
                    "unclassified target raster decoder failure"
                ) from exc
            _recoverable(
                root=inventory.raw_root,
                relative_path=target_relative,
                reason_code=reason,
                stage=stage,
                observed_exception_class=exception_name,
            )
            raise AssertionError("unreachable")
        if not bool(amodal.any()):
            _recoverable(
                root=inventory.raw_root,
                relative_path=target_relative,
                reason_code="ROW_LOCAL_PREDICATE_INVALID_STABLE",
                stage="amodal_nonempty",
            )
        target_rgba = np.ascontiguousarray(
            np.concatenate([target_rgb, target_alpha[..., None]], axis=-1)
        )
        geometry = inventory.geometry_rows[pair_key]
        condition_path = Path(geometry["condition_path"])
        object_path = Path(geometry["object_manifest_path"])
        condition_relative = condition_path.relative_to(
            inventory.geometry_root
        ).as_posix()
        object_relative = object_path.relative_to(
            inventory.geometry_root
        ).as_posix()
        geometry_pair = dict(geometry["pair"])
        object_payload, object_file = _read_pair_leaf(
            root=inventory.geometry_root,
            relative_path=object_relative,
            expected=geometry["object_manifest_file"],
            open_stage="pair_local_geometry_open",
            digest_stage="pair_local_geometry_digest",
        )
        try:
            geometry_document = json.loads(object_payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            exception_name = (
                "json.JSONDecodeError"
                if isinstance(exc, json.JSONDecodeError)
                else type(exc).__name__
            )
            _recoverable(
                root=inventory.geometry_root,
                relative_path=object_relative,
                reason_code="ROW_LOCAL_DECODE_INVALID_STABLE",
                stage="pair_local_geometry_decode",
                observed_exception_class=exception_name,
            )
            raise AssertionError("unreachable")
        if (
            not isinstance(geometry_document, Mapping)
            or not isinstance(geometry_document.get("instance_label"), int)
            or isinstance(geometry_document.get("instance_label"), bool)
            or not isinstance(geometry_document.get("pairs"), Mapping)
            or str(view_index) not in geometry_document["pairs"]
            or not isinstance(geometry_document["pairs"][str(view_index)], Mapping)
        ):
            _recoverable(
                root=inventory.geometry_root,
                relative_path=object_relative,
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="pair_local_geometry_schema",
            )
        pair_source = dict(geometry_document["pairs"][str(view_index)])
        if pair_source != geometry_pair:
            _recoverable(
                root=inventory.geometry_root,
                relative_path=object_relative,
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="pair_local_geometry_schema",
            )
        target_instance_id = int(geometry_document["instance_label"])
        if target_id not in declared_objects or (
            declared_objects.index(target_id) + 1 != target_instance_id
        ):
            _recoverable(
                root=inventory.geometry_root,
                relative_path=object_relative,
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="pair_local_geometry_schema",
            )
        visible = np.ascontiguousarray(owner == target_instance_id)
        if bool((visible & ~amodal).any()):
            _recoverable(
                root=inventory.raw_root,
                relative_path=target_relative,
                reason_code="ROW_LOCAL_PREDICATE_INVALID_STABLE",
                stage="visible_inside_amodal",
            )
        pair = build_common_controlled_image_pair(
            scene_rgb,
            target_rgb,
            target_alpha,
            owner,
            target_instance_id=target_instance_id,
            declared_instance_ids=tuple(range(1, len(declared_objects) + 1)),
        )
        visible_pixels = int(pair.roles.visible.sum())
        amodal_pixels = int(pair.roles.amodal.sum())
        known_occluder_pixels = int(
            np.count_nonzero(pair.roles.revealed & (owner != 0))
        )
        _, full_to_crop = square_crop_affine(amodal)

        condition_payload, condition_file = _read_pair_leaf(
            root=inventory.geometry_root,
            relative_path=condition_relative,
            expected={"sha256": str(geometry_pair["condition_sha256"])},
            open_stage="pair_local_geometry_open",
            digest_stage="pair_local_geometry_digest",
        )
        condition_ref = {
            "relative_path": condition_relative,
            "file": condition_file,
        }
        object_ref = {
            "relative_path": object_relative,
            "file": object_file,
        }
        condition_arrays = _decode_npz_payload(
            condition_payload,
            expected_names=set(
                _json_pair_array_names(inventory.paths.geometry_manifest)
            ),
            root=inventory.geometry_root,
            relative_path=condition_relative,
            decode_stage="pair_local_geometry_decode",
            schema_stage="pair_local_geometry_schema",
        )
        local_to_world = np.ascontiguousarray(latent["local_to_world"], dtype=np.float64)
        if (
            not np.array_equal(
                np.ascontiguousarray(condition_arrays["full_to_crop"]), full_to_crop
            )
            or not np.array_equal(
                np.ascontiguousarray(condition_arrays["local_to_world"]),
                local_to_world,
            )
        ):
            _recoverable(
                root=inventory.geometry_root,
                relative_path=condition_relative,
                reason_code="ROW_LOCAL_PREDICATE_INVALID_STABLE",
                stage="sealed_transform_projection",
            )

        intrinsics = np.ascontiguousarray(camera["intrinsics_K"], dtype=np.float64)
        cam2world = np.ascontiguousarray(
            camera["views"][view_index]["cam2world"], dtype=np.float64
        )
        projection = project_sparse_coords_original_camera(
            coords,
            local_to_world=local_to_world,
            cam2world=cam2world,
            intrinsics=intrinsics,
            full_to_crop=full_to_crop,
            grid_resolution=64,
            crop_size=512,
        )
        queries = projection.get("feature_queries_ndc")
        camera_depth = projection.get("camera_depth")
        in_crop_value = projection.get("in_crop_mask")
        if (
            not isinstance(queries, np.ndarray)
            or queries.dtype != np.float32
            or queries.shape != (coords.shape[0], 2)
            or not queries.flags.c_contiguous
            or not isinstance(camera_depth, np.ndarray)
            or camera_depth.dtype != np.float32
            or camera_depth.shape != (coords.shape[0],)
            or not camera_depth.flags.c_contiguous
            or not isinstance(in_crop_value, np.ndarray)
            or in_crop_value.dtype != np.uint8
            or in_crop_value.shape != (coords.shape[0],)
            or not in_crop_value.flags.c_contiguous
        ):
            _recoverable(
                root=inventory.geometry_root,
                relative_path=condition_relative,
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="projection_pair_schema",
            )
        finite = np.isfinite(projection["feature_queries_ndc"]).all(axis=1) & np.isfinite(
            projection["camera_depth"]
        )
        front = np.ascontiguousarray(
            finite & (projection["camera_depth"] > np.float32(0.0)), dtype=np.uint8
        )
        in_crop = np.ascontiguousarray(projection["in_crop_mask"], dtype=np.uint8)

        surface = inventory.surface_rows[pair_key]
        surface_path = inventory.surface_payload_root / surface["relative_scene_shard"]
        surface_ref = _file_record(surface_path, inventory.surface_payload_root)
        if surface_ref["file"]["sha256"] != surface["scene_shard_sha256"]:
            raise FatalTrustedV3Error("shared surface scene shard digest differs")
        arrays, surface_metadata = load_bounded_scene_arrays_for_join(
            scene_path=surface_path,
            scene_sha256=surface["scene_shard_sha256"],
        )
        ordinal = int(surface["pair_ordinal"])
        surface_pairs = surface_metadata.get("pairs")
        if (
            not isinstance(surface_pairs, list)
            or ordinal < 0
            or ordinal >= len(surface_pairs)
            or not isinstance(surface_pairs[ordinal], Mapping)
        ):
            _recoverable(
                root=inventory.surface_payload_root,
                relative_path=str(surface["relative_scene_shard"]),
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="surface_pair_schema",
            )
        surface_pair = surface_pairs[ordinal]
        identity_fields = {
            "pair_key": pair_key,
            "logical_key": surface["logical_key"],
            "latent_coords_sha256": surface["latent_coords_sha256"],
            "latent_payload_sha256": surface["latent_payload_sha256"],
            "target_transform_sha256": surface["target_transform_sha256"],
            "context_closure_sha256": surface["context_closure_sha256"],
        }
        if any(surface_pair.get(name) != value for name, value in identity_fields.items()):
            _recoverable(
                root=inventory.surface_payload_root,
                relative_path=str(surface["relative_scene_shard"]),
                reason_code="ROW_LOCAL_PREDICATE_INVALID_STABLE",
                stage="surface_pair_identity",
            )
        try:
            cache, _, _ = load_bounded_pair_from_loaded_scene(
                arrays=arrays,
                metadata=surface_metadata,
                pair_ordinal=ordinal,
                expected_logical_key=BoundedPairLogicalKey.from_mapping(
                    surface["logical_key"]
                ),
                expected_pair_key=pair_key,
                expected_query_runtime_identity_digest=inventory.surface_root[
                    "query_runtime_identity_digest"
                ],
                expected_latent_file_identity={
                    "path": str(latent_path),
                    **latent_ref["file"],
                },
                expected_latent_coords_sha256=surface["latent_coords_sha256"],
                expected_latent_payload_sha256=surface["latent_payload_sha256"],
                expected_target_transform_sha256=surface["target_transform_sha256"],
                expected_context_closure_sha256=surface[
                    "context_closure_sha256"
                ],
                allow_latent_file_relocation=(
                    self.portable_source_relocation
                ),
            )
            surface_features = materialize_bounded_surface_field(
                coords=coords, cache=cache, spec=self.loader.surface_field_spec
            )
        except (BoundedSurfaceFieldSidecarError, BoundedSurfaceFieldCacheError):
            _recoverable(
                root=inventory.surface_payload_root,
                relative_path=str(surface["relative_scene_shard"]),
                reason_code="ROW_LOCAL_SCHEMA_INVALID_STABLE",
                stage="surface_pair_schema",
            )
            raise AssertionError("unreachable")
        row_start = 0
        row_stop = int(cache.row_index.shape[0])

        row = {
            "schema_version": "pixal3d_slat_occluded_amodal_join_row_v2",
            "pair_key": pair_key,
            "scene_id": scene_id,
            "room_id": scene_id.split("/", 1)[1],
            "target_id": target_id,
            "view_index": view_index,
            "target_instance_id": target_instance_id,
            "latent": {
                **latent_ref,
                "coords_dtype": str(coords.dtype),
                "coords_shape": list(coords.shape),
                "feats_dtype": str(feats.dtype),
                "feats_shape": list(feats.shape),
                "coords_payload_sha256": latent_hashes["contract_coords_sha256"],
                "feats_payload_sha256": latent_hashes["contract_feats_sha256"],
                "coords_feats_payload_sha256": latent_hashes["contract_payload_sha256"],
            },
            "surface": {
                **surface_ref,
                "pair_ordinal": int(surface["pair_ordinal"]),
                "logical_key": surface["logical_key"],
                "row_start": row_start,
                "row_stop": row_stop,
                "coords_dtype": str(coords.dtype),
                "coords_shape": list(coords.shape),
                "coords_payload_sha256": array_payload_sha256(coords),
                "features_dtype": str(surface_features.dtype),
                "features_shape": list(surface_features.shape),
                "features_payload_sha256": array_payload_sha256(surface_features),
                "cache_payload_sha256": surface["cache_payload_sha256"],
                "target_transform_sha256": surface["target_transform_sha256"],
                "context_closure_sha256": surface["context_closure_sha256"],
                "latent_coords_sha256": surface["latent_coords_sha256"],
                "latent_payload_sha256": surface["latent_payload_sha256"],
            },
            "geometry": {
                "pair_identity": {
                    "scene_id": scene_id,
                    "target_id": target_id,
                    "view_index": view_index,
                    "pair_schema_version": pair_source["schema_version"],
                    "pair_payload_sha256": hashlib.sha256(
                        canonical_json_bytes(pair_source)
                    ).hexdigest(),
                },
                "condition_relative_path": condition_ref["relative_path"],
                "condition_file": condition_ref["file"],
                "object_manifest_relative_path": object_ref["relative_path"],
                "object_manifest_file": object_ref["file"],
                "full_to_crop": full_to_crop.tolist(),
                "full_to_crop_dtype": str(full_to_crop.dtype),
                "full_to_crop_shape": list(full_to_crop.shape),
                "full_to_crop_payload_sha256": array_payload_sha256(full_to_crop),
                "feature_queries_ndc_dtype": str(projection["feature_queries_ndc"].dtype),
                "feature_queries_ndc_shape": list(projection["feature_queries_ndc"].shape),
                "feature_queries_ndc_payload_sha256": array_payload_sha256(
                    projection["feature_queries_ndc"]
                ),
                "front_mask_dtype": str(front.dtype),
                "front_mask_shape": list(front.shape),
                "front_mask_payload_sha256": array_payload_sha256(front),
                "in_crop_mask_dtype": str(in_crop.dtype),
                "in_crop_mask_shape": list(in_crop.shape),
                "in_crop_mask_payload_sha256": array_payload_sha256(in_crop),
                "local_to_world": local_to_world.tolist(),
                "local_to_world_dtype": str(local_to_world.dtype),
                "local_to_world_shape": list(local_to_world.shape),
                "local_to_world_payload_sha256": array_payload_sha256(local_to_world),
            },
            "camera": {
                **camera_ref,
                "intrinsics_K": intrinsics.tolist(),
                "intrinsics_dtype": str(intrinsics.dtype),
                "intrinsics_shape": list(intrinsics.shape),
                "intrinsics_payload_sha256": array_payload_sha256(intrinsics),
                "cam2world": cam2world.tolist(),
                "cam2world_dtype": str(cam2world.dtype),
                "cam2world_shape": list(cam2world.shape),
                "cam2world_payload_sha256": array_payload_sha256(cam2world),
            },
            "image_sources": {
                "scene_rgb": {
                    **scene_ref,
                    "decoded_dtype": str(scene_rgb.dtype),
                    "decoded_shape": list(scene_rgb.shape),
                    "decoded_payload_sha256": array_payload_sha256(scene_rgb),
                },
                "owner": {
                    **owner_ref,
                    "decoded_dtype": str(owner.dtype),
                    "decoded_shape": list(owner.shape),
                    "decoded_payload_sha256": array_payload_sha256(owner),
                },
                "target_rgba": {
                    **target_ref,
                    "decoded_dtype": str(target_rgba.dtype),
                    "decoded_shape": list(target_rgba.shape),
                    "decoded_payload_sha256": array_payload_sha256(target_rgba),
                },
            },
            "eligibility": {
                "visible_pixels": visible_pixels,
                "amodal_pixels": amodal_pixels,
                "known_occluder_pixels": known_occluder_pixels,
                "partial_eligible": pair_key in inventory.partial_keys,
            },
            "source_artifact_sha256": {
                "eligibility_receipt": inventory.containers["science"]["manifest_sha256"],
                "latent_snapshot": inventory.containers["latent"]["manifest_sha256"],
                "surface_index": inventory.containers["surface"]["manifest_sha256"],
                "geometry_manifest": inventory.containers["geometry"]["manifest_sha256"],
            },
        }
        exact = {
            "coords_payload_sha256": latent_hashes["contract_coords_sha256"],
            "feats_payload_sha256": latent_hashes["contract_feats_sha256"],
            "coords_feats_payload_sha256": latent_hashes["contract_payload_sha256"],
            "surface_span": (row_start, row_stop),
            "projection_sha256": array_payload_sha256(
                projection["feature_queries_ndc"], front, in_crop
            ),
        }
        return row, exact

    def load(
        self,
        pair_key: str,
        *,
        audit_variant: str,
        occurrence: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        mapping = {
            "partial": "partial",
            "complete_shared": "complete",
            "complete_only": "complete",
        }
        if audit_variant not in mapping:
            raise TrustedV3ContractError("unknown audit variant")
        row, exact = self.build_legacy_row(pair_key)
        sample = self.loader._load_row(
            row, variant=mapping[audit_variant], occurrence=int(occurrence)
        )
        debug = dict(self.loader._last_debug_sample or {})
        debug.update(
            {
                "legacy_row": row,
                "legacy_join_row_sha256": hashlib.sha256(
                    canonical_json_bytes(row)
                ).hexdigest(),
                "materialized_payload_sha256": _sample_payload_sha256(sample),
                "exact_compact_metadata": exact,
            }
        )
        return sample, debug


_GEOMETRY_ARRAY_NAMES: dict[Path, tuple[str, ...]] = {}


def _json_pair_array_names(manifest: Path) -> tuple[str, ...]:
    path = Path(manifest)
    cached = _GEOMETRY_ARRAY_NAMES.get(path)
    if cached is None:
        try:
            value = json.loads(
                read_secure_regular_file(path).payload.decode("utf-8")
            )
            cached = tuple(str(name) for name in value["pair_array_names"])
        except Exception as exc:
            raise FatalTrustedV3Error(
                "shared geometry manifest cannot be read",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc
        _GEOMETRY_ARRAY_NAMES[path] = cached
    return cached


__all__ = [
    "LegacyReferenceWrapper",
    "NORMALIZATION_EXPECTATION",
    "NORMALIZATION_EXPECTATION_SHA256",
    "NORMALIZATION_VALUE_SHA256",
    "SURFACE_CONTROL",
    "load_released_normalization",
]
