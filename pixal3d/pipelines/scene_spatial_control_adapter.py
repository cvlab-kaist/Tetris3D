"""Strict local bridge from spatial SS occupancy to the released Pixal3D cascade."""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import math
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping

if TYPE_CHECKING:
    from .pixal3d_image_to_3d import Pixal3DImageTo3DPipeline

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from ..inference.atomic_io import StableFileReadError, read_stable_regular_file
from ..inference.checkpoint import (
    MOGE_BRIDGE_VERSION,
    RELEASED_CASCADE_SCHEMA,
    SpatialCheckpointError,
    ValidatedSpatialReceipt,
    receipt_sha256,
    require_validated_spatial_receipt,
    validate_receipt_file_identity,
    validate_spatial_receipt_preflight,
)
from ..inference.generation import SparseStructureGeneration
from ..inference.scene_placement import (
    O_VOXEL_AXIS_BRIDGE_VERSION,
    O_VOXEL_GLB_TO_MODEL_NATIVE,
    o_voxel_glb_to_world_matrix,
)
from ..modules import sparse as sp
from ..modules.spatial_control.state_validation import validate_strict_state_dict
from ..utils.safetensors_compat import load_file_compatible
from . import samplers


@dataclass(frozen=True)
class LegacyCameraEstimate:
    """Released three-scalar crop-camera bridge plus mismatch evidence."""

    camera_angle_x: float
    distance: float
    mesh_scale: float
    audit: dict[str, object]

    def as_pipeline_mapping(self) -> dict[str, float]:
        return {
            "camera_angle_x": self.camera_angle_x,
            "distance": self.distance,
            "mesh_scale": self.mesh_scale,
        }


@dataclass(frozen=True)
class ReleasedCascadeGeneration:
    """One released shape/texture result seeded by spatial R32 occupancy."""

    mesh: object
    resolution: int
    camera: LegacyCameraEstimate
    audit: dict[str, object]


def _tensor_sha256(value: torch.Tensor) -> str:
    array = np.ascontiguousarray(value.detach().float().cpu().numpy(), dtype="<f4")
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _require_cascade(receipt: Mapping[str, Any]) -> Mapping[str, Any]:
    cascade = receipt.get("released_cascade")
    if (
        not isinstance(cascade, Mapping)
        or cascade.get("schema_version") != RELEASED_CASCADE_SCHEMA
    ):
        raise SpatialCheckpointError("receipt has no sealed released cascade")
    return cascade


def _validate_released_storage_schema(
    state: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> tuple[str, ...]:
    """Validate immutable on-disk schema before any runtime dtype conversion."""
    missing = set(target) - set(state)
    unexpected = set(state) - set(target)
    allowed_missing = {"rope_phases"} if missing == {"rope_phases"} else set()
    if missing != allowed_missing or unexpected:
        raise RuntimeError(
            f"{label} storage keys mismatch: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    shape_mismatch = {
        key: (tuple(state[key].shape), tuple(target[key].shape))
        for key in state
        if key in target and state[key].shape != target[key].shape
    }
    if shape_mismatch:
        raise RuntimeError(f"{label} storage shape mismatch: {shape_mismatch}")
    source_dtypes = {value.dtype for value in state.values()}
    if "flow_model" in label:
        expected_storage = {torch.float32}
    elif label in {"shape_slat_decoder", "tex_slat_decoder"}:
        expected_storage = {torch.float16}
    else:
        raise RuntimeError(f"no released storage-dtype policy for {label}")
    if source_dtypes != expected_storage:
        raise RuntimeError(
            f"{label} storage dtype profile drifted: {sorted(map(str, source_dtypes))}"
        )
    if allowed_missing:
        rope = target["rope_phases"]
        if rope.dtype != torch.complex64:
            raise RuntimeError(f"{label} omitted rope_phases is not target C64")
    return tuple(sorted(allowed_missing))


def _load_released_state_strict(model: nn.Module, state_path: Path, label: str) -> None:
    """Load a verified storage state with an explicit runtime dtype materialization."""
    state = load_file_compatible(state_path, device="cpu")
    target = model.state_dict()
    allowed_missing = _validate_released_storage_schema(
        state, target, label=label
    )
    converted_keys = []
    for key in sorted(state):
        runtime_dtype = target[key].dtype
        if state[key].dtype != runtime_dtype:
            state[key] = state[key].to(dtype=runtime_dtype)
            converted_keys.append(key)
    comparison_target = {
        key: value for key, value in target.items() if key not in allowed_missing
    }
    validate_strict_state_dict(
        state,
        comparison_target,
        label=f"{label} materialized runtime state",
    )
    if allowed_missing:
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.missing_keys != ["rope_phases"] or incompatible.unexpected_keys:
            raise RuntimeError(f"{label} C64 rope compatibility report drifted")
    else:
        model.load_state_dict(state, strict=True)
    if converted_keys:
        warnings.warn(
            f"RELEASED DTYPE MATERIALIZATION [{label}]: explicitly converted "
            f"{len(converted_keys)} hash-verified storage tensors to config runtime "
            "dtypes; implicit load_state_dict casting was not used.",
            RuntimeWarning,
            stacklevel=2,
        )
    model._spatial_inference_load_audit = {
        "policy": "verified-storage-dtype-explicit-runtime-cast-v1",
        "converted_tensor_count": len(converted_keys),
        "storage_dtype": (
            "float32" if "flow_model" in label else "float16"
        ),
        "omitted_keys": list(allowed_missing),
    }
    del state


def _load_released_model(
    cascade: Mapping[str, Any],
    logical_name: str,
) -> nn.Module:
    models = cascade.get("models")
    if not isinstance(models, Mapping) or not isinstance(
        models.get(logical_name), Mapping
    ):
        raise SpatialCheckpointError(f"cascade model is missing: {logical_name}")
    row = models[logical_name]
    config_row = row["config"]
    weights_row = row["weights"]
    validate_receipt_file_identity(
        config_row, label=f"{logical_name} config pre-load"
    )
    validate_receipt_file_identity(
        weights_row, label=f"{logical_name} weights pre-load"
    )
    config_path = Path(str(config_row["path"]))
    weights_path = Path(str(weights_row["path"]))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("name"), str)
        or not isinstance(config.get("args"), dict)
    ):
        raise SpatialCheckpointError(f"invalid model config: {logical_name}")
    from .. import models as model_registry

    try:
        model_class = getattr(model_registry, config["name"])
    except AttributeError as exc:
        raise SpatialCheckpointError(
            f"unsupported released model class: {config['name']}"
        ) from exc
    model = model_class(**config["args"])
    _load_released_state_strict(model, weights_path, logical_name)
    validate_receipt_file_identity(
        config_row, label=f"{logical_name} config post-load"
    )
    validate_receipt_file_identity(
        weights_row, label=f"{logical_name} weights post-load"
    )
    return model.eval().requires_grad_(False).cpu()


def _namespace_modules(namespace: str) -> dict[str, object]:
    prefix = f"{namespace}."
    return {
        name: module
        for name, module in sys.modules.items()
        if name == namespace or name.startswith(prefix)
    }


def _reject_preloaded_namespace(namespace: str, *, label: str) -> None:
    """Reject both foreign and same-root cached code before a sealed import."""
    loaded = sorted(_namespace_modules(namespace))
    if loaded:
        raise SpatialCheckpointError(
            f"{label} namespace is already loaded and cannot be authenticated: "
            f"{loaded}"
        )


def _validate_loaded_namespace(
    namespace: str,
    *,
    source_root: Path,
    source_closure: Mapping[str, Mapping[str, object]],
    namespace_packages: Mapping[str, Path],
    label: str,
) -> tuple[str, ...]:
    """Bind every actually imported namespace module to one sealed source row."""
    root = source_root.resolve(strict=True)
    loaded = _namespace_modules(namespace)
    if namespace not in loaded:
        raise SpatialCheckpointError(f"{label} root package was not imported")
    validated = []
    for module_name, module in sorted(loaded.items()):
        source_value = getattr(module, "__file__", None)
        if not isinstance(source_value, str) or not source_value:
            expected_directory = namespace_packages.get(module_name)
            search_path = getattr(module, "__path__", None)
            if expected_directory is None or search_path is None:
                raise SpatialCheckpointError(
                    f"{label} module has no concrete source file: {module_name}"
                )
            try:
                resolved_search_path = tuple(
                    Path(value).resolve(strict=True) for value in search_path
                )
            except (OSError, ValueError, TypeError) as exc:
                raise SpatialCheckpointError(
                    f"{label} namespace package path is invalid: {module_name}"
                ) from exc
            if resolved_search_path != (expected_directory,):
                raise SpatialCheckpointError(
                    f"{label} namespace package has foreign search roots: "
                    f"{module_name}"
                )
            validated.append(module_name)
            continue
        source = Path(source_value).resolve(strict=True)
        try:
            relative = source.relative_to(root).as_posix()
        except ValueError as exc:
            raise SpatialCheckpointError(
                f"{label} module resolved outside sealed root: {module_name}"
            ) from exc
        row = source_closure.get(relative)
        if not isinstance(row, Mapping):
            raise SpatialCheckpointError(
                f"{label} imported source is absent from receipt: {relative}"
            )
        if Path(str(row.get("path", ""))).resolve(strict=True) != source:
            raise SpatialCheckpointError(
                f"{label} receipt path differs from imported module: {relative}"
            )
        validate_receipt_file_identity(
            row, label=f"{label} imported source {module_name}"
        )
        validated.append(module_name)
    return tuple(validated)


class _VerifiedSourceLoader(importlib.abc.Loader):
    """Execute only the stable source bytes authenticated by the receipt."""

    def __init__(
        self,
        *,
        fullname: str,
        source: Path,
        receipt_row: Mapping[str, object],
        executed_modules: set[str],
        label: str,
    ) -> None:
        self.fullname = fullname
        self.source = source
        self.receipt_row = receipt_row
        self.executed_modules = executed_modules
        self.label = label

    def create_module(self, spec):  # noqa: ANN001 - importlib Loader protocol
        return None

    def exec_module(self, module) -> None:  # noqa: ANN001 - Loader protocol
        expected_path = Path(str(self.receipt_row.get("path", "")))
        try:
            if expected_path.resolve(strict=True) != self.source:
                raise SpatialCheckpointError(
                    f"{self.label} receipt path differs from import source: "
                    f"{self.fullname}"
                )
            snapshot = read_stable_regular_file(self.source, allow_empty=True)
        except SpatialCheckpointError:
            raise
        except (OSError, ValueError, StableFileReadError) as exc:
            raise SpatialCheckpointError(
                f"{self.label} could not stable-read sealed source: "
                f"{self.fullname}"
            ) from exc
        if (
            snapshot.size_bytes != self.receipt_row.get("size_bytes")
            or snapshot.sha256 != self.receipt_row.get("sha256")
        ):
            raise SpatialCheckpointError(
                f"{self.label} source snapshot differs from receipt: "
                f"{self.fullname}"
            )
        try:
            code = compile(
                snapshot.payload,
                str(self.source),
                "exec",
                dont_inherit=True,
            )
            exec(code, module.__dict__)
        except SpatialCheckpointError:
            raise
        except Exception as exc:
            raise SpatialCheckpointError(
                f"{self.label} sealed source execution failed: {self.fullname}"
            ) from exc
        self.executed_modules.add(self.fullname)


class _VerifiedSourceFinder(importlib.abc.MetaPathFinder):
    """Resolve one package namespace while refusing bytecode/foreign loaders."""

    def __init__(
        self,
        *,
        namespace: str,
        source_root: Path,
        source_closure: Mapping[str, Mapping[str, object]],
        label: str,
    ) -> None:
        self.namespace = namespace
        self.source_root = source_root
        self.source_closure = source_closure
        self.label = label
        self.executed_modules: set[str] = set()
        self.namespace_packages: dict[str, Path] = {}

    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001
        if fullname != self.namespace and not fullname.startswith(
            f"{self.namespace}."
        ):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if (
            spec is not None
            and spec.loader is None
            and spec.submodule_search_locations is not None
        ):
            expected = self.source_root.joinpath(*fullname.split(".")).resolve(
                strict=True
            )
            try:
                locations = tuple(
                    Path(value).resolve(strict=True)
                    for value in spec.submodule_search_locations
                )
            except (OSError, ValueError, TypeError) as exc:
                raise SpatialCheckpointError(
                    f"{self.label} namespace package path is invalid: {fullname}"
                ) from exc
            if locations != (expected,):
                raise SpatialCheckpointError(
                    f"{self.label} namespace package has foreign search roots: "
                    f"{fullname}"
                )
            self.namespace_packages[fullname] = expected
            return spec
        if (
            spec is None
            or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
            or not isinstance(spec.origin, str)
            or not spec.origin.endswith(".py")
        ):
            raise SpatialCheckpointError(
                f"{self.label} import did not resolve to sealed Python source: "
                f"{fullname}"
            )
        try:
            source = Path(spec.origin).resolve(strict=True)
            relative = source.relative_to(self.source_root).as_posix()
        except (OSError, ValueError) as exc:
            raise SpatialCheckpointError(
                f"{self.label} import escaped sealed source root: {fullname}"
            ) from exc
        row = self.source_closure.get(relative)
        if not isinstance(row, Mapping):
            raise SpatialCheckpointError(
                f"{self.label} imported source is absent from receipt: {relative}"
            )
        spec.loader = _VerifiedSourceLoader(
            fullname=fullname,
            source=source,
            receipt_row=row,
            executed_modules=self.executed_modules,
            label=self.label,
        )
        spec.cached = None
        return spec


@contextmanager
def _verified_class_context(
    *,
    namespace: str,
    module_name: str,
    class_name: str,
    source_root: Path,
    source_closure: Mapping[str, Mapping[str, object]],
    label: str,
) -> Iterator[type]:
    """Keep source-only authentication active through model construction.

    Constructors can perform lazy package imports. The context therefore spans
    construction and state loading in the strict NAF/MoGe paths instead of
    authenticating only the entry module import.
    """
    root = source_root.resolve(strict=True)
    _reject_preloaded_namespace(namespace, label=label)
    finder = _VerifiedSourceFinder(
        namespace=namespace,
        source_root=root,
        source_closure=source_closure,
        label=label,
    )
    root_text = str(root)
    sys.path.insert(0, root_text)
    sys.meta_path.insert(0, finder)
    try:
        importlib.invalidate_caches()
        module = importlib.import_module(module_name)
        try:
            model_class = getattr(module, class_name)
        except AttributeError as exc:
            raise SpatialCheckpointError(
                f"{label} class is missing: {class_name}"
            ) from exc
        yield model_class
        validated = set(
            _validate_loaded_namespace(
                namespace,
                source_root=root,
                source_closure=source_closure,
                namespace_packages=finder.namespace_packages,
                label=label,
            )
        )
        authenticated = finder.executed_modules | set(finder.namespace_packages)
        if validated != authenticated:
            raise SpatialCheckpointError(
                f"{label} executed module set differs from verified source loads: "
                f"validated={sorted(validated)}, "
                f"authenticated={sorted(authenticated)}"
            )
    finally:
        try:
            sys.meta_path.remove(finder)
        except ValueError:
            pass
        try:
            sys.path.remove(root_text)
        except ValueError:
            pass


def _import_verified_class(
    *,
    namespace: str,
    module_name: str,
    class_name: str,
    source_root: Path,
    source_closure: Mapping[str, Mapping[str, object]],
    label: str,
):
    """One-shot compatibility wrapper around the source-only import context."""
    with _verified_class_context(
        namespace=namespace,
        module_name=module_name,
        class_name=class_name,
        source_root=source_root,
        source_closure=source_closure,
        label=label,
    ) as model_class:
        return model_class


def load_naf_strict(
    receipt: ValidatedSpatialReceipt,
    *,
    allow_development_posthoc: bool,
) -> nn.Module:
    """Construct local NAF directly; never call torch.hub or a network loader."""
    value = require_validated_spatial_receipt(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    cascade = _require_cascade(value)
    identity = cascade.get("naf")
    if not isinstance(identity, Mapping):
        raise SpatialCheckpointError("NAF identity is missing")
    rows = [("NAF checkpoint", identity["checkpoint"])] + [
        (f"NAF source {name}", row)
        for name, row in sorted(identity["source_closure"].items())
    ]
    for label, row in rows:
        validate_receipt_file_identity(row, label=f"{label} pre-load")
    source_closure = identity["source_closure"]
    naf_root = Path(str(identity["repository_root"]))
    with _verified_class_context(
        namespace="src",
        module_name="src.model.naf",
        class_name="NAF",
        source_root=naf_root,
        source_closure=source_closure,
        label="NAF",
    ) as naf_class:
        model = naf_class()
        state = torch.load(
            identity["checkpoint"]["path"],
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        validate_strict_state_dict(
            state, model.state_dict(), label="sealed local NAF"
        )
        model.load_state_dict(state, strict=True)
        del state
    for label, row in rows:
        validate_receipt_file_identity(row, label=f"{label} post-load")
    model._spatial_inference_receipt_sha256 = value["receipt_sha256"]
    return model.eval().requires_grad_(False).cpu()


def load_moge_strict(
    receipt: ValidatedSpatialReceipt,
    *,
    device: torch.device | str,
    allow_development_posthoc: bool,
) -> nn.Module:
    """Construct MoGe from its embedded config and exact local flat state."""
    value = require_validated_spatial_receipt(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    cascade = _require_cascade(value)
    identity = cascade.get("moge")
    if (
        not isinstance(identity, Mapping)
        or identity.get("bridge_version") != MOGE_BRIDGE_VERSION
    ):
        raise SpatialCheckpointError("MoGe bridge identity is missing")
    rows = [("MoGe checkpoint", identity["checkpoint"])] + [
        (f"MoGe source {name}", row)
        for name, row in sorted(identity["source_closure"].items())
    ]
    for label, row in rows:
        validate_receipt_file_identity(row, label=f"{label} pre-load")
    checkpoint = torch.load(
        identity["checkpoint"]["path"],
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if (
        not isinstance(checkpoint, Mapping)
        or not isinstance(checkpoint.get("model_config"), Mapping)
        or not isinstance(checkpoint.get("model"), Mapping)
    ):
        raise SpatialCheckpointError("MoGe checkpoint schema mismatch")
    config_digest = hashlib.sha256(
        json.dumps(
            checkpoint["model_config"],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if config_digest != identity.get("embedded_model_config_sha256"):
        raise SpatialCheckpointError("MoGe embedded config digest mismatch")
    source_closure = identity["source_closure"]
    moge_root = Path(str(identity["source_root"]))
    import_closure = {
        f"moge/{name}": row for name, row in source_closure.items()
    }
    with _verified_class_context(
        namespace="moge",
        module_name="moge.model.v2",
        class_name="MoGeModel",
        source_root=moge_root.parent,
        source_closure=import_closure,
        label="MoGe",
    ) as moge_class:
        model = moge_class(**dict(checkpoint["model_config"]))
        state = checkpoint["model"]
        validate_strict_state_dict(
            state, model.state_dict(), label="sealed local MoGe"
        )
        model.load_state_dict(state, strict=True)
        del checkpoint, state
    for label, row in rows:
        validate_receipt_file_identity(row, label=f"{label} post-load")
    model._spatial_inference_receipt_sha256 = value["receipt_sha256"]
    return model.eval().requires_grad_(False).to(device)


def _compute_f_pixels(camera_angle_x: float, resolution: int) -> float:
    focal_length = 16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0))
    return float((focal_length * resolution / 32.0).item())


def _legacy_distance(camera_angle_x: float, image_resolution: int = 512) -> float:
    rotation = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    )
    grid_point = torch.tensor([-1.0, 0.0, 0.0]) @ rotation.T
    grid_point = grid_point.to(torch.float32) / 2.0
    x_world, y_world = grid_point[0].item(), grid_point[1].item()
    x_target = 0.0
    x_ndc = x_target - image_resolution / 2.0
    return _compute_f_pixels(camera_angle_x, image_resolution) * x_world / x_ndc - y_world


@torch.inference_mode()
def estimate_legacy_crop_camera(
    crop_rgb_512: np.ndarray,
    *,
    full_to_crop: np.ndarray,
    scene_K: np.ndarray,
    moge_model: nn.Module,
    device: torch.device | str,
) -> LegacyCameraEstimate:
    """Run MoGe on the exact decoded crop tensor with no file/rembg/re-crop."""
    rgb = np.asarray(crop_rgb_512)
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("legacy MoGe input must be decoded uint8 [512,512,3]")
    tensor = (
        torch.from_numpy(np.array(rgb, copy=True, order="C"))
        .permute(2, 0, 1)
        .to(device=device, dtype=torch.float32)
        .div_(255.0)
    )
    output = moge_model.infer(tensor, use_fp16=True)
    intrinsics = output["intrinsics"].squeeze().detach().float().cpu().numpy()
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise RuntimeError("MoGe returned invalid normalized intrinsics")
    fx = float(intrinsics[0, 0]) * 512.0
    if not math.isfinite(fx) or fx <= 0:
        raise RuntimeError("MoGe returned non-positive focal length")
    camera_angle_x = 2.0 * math.atan(512.0 / (2.0 * fx))
    distance = _legacy_distance(camera_angle_x, 512)
    physical_crop_K = np.asarray(full_to_crop, dtype=np.float64) @ np.asarray(
        scene_K, dtype=np.float64
    )
    legacy_K = np.asarray(
        [
            [_compute_f_pixels(camera_angle_x, 512), 0.0, 256.0],
            [0.0, _compute_f_pixels(camera_angle_x, 512), 256.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    audit = {
        "schema_version": "legacy-crop-moge-camera-audit-v1",
        "bridge_version": MOGE_BRIDGE_VERSION,
        "moge_normalized_intrinsics": intrinsics.tolist(),
        "camera_angle_x": camera_angle_x,
        "distance": distance,
        "mesh_scale": 1.0,
        "physical_crop_K": physical_crop_K.tolist(),
        "legacy_conditioner_K": legacy_K.tolist(),
        "principal_point_error_pixels": (
            physical_crop_K[:2, 2] - legacy_K[:2, 2]
        ).tolist(),
        "intrinsic_frobenius_error": float(
            np.linalg.norm(physical_crop_K - legacy_K)
        ),
        "physical_projection_is_hard_gate": False,
    }
    return LegacyCameraEstimate(camera_angle_x, distance, 1.0, audit)


class OfflineLegacyProjConditioner(nn.Module):

    def __init__(
        self,
        *,
        dino_model: nn.Module,
        naf_model: nn.Module,
        image_size: int,
        grid_resolution: int,
        naf_target_size: int,
    ) -> None:
        super().__init__()
        from ..trainers.flow_matching.mixins.image_conditioned_proj import ProjGrid

        self.model = dino_model
        self.naf_model = naf_model
        self.image_size = int(image_size)
        self.grid_resolution = int(grid_resolution)
        self.naf_target_size = (int(naf_target_size), int(naf_target_size))
        self.use_naf_upsample = True
        self.patch_size = int(self.model.config.patch_size)
        self.patch_number = self.image_size // self.patch_size
        self.embed_dim = int(self.model.config.hidden_size)
        self.proj_channels = self.embed_dim * 2
        self.proj_grid = ProjGrid(
            grid_resolution=self.grid_resolution,
            image_resolution=self.image_size,
        )

    @staticmethod
    def _normalize(image: torch.Tensor) -> torch.Tensor:
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (image - mean) / std

    def _images(self, image) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            if image.ndim != 4:
                raise ValueError("conditioner tensor input must be BCHW")
            return image.to(next(self.model.parameters()).device)
        if not isinstance(image, list) or not all(
            isinstance(value, Image.Image) for value in image
        ):
            raise TypeError("conditioner input must be BCHW or list[PIL.Image]")
        arrays = []
        for value in image:
            resized = value.resize(
                (self.image_size, self.image_size), Image.Resampling.LANCZOS
            )
            array = np.asarray(resized.convert("RGB"), dtype=np.float32) / 255.0
            arrays.append(torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1))
        return torch.stack(arrays).to(next(self.model.parameters()).device)

    def _hidden(self, normalized: torch.Tensor) -> torch.Tensor:
        hidden = self.model.embeddings(normalized, bool_masked_pos=None)
        position = self.model.rope_embeddings(normalized)
        for layer in self.model.layer:
            hidden = layer(hidden, position_embeddings=position)
        return F.layer_norm(hidden, hidden.shape[-1:])

    @torch.inference_mode()
    def forward(
        self,
        image,
        *,
        camera_angle_x: torch.Tensor,
        distance: torch.Tensor,
        mesh_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self._images(image)
        hidden = self._hidden(self._normalize(raw))
        register_count = int(getattr(self.model.config, "num_register_tokens", 4))
        global_features = torch.cat(
            [hidden[:, :1], hidden[:, 1 : 1 + register_count]], dim=1
        )
        patches = hidden[:, 1 + register_count :].reshape(
            raw.shape[0], self.patch_number, self.patch_number, self.embed_dim
        )
        projected_lr = self.proj_grid(
            patches, camera_angle_x, distance, mesh_scale
        )
        high_resolution = self.naf_model(
            raw,
            patches.permute(0, 3, 1, 2),
            self.naf_target_size,
        )
        projected_hr = self.proj_grid(
            high_resolution,
            camera_angle_x,
            distance,
            mesh_scale,
            BHWC=False,
        )
        return global_features, torch.cat([projected_lr, projected_hr], dim=-1)


def _pipeline_args(cascade: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(cascade["pipeline"]["path"]))
    value = json.loads(path.read_text(encoding="utf-8"))
    try:
        args = value["args"]
    except (KeyError, TypeError) as exc:
        raise SpatialCheckpointError("sealed pipeline args are invalid") from exc
    if not isinstance(args, dict):
        raise SpatialCheckpointError("sealed pipeline args must be an object")
    return args


def build_released_cascade_pipeline(
    receipt: ValidatedSpatialReceipt,
    *,
    dino_model: nn.Module,
    naf_model: nn.Module,
    device: torch.device | str,
    allow_development_posthoc: bool,
    geometry_only: bool = False,
) -> Pixal3DImageTo3DPipeline:
    """Strict-load released downstream models and injected conditioners."""
    value = require_validated_spatial_receipt(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    expected_digest = value["receipt_sha256"]
    if getattr(naf_model, "_spatial_inference_receipt_sha256", None) != expected_digest:
        raise SpatialCheckpointError("NAF model is not receipt-bound")
    cascade = _require_cascade(value)
    if getattr(dino_model, "_spatial_inference_dino_identity", None) != cascade.get(
        "dino"
    ):
        raise SpatialCheckpointError(
            "DINO model is not bound to the receipt's local snapshot identity"
        )
    from .pixal3d_image_to_3d import Pixal3DImageTo3DPipeline

    shape_required = (
        "shape_slat_flow_model_512",
        "shape_slat_flow_model_1024",
        "shape_slat_decoder",
    )
    texture_required = (
        "tex_slat_flow_model_1024",
        "tex_slat_decoder",
    )
    required = (
        shape_required
        if geometry_only
        else shape_required + texture_required
    )
    models = {name: _load_released_model(cascade, name) for name in required}
    args = _pipeline_args(cascade)
    ss_spec = args["sparse_structure_sampler"]
    shape_spec = args["shape_slat_sampler"]
    tex_spec = args["tex_slat_sampler"]
    pipeline = Pixal3DImageTo3DPipeline(
        models=models,
        sparse_structure_sampler=getattr(samplers, ss_spec["name"])(
            **ss_spec["args"]
        ),
        shape_slat_sampler=getattr(samplers, shape_spec["name"])(
            **shape_spec["args"]
        ),
        tex_slat_sampler=getattr(samplers, tex_spec["name"])(
            **tex_spec["args"]
        ),
        sparse_structure_sampler_params=copy.deepcopy(ss_spec["params"]),
        shape_slat_sampler_params=copy.deepcopy(shape_spec["params"]),
        tex_slat_sampler_params=copy.deepcopy(tex_spec["params"]),
        shape_slat_normalization=copy.deepcopy(args["shape_slat_normalization"]),
        tex_slat_normalization=copy.deepcopy(args["tex_slat_normalization"]),
        low_vram=True,
        default_pipeline_type="1024_cascade",
    )
    pipeline.image_cond_model_shape_512 = OfflineLegacyProjConditioner(
        dino_model=dino_model,
        naf_model=naf_model,
        image_size=512,
        grid_resolution=32,
        naf_target_size=512,
    )
    pipeline.image_cond_model_shape_1024 = OfflineLegacyProjConditioner(
        dino_model=dino_model,
        naf_model=naf_model,
        image_size=1024,
        grid_resolution=64,
        naf_target_size=512,
    )
    if not geometry_only:
        pipeline.image_cond_model_tex_1024 = OfflineLegacyProjConditioner(
            dino_model=dino_model,
            naf_model=naf_model,
            image_size=1024,
            grid_resolution=64,
            naf_target_size=1024,
        )
    pipeline._device = torch.device(device)
    pipeline._spatial_inference_receipt_sha256 = expected_digest
    pipeline._spatial_geometry_only = bool(geometry_only)
    return pipeline


def _validate_r32_coords(coords: torch.Tensor) -> None:
    if coords.ndim != 2 or coords.shape[1] != 4 or coords.dtype != torch.int32:
        raise ValueError("R32 coords must be int32 [N,4]")
    if coords.numel() == 0:
        raise RuntimeError("spatial SS decoder produced empty R32 occupancy")
    if bool((coords[:, 0] != 0).any()) or bool(
        ((coords[:, 1:] < 0) | (coords[:, 1:] >= 32)).any()
    ):
        raise ValueError("R32 coords are outside batch-0 [0,31]^3")
    if torch.unique(coords, dim=0).shape[0] != coords.shape[0]:
        raise ValueError("R32 coords contain duplicates")


@torch.inference_mode()
def run_released_cascade_from_ss(
    generation: SparseStructureGeneration,
    *,
    pipeline: Pixal3DImageTo3DPipeline,
    camera: LegacyCameraEstimate,
    receipt: ValidatedSpatialReceipt,
    allow_development_posthoc: bool,
    seed: int,
    max_num_tokens: int = 49152,
) -> ReleasedCascadeGeneration:
    """Run the released shape cascade and optional texture cascade from R32."""
    value = require_validated_spatial_receipt(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    if getattr(pipeline, "_spatial_inference_receipt_sha256", None) != value[
        "receipt_sha256"
    ]:
        raise SpatialCheckpointError("released cascade pipeline is not receipt-bound")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    coords = generation.coords_r32.to(pipeline.device)
    _validate_r32_coords(coords)
    crop = Image.fromarray(generation.condition.prepared.crop_rgb_512, mode="RGB")
    params = camera.as_pipeline_mapping()

    torch.manual_seed(seed)
    shadow_noise = torch.randn(
        generation.initial_noise.shape,
        device="cpu",
        dtype=generation.initial_noise.dtype,
    ).to(pipeline.device)
    if not torch.equal(shadow_noise, generation.initial_noise.to(pipeline.device)):
        raise RuntimeError(
            "external SS noise is not the sealed seed-derived CUDA tensor; "
            "released downstream RNG alignment cannot be claimed"
        )
    del shadow_noise

    cond_lr = pipeline.get_proj_cond_shape(
        pipeline.image_cond_model_shape_512,
        [crop],
        coords,
        **params,
    )
    lr_slat = pipeline.sample_shape_slat(
        cond_lr,
        pipeline.models["shape_slat_flow_model_512"],
        coords,
    )
    del cond_lr
    torch.cuda.empty_cache()

    decoder = pipeline.models["shape_slat_decoder"]
    decoder.to(pipeline.device)
    decoder.low_vram = True
    hr_coords = decoder.upsample(lr_slat, upsample_times=4)
    decoder.cpu()
    decoder.low_vram = False

    actual_resolution = 1024
    while True:
        grid_resolution = actual_resolution // 16
        quantized = torch.cat(
            [
                hr_coords[:, :1],
                (
                    (hr_coords[:, 1:] + 0.5)
                    / 512
                    * (grid_resolution - 1)
                ).round().int(),
            ],
            dim=1,
        )
        unique_hr_coords = quantized.unique(dim=0)
        if unique_hr_coords.shape[0] < max_num_tokens:
            break
        if actual_resolution == 1024:
            break
        actual_resolution -= 128
    del lr_slat, hr_coords, quantized
    torch.cuda.empty_cache()

    cond_hr = pipeline.get_proj_cond_shape(
        pipeline.image_cond_model_shape_1024,
        [crop],
        unique_hr_coords,
        grid_resolution_override=actual_resolution // 16,
        **params,
    )
    flow_hr = pipeline.models["shape_slat_flow_model_1024"]
    noise_hr = sp.SparseTensor(
        feats=torch.randn(
            unique_hr_coords.shape[0],
            flow_hr.in_channels,
            device="cpu",
        ).to(pipeline.device),
        coords=unique_hr_coords,
    )
    flow_hr.to(pipeline.device)
    hr_slat = pipeline.shape_slat_sampler.sample(
        flow_hr,
        noise_hr,
        **cond_hr,
        **pipeline.shape_slat_sampler_params,
        verbose=True,
        tqdm_desc="Sampling HR shape SLat (sealed spatial adapter)",
    ).samples
    flow_hr.cpu()
    std = torch.tensor(pipeline.shape_slat_normalization["std"])[None].to(
        hr_slat.device
    )
    mean = torch.tensor(pipeline.shape_slat_normalization["mean"])[None].to(
        hr_slat.device
    )
    shape_slat = hr_slat * std + mean
    del cond_hr, noise_hr, hr_slat, unique_hr_coords
    torch.cuda.empty_cache()

    geometry_only = bool(getattr(pipeline, "_spatial_geometry_only", False))
    if geometry_only:
        meshes, subs = pipeline.decode_shape_slat(shape_slat, actual_resolution)
        if len(meshes) != 1:
            raise RuntimeError(
                "single-object shape cascade returned an unexpected batch"
            )
        meshes[0].fill_holes()
        audit = {
            "schema_version": "released-shape-cascade-from-spatial-ss-audit-v1",
            "bridge_version": MOGE_BRIDGE_VERSION,
            "geometry_only": True,
            "texture_stage": "skipped",
            "seed": seed,
            "downstream_rng_policy": "released-ss-draw-offset-replayed-v1",
            "input_r32_token_count": int(coords.shape[0]),
            "shape_token_count": int(shape_slat.coords.shape[0]),
            "shape_slat_sha256": _tensor_sha256(shape_slat.feats),
            "resolution": actual_resolution,
            "camera": camera.audit,
            "released_model_loads": {
                name: dict(
                    getattr(model, "_spatial_inference_load_audit", {})
                )
                for name, model in pipeline.models.items()
            },
        }
        mesh = meshes[0]
        del meshes, subs, shape_slat
        torch.cuda.empty_cache()
        return ReleasedCascadeGeneration(mesh, actual_resolution, camera, audit)

    cond_tex = pipeline.get_proj_cond_shape(
        pipeline.image_cond_model_tex_1024,
        [crop],
        shape_slat.coords,
        grid_resolution_override=actual_resolution // 16,
        **params,
    )
    tex_slat = pipeline.sample_tex_slat(
        cond_tex,
        pipeline.models["tex_slat_flow_model_1024"],
        shape_slat,
    )
    del cond_tex
    torch.cuda.empty_cache()
    meshes = pipeline.decode_latent(shape_slat, tex_slat, actual_resolution)
    if len(meshes) != 1:
        raise RuntimeError("single-object cascade returned an unexpected batch")
    audit = {
        "schema_version": "released-cascade-from-spatial-ss-audit-v1",
        "bridge_version": MOGE_BRIDGE_VERSION,
        "seed": seed,
        "downstream_rng_policy": "released-ss-draw-offset-replayed-v1",
        "input_r32_token_count": int(coords.shape[0]),
        "shape_token_count": int(shape_slat.coords.shape[0]),
        "texture_token_count": int(tex_slat.coords.shape[0]),
        "shape_slat_sha256": _tensor_sha256(shape_slat.feats),
        "texture_slat_sha256": _tensor_sha256(tex_slat.feats),
        "resolution": actual_resolution,
        "camera": camera.audit,
        "released_model_loads": {
            name: dict(
                getattr(model, "_spatial_inference_load_audit", {})
            )
            for name, model in pipeline.models.items()
        },
    }
    return ReleasedCascadeGeneration(meshes[0], actual_resolution, camera, audit)


def export_released_cascade_geometry_glbs(
    transaction,
    cascade: ReleasedCascadeGeneration,
    *,
    local_to_world: np.ndarray,
    artifact_prefix: str = "",
) -> dict[str, object]:
    """Export decoder geometry without UV unwrapping or texture baking.

    The local GLB deliberately retains the same ``(x, z, -y)`` serialization
    convention as :func:`export_released_cascade_glbs`.  Consequently the
    existing scene-placement bridge produces the same world coordinates.
    """
    import trimesh

    prefix_path = Path(artifact_prefix)
    if prefix_path.is_absolute() or ".." in prefix_path.parts:
        raise ValueError("artifact prefix must be a confined relative path")

    def relative(path: str) -> str:
        return (prefix_path / path).as_posix() if artifact_prefix else path

    matrix = np.asarray(local_to_world, dtype=np.float64)
    glb_to_world = o_voxel_glb_to_world_matrix(matrix)
    bridge = np.asarray(O_VOXEL_GLB_TO_MODEL_NATIVE, dtype=np.float64)
    model_native_to_glb = np.linalg.inv(bridge)
    determinant = float(np.linalg.det(matrix[:3, :3]))
    applied_determinant = float(np.linalg.det(glb_to_world[:3, :3]))

    source = cascade.mesh
    vertices = np.ascontiguousarray(
        source.vertices.detach().float().cpu().numpy(), dtype=np.float32
    )
    faces = np.ascontiguousarray(
        source.faces.detach().long().cpu().numpy(), dtype=np.int64
    )
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or len(vertices) == 0
        or len(faces) == 0
        or not np.isfinite(vertices).all()
        or int(faces.min()) < 0
        or int(faces.max()) >= len(vertices)
    ):
        raise RuntimeError("decoded geometry is empty, non-finite, or invalid")

    glb = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    glb.apply_transform(model_native_to_glb)
    local_relative = relative("meshes/04_generated_object_local.glb")
    local_path = transaction.external_artifact_path(
        local_relative, estimated_bytes=768 * 1024 ** 2
    )
    glb.export(local_path, file_type="glb")
    transaction.register_external_artifact(local_relative)

    glb.apply_transform(glb_to_world)
    world_relative = relative("meshes/05_generated_object_scene_world.glb")
    world_path = transaction.external_artifact_path(
        world_relative, estimated_bytes=768 * 1024 ** 2
    )
    glb.export(world_path, file_type="glb")
    transaction.register_external_artifact(world_relative)

    audit = {
        "schema_version": "scene-placement-geometry-only-audit-v1",
        "export_mode": "raw-decoder-geometry-only-v1",
        "local_to_world": matrix.tolist(),
        "linear_determinant": determinant,
        "model_native_to_glb": model_native_to_glb.tolist(),
        "glb_to_model_native": [
            list(row) for row in O_VOXEL_GLB_TO_MODEL_NATIVE
        ],
        "glb_to_world": glb_to_world.tolist(),
        "applied_linear_determinant": applied_determinant,
        "axis_bridge_version": O_VOXEL_AXIS_BRIDGE_VERSION,
        "o_voxel_axis_conversion_undone": True,
        "normal_transform": "trimesh-generated-inverse-transpose-normalize-v1",
        "winding_policy": "preserve-positive-determinant-v1",
        "presentation_rotation_applied": False,
        "uv_unwrap": False,
        "texture_baking": False,
        "remesh": False,
        "simplification": False,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "local_glb": local_relative,
        "world_glb": world_relative,
    }
    transaction.write_json(relative("audits/cascade_generation.json"), cascade.audit)
    transaction.write_json(relative("audits/scene_placement.json"), audit)
    return audit


def export_released_cascade_glbs(
    transaction,
    cascade: ReleasedCascadeGeneration,
    *,
    local_to_world: np.ndarray,
    texture_size: int = 1024,
    artifact_prefix: str = "",
) -> dict[str, object]:
    """Export GLB-local and correctly world-placed meshes.

    The optional prefix lets one atomic scene transaction hold many objects;
    the empty default preserves the original single-object artifact schema.
    """
    import o_voxel

    prefix_path = Path(artifact_prefix)
    if prefix_path.is_absolute() or ".." in prefix_path.parts:
        raise ValueError("artifact prefix must be a confined relative path")

    def relative(path: str) -> str:
        return (prefix_path / path).as_posix() if artifact_prefix else path

    matrix = np.asarray(local_to_world, dtype=np.float64)
    glb_to_world = o_voxel_glb_to_world_matrix(matrix)
    determinant = float(np.linalg.det(matrix[:3, :3]))
    applied_determinant = float(np.linalg.det(glb_to_world[:3, :3]))
    mesh = cascade.mesh
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout={
            "base_color": slice(0, 3),
            "metallic": slice(3, 4),
            "roughness": slice(4, 5),
            "alpha": slice(5, 6),
        },
        grid_size=cascade.resolution,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1_000_000,
        texture_size=texture_size,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        use_tqdm=True,
    )
    local_relative = relative("meshes/04_generated_object_local.glb")
    local_path = transaction.external_artifact_path(
        local_relative, estimated_bytes=768 * 1024 ** 2
    )
    glb.export(local_path, extension_webp=True)
    transaction.register_external_artifact(local_relative)

    glb.apply_transform(glb_to_world)
    world_relative = relative("meshes/05_generated_object_scene_world.glb")
    world_path = transaction.external_artifact_path(
        world_relative, estimated_bytes=768 * 1024 ** 2
    )
    glb.export(world_path, extension_webp=True)
    transaction.register_external_artifact(world_relative)
    audit = {
        "schema_version": "scene-placement-audit-v2",
        "local_to_world": matrix.tolist(),
        "linear_determinant": determinant,
        "glb_to_model_native": [
            list(row) for row in O_VOXEL_GLB_TO_MODEL_NATIVE
        ],
        "glb_to_world": glb_to_world.tolist(),
        "applied_linear_determinant": applied_determinant,
        "axis_bridge_version": O_VOXEL_AXIS_BRIDGE_VERSION,
        "o_voxel_axis_conversion_undone": True,
        "normal_transform": "inverse-transpose-normalize-v1",
        "winding_policy": "preserve-positive-determinant-v1",
        "presentation_rotation_applied": False,
        "local_glb": local_relative,
        "world_glb": world_relative,
    }
    transaction.write_json(relative("audits/cascade_generation.json"), cascade.audit)
    transaction.write_json(relative("audits/scene_placement.json"), audit)
    return audit


def load_and_validate_cascade_receipt(
    receipt: Mapping[str, Any],
    *,
    allow_development_posthoc: bool,
) -> dict[str, Any]:
    value = validate_spatial_receipt_preflight(
        receipt,
        allow_development_posthoc=allow_development_posthoc,
    )
    if receipt_sha256(value) != value["receipt_sha256"]:
        raise SpatialCheckpointError("cascade receipt digest mismatch")
    _require_cascade(value)
    return value


__all__ = [
    "LegacyCameraEstimate",
    "OfflineLegacyProjConditioner",
    "ReleasedCascadeGeneration",
    "build_released_cascade_pipeline",
    "estimate_legacy_crop_camera",
    "export_released_cascade_geometry_glbs",
    "export_released_cascade_glbs",
    "load_and_validate_cascade_receipt",
    "load_moge_strict",
    "load_naf_strict",
    "run_released_cascade_from_ss",
]
