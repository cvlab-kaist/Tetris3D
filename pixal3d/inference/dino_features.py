"""Pinned offline DINO extraction and six-key condition construction."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..modules.spatial_control import (
    CROP_PATCH_GRID_SIZE,
    FEATURE_DIMENSION,
    GLOBAL_TOKEN_COUNT,
    SCENE_PATCH_GRID_SIZE,
    ProjectionGeometry,
    build_spatial_control_condition_with_field,
    dequantize_patch_map,
    quantize_patch_map,
    sample_patch_map_torch,
)
from ..modules.spatial_control.depth_aware_field import DepthAwareField
from .preprocessing import PreparedSceneSpatialControl


DINO_MODEL_ID = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
DINO_REVISION = "3c276edd87d6f6e569ff0c4400e086807d0f3881"
DINO_CONFIG_SHA256 = (
    "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5"
)
DINO_WEIGHTS_SHA256 = (
    "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"
)
DEFAULT_DINO_SNAPSHOT = Path(
    "models/huggingface/hub/"
    "models--camenduru--dinov3-vitl16-pretrain-lvd1689m/snapshots/"
    f"{DINO_REVISION}"
)


class DinoFeatureProvider(Protocol):

    def extract(
        self,
        crop_rgb_512: np.ndarray,
        scene_rgb_1024: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 crop globals [1,5,1024] and scene map [1,64,64,1024]."""


@dataclass(frozen=True)
class PreparedSpatialCondition:
    """Model-ready spatial tensors with their codec/debug evidence."""

    prepared: PreparedSceneSpatialControl
    geometry: ProjectionGeometry
    crop_global_native: torch.Tensor
    crop_global_codec: torch.Tensor
    scene_patch_native: torch.Tensor
    scene_patch_quantized: np.ndarray
    scene_patch_scale: np.ndarray
    scene_patch_decoded: torch.Tensor
    projected_features: torch.Tensor
    cond: dict[str, torch.Tensor]
    neg_cond: dict[str, torch.Tensor]
    depth_field: DepthAwareField
    audit: dict[str, object]


@dataclass(frozen=True)
class SpatialConditionRuntimeFlags:
    """Inference-only switches that never alter the checkpoint topology."""

    rayfill: bool
    depth: bool
    occupied: bool
    normal: bool

    def __post_init__(self) -> None:
        for name in ("rayfill", "depth", "occupied", "normal"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} runtime flag must be bool")

    @classmethod
    def from_prepared_spec(
        cls, prepared: PreparedSceneSpatialControl
    ) -> "SpatialConditionRuntimeFlags":
        """Return the no-ablation runtime policy for one sealed variant."""
        spec = prepared.spec
        return cls(
            rayfill=spec.use_rayfill,
            depth=spec.use_depth,
            occupied=spec.use_occupancy,
            normal=spec.use_occupancy,
        )

    def to_dict(self) -> dict[str, bool]:
        return {
            "rayfill": self.rayfill,
            "depth": self.depth,
            "occupied": self.occupied,
            "normal": self.normal,
        }


def _apply_runtime_condition_flags(
    cond: dict[str, torch.Tensor],
    neg_cond: dict[str, torch.Tensor],
    field: DepthAwareField,
    *,
    prepared: PreparedSceneSpatialControl,
    flags: SpatialConditionRuntimeFlags,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], DepthAwareField]:
    """Zero disabled branches identically in positive and negative CFG inputs."""
    spec = prepared.spec
    requested = {
        "rayfill": (flags.rayfill, spec.use_rayfill),
        "depth": (flags.depth, spec.use_depth),
        "occupied": (flags.occupied, spec.use_occupancy),
        "normal": (flags.normal, spec.use_occupancy),
    }
    invalid = [
        name
        for name, (enabled, trained) in requested.items()
        if enabled and not trained
    ]
    if invalid:
        raise ValueError(
            "runtime flags cannot enable branches absent from checkpoint topology: "
            + ", ".join(invalid)
        )

    all_conditions = "occupied_embedding_valid_mask" in cond

    def replace_runtime(name: str, value: torch.Tensor) -> None:
        cond[name] = value
        if not all_conditions:
            neg_cond[name] = value

    if not flags.rayfill:
        replace_runtime(
            "ray_valid_mask", torch.zeros_like(cond["ray_valid_mask"])
        )
    if not flags.depth:
        disabled_depth = torch.zeros_like(cond["depth_valid_mask"])
        replace_runtime("depth_valid_mask", disabled_depth)
        field = DepthAwareField(
            depth_valid_mask=disabled_depth,
            sampled_depth=field.sampled_depth,
            delta_cells=field.delta_cells,
        )
    if not flags.normal:
        replace_runtime(
            "preoccupied_surface_normal",
            torch.zeros_like(cond["preoccupied_surface_normal"]),
        )
        if all_conditions:
            cond["occupied_normal_valid_mask"] = torch.zeros_like(
                cond["occupied_normal_valid_mask"]
            )
    if not flags.occupied and all_conditions:
        cond["occupied_embedding_valid_mask"] = torch.zeros_like(
            cond["occupied_embedding_valid_mask"]
        )
    if not flags.occupied and not flags.normal:
        replace_runtime(
            "preoccupied_mask", torch.zeros_like(cond["preoccupied_mask"])
        )
    return cond, neg_cond, field


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_local_dino_snapshot(snapshot: str | Path) -> dict[str, object]:
    """Verify the immutable local snapshot without invoking Hub code."""
    root = Path(snapshot).expanduser().resolve(strict=True)
    config = (root / "config.json").resolve(strict=True)
    weights = (root / "model.safetensors").resolve(strict=True)
    if _sha256_file(config) != DINO_CONFIG_SHA256:
        raise RuntimeError("local DINO config hash mismatch")
    if _sha256_file(weights) != DINO_WEIGHTS_SHA256:
        raise RuntimeError("local DINO weights hash mismatch")
    return {
        "model_id": DINO_MODEL_ID,
        "revision": DINO_REVISION,
        "snapshot": str(root),
        "config_path": str(config),
        "config_sha256": DINO_CONFIG_SHA256,
        "weights_path": str(weights),
        "weights_size_bytes": weights.stat().st_size,
        "weights_sha256": DINO_WEIGHTS_SHA256,
    }


def ensure_local_dino_snapshot(
    snapshot: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    allow_download: bool = True,
) -> dict[str, object]:
    """Resolve or download the pinned DINOv3 snapshot, then hash it."""

    candidates: list[Path] = []
    if snapshot is not None and str(snapshot).lower() != "auto":
        candidates.append(Path(snapshot).expanduser())
    environment_snapshot = os.environ.get("PIXAL3D_DINO_SNAPSHOT")
    if environment_snapshot:
        candidates.append(Path(environment_snapshot).expanduser())
    candidates.append(DEFAULT_DINO_SNAPSHOT)
    for candidate in candidates:
        if candidate.is_dir():
            return validate_local_dino_snapshot(candidate)
    if not allow_download:
        raise FileNotFoundError(
            "pinned DINOv3 snapshot is absent and downloads are disabled"
        )
    try:
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(
            repo_id=DINO_MODEL_ID,
            revision=DINO_REVISION,
            cache_dir=(None if cache_dir is None else str(cache_dir)),
            allow_patterns=("config.json", "model.safetensors"),
        )
    except Exception as exc:
        raise RuntimeError(
            "cannot prepare the pinned DINOv3 snapshot; provide "
            "PIXAL3D_DINO_SNAPSHOT for offline training"
        ) from exc
    return validate_local_dino_snapshot(downloaded)


def occluded_amodal_local_dino_runtime_identity(
    snapshot: str | Path = DEFAULT_DINO_SNAPSHOT,
) -> dict[str, object]:
    """Return the shared manifest/conditioner identity for online two-forward DINO."""
    return {
        "schema_version": "occluded-amodal-local-dino-runtime-v2",
        "provider": validate_local_dino_snapshot(snapshot),
        "forward_order": ["crop_512", "scene_1024"],
        "forward_count": 2,
        "input_abi": "uint8-hwc-v1",
        "patch_mix": "valid-times-dino-plus-invalid-times-null-v1",
        "query_sampler": "bilinear-zero-pad-align-corners-false-v1",
    }


class LocalDinoV3FeatureProvider(torch.nn.Module):
    """Strict, local-only DINOv3 provider matching the training extractor."""

    def __init__(
        self,
        *,
        snapshot: str | Path = DEFAULT_DINO_SNAPSHOT,
        device: torch.device | str = "cuda:0",
        expected_identity: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        identity = validate_local_dino_snapshot(snapshot)
        if expected_identity is not None and dict(expected_identity) != identity:
            raise RuntimeError("local DINO identity differs from validated receipt")
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        config = DINOv3ViTConfig.from_json_file(identity["config_path"])
        model = DINOv3ViTModel(config)
        target = model.state_dict()
        dtype_names = {
            torch.float32: "F32",
            torch.float16: "F16",
            torch.bfloat16: "BF16",
            torch.int64: "I64",
        }
        with safe_open(
            identity["weights_path"], framework="pt", device="cpu"
        ) as handle:
            source_keys = set(handle.keys())
            target_keys = set(target)
            if source_keys != target_keys:
                raise RuntimeError(
                    "DINO state key mismatch: "
                    f"missing={sorted(target_keys-source_keys)}, "
                    f"unexpected={sorted(source_keys-target_keys)}"
                )
            mismatched = {}
            for key in sorted(target):
                view = handle.get_slice(key)
                expected_dtype = dtype_names.get(target[key].dtype)
                actual = (tuple(view.get_shape()), view.get_dtype())
                expected = (tuple(target[key].shape), expected_dtype)
                if actual != expected:
                    mismatched[key] = (actual, expected)
            if mismatched:
                raise RuntimeError(f"DINO state schema mismatch: {mismatched}")
        state = load_file(identity["weights_path"], device="cpu")
        model.load_state_dict(state, strict=True)
        del state
        if validate_local_dino_snapshot(snapshot) != identity:
            raise RuntimeError("local DINO snapshot changed during strict load")
        model.eval().requires_grad_(False)
        model._spatial_inference_dino_identity = dict(identity)
        self.model = model.to(device=device, dtype=torch.float32)
        self.device = torch.device(device)
        self.identity = identity
        self.patch_size = int(config.patch_size)
        self.embed_dim = int(config.hidden_size)
        self.register_count = int(config.num_register_tokens)
        if (
            self.patch_size != 16
            or self.embed_dim != FEATURE_DIMENSION
            or self.register_count != GLOBAL_TOKEN_COUNT - 1
        ):
            raise RuntimeError("DINO topology differs from the sealed contract")

    def _raw_tensor(self, rgb8: np.ndarray, size: int) -> torch.Tensor:
        array = np.asarray(rgb8)
        if array.shape != (size, size, 3) or array.dtype != np.uint8:
            raise ValueError(f"DINO RGB must be uint8 [{size},{size},3]")
        return (
            torch.from_numpy(np.array(array, copy=True, order="C"))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
            .div_(255.0)
        )

    def _raw_batch(self, rgb8: np.ndarray, size: int) -> torch.Tensor:
        """Convert one ordered uint8 HWC batch without resize/pad/mixing."""
        array = np.asarray(rgb8)
        if array.ndim == 3:
            array = array[None]
        if (
            array.ndim != 4
            or tuple(array.shape[1:]) != (size, size, 3)
            or array.dtype != np.uint8
            or array.shape[0] == 0
        ):
            raise ValueError(
                f"DINO RGB batch must be uint8 [B,{size},{size},3]"
            )
        return (
            torch.from_numpy(np.array(array, copy=True, order="C"))
            .permute(0, 3, 1, 2)
            .to(device=self.device, dtype=torch.float32)
            .div_(255.0)
        )

    def _raw_tensor_batch(self, rgb8: torch.Tensor, size: int) -> torch.Tensor:
        """Convert the dataset ABI uint8 HWC tensor on its current device."""
        if rgb8.ndim == 3:
            rgb8 = rgb8.unsqueeze(0)
        if (
            rgb8.ndim != 4
            or tuple(rgb8.shape[1:]) != (size, size, 3)
            or rgb8.dtype != torch.uint8
            or rgb8.shape[0] == 0
        ):
            raise ValueError(
                f"DINO RGB tensor batch must be uint8 [B,{size},{size},3]"
            )
        return (
            rgb8.to(device=self.device, non_blocking=True)
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(dtype=torch.float32)
            .div_(255.0)
        )

    @staticmethod
    def _normalize(image: torch.Tensor) -> torch.Tensor:
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (image - mean) / std

    def _hidden(self, image: torch.Tensor) -> torch.Tensor:
        normalized = self._normalize(image)
        hidden = self.model.embeddings(normalized, bool_masked_pos=None)
        position = self.model.rope_embeddings(normalized)
        for layer in self.model.layer:
            hidden = layer(hidden, position_embeddings=position)
        return F.layer_norm(hidden, hidden.shape[-1:])

    @torch.inference_mode()
    def extract(
        self,
        crop_rgb_512: np.ndarray,
        scene_rgb_1024: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        crop = self._raw_tensor(crop_rgb_512, 512)
        scene = self._raw_tensor(scene_rgb_1024, 1024)
        crop_hidden = self._hidden(crop)
        crop_global = torch.cat(
            [crop_hidden[:, :1], crop_hidden[:, 1 : 1 + self.register_count]],
            dim=1,
        ).float()
        scene_hidden = self._hidden(scene)
        patches = scene_hidden[:, 1 + self.register_count :]
        expected = SCENE_PATCH_GRID_SIZE ** 2
        if patches.shape[1] != expected:
            raise RuntimeError(
                f"DINO returned {patches.shape[1]} scene patches; expected {expected}"
            )
        scene_map = patches.reshape(
            1,
            SCENE_PATCH_GRID_SIZE,
            SCENE_PATCH_GRID_SIZE,
            FEATURE_DIMENSION,
        ).float()
        return crop_global, scene_map

    @torch.inference_mode()
    def extract_batch(
        self,
        crop_rgb_512: np.ndarray,
        scene_rgb_1024: np.ndarray,
        *,
        pair_keys: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run exactly two ordered size-bucket forwards for one logical batch."""
        crop = self._raw_batch(crop_rgb_512, 512)
        scene = self._raw_batch(scene_rgb_1024, 1024)
        return self._extract_prepared_batch(
            crop, scene, pair_keys=pair_keys
        )

    @torch.inference_mode()
    def extract_batch_with_crop_patches(
        self,
        crop_rgb_512: np.ndarray,
        scene_rgb_1024: np.ndarray,
        *,
        pair_keys: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop = self._raw_batch(crop_rgb_512, 512)
        scene = self._raw_batch(scene_rgb_1024, 1024)
        return self._extract_prepared_batch_with_crop_patches(
            crop, scene, pair_keys=pair_keys
        )

    @torch.no_grad()
    def extract_tensor_batch(
        self,
        crop_rgb_512: torch.Tensor,
        scene_rgb_1024: torch.Tensor,
        *,
        pair_keys: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tensor form of :meth:`extract_batch` for the trainer ABI."""
        crop = self._raw_tensor_batch(crop_rgb_512, 512)
        scene = self._raw_tensor_batch(scene_rgb_1024, 1024)
        return self._extract_prepared_batch(
            crop, scene, pair_keys=pair_keys
        )

    @torch.no_grad()
    def extract_tensor_batch_with_crop_patches(
        self,
        crop_rgb_512: torch.Tensor,
        scene_rgb_1024: torch.Tensor,
        *,
        pair_keys: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trainer tensor ABI exposing crop patches without another forward."""
        crop = self._raw_tensor_batch(crop_rgb_512, 512)
        scene = self._raw_tensor_batch(scene_rgb_1024, 1024)
        return self._extract_prepared_batch_with_crop_patches(
            crop, scene, pair_keys=pair_keys
        )

    def _extract_prepared_batch(
        self,
        crop: torch.Tensor,
        scene: torch.Tensor,
        *,
        pair_keys: Sequence[str] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute the sealed crop-then-scene forward sequence."""
        crop_global, _crop_map, scene_map = self._extract_prepared_batch_impl(
            crop, scene, pair_keys=pair_keys, expose_crop_patches=False
        )
        return crop_global, scene_map

    def _extract_prepared_batch_with_crop_patches(
        self,
        crop: torch.Tensor,
        scene: torch.Tensor,
        *,
        pair_keys: Sequence[str] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop_global, crop_map, scene_map = self._extract_prepared_batch_impl(
            crop, scene, pair_keys=pair_keys, expose_crop_patches=True
        )
        if crop_map is None:
            raise RuntimeError("crop patch map was not materialized")
        return crop_map, crop_global, scene_map

    def _extract_prepared_batch_impl(
        self,
        crop: torch.Tensor,
        scene: torch.Tensor,
        *,
        pair_keys: Sequence[str] | None,
        expose_crop_patches: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Shared implementation; ``expose_crop_patches`` adds no forward."""
        if crop.shape[0] != scene.shape[0]:
            raise ValueError("crop and scene DINO batch sizes must match")
        batch_size = int(crop.shape[0])
        if pair_keys is not None:
            if (
                len(pair_keys) != batch_size
                or any(not isinstance(key, str) or not key for key in pair_keys)
                or len(set(pair_keys)) != batch_size
            ):
                raise ValueError(
                    "pair_keys must be ordered, unique non-empty strings"
                )
            pair_key_bytes = b"\0".join(
                key.encode("utf-8") for key in pair_keys
            )
            pair_order_sha256 = hashlib.sha256(pair_key_bytes).hexdigest()
        else:
            pair_order_sha256 = None

        crop_hidden = self._hidden(crop)
        crop_global = torch.cat(
            [crop_hidden[:, :1], crop_hidden[:, 1 : 1 + self.register_count]],
            dim=1,
        ).float()
        crop_map = None
        if expose_crop_patches:
            crop_patches = crop_hidden[:, 1 + self.register_count :]
            expected_crop = CROP_PATCH_GRID_SIZE ** 2
            if crop_patches.shape[1] != expected_crop:
                raise RuntimeError(
                    f"DINO returned {crop_patches.shape[1]} crop patches; "
                    f"expected {expected_crop}"
                )
            crop_map = crop_patches.reshape(
                batch_size,
                CROP_PATCH_GRID_SIZE,
                CROP_PATCH_GRID_SIZE,
                FEATURE_DIMENSION,
            ).float()
        scene_hidden = self._hidden(scene)
        patches = scene_hidden[:, 1 + self.register_count :]
        expected = SCENE_PATCH_GRID_SIZE ** 2
        if patches.shape[1] != expected:
            raise RuntimeError(
                f"DINO returned {patches.shape[1]} scene patches; expected {expected}"
            )
        scene_map = patches.reshape(
            batch_size,
            SCENE_PATCH_GRID_SIZE,
            SCENE_PATCH_GRID_SIZE,
            FEATURE_DIMENSION,
        ).float()
        self.last_batch_receipt = {
            "schema_version": (
                "local-dino-two-forward-dual-mask-batch-receipt-v2"
                if expose_crop_patches
                else "local-dino-two-forward-batch-receipt-v1"
            ),
            "batch_size": batch_size,
            "forward_count": 2,
            "forward_order": ["crop_512", "scene_1024"],
            "pair_order_sha256": pair_order_sha256,
            "crop_shape": list(crop_global.shape),
            "scene_shape": list(scene_map.shape),
        }
        if crop_map is not None:
            self.last_batch_receipt["crop_patch_shape"] = list(crop_map.shape)
        return crop_global, crop_map, scene_map


def build_masked_crop_context(
    crop_patch_map: torch.Tensor,
    crop_patch_valid_ratio: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool the 32x32 crop lattice into five exactly linear context tokens."""
    if (
        not isinstance(crop_patch_map, torch.Tensor)
        or crop_patch_map.ndim != 4
        or tuple(crop_patch_map.shape[1:3])
        != (CROP_PATCH_GRID_SIZE, CROP_PATCH_GRID_SIZE)
        or crop_patch_map.shape[-1] != FEATURE_DIMENSION
        or not torch.is_floating_point(crop_patch_map)
    ):
        raise ValueError("crop_patch_map must be floating [B,32,32,1024]")
    expected_ratio_shape = (
        crop_patch_map.shape[0],
        CROP_PATCH_GRID_SIZE,
        CROP_PATCH_GRID_SIZE,
    )
    if (
        not isinstance(crop_patch_valid_ratio, torch.Tensor)
        or tuple(crop_patch_valid_ratio.shape) != expected_ratio_shape
        or not torch.is_floating_point(crop_patch_valid_ratio)
    ):
        raise ValueError(
            "crop_patch_valid_ratio must be floating [B,32,32]"
        )
    validity = crop_patch_valid_ratio.to(
        device=crop_patch_map.device, dtype=crop_patch_map.dtype
    )
    if (
        not bool(torch.isfinite(validity).all())
        or bool(((validity < 0) | (validity > 1)).any())
    ):
        raise ValueError("crop_patch_valid_ratio must be finite in [0,1]")
    channels_first = crop_patch_map.permute(0, 3, 1, 2)
    weighted = channels_first * validity[:, None]

    full_feature = weighted.mean(dim=(2, 3), keepdim=False)[:, None]
    full_validity = validity.mean(dim=(1, 2), keepdim=False)[:, None, None]
    quadrant_feature = F.adaptive_avg_pool2d(weighted, (2, 2)).flatten(2)
    quadrant_feature = quadrant_feature.transpose(1, 2)
    quadrant_validity = F.adaptive_avg_pool2d(
        validity[:, None], (2, 2)
    ).flatten(2).transpose(1, 2)
    return (
        torch.cat((full_feature, quadrant_feature), dim=1),
        torch.cat((full_validity, quadrant_validity), dim=1),
    )


def projection_geometry_to(
    geometry: ProjectionGeometry,
    device: torch.device | str,
) -> ProjectionGeometry:
    """Move all projection tensors without changing dtype/value semantics."""
    target = torch.device(device)
    return ProjectionGeometry(
        feature_queries_ndc=geometry.feature_queries_ndc.to(target),
        depth_queries_ndc=geometry.depth_queries_ndc.to(target),
        grid_depth=geometry.grid_depth.to(target),
        in_camera=geometry.in_camera.to(target),
        cell_size=geometry.cell_size.to(target),
        grid_resolution=geometry.grid_resolution,
        depth_distance_mode=geometry.depth_distance_mode,
        ray_forward_cosine=(
            geometry.ray_forward_cosine.to(target)
            if geometry.ray_forward_cosine is not None
            else None
        ),
    )


@torch.inference_mode()
def build_scene_spatial_control_condition(
    prepared: PreparedSceneSpatialControl,
    dino_provider: DinoFeatureProvider,
    *,
    device: torch.device | str,
    preoccupied_mask: torch.Tensor | None = None,
    preoccupied_surface_normal: torch.Tensor | None = None,
    runtime_flags: SpatialConditionRuntimeFlags | None = None,
) -> PreparedSpatialCondition:
    """Run the training-equivalent feature codec and shared condition builder.

    ``preoccupied_mask`` and ``preoccupied_surface_normal`` stay explicit here:
    A/B callers omit both and receive typed zero sentinels, while O1 callers
    must supply the exact target-local R16 tensors produced from context meshes.
    """
    geometry = projection_geometry_to(prepared.geometry.projection, device)
    crop_native, scene_native = dino_provider.extract(
        prepared.crop_rgb_512,
        prepared.scene_rgb_1024,
    )
    target = torch.device(device)
    crop_native = crop_native.to(target, dtype=torch.float32)
    scene_native = scene_native.to(target, dtype=torch.float32)
    if tuple(crop_native.shape) != (1, GLOBAL_TOKEN_COUNT, FEATURE_DIMENSION):
        raise RuntimeError("DINO crop global shape mismatch")
    if tuple(scene_native.shape) != (
        1,
        SCENE_PATCH_GRID_SIZE,
        SCENE_PATCH_GRID_SIZE,
        FEATURE_DIMENSION,
    ):
        raise RuntimeError("DINO scene map shape mismatch")
    if not bool(torch.isfinite(crop_native).all()) or not bool(
        torch.isfinite(scene_native).all()
    ):
        raise RuntimeError("DINO output contains NaN or infinity")

    crop_codec = crop_native.to(torch.float16).to(torch.float32)
    native_np = np.ascontiguousarray(
        scene_native[0].cpu().numpy().astype("<f4", copy=False)
    )
    quantized, scale = quantize_patch_map(
        native_np, grid_size=SCENE_PATCH_GRID_SIZE
    )
    decoded_np = dequantize_patch_map(
        quantized, scale, grid_size=SCENE_PATCH_GRID_SIZE
    )
    scene_decoded = torch.from_numpy(decoded_np).unsqueeze(0).to(target)
    projected = sample_patch_map_torch(
        scene_decoded,
        geometry.feature_queries_ndc,
        geometry.in_camera,
        grid_size=SCENE_PATCH_GRID_SIZE,
    )

    depth = torch.from_numpy(prepared.canonical_depth)[None, None].to(target)
    cond, neg_cond, field = build_spatial_control_condition_with_field(
        crop_codec,
        projected,
        geometry,
        depth=depth,
        preoccupied_mask=preoccupied_mask,
        preoccupied_surface_normal=preoccupied_surface_normal,
        config=prepared.spec.spatial_control_mapping(),
    )
    available = {
        "rayfill": int(cond["ray_valid_mask"].sum()),
        "depth": int(cond["depth_valid_mask"].sum()),
        "occupied": int(cond["preoccupied_mask"].sum()),
        "normal": int(
            (
                cond["preoccupied_mask"][..., 0]
                & (
                    torch.linalg.vector_norm(
                        cond["preoccupied_surface_normal"].float(), dim=-1
                    )
                    > 1e-8
                )
            ).sum()
        ),
    }
    flags = runtime_flags or SpatialConditionRuntimeFlags.from_prepared_spec(
        prepared
    )
    cond, neg_cond, field = _apply_runtime_condition_flags(
        cond,
        neg_cond,
        field,
        prepared=prepared,
        flags=flags,
    )
    normal = cond["preoccupied_surface_normal"]
    occupied = cond["preoccupied_mask"][..., 0]
    audit = {
        "schema_version": "live-dino-condition-audit-v1",
        "crop_global_codec": "float32-to-float16-to-float32-v1",
        "scene_patch_codec": "symmetric-int8-per-map-channel-v1",
        "scene_native_sha256": hashlib.sha256(native_np.tobytes()).hexdigest(),
        "scene_quantized_sha256": hashlib.sha256(quantized.tobytes()).hexdigest(),
        "scene_scale_sha256": hashlib.sha256(scale.tobytes()).hexdigest(),
        "scene_decoded_sha256": hashlib.sha256(decoded_np.tobytes()).hexdigest(),
        "runtime_condition_flags": flags.to_dict(),
        "available_condition_voxel_count_before_runtime_flags": available,
        "projected_nonzero_voxel_count": int(
            (projected.abs().sum(dim=-1) > 0).sum()
        ),
        "condition_key_order": list(cond),
        "negative_condition_key_order": list(neg_cond),
        "ray_valid_voxel_count": int(cond["ray_valid_mask"].sum()),
        "depth_valid_voxel_count": int(cond["depth_valid_mask"].sum()),
        "occupancy_valid_voxel_count": int(cond["preoccupied_mask"].sum()),
        "occupied_embedding_valid_voxel_count": (
            int(cond["preoccupied_mask"].sum()) if flags.occupied else 0
        ),
        "occupancy_normal_valid_voxel_count": int(
            (
                occupied
                & (torch.linalg.vector_norm(normal.float(), dim=-1) > 1e-8)
            ).sum()
        ),
    }
    return PreparedSpatialCondition(
        prepared=prepared,
        geometry=geometry,
        crop_global_native=crop_native,
        crop_global_codec=crop_codec,
        scene_patch_native=scene_native,
        scene_patch_quantized=quantized,
        scene_patch_scale=scale,
        scene_patch_decoded=scene_decoded,
        projected_features=projected,
        cond=cond,
        neg_cond=neg_cond,
        depth_field=field,
        audit=audit,
    )


__all__ = [
    "DEFAULT_DINO_SNAPSHOT",
    "DINO_CONFIG_SHA256",
    "DINO_MODEL_ID",
    "DINO_REVISION",
    "DINO_WEIGHTS_SHA256",
    "DinoFeatureProvider",
    "LocalDinoV3FeatureProvider",
    "PreparedSpatialCondition",
    "SpatialConditionRuntimeFlags",
    "build_masked_crop_context",
    "build_scene_spatial_control_condition",
    "occluded_amodal_local_dino_runtime_identity",
    "projection_geometry_to",
    "validate_local_dino_snapshot",
]
