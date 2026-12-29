"""Strict local DINO+NAF conditioner for row-owned Shape-SLat queries."""

from __future__ import annotations

import json
from pathlib import Path
import platform
from typing import Any, Mapping

import numpy as np
import PIL
from PIL import features as pillow_features
import torch
import torch.nn as nn
import torch.nn.functional as F

from ....inference.dino_features import (
    LocalDinoV3FeatureProvider,
    validate_local_dino_snapshot,
)
from ....modules import sparse as sp
from ....modules.spatial_control.state_validation import (
    validate_strict_state_dict,
)
from ....pipelines.scene_spatial_control_adapter import (
    _verified_class_context,
)
from ....utils.slat_3dfront_training import (
    EXPECTATION_SCHEMA,
    GRID_RESOLUTION,
    ThreeDFrontSLatContractError,
    canonical_digest,
    stable_file_identity,
    validate_file_identity,
    validate_source_closure,
    verify_package_distribution_identity,
)
from .image_conditioned_proj import sample_features


class SLatLocalConditionerError(RuntimeError):
    """Raised before conditioning when local frozen dependencies drift."""


def _read_expectation(
    path: str | Path, expected_digest: str
) -> tuple[Path, dict[str, Any]]:
    raw = Path(path)
    if raw.is_symlink():
        raise SLatLocalConditionerError("condition expectation cannot be a symlink")
    resolved = raw.resolve(strict=True)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SLatLocalConditionerError("cannot parse condition expectation") from exc
    if not isinstance(value, Mapping) or value.get("schema_version") != EXPECTATION_SCHEMA:
        raise SLatLocalConditionerError("condition expectation schema differs")
    expected_fields = {
        "schema_version",
        "dino",
        "naf",
        "distributions",
        "natten_contract",
        "runtime_constraint",
        "image_contract",
        "projection_contract",
        "released",
        "adapter",
        "project_source_root",
        "project_source_closure",
        "network_policy",
        "identity_sha256",
    }
    if set(value) != expected_fields:
        raise SLatLocalConditionerError("condition expectation fields differ")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != canonical_digest(body) or claimed != expected_digest:
        raise SLatLocalConditionerError("condition expectation digest differs")
    return resolved, dict(value)


def validate_condition_runtime_expectation(
    path: str | Path, expected_digest: str
) -> dict[str, Any]:
    """Re-hash every CPU-visible dependency before model construction."""
    expectation_path, value = _read_expectation(path, expected_digest)
    stable_file_identity(expectation_path, label="condition expectation")
    for distribution in value["distributions"].values():
        verify_package_distribution_identity(distribution)

    runtime = value["runtime_constraint"]
    if runtime != {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "requires_cuda": True,
        "requires_bfloat16": True,
        "physical_gpu_index": 0,
    }:
        raise SLatLocalConditionerError("Python/Torch/CUDA build expectation differs")
    image_contract = value["image_contract"]
    if (
        image_contract.get("pillow_version") != PIL.__version__
        or image_contract.get("libwebp_version") != pillow_features.version("webp")
        or image_contract.get("numpy_version") != np.__version__
        or image_contract.get("encoded") != "WEBP RGB 512x512"
        or image_contract.get("decoded_dtype") != "uint8"
        or image_contract.get("resize")
        != "Pillow uint8 RGB LANCZOS 512x512->1024x1024"
        or image_contract.get("model_storage")
        != "float32 BCHW in [0,1] from uint8/255"
        or image_contract.get("normalization")
        != "ImageNet mean/std exactly once"
    ):
        raise SLatLocalConditionerError("image decode/resize expectation differs")
    if value["projection_contract"] != {
        "grid_resolution": GRID_RESOLUTION,
        "node_position": "coord/63-0.5",
        "flatten_order": "x*64^2+y*64+z",
        "query_dtype": "float32",
        "sampler": "torch.nn.functional.grid_sample",
        "mode": "bilinear",
        "padding_mode": "border",
        "align_corners": False,
        "naf_target_size": [512, 512],
        "dino_calls_per_batch": 1,
        "naf_calls_per_batch": 1,
    }:
        raise SLatLocalConditionerError("projection/sampling expectation differs")
    if value.get("network_policy") != (
        "local-files-only; no torch.hub or network access"
    ):
        raise SLatLocalConditionerError("conditioner network policy differs")

    import natten
    import natten.functional as natten_functional

    contract = value["natten_contract"]
    actual = {
        "version": value["distributions"]["natten"]["version"],
        "modern_na2d": callable(getattr(natten, "na2d", None)),
        "legacy_na2d_qk": callable(
            getattr(natten_functional, "na2d_qk", None)
        ),
        "legacy_na2d_av": callable(
            getattr(natten_functional, "na2d_av", None)
        ),
    }
    for name, observed in actual.items():
        if observed != contract[name]:
            raise SLatLocalConditionerError(f"NATTEN {name} differs")
    if (
        contract["required_branch"] != "modern"
        or contract["required_backend_argument"] != "cutlass-fna"
    ):
        raise SLatLocalConditionerError("NATTEN branch/backend contract differs")
    for row in contract["compiled_shared_objects"]:
        validate_file_identity(row, label="NATTEN shared object")

    dino = value["dino"]
    current_dino = validate_local_dino_snapshot(dino["snapshot"])
    if (
        current_dino["revision"] != dino["revision"]
        or current_dino["config_sha256"] != dino["config"]["sha256"]
        or current_dino["weights_sha256"] != dino["weights"]["sha256"]
    ):
        raise SLatLocalConditionerError("local DINO identity differs")
    validate_file_identity(dino["config"], label="DINO config")
    validate_file_identity(dino["weights"], label="DINO weights")

    naf = value["naf"]
    validate_file_identity(naf["checkpoint"], label="NAF checkpoint")
    validate_source_closure(naf["repository_root"], naf["source_closure"])
    released = value["released"]
    validate_file_identity(released["config"], label="released Shape-SLat config")
    validate_file_identity(
        released["raw_weights"], label="released Shape-SLat RAW weights"
    )
    validate_file_identity(
        released["normalization"]["pipeline"], label="normalization pipeline"
    )
    adapter = value["adapter"]
    validate_file_identity(adapter["identity_file"], label="dataset adapter")
    validate_file_identity(
        adapter["coordinate_contract"], label="coordinate contract"
    )
    validate_source_closure(
        value["project_source_root"], value["project_source_closure"]
    )
    return value


def _load_naf(expectation: Mapping[str, Any]) -> nn.Module:
    """Load NAF from authenticated source bytes with no Hub/network path."""
    naf = expectation["naf"]
    rows = [naf["checkpoint"], *naf["source_closure"].values()]
    for index, row in enumerate(rows):
        validate_file_identity(row, label=f"NAF dependency {index} pre-load")
    root = Path(str(naf["repository_root"]))
    with _verified_class_context(
        namespace="src",
        module_name="src.model.naf",
        class_name="NAF",
        source_root=root,
        source_closure=naf["source_closure"],
        label="3D-FRONT Shape-SLat NAF",
    ) as naf_class:
        model = naf_class()
        state = torch.load(
            naf["checkpoint"]["path"],
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        validate_strict_state_dict(
            state, model.state_dict(), label="3D-FRONT Shape-SLat NAF"
        )
        model.load_state_dict(state, strict=True)
        del state
    for index, row in enumerate(rows):
        validate_file_identity(row, label=f"NAF dependency {index} post-load")
    return model.eval().requires_grad_(False)


def _require_normal_frozen_tensor(value: torch.Tensor, *, label: str) -> None:
    is_inference = getattr(value, "is_inference", lambda: False)()
    if (
        is_inference
        or value.requires_grad
        or value.grad_fn is not None
        or not bool(torch.isfinite(value).all())
    ):
        raise SLatLocalConditionerError(
            f"{label} must be finite, graph-free, non-inference tensor"
        )


class SLatLocalDinoNafSparseFeatureExtractor(nn.Module):
    """Run DINO/NAF once, then sample per-row crop queries in FP32.

    The module owns no trainable parameters and is intentionally not registered
    in the trainer's model/optimizer/EMA/checkpoint dictionaries.  The outputs
    are created under ``torch.no_grad`` (not inference mode) so downstream
    trainable projection weights can safely save these tensors for backward.
    """

    def __init__(
        self,
        *,
        expectation_path: str,
        expected_expectation_identity_sha256: str,
        image_size: int = 1024,
        grid_resolution: int = 64,
        naf_target_size: int = 512,
    ) -> None:
        super().__init__()
        if (
            int(image_size) != 1024
            or int(grid_resolution) != GRID_RESOLUTION
            or int(naf_target_size) != 512
        ):
            raise SLatLocalConditionerError(
                "pilot conditioner requires image1024/R64/NAF512"
            )
        self.expectation_path = str(Path(expectation_path).resolve(strict=True))
        self.expectation_identity_sha256 = str(
            expected_expectation_identity_sha256
        )
        self.runtime_expectation = validate_condition_runtime_expectation(
            self.expectation_path, self.expectation_identity_sha256
        )
        self.image_size = 1024
        self.grid_resolution = GRID_RESOLUTION
        self.naf_target_size = (512, 512)
        self.embed_dim = 1024
        self.proj_channels = 2048
        self.register_count = 4
        self.dino_provider = LocalDinoV3FeatureProvider(
            snapshot=self.runtime_expectation["dino"]["snapshot"],
            device="cpu",
            expected_identity={
                "model_id": validate_local_dino_snapshot(
                    self.runtime_expectation["dino"]["snapshot"]
                )["model_id"],
                "revision": self.runtime_expectation["dino"]["revision"],
                "snapshot": self.runtime_expectation["dino"]["snapshot"],
                "config_path": self.runtime_expectation["dino"]["config"]["path"],
                "config_sha256": self.runtime_expectation["dino"]["config"]["sha256"],
                "weights_path": self.runtime_expectation["dino"]["weights"]["path"],
                "weights_size_bytes": self.runtime_expectation["dino"]["weights"]["size_bytes"],
                "weights_sha256": self.runtime_expectation["dino"]["weights"]["sha256"],
            },
        )
        self.naf_model = _load_naf(self.runtime_expectation)
        self.eval().requires_grad_(False)
        self.last_dino_call_count = 0
        self.last_naf_call_count = 0

    def train(self, mode: bool = True):
        """Frozen dependencies stay eval even when the trainer calls train()."""
        super().train(False)
        self.dino_provider.eval()
        self.dino_provider.model.eval()
        self.naf_model.eval()
        return self

    @staticmethod
    def _normalize(image: torch.Tensor) -> torch.Tensor:
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (image - mean) / std

    def _hidden(self, image: torch.Tensor) -> torch.Tensor:
        model = self.dino_provider.model
        image = image.to(model.embeddings.patch_embeddings.weight.dtype)
        hidden = model.embeddings(image, bool_masked_pos=None)
        position = model.rope_embeddings(image)
        for layer in model.layer:
            hidden = layer(hidden, position_embeddings=position)
        return F.layer_norm(hidden, hidden.shape[-1:])

    def forward(
        self,
        image: torch.Tensor,
        projection_queries: sp.SparseTensor,
        *,
        return_maps: bool = False,
    ):
        if (
            not isinstance(image, torch.Tensor)
            or image.ndim != 4
            or tuple(image.shape[1:]) != (3, 1024, 1024)
            or not torch.is_floating_point(image)
            or not bool(torch.isfinite(image).all())
            or float(image.min()) < 0.0
            or float(image.max()) > 1.0
        ):
            raise SLatLocalConditionerError(
                "condition image must be finite float BCHW [0,1] at 1024"
            )
        if not isinstance(projection_queries, sp.SparseTensor):
            raise SLatLocalConditionerError("projection queries must be sparse")
        if (
            projection_queries.feats.dtype != torch.float32
            or projection_queries.feats.ndim != 2
            or projection_queries.feats.shape[1] != 2
            or projection_queries.coords.dtype != torch.int32
            or not projection_queries.feats.is_contiguous()
            or not projection_queries.coords.is_contiguous()
            or not bool(torch.isfinite(projection_queries.feats).all())
            or int(projection_queries.shape[0]) != image.shape[0]
        ):
            raise SLatLocalConditionerError("projection sparse query schema differs")
        device = next(self.dino_provider.model.parameters()).device
        if image.device != device or projection_queries.device != device:
            raise SLatLocalConditionerError(
                "image/query/conditioner devices must already match"
            )

        self.last_dino_call_count = 0
        self.last_naf_call_count = 0
        with torch.no_grad():
            raw = image
            hidden = self._hidden(self._normalize(raw))
            self.last_dino_call_count += 1
            global_features = torch.cat(
                [
                    hidden[:, :1],
                    hidden[:, 1 : 1 + self.register_count],
                ],
                dim=1,
            )
            patches = hidden[:, 1 + self.register_count :]
            expected_patches = 64 * 64
            if patches.shape[1] != expected_patches or patches.shape[2] != 1024:
                raise SLatLocalConditionerError("DINO patch topology differs")
            low_map = patches.reshape(image.shape[0], 64, 64, 1024)
            low_bchw = low_map.permute(0, 3, 1, 2).contiguous()
            high_bchw = self.naf_model(raw, low_bchw, self.naf_target_size)
            self.last_naf_call_count += 1
            if tuple(high_bchw.shape) != (
                image.shape[0],
                1024,
                512,
                512,
            ):
                raise SLatLocalConditionerError("NAF output topology differs")

            sampled = []
            for batch_index, layout in enumerate(projection_queries.layout):
                query_fp32 = projection_queries.feats[layout].unsqueeze(0)
                if query_fp32.dtype != torch.float32:
                    raise SLatLocalConditionerError("query was cast away from FP32")
                low = sample_features(
                    low_bchw[batch_index : batch_index + 1], query_fp32
                ).squeeze(0).transpose(0, 1)
                high = sample_features(
                    high_bchw[batch_index : batch_index + 1], query_fp32
                ).squeeze(0).transpose(0, 1)
                sampled.append(torch.cat([low, high], dim=1))
            projected = torch.cat(sampled, dim=0).contiguous()

        for label, value in (
            ("DINO global", global_features),
            ("DINO low map", low_map),
            ("NAF high map", high_bchw),
            ("projected", projected),
        ):
            _require_normal_frozen_tensor(value, label=label)
        if self.last_dino_call_count != 1 or self.last_naf_call_count != 1:
            raise SLatLocalConditionerError("conditioner call count differs")
        projected_sparse = projection_queries.replace(projected)
        if return_maps:
            return global_features, projected_sparse, low_map, high_bchw
        return global_features, projected_sparse


__all__ = [
    "SLatLocalConditionerError",
    "SLatLocalDinoNafSparseFeatureExtractor",
    "validate_condition_runtime_expectation",
]
