"""Online frozen DINO+NAF conditioner for occluded-amodal Shape-SLat."""

from __future__ import annotations

import hashlib
import json
import importlib
from pathlib import Path
from typing import Any, Mapping

import natten
import natten.functional as natten_functional
import numpy as np
import PIL
from PIL import features as pillow_features
import torch
import torch.nn as nn
import torch.nn.functional as F

from ....inference.dino_features import (
    LocalDinoV3FeatureProvider,
    ensure_local_dino_snapshot,
    validate_local_dino_snapshot,
)
from ....modules import sparse as sp
from ....utils.slat_3dfront_training import (
    validate_file_identity,
    validate_source_closure,
    verify_package_distribution_identity,
)
from ....utils.slat_occluded_amodal_contract import (
    build_global_context,
    pool_validity_8x8,
    project_dual_features,
)
from ....utils.slat_occluded_amodal_runtime import (
    validate_component_runtime_expectation as validate_v1_component_runtime,
    validate_final_runtime_expectation as validate_v1_final_runtime,
)
from .slat_local_dino_naf_sparse import (
    SLatLocalConditionerError,
    SLatLocalDinoNafSparseFeatureExtractor,
    _load_naf,
    _read_expectation,
    _require_normal_frozen_tensor,
)


class SLatOccludedAmodalDinoNafFeatureExtractor(
    SLatLocalDinoNafSparseFeatureExtractor
):
    """Run one frozen DINO and one frozen NAF call per active microbatch.

    Inputs are lossless model-ready tensors created by the active dataset:
    ``image_512`` feeds NAF, ``image_1024`` feeds DINO, and ``valid_high`` is
    the conservative 512-square validity support.  No image is re-encoded.
    """

    def __init__(
        self,
        *,
        final_runtime_expectation_path: str,
        expected_final_runtime_sha256: str,
        expected_join_identity_sha256: str,
        expected_semantic_topology_sha256: str,
        image_size: int = 1024,
        grid_resolution: int = 64,
        naf_target_size: int = 512,
    ) -> None:
        nn.Module.__init__(self)
        if (
            int(image_size) != 1024
            or int(grid_resolution) != 64
            or int(naf_target_size) != 512
        ):
            raise SLatLocalConditionerError(
                "active conditioner requires image1024/R64/NAF512"
            )
        self.final_runtime_expectation_path = str(
            final_runtime_expectation_path
        )
        self.final_runtime_sha256 = str(expected_final_runtime_sha256)
        with open(self.final_runtime_expectation_path, "rb") as handle:
            runtime_schema = json.loads(handle.read().decode("utf-8")).get(
                "schema_version"
            )
        if runtime_schema == "pixal3d_slat_two_cohort_final_runtime_v2":
            v2_runtime = importlib.import_module(
                "pixal3d.utils.slat_two_cohort_runtime"
            )
            validate_component = v2_runtime.validate_component_runtime_expectation
            validate_final = v2_runtime.validate_final_runtime_expectation
        else:
            validate_component = validate_v1_component_runtime
            validate_final = validate_v1_final_runtime
        runtime = validate_final(
            self.final_runtime_expectation_path,
            expected_file_sha256=self.final_runtime_sha256,
            expected_join_identity_sha256=expected_join_identity_sha256,
            expected_semantic_topology_sha256=(
                expected_semantic_topology_sha256
            ),
        )
        component_ref = dict(runtime["component_expectation"])
        component_ref.pop("identity_sha256")
        component = validate_component(
            component_ref["path"],
            expected_file_sha256=component_ref["sha256"],
        )
        upstream_ref = dict(component["upstream_condition_expectation"])
        upstream_identity = upstream_ref.pop("identity_sha256")
        _, upstream = _read_expectation(
            upstream_ref["path"], upstream_identity
        )
        self._validate_active_upstream_evidence(upstream)
        self.runtime_expectation = upstream
        self.image_size = 1024
        self.grid_resolution = 64
        self.naf_target_size = (512, 512)
        self.embed_dim = 1024
        self.proj_channels = 2048
        self.register_count = 4
        dino_current = validate_local_dino_snapshot(upstream["dino"]["snapshot"])
        self.dino_provider = LocalDinoV3FeatureProvider(
            snapshot=upstream["dino"]["snapshot"],
            device="cpu",
            expected_identity={
                "model_id": dino_current["model_id"],
                "revision": upstream["dino"]["revision"],
                "snapshot": upstream["dino"]["snapshot"],
                "config_path": upstream["dino"]["config"]["path"],
                "config_sha256": upstream["dino"]["config"]["sha256"],
                "weights_path": upstream["dino"]["weights"]["path"],
                "weights_size_bytes": upstream["dino"]["weights"][
                    "size_bytes"
                ],
                "weights_sha256": upstream["dino"]["weights"]["sha256"],
            },
        )
        self.naf_model = _load_naf(upstream)
        self.eval().requires_grad_(False)
        self.last_dino_call_count = 0
        self.last_naf_call_count = 0
        self._last_active_debug: dict[str, torch.Tensor] = {}

    @staticmethod
    def _validate_active_upstream_evidence(value: Mapping[str, Any]) -> None:
        for distribution in value["distributions"].values():
            verify_package_distribution_identity(distribution)
        image_contract = value["image_contract"]
        if (
            image_contract.get("pillow_version") != PIL.__version__
            or image_contract.get("libwebp_version")
            != pillow_features.version("webp")
            or image_contract.get("numpy_version") != np.__version__
        ):
            raise SLatLocalConditionerError(
                "active image dependency versions differ"
            )
        contract = value["natten_contract"]
        actual = {
            "modern_na2d": callable(getattr(natten, "na2d", None)),
            "legacy_na2d_qk": callable(
                getattr(natten_functional, "na2d_qk", None)
            ),
            "legacy_na2d_av": callable(
                getattr(natten_functional, "na2d_av", None)
            ),
        }
        if any(actual[name] != contract[name] for name in actual) or (
            contract["required_branch"] != "modern"
            or contract["required_backend_argument"] != "cutlass-fna"
        ):
            raise SLatLocalConditionerError("active NATTEN contract differs")
        for row in contract["compiled_shared_objects"]:
            validate_file_identity(row, label="active NATTEN shared object")
        dino = value["dino"]
        current = validate_local_dino_snapshot(dino["snapshot"])
        if (
            current["revision"] != dino["revision"]
            or current["config_sha256"] != dino["config"]["sha256"]
            or current["weights_sha256"] != dino["weights"]["sha256"]
        ):
            raise SLatLocalConditionerError("active local DINO identity differs")
        validate_file_identity(dino["config"], label="active DINO config")
        validate_file_identity(dino["weights"], label="active DINO weights")
        naf = value["naf"]
        validate_file_identity(naf["checkpoint"], label="active NAF checkpoint")
        validate_source_closure(naf["repository_root"], naf["source_closure"])
        validate_file_identity(
            value["released"]["normalization"]["pipeline"],
            label="active normalization pipeline",
        )
        validate_file_identity(
            value["adapter"]["identity_file"], label="active adapter evidence"
        )
        validate_file_identity(
            value["adapter"]["coordinate_contract"],
            label="active coordinate evidence",
        )

    def forward(
        self,
        condition: Mapping[str, Any],
        projection_queries: sp.SparseTensor,
        *,
        projection_front_mask: torch.Tensor,
        projection_in_crop_mask: torch.Tensor,
        return_maps: bool = False,
    ):
        if not isinstance(condition, Mapping) or set(condition) != {
            "image_512",
            "image_1024",
            "valid_high",
        }:
            raise SLatLocalConditionerError(
                "active image condition must contain image_512/image_1024/valid_high"
            )
        image_512 = condition["image_512"]
        image_1024 = condition["image_1024"]
        valid_high = condition["valid_high"]
        batch_size = int(image_512.shape[0]) if isinstance(image_512, torch.Tensor) else -1
        if (
            not isinstance(image_512, torch.Tensor)
            or tuple(image_512.shape) != (batch_size, 3, 512, 512)
            or not isinstance(image_1024, torch.Tensor)
            or tuple(image_1024.shape) != (batch_size, 3, 1024, 1024)
            or not isinstance(valid_high, torch.Tensor)
            or tuple(valid_high.shape) != (batch_size, 512, 512)
            or image_512.dtype != torch.float32
            or image_1024.dtype != torch.float32
            or valid_high.dtype != torch.float32
            or not bool(torch.isfinite(image_512).all())
            or not bool(torch.isfinite(image_1024).all())
            or not bool(torch.isfinite(valid_high).all())
            or bool(((image_512 < 0) | (image_512 > 1)).any())
            or bool(((image_1024 < 0) | (image_1024 > 1)).any())
            or bool(((valid_high < 0) | (valid_high > 1)).any())
        ):
            raise SLatLocalConditionerError(
                "active images/validity must be finite FP32 BCHW [0,1]"
            )
        if not isinstance(projection_queries, sp.SparseTensor):
            raise SLatLocalConditionerError("projection queries must be sparse")
        rows = int(projection_queries.feats.shape[0])
        if (
            projection_queries.feats.dtype != torch.float32
            or projection_queries.feats.shape != (rows, 2)
            or projection_queries.coords.dtype != torch.int32
            or not projection_queries.feats.is_contiguous()
            or not projection_queries.coords.is_contiguous()
            or int(projection_queries.shape[0]) != batch_size
            or projection_front_mask.dtype != torch.bool
            or projection_front_mask.shape != (rows,)
            or projection_in_crop_mask.dtype != torch.bool
            or projection_in_crop_mask.shape != (rows,)
        ):
            raise SLatLocalConditionerError("active sparse projection ABI differs")
        device = next(self.dino_provider.model.parameters()).device
        tensors = (
            image_512,
            image_1024,
            valid_high,
            projection_queries.feats,
            projection_front_mask,
            projection_in_crop_mask,
        )
        if any(value.device != device for value in tensors):
            raise SLatLocalConditionerError(
                "image/query/validity/conditioner devices must already match"
            )

        self.last_dino_call_count = 0
        self.last_naf_call_count = 0
        with torch.no_grad():
            hidden = self._hidden(self._normalize(image_1024))
            self.last_dino_call_count += 1
            patches = hidden[:, 1 + self.register_count :]
            if tuple(patches.shape) != (batch_size, 64 * 64, 1024):
                raise SLatLocalConditionerError("DINO patch topology differs")
            low_map = patches.reshape(batch_size, 64, 64, 1024).float()
            low_bchw = low_map.permute(0, 3, 1, 2).contiguous()
            high_bchw = self.naf_model(
                image_512,
                low_bchw.to(dtype=image_512.dtype),
                self.naf_target_size,
            ).float()
            self.last_naf_call_count += 1
            if tuple(high_bchw.shape) != (batch_size, 1024, 512, 512):
                raise SLatLocalConditionerError("NAF output topology differs")

            valid_low = pool_validity_8x8(valid_high)
            global_payload, global_weight = build_global_context(
                low_map, valid_low
            )
            projected_rows = []
            dino_weight_rows = []
            naf_weight_rows = []
            active_rows = []
            safe_query_rows = []
            for batch_index, layout in enumerate(projection_queries.layout):
                result = project_dual_features(
                    low_bchw[batch_index : batch_index + 1],
                    high_bchw[batch_index : batch_index + 1],
                    valid_low[batch_index : batch_index + 1],
                    valid_high[batch_index : batch_index + 1],
                    projection_queries.feats[layout].unsqueeze(0),
                    front_mask=projection_front_mask[layout].unsqueeze(0),
                    in_crop_mask=projection_in_crop_mask[layout].unsqueeze(0),
                )
                projected_rows.append(result.projected.squeeze(0))
                dino_weight_rows.append(result.dino_valid_weight.squeeze(0))
                naf_weight_rows.append(result.naf_valid_weight.squeeze(0))
                active_rows.append(result.active_mask.squeeze(0))
                safe_query_rows.append(result.safe_queries.squeeze(0))
            projected = torch.cat(projected_rows, dim=0).float().contiguous()
            dino_weight = torch.cat(dino_weight_rows, dim=0).float().contiguous()
            naf_weight = torch.cat(naf_weight_rows, dim=0).float().contiguous()

        for label, value in (
            ("DINO low map", low_map),
            ("NAF high map", high_bchw),
            ("global payload", global_payload),
            ("global weight", global_weight),
            ("projected payload", projected),
            ("projected DINO weight", dino_weight),
            ("projected NAF weight", naf_weight),
        ):
            _require_normal_frozen_tensor(value, label=label)
        if self.last_dino_call_count != 1 or self.last_naf_call_count != 1:
            raise SLatLocalConditionerError("conditioner call count differs")

        projected_sparse = projection_queries.replace(projected)
        dino_weight_sparse = projection_queries.replace(dino_weight)
        naf_weight_sparse = projection_queries.replace(naf_weight)
        self._last_active_debug = {
            "valid_high": valid_high.detach(),
            "valid_low": valid_low.detach(),
            "low_map": low_map.detach(),
            "high_bchw": high_bchw.detach(),
            "safe_queries": torch.cat(safe_query_rows).detach(),
            "active_mask": torch.cat(active_rows).detach(),
            "global_weight": global_weight.detach(),
            "dino_weight": dino_weight.detach(),
            "naf_weight": naf_weight.detach(),
        }
        values = (
            global_payload.float().contiguous(),
            global_weight.float().contiguous(),
            projected_sparse,
            dino_weight_sparse,
            naf_weight_sparse,
        )
        if return_maps:
            return (*values, low_map, high_bchw)
        return values


class PortableSLatDinoNafFeatureExtractor(
    SLatOccludedAmodalDinoNafFeatureExtractor
):
    """Portable bootstrap variant with the same model-facing tensor ABI."""

    NAF_CHECKPOINT_SHA256 = (
        "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f"
    )

    def __init__(
        self,
        *,
        dino_snapshot: str | None = None,
        shared_dino: LocalDinoV3FeatureProvider | None = None,
        dino_cache_dir: str | None = None,
        allow_model_download: bool = True,
        image_size: int = 1024,
        grid_resolution: int = 64,
        naf_target_size: int = 512,
    ) -> None:
        nn.Module.__init__(self)
        if (
            int(image_size) != 1024
            or int(grid_resolution) != 64
            or int(naf_target_size) != 512
        ):
            raise SLatLocalConditionerError(
                "portable conditioner requires image1024/R64/NAF512"
            )
        identity = ensure_local_dino_snapshot(
            dino_snapshot,
            cache_dir=dino_cache_dir,
            allow_download=bool(allow_model_download),
        )
        self.image_size = 1024
        self.grid_resolution = 64
        self.naf_target_size = (512, 512)
        self.embed_dim = 1024
        self.proj_channels = 2048
        self.register_count = 4
        self.runtime_expectation = {
            "schema_version": "pixal3d_vanguard_portable_conditioner_v1",
            "dino": identity,
            "naf_source": "torch.hub:valeoai/NAF:naf:pretrained",
        }
        if shared_dino is None:
            shared_dino = LocalDinoV3FeatureProvider(
                snapshot=str(identity["snapshot"]), device="cpu", expected_identity=identity
            )
        elif shared_dino.identity != identity or shared_dino.model.training:
            raise ValueError("Shared DINO must match the validated inference snapshot")
        self.dino_provider = shared_dino
        self.naf_model = load_portable_naf(
            allow_download=bool(allow_model_download)
        )
        self.naf_model.eval().requires_grad_(False)
        self.eval().requires_grad_(False)
        self.last_dino_call_count = 0
        self.last_naf_call_count = 0
        self._last_active_debug: dict[str, torch.Tensor] = {}


def load_portable_naf(*, allow_download: bool = True) -> nn.Module:
    """Load the release NAF, preferring the existing local Torch Hub cache."""

    try:
        import torch.hub

        hub_root = Path(torch.hub.get_dir())
        local_repository = hub_root / "valeoai_NAF_main"
        checkpoint = hub_root / "checkpoints" / "naf_release.pth"
        cache_complete = local_repository.is_dir() and checkpoint.is_file()
        if cache_complete:
            model = torch.hub.load(
                str(local_repository),
                "naf",
                pretrained=True,
                device="cpu",
                source="local",
                trust_repo=True,
            )
        elif allow_download:
            model = torch.hub.load(
                "valeoai/NAF",
                "naf",
                pretrained=True,
                device="cpu",
                trust_repo=True,
                skip_validation=False,
            )
        else:
            raise SLatLocalConditionerError(
                "offline NAF repository/checkpoint cache is absent"
            )
        if not checkpoint.is_file():
            raise SLatLocalConditionerError(
                "portable NAF release checkpoint is absent after load"
            )
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != PortableSLatDinoNafFeatureExtractor.NAF_CHECKPOINT_SHA256:
            raise SLatLocalConditionerError(
                "portable NAF release checkpoint hash differs"
            )
    except Exception as exc:
        if isinstance(exc, SLatLocalConditionerError):
            raise
        raise SLatLocalConditionerError(
            "cannot prepare NAF; pre-populate the Torch Hub cache for "
            "offline training"
        ) from exc
    return model.eval().requires_grad_(False)


__all__ = [
    "PortableSLatDinoNafFeatureExtractor",
    "SLatOccludedAmodalDinoNafFeatureExtractor",
    "load_portable_naf",
]
