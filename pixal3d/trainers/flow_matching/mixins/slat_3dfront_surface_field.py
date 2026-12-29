from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ....modules import sparse as sp
from ....modules.conditionwise_cfg import CFG_ALL_CONDITIONS
from ....utils.slat_3dfront_training import GRID_RESOLUTION
from .slat_local_dino_naf_sparse import (
    SLatLocalDinoNafSparseFeatureExtractor,
)
from .slat_surface_field import (
    SLatSurfaceFieldConditionError,
    SLatSurfaceFieldConditioningMixin,
)


class SLatThreeDFrontSurfaceFieldConditioningMixin(
    SLatSurfaceFieldConditioningMixin
):
    """Fuse exact R64 crop queries with row-aligned interaction geometry.

    Image global/projected features participate in CFG dropout.  Geometry is
    common conditioning: positive and negative branches retain the exact same
    ``surface_field`` and interaction-type objects.  Validity channels remain
    audit/control metadata and are not concatenated by the denoiser encoder.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        module = getattr(self, "_image_cond_module", self.image_cond_model)
        if not isinstance(module, SLatLocalDinoNafSparseFeatureExtractor):
            raise SLatSurfaceFieldConditionError(
                "3D-FRONT pilot requires strict local sparse DINO+NAF"
            )
        expected = self.surface_field_dataset_identity.get(
            "expectation_identity_sha256"
        )
        if module.expectation_identity_sha256 != expected:
            raise SLatSurfaceFieldConditionError(
                "dataset and conditioner expectation digests differ"
            )
        if (
            module.grid_resolution != GRID_RESOLUTION
            or module.proj_channels != 2048
            or any(parameter.requires_grad for parameter in module.parameters())
        ):
            raise SLatSurfaceFieldConditionError(
                "strict conditioner topology/frozen state differs"
            )
        model_parameter_ids = {
            id(parameter)
            for model in self.models.values()
            for parameter in model.parameters()
        }
        conditioner_parameter_ids = {id(parameter) for parameter in module.parameters()}
        if model_parameter_ids & conditioner_parameter_ids:
            raise SLatSurfaceFieldConditionError(
                "conditioner leaked into trainable model ownership"
            )

    @staticmethod
    def _require_three_way_rows(
        coords: torch.Tensor,
        surface_field: sp.SparseTensor,
        projection_queries: sp.SparseTensor,
    ) -> None:
        if (
            coords.dtype != torch.int32
            or surface_field.coords.dtype != torch.int32
            or projection_queries.coords.dtype != torch.int32
            or not coords.is_contiguous()
            or not surface_field.coords.is_contiguous()
            or not projection_queries.coords.is_contiguous()
            or not torch.equal(coords, surface_field.coords)
            or not torch.equal(coords, projection_queries.coords)
        ):
            raise SLatSurfaceFieldConditionError(
                "trainer 3-way latent/surface/query rows differ"
            )

    def _prepare_surface_condition(
        self,
        cond,
        *,
        kwargs: dict[str, Any],
        training: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        surface_field = kwargs.pop("surface_field", None)
        interaction_type_ids = kwargs.pop("interaction_type_ids", None)
        projection_queries = kwargs.pop("projection_queries", None)
        latent_coords = kwargs.pop("coords", None)
        surface_digest = kwargs.pop("surface_field_contract_digest", None)
        projection_digest = kwargs.pop("projection_contract_digest", None)
        runtime_resolution = kwargs.pop("stage_runtime_grid_resolution", None)
        for name in (
            "surface_field_logical_key",
            "pair_key",
            "view_idx",
            "_dataset_name",
            "_sha256",
        ):
            kwargs.pop(name, None)
        if not isinstance(surface_field, sp.SparseTensor):
            raise SLatSurfaceFieldConditionError("surface field must be sparse")
        if not isinstance(projection_queries, sp.SparseTensor):
            raise SLatSurfaceFieldConditionError("projection queries must be sparse")
        coords = projection_queries.coords
        self._require_three_way_rows(coords, surface_field, projection_queries)
        if (
            not isinstance(latent_coords, torch.Tensor)
            or latent_coords.dtype != torch.int32
            or not latent_coords.is_contiguous()
            or not torch.equal(latent_coords, coords)
        ):
            raise SLatSurfaceFieldConditionError(
                "trainer latent/surface/query rows differ"
            )

        model = self.models["denoiser"]
        batch_size = int(surface_field.shape[0])
        self._require_digest_batch(
            surface_digest, model.surface_field_spec.digest_hex, batch_size
        )
        self._require_digest_batch(
            projection_digest,
            self.surface_field_dataset_identity["projection_contract_digest"],
            batch_size,
        )
        if runtime_resolution is None:
            raise SLatSurfaceFieldConditionError("runtime R batch is missing")
        runtime_values = torch.as_tensor(runtime_resolution).reshape(-1)
        if (
            runtime_values.numel() != batch_size
            or not bool((runtime_values == GRID_RESOLUTION).all())
        ):
            raise SLatSurfaceFieldConditionError("pilot runtime R must be 64")
        model.surface_field_spec.validate_runtime_resolution(
            GRID_RESOLUTION,
            nominal_grid_resolution=model.resolution,
            pe_mode=model.pe_mode,
        )

        module = getattr(self, "_image_cond_module", self.image_cond_model)
        global_features, projected = module(cond, projection_queries)
        if not isinstance(projected, sp.SparseTensor) or not torch.equal(
            projected.coords, coords
        ):
            raise SLatSurfaceFieldConditionError(
                "conditioner changed sparse projection rows"
            )
        target_dtype = model.dtype
        global_positive = global_features.to(dtype=target_dtype).contiguous()
        proj_positive = projected.replace(
            projected.feats.to(dtype=target_dtype).contiguous()
        )
        global_negative = torch.zeros_like(global_positive)
        proj_negative = proj_positive.replace(torch.zeros_like(proj_positive.feats))
        if surface_field.device != coords.device:
            raise SLatSurfaceFieldConditionError(
                "surface field and final rows must share device"
            )
        if surface_field.feats.dtype != target_dtype:
            surface_field = surface_field.replace(
                surface_field.feats.to(dtype=target_dtype).contiguous()
            )
        elif not surface_field.feats.is_contiguous():
            raise SLatSurfaceFieldConditionError(
                "surface field features must be contiguous"
            )
        if interaction_type_ids is not None and (
            not isinstance(interaction_type_ids, torch.Tensor)
            or interaction_type_ids.dtype != torch.int64
            or interaction_type_ids.shape != (coords.shape[0],)
            or interaction_type_ids.device != coords.device
            or not interaction_type_ids.is_contiguous()
        ):
            raise SLatSurfaceFieldConditionError(
                "interaction_type_ids must be row-aligned contiguous int64 [T]"
            )
        if self.conditionwise_cfg_spec.mode == CFG_ALL_CONDITIONS:
            positive, negative = self._prepare_all_condition_slat_context(
                image_context={
                    "global": global_positive,
                    "proj": proj_positive,
                },
                surface_field=surface_field,
                interaction_type_ids=interaction_type_ids,
                batch_size=batch_size,
                training=training,
            )
            return positive, negative, {
                **kwargs,
                "stage_runtime_grid_resolution": runtime_resolution,
            }
        positive = {
            "global": global_positive,
            "proj": proj_positive,
            "surface_field": surface_field,
        }
        negative = {
            "global": global_negative,
            "proj": proj_negative,
            "surface_field": surface_field,
        }
        if interaction_type_ids is not None:
            positive["interaction_type_ids"] = interaction_type_ids
            negative["interaction_type_ids"] = interaction_type_ids
        if positive["surface_field"] is not negative["surface_field"]:
            raise AssertionError("CFG branches stopped sharing surface field")
        if positive.get("interaction_type_ids") is not negative.get(
            "interaction_type_ids"
        ):
            raise AssertionError("CFG branches stopped sharing interaction types")

        if training and self.p_uncond > 0:
            random_helper = getattr(self, "_training_random_values", None)
            random_values = (
                random_helper(batch_size, purpose="cfg_dropout")
                if callable(random_helper)
                else np.random.rand(batch_size)
            )
            dropped = torch.as_tensor(
                random_values < self.p_uncond,
                device=coords.device,
                dtype=torch.bool,
            )
            if getattr(self, "surface_field_validation_trace", None) is not None:
                from ....utils.slat_training_validation import (
                    tensor_payload_sha256,
                )

                self._last_surface_validation_cfg_mask_sha256 = (
                    tensor_payload_sha256(dropped)
                )
            global_mask = dropped.reshape(
                batch_size, *([1] * (global_positive.ndim - 1))
            )
            positive["global"] = torch.where(
                global_mask, global_negative, global_positive
            )
            row_mask = dropped[coords[:, 0].long()].reshape(-1, 1)
            positive["proj"] = proj_positive.replace(
                torch.where(row_mask, proj_negative.feats, proj_positive.feats)
            )
        elif training and getattr(
            self, "surface_field_validation_trace", None
        ) is not None:
            from ....utils.slat_training_validation import tensor_payload_sha256

            self._last_surface_validation_cfg_mask_sha256 = (
                tensor_payload_sha256(
                    torch.zeros(batch_size, device=coords.device, dtype=torch.bool)
                )
            )
        return positive, negative, {
            **kwargs,
            "stage_runtime_grid_resolution": runtime_resolution,
        }


__all__ = ["SLatThreeDFrontSurfaceFieldConditioningMixin"]
