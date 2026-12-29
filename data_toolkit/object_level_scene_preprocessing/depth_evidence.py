"""Immutable visible-depth evidence and runtime radius materialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from pixal3d.utils.adaptive_scene_conditioning_contract import (
    AdaptiveSceneRunContract,
    canonical_json_bytes,
    canonical_json_sha256,
)
from pixal3d.utils.adaptive_scene_preprocessing import (
    PreparedAdaptiveSceneConditioning,
)

from .contracts import (
    DEPTH_DISTANCE_MODE,
    DEPTH_EVIDENCE_SCHEMA,
    DEPTH_MATERIALIZER,
    FLATTEN_ORDER,
    LATTICE_RESOLUTION,
    ObjectLevelPreprocessError,
    array_set_identity,
    deterministic_npz_bytes,
    require_nonnegative_finite_number,
    require_sha256,
    sha256_bytes,
)


_TOKEN_COUNT = LATTICE_RESOLUTION ** 3


def _require_array(
    value: np.ndarray,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape or array.dtype != dtype:
        raise ObjectLevelPreprocessError(
            f"{name} must be {dtype.str} {list(shape)}, got "
            f"{array.dtype.str} {list(array.shape)}"
        )
    return np.ascontiguousarray(array)


def _bitwise_float32_equal(first: np.ndarray, second: np.ndarray) -> bool:
    return np.array_equal(
        np.ascontiguousarray(first).view(np.uint32),
        np.ascontiguousarray(second).view(np.uint32),
    )


@dataclass(frozen=True)
class _RecomputedDepth:
    finite_positive: np.ndarray
    cosine_valid: np.ndarray
    finite_delta: np.ndarray
    delta_cells: np.ndarray


@dataclass(frozen=True)
class DepthEvidence:

    logical_key: str
    run_contract_sha256: str
    prepared_receipt_sha256: str
    sampled_surface_depth: np.ndarray
    grid_camera_depth: np.ndarray
    grid_ray_forward_cosine: np.ndarray
    cell_size_camera_metric: np.ndarray
    delta_cells: np.ndarray
    target_support_mask: np.ndarray
    in_camera_mask: np.ndarray
    default_depth_valid_mask: np.ndarray
    default_radius_cells: int
    cosine_epsilon: float
    depth_boundary_tolerance: float

    def __post_init__(self) -> None:
        if not isinstance(self.logical_key, str) or not self.logical_key:
            raise ObjectLevelPreprocessError("logical_key must be non-empty")
        require_sha256(self.run_contract_sha256, label="run contract sha256")
        require_sha256(
            self.prepared_receipt_sha256,
            label="prepared receipt sha256",
        )
        if (
            isinstance(self.default_radius_cells, bool)
            or not isinstance(self.default_radius_cells, (int, np.integer))
            or int(self.default_radius_cells) < 0
        ):
            raise ObjectLevelPreprocessError(
                "default_radius_cells must be a non-negative integer"
            )
        epsilon = require_nonnegative_finite_number(
            self.cosine_epsilon,
            label="cosine_epsilon",
        )
        if epsilon <= 0.0:
            raise ObjectLevelPreprocessError("cosine_epsilon must be positive")
        require_nonnegative_finite_number(
            self.depth_boundary_tolerance,
            label="depth_boundary_tolerance",
        )
        specifications = {
            "sampled_surface_depth": ((_TOKEN_COUNT,), np.dtype("<f4")),
            "grid_camera_depth": ((_TOKEN_COUNT,), np.dtype("<f4")),
            "grid_ray_forward_cosine": ((_TOKEN_COUNT,), np.dtype("<f4")),
            "cell_size_camera_metric": ((1,), np.dtype("<f4")),
            "delta_cells": ((_TOKEN_COUNT,), np.dtype("<f4")),
            "target_support_mask": ((_TOKEN_COUNT,), np.dtype(np.bool_)),
            "in_camera_mask": ((_TOKEN_COUNT,), np.dtype(np.bool_)),
            "default_depth_valid_mask": ((_TOKEN_COUNT,), np.dtype(np.bool_)),
        }
        for name, (shape, dtype) in specifications.items():
            array = _require_array(
                getattr(self, name),
                name=name,
                shape=shape,
                dtype=dtype,
            ).copy()
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "default_radius_cells", int(self.default_radius_cells))
        object.__setattr__(self, "cosine_epsilon", float(self.cosine_epsilon))
        object.__setattr__(
            self,
            "depth_boundary_tolerance",
            float(self.depth_boundary_tolerance),
        )
        self.validate()

    @classmethod
    def from_prepared(
        cls,
        prepared: PreparedAdaptiveSceneConditioning,
        run_contract: AdaptiveSceneRunContract,
    ) -> "DepthEvidence":
        """Extract exact parent-produced depth arrays without resampling input."""
        if not isinstance(prepared, PreparedAdaptiveSceneConditioning):
            raise TypeError("prepared must be PreparedAdaptiveSceneConditioning")
        if not isinstance(run_contract, AdaptiveSceneRunContract):
            raise TypeError("run_contract must be AdaptiveSceneRunContract")
        if prepared.run_contract_sha256 != run_contract.sha256:
            raise ObjectLevelPreprocessError("prepared/run contract identity mismatch")
        receipt = dict(prepared.receipt)
        receipt_sha = receipt.get("receipt_sha256")
        if not isinstance(receipt_sha, str):
            raise ObjectLevelPreprocessError("prepared receipt lacks receipt_sha256")
        unsigned = dict(receipt)
        unsigned.pop("receipt_sha256", None)
        if canonical_json_sha256(unsigned) != receipt_sha:
            raise ObjectLevelPreprocessError("prepared receipt self-hash mismatch")
        arrays = prepared.fixed_model_arrays()
        return cls(
            logical_key=prepared.logical_key,
            run_contract_sha256=run_contract.sha256,
            prepared_receipt_sha256=receipt_sha,
            sampled_surface_depth=arrays["sampled_depth"],
            grid_camera_depth=arrays["grid_camera_depth"],
            grid_ray_forward_cosine=arrays["grid_ray_forward_cosine"],
            cell_size_camera_metric=arrays["cell_size_camera_metric"],
            delta_cells=arrays["delta_cells"],
            target_support_mask=arrays["target_support_mask"],
            in_camera_mask=arrays["in_camera_mask"],
            default_depth_valid_mask=arrays["depth_valid_mask"],
            default_radius_cells=run_contract.depth_band_radius,
            cosine_epsilon=run_contract.cosine_epsilon,
            depth_boundary_tolerance=run_contract.depth_boundary_tolerance,
        )

    def _recompute(self) -> _RecomputedDepth:
        """Replay the parent FP32 evaluation order on CPU torch tensors."""
        sampled = torch.from_numpy(np.array(self.sampled_surface_depth, copy=True))
        grid_depth = torch.from_numpy(np.array(self.grid_camera_depth, copy=True))
        cosine = torch.from_numpy(
            np.array(self.grid_ray_forward_cosine, copy=True)
        )
        cell_size = torch.from_numpy(
            np.array(self.cell_size_camera_metric, copy=True)
        )
        in_camera = torch.from_numpy(np.array(self.in_camera_mask, copy=True))

        finite_positive = torch.isfinite(sampled) & (sampled > 0)
        safe_sampled = torch.where(
            finite_positive,
            sampled,
            torch.zeros_like(sampled),
        )
        if not torch.isfinite(cell_size).all() or not (cell_size > 0).all():
            raise ObjectLevelPreprocessError(
                "cell_size_camera_metric must be finite and positive"
            )
        cosine_valid = (
            in_camera
            & torch.isfinite(cosine)
            & (cosine > float(self.cosine_epsilon))
        )
        safe_cosine = torch.where(cosine_valid, cosine, torch.ones_like(cosine))
        planar_delta = grid_depth - safe_sampled
        delta_raw = planar_delta / safe_cosine / cell_size
        finite_delta = torch.isfinite(delta_raw)
        delta_cells = torch.where(
            finite_delta,
            delta_raw,
            torch.zeros_like(delta_raw),
        )
        return _RecomputedDepth(
            finite_positive=finite_positive.numpy(),
            cosine_valid=cosine_valid.numpy(),
            finite_delta=finite_delta.numpy(),
            delta_cells=delta_cells.numpy(),
        )

    def _mask_from_recomputed(
        self,
        recomputed: _RecomputedDepth,
        radius_cells: int,
    ) -> np.ndarray:
        half_width = np.float32(
            radius_cells + 0.5 + self.depth_boundary_tolerance
        )
        valid = (
            np.asarray(self.in_camera_mask)
            & recomputed.cosine_valid
            & np.asarray(self.target_support_mask)
            & recomputed.finite_delta
            & (np.abs(recomputed.delta_cells) <= half_width)
        )
        return np.ascontiguousarray(valid.astype(np.bool_, copy=False))

    def validate(self) -> None:
        """Enforce support, signed-distance, and default-mask bitwise parity."""
        self._validated_recomputed()

    def _validated_recomputed(self) -> _RecomputedDepth:
        """Replay and validate every stored depth oracle as one invariant set."""
        recomputed = self._recompute()
        if not np.array_equal(
            np.asarray(self.target_support_mask),
            recomputed.finite_positive,
        ):
            raise ObjectLevelPreprocessError(
                "target_support_mask is not bitwise-equal to finite positive depth"
            )
        if not _bitwise_float32_equal(
            np.asarray(self.delta_cells),
            recomputed.delta_cells,
        ):
            raise ObjectLevelPreprocessError(
                "stored delta_cells does not match the parent FP32 replay"
            )
        default = self._mask_from_recomputed(
            recomputed,
            self.default_radius_cells,
        )
        if not np.array_equal(
            np.asarray(self.default_depth_valid_mask),
            default,
        ):
            raise ObjectLevelPreprocessError(
                "default depth mask does not match parent-radius materialization"
            )
        return recomputed

    def materialize_depth_mask(self, radius_cells: int) -> np.ndarray:
        """Materialize one symmetric depth band from immutable raw evidence."""
        if (
            isinstance(radius_cells, bool)
            or not isinstance(radius_cells, (int, np.integer))
            or int(radius_cells) < 0
        ):
            raise ObjectLevelPreprocessError(
                "radius_cells must be a non-negative integer (bool is forbidden)"
            )
        recomputed = self._validated_recomputed()
        return self._mask_from_recomputed(recomputed, int(radius_cells))

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "sampled_surface_depth": np.array(self.sampled_surface_depth, copy=True),
            "grid_camera_depth": np.array(self.grid_camera_depth, copy=True),
            "grid_ray_forward_cosine": np.array(
                self.grid_ray_forward_cosine,
                copy=True,
            ),
            "cell_size_camera_metric": np.array(
                self.cell_size_camera_metric,
                copy=True,
            ),
            "delta_cells": np.array(self.delta_cells, copy=True),
            "target_support_mask": np.array(self.target_support_mask, copy=True),
            "in_camera_mask": np.array(self.in_camera_mask, copy=True),
            "default_depth_valid_mask": np.array(
                self.default_depth_valid_mask,
                copy=True,
            ),
        }

    @property
    def receipt(self) -> dict[str, Any]:
        """Return a canonical receipt joined to parent preparation identity."""
        arrays = self.arrays()
        value: dict[str, Any] = {
            "schema_version": DEPTH_EVIDENCE_SCHEMA,
            "logical_key": self.logical_key,
            "run_contract_sha256": self.run_contract_sha256,
            "prepared_receipt_sha256": self.prepared_receipt_sha256,
            "grid_resolution": LATTICE_RESOLUTION,
            "flatten_order": FLATTEN_ORDER,
            "distance_mode": DEPTH_DISTANCE_MODE,
            "materializer": DEPTH_MATERIALIZER,
            "default_radius_cells": self.default_radius_cells,
            "cosine_epsilon": self.cosine_epsilon,
            "depth_boundary_tolerance": self.depth_boundary_tolerance,
            "array_set": array_set_identity(arrays),
        }
        value["receipt_sha256"] = sha256_bytes(canonical_json_bytes(value))
        return value

    @property
    def payload_bytes(self) -> bytes:
        """Return deterministic immutable NPZ bytes."""
        return deterministic_npz_bytes(self.arrays())

    @property
    def payload_sha256(self) -> str:
        return sha256_bytes(self.payload_bytes)

    @property
    def receipt_bytes(self) -> bytes:
        """Return the canonical receipt artifact bytes."""
        return canonical_json_bytes(self.receipt) + b"\n"

    @property
    def receipt_payload_sha256(self) -> str:
        """Hash the stored receipt bytes, distinct from its unsigned self-hash."""
        return sha256_bytes(self.receipt_bytes)

    def materialized_identity(self, radius_cells: int) -> Mapping[str, Any]:
        """Return the resume-relevant identity for a chosen runtime bandwidth."""
        mask = self.materialize_depth_mask(radius_cells)
        return {
            "evidence_payload_sha256": self.payload_sha256,
            "radius_cells": int(radius_cells),
            "materialized_mask_sha256": array_set_identity({"mask": mask})[
                "sha256"
            ],
        }
