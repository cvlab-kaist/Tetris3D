"""Sealed policy configuration and stateless augmentation draws."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

from ..ss_crop_aug_v1.config import CropAugSpec, SUPPORT_POLICY


SCHEMA = "ss-interaction-crop-online-v2"
POLICY = "gt-primitive-visible25-target-preserving-v3"
RGB_POLICY = "appearance-target-only-bbox-context-excluded-v3"
TARGET_COVERAGE_POLICY = "all-appearance-target-pixel-edges-or-same-pair-gt-fallback"
MODES = {"gt": 1, "primitive": 2, "visible25": 3}


@dataclass(frozen=True)
class InteractionCropSpec:
    encoder: str
    encoder_config_sha256: str
    encoder_weights_sha256: str
    p_gt: float = 0.2
    p_primitive: float = 0.4
    p_visible25: float = 0.4
    seed: int = 20261001
    max_shift_fraction: float = 0.2
    crop_scale_min: float = 0.7
    crop_scale_max: float = 1.5
    visible_crop_multiplier: float = 2.5
    schema: str = SCHEMA
    policy: str = POLICY

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "InteractionCropSpec":
        if not isinstance(value, Mapping):
            raise ValueError("interaction crop configuration must be a mapping")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown interaction crop fields: {sorted(unknown)}")
        result = cls(**dict(value))
        if result.schema != SCHEMA or result.policy != POLICY:
            raise ValueError("unsupported interaction crop schema/policy")
        result.encoder_spec()
        for name in ("max_shift_fraction", "crop_scale_min", "crop_scale_max", "visible_crop_multiplier",
                     "p_gt", "p_primitive", "p_visible25"):
            val = getattr(result, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number")
        if not (0 <= result.max_shift_fraction <= 1
                and 0 < result.crop_scale_min <= result.crop_scale_max
                and result.visible_crop_multiplier > 0):
            raise ValueError("require shift in [0,1], positive crop scales, and ordered scale bounds")
        probabilities = (result.p_gt, result.p_primitive, result.p_visible25)
        if any(p < 0 or p > 1 for p in probabilities) or not math.isclose(sum(probabilities), 1., rel_tol=0., abs_tol=1e-12):
            raise ValueError("mode probabilities must be in [0,1] and sum to 1")
        return result

    def encoder_spec(self) -> CropAugSpec:
        """V1 encoder/init adapter only; never used to select v2 geometry."""
        return CropAugSpec.from_mapping(dict(
            scales=[1.0], encoder=self.encoder, seed=self.seed,
            encoder_config_sha256=self.encoder_config_sha256,
            encoder_weights_sha256=self.encoder_weights_sha256))

    def verify_encoder(self) -> dict[str, Any]:
        return self.encoder_spec().verify_encoder()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def identity(self) -> dict[str, Any]:
        return {**self.to_dict(), "support_policy": SUPPORT_POLICY,
                "rgb_policy": RGB_POLICY, "target_pixel_side_multiplier": 2.0,
                "target_coverage_policy": TARGET_COVERAGE_POLICY,
                "cube_solver": "original-training-contract-camera-aligned-v2",
                "gt_selection": "original-amodal-crop-and-cube; same-pair-fallback-no-clip-no-expansion",
                "encoder_dtype": "fp16-torso-fp32-io", "sample_posterior": False}

    def draw(self, pair_key: str, occurrence: int, epoch: int) -> dict[str, Any]:
        if not isinstance(pair_key, str) or not pair_key:
            raise ValueError("pair_key must be nonempty")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (occurrence, epoch)):
            raise ValueError("occurrence and epoch must be nonnegative integers")

        def uniform(stream: str) -> float:
            data = [POLICY, self.seed, pair_key, occurrence, epoch, stream]
            payload = json.dumps(data, separators=(",", ":")).encode()
            return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64

        selection = uniform("mode")
        mode = ("gt" if selection < self.p_gt else "primitive"
                if selection < self.p_gt + self.p_primitive else "visible25")
        return dict(mode=mode,
                    crop_scale=(self.crop_scale_min + (self.crop_scale_max - self.crop_scale_min) * uniform("crop_scale"))
                    if mode == "primitive" else 1.,
                    shift=[(2 * uniform(axis) - 1) * self.max_shift_fraction for axis in ("dx", "dy")]
                    if mode == "primitive" else [0., 0.],
                    epoch=epoch, occurrence=occurrence, seed=self.seed)
