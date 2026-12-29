"""Small, versioned configuration for the isolated augmentation family."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "ss-crop-aug-online-v1"
SUPPORT_POLICY = "shape-dual-grid1024-s2c4-coordinate-support-v1"
RGB_POLICY = "appearance-target-plus-observed-context-separate-validity-v1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CropAugSpec:
    scales: tuple[float, ...]
    encoder: str
    encoder_config_sha256: str
    encoder_weights_sha256: str
    image_padding: float = 1.0
    seed: int = 0
    policy: str = "scale_cube_v1"
    schema: str = SCHEMA

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CropAugSpec":
        if not isinstance(value, Mapping):
            raise ValueError("crop_augmentation must be an explicit mapping")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown crop augmentation fields: {sorted(unknown)}")
        values = dict(value)
        scales = values.get("scales")
        if not isinstance(scales, (tuple, list)) or not scales:
            raise ValueError("scales must explicitly list finite factors >= 1")
        if any(isinstance(x, bool) or not isinstance(x, (int, float))
               or not math.isfinite(x) or x < 1 for x in scales):
            raise ValueError("scale-only augmentation requires factors >= 1")
        if len(set(scales)) != len(scales):
            raise ValueError("duplicate scales are not allowed")
        values["scales"] = tuple(float(x) for x in scales)
        spec = cls(**values)
        if spec.schema != SCHEMA or spec.policy != "scale_cube_v1":
            raise ValueError("unsupported crop policy/schema")
        if isinstance(spec.seed, bool) or not isinstance(spec.seed, int) or spec.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (isinstance(spec.image_padding, bool)
                or not isinstance(spec.image_padding, (int, float))
                or not math.isfinite(spec.image_padding) or spec.image_padding < 1):
            raise ValueError("image_padding must be finite and >= 1")
        for digest in (spec.encoder_config_sha256, spec.encoder_weights_sha256):
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("encoder config/weights SHA256 must be pinned")
        if not isinstance(spec.encoder, str) or not Path(spec.encoder).is_absolute():
            raise ValueError("encoder must be an absolute local checkpoint prefix")
        return spec

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["scales"] = list(self.scales)
        return result

    def identity(self) -> dict[str, Any]:
        return {**self.to_dict(), "support_policy": SUPPORT_POLICY,
                "rgb_policy": RGB_POLICY, "encoder_dtype": "fp16-torso-fp32-io",
                "sample_posterior": False}

    def scale_for(self, pair_key: str, occurrence: int, epoch: int) -> float:
        if not pair_key or any(isinstance(x, bool) or not isinstance(x, int) or x < 0
                               for x in (occurrence, epoch)):
            raise ValueError("crop draw needs pair_key and nonnegative occurrence/epoch")
        payload = json.dumps([self.schema, self.policy, self.seed, pair_key, occurrence, epoch],
                             separators=(",", ":")).encode()
        index = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % len(self.scales)
        return self.scales[index]

    def verify_encoder(self) -> dict[str, Any]:
        config_path = Path(self.encoder + ".json")
        weights_path = Path(self.encoder + ".safetensors")
        if file_sha256(config_path) != self.encoder_config_sha256 or file_sha256(weights_path) != self.encoder_weights_sha256:
            raise ValueError("pinned SS encoder content changed")
        config = json.loads(config_path.read_text())
        args = config.get("args", {})
        if (config.get("name") != "SparseStructureEncoder"
                or args.get("in_channels") != 1 or args.get("latent_channels") != 8
                or args.get("channels") != [32, 128, 512]
                or args.get("use_fp16") is not True):
            raise ValueError("encoder is not the original ss_enc_conv3d_16l8_fp16 topology")
        return config
