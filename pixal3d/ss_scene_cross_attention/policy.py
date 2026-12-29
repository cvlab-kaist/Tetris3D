"""Versioned, deliberately small first full-scene cross-attention contract."""

from dataclasses import asdict, dataclass
import hashlib
import json
from collections.abc import Mapping


@dataclass(frozen=True)
class SceneCrossAttentionSpec:
    schema: str = "ss-full-scene-cross-attention-v1"
    enabled: bool = False
    image_size: int = 512
    pooling: str = "patch-mean-plus-four-quadrants"
    source_embedding: str = "learnable-scene-offset"
    cfg_policy: str = "share-existing-global-image-draw"
    appearance_policy: str = "same-realized-variant"
    initialization_seed: int = 20261215

    @classmethod
    def from_mapping(cls, value: Mapping | None = None) -> "SceneCrossAttentionSpec":
        """Reject unsupported policies rather than silently changing semantics."""
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("scene_cross_attention must be a mapping")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown scene cross-attention options: {sorted(unknown)}")
        spec = cls(**value)
        baseline = cls()
        for key in ("schema", "image_size", "pooling", "source_embedding", "cfg_policy", "appearance_policy"):
            if getattr(spec, key) != getattr(baseline, key):
                raise ValueError(f"unsupported scene cross-attention {key}")
        if type(spec.enabled) is not bool or type(spec.image_size) is not int:
            raise ValueError("enabled must be bool and image_size must be int")
        if type(spec.initialization_seed) is not int or not 0 <= spec.initialization_seed < 2**63:
            raise ValueError("scene initialization_seed must be a nonnegative int64")
        return spec

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> bytes:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).digest()
