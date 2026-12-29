"""Versioned execution policy, independent of checkpoint parameter topology."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class LateConditioningSpec:
    schema: str = "ss-late-null-v2i-off-v1"
    enabled: bool = False
    disabled_tail_fraction: float = 0.3

    @classmethod
    def from_mapping(cls, value=None):
        spec = cls(**dict(value or {}))
        if spec.schema != cls.schema or not isinstance(spec.enabled, bool):
            raise ValueError("invalid late-conditioning schema/enabled value")
        ratio = spec.disabled_tail_fraction
        if isinstance(ratio, bool) or not isinstance(ratio, (float, int)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("disabled_tail_fraction must be finite in [0, 1]")
        return spec

    def first_disabled_block(self, num_blocks: int) -> int:
        """Keep floor(N*(1-tail)) blocks; 30 blocks and 0.3 give 21 + 9."""
        if not self.enabled:
            return num_blocks
        return math.floor(num_blocks * (1 - self.disabled_tail_fraction) + 1e-9)

    def to_dict(self):
        return asdict(self)
