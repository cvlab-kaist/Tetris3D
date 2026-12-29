"""SS-only runtime ablation with exactly the original parameter topology."""

from ..ss_nearest_surface_field_v1.models import SSNearestSurfaceFieldOnlySparseStructureFlowModel
from .policy import LateConditioningSpec


class LateConditioningSSFlowModel(SSNearestSurfaceFieldOnlySparseStructureFlowModel):
    """Keep masked image evidence; disable only late learned null and V2I.

    The completion specification still installs all original modules. Native
    RAW/EMA and Adam state therefore load without dropping/renaming parameters.
    These runtime flags are reconstructed from the saved model configuration.
    """

    def __init__(self, *args, late_conditioning=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.late_conditioning_spec = LateConditioningSpec.from_mapping(late_conditioning)
        boundary = self.late_conditioning_spec.first_disabled_block(len(self.blocks))
        if self.late_conditioning_spec.enabled:
            if not all(hasattr(block, "amodal_completion") for block in self.blocks):
                raise ValueError("late null/V2I ablation requires the full parent completion topology")
            if not all(block.cross_attn.occlusion_null_capability == "masked_null_mix_v3" for block in self.blocks):
                raise ValueError("late null ablation requires the parent dual-null v3 conditioning")
        for index, block in enumerate(self.blocks):
            if index >= boundary:
                block.cross_attn.occlusion_null_runtime_enabled = False
                block.amodal_completion.runtime_enabled = False

    def late_conditioning_summary(self):
        return {
            "policy": self.late_conditioning_spec.to_dict(),
            "num_blocks": len(self.blocks),
            "null_active_blocks": [i for i, b in enumerate(self.blocks) if b.cross_attn.occlusion_null_runtime_enabled],
            "v2i_active_blocks": [i for i, b in enumerate(self.blocks) if hasattr(b, "amodal_completion") and b.amodal_completion.runtime_enabled],
            "visibility_masking": "unchanged",
            "checkpoint_topology": "unchanged",
        }
