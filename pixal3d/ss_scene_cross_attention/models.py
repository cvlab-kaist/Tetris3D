"""Same backbone/rayfill, an appended source tag and ten global CA tokens."""

import torch
from torch import nn

from ..ss_late_conditioning.models import LateConditioningSSFlowModel
from .conditioning import KEEP_KEY, TOKENS_KEY, concat_scene_context
from .policy import SceneCrossAttentionSpec


class SceneSourceEmbedding(nn.Module):
    def __init__(self, spec):
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(spec.initialization_seed)
        self.source_embedding = nn.Parameter(torch.randn(1024, generator=generator) * 0.02)
        self.register_buffer("contract_digest", torch.tensor(list(spec.digest()), dtype=torch.uint8))


class SceneCrossAttentionSSFlowModel(LateConditioningSSFlowModel):
    def __init__(self, *args, scene_cross_attention=None, **kwargs):
        self.scene_ca_spec = SceneCrossAttentionSpec.from_mapping(scene_cross_attention)
        super().__init__(*args, **kwargs)
        if self.scene_ca_spec.enabled:
            self.scene_cross_attention = SceneSourceEmbedding(self.scene_ca_spec)

    def forward(self, x, t, cond, **kwargs):
        if self.scene_ca_spec.enabled:
            cond = concat_scene_context(cond, self.scene_cross_attention.source_embedding)
        elif TOKENS_KEY in cond or KEEP_KEY in cond:
            raise ValueError("disabled scene CA does not accept extra scene tokens")
        return super().forward(x, t, cond, **kwargs)
