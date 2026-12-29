"""Third frozen DINO forward, using the very same pinned provider instance."""

from typing import Any

import torch

from ..inference.dino_features import build_masked_crop_context


@torch.no_grad()
def extract_scene_tokens(provider: Any, scene_rgb: torch.Tensor) -> torch.Tensor:
    """Full-frame 512 -> 32x32 patches -> five unmasked observed-context tokens.

    Ordinary no-grad tensors (not inference tensors) can enter trainable
    projections. The old two-forward receipt is left intact, not mislabelled
    as the total cost of this additional branch.
    """
    if provider.register_count != 4 or provider.model.training:
        raise ValueError("scene CA requires the frozen eval-mode DINOv3 provider")
    image = provider._raw_tensor_batch(scene_rgb, 512)
    hidden = provider._hidden(image)
    patches = hidden[:, 1 + provider.register_count:]
    if tuple(patches.shape[1:]) != (1024, 1024):
        raise ValueError("scene CA DINO patches must be [B,1024,1024]")
    patches = patches.reshape(image.shape[0], 32, 32, 1024).float()
    tokens, _ = build_masked_crop_context(patches, torch.ones_like(patches[..., 0]))
    if tokens.is_inference() or not bool(torch.isfinite(tokens).all()):
        raise ValueError("scene CA tokens must be finite ordinary no-grad tensors")
    return tokens
