"""Plain-tensor DDP carrier; concatenate only at the global CA boundary."""

from collections.abc import Mapping
from typing import Any

import torch


TOKENS_KEY = "_scene_ca_tokens"
KEEP_KEY = "_scene_ca_image_keep"


def attach_scene_context(condition: Mapping[str, Any], tokens: torch.Tensor,
                         keep: torch.Tensor) -> dict[str, Any]:
    """Attach an explicit image selector, never infer it from feature zeros."""
    if TOKENS_KEY in condition or KEEP_KEY in condition:
        raise ValueError("scene CA carrier was already attached")
    reference = condition["global"]
    if tokens.shape != (reference.shape[0], 5, 1024) or not torch.is_floating_point(tokens):
        raise ValueError("scene CA tokens must be floating [B,5,1024]")
    if keep.dtype != torch.bool or keep.shape != (reference.shape[0],):
        raise ValueError("scene CA image keep must be bool [B]")
    return {**condition, TOKENS_KEY: tokens.to(reference), KEEP_KEY: keep.to(reference.device)}


def concat_scene_context(condition: Mapping[str, Any],
                         embedding: torch.Tensor) -> dict[str, Any]:
    """No local payload is modified or copied; source tags share image CFG."""
    if TOKENS_KEY not in condition or KEEP_KEY not in condition:
        raise ValueError("enabled scene CA model requires tokens and explicit image keep")
    result = dict(condition)
    tokens, keep = result.pop(TOKENS_KEY), result.pop(KEEP_KEY)
    reference = result["global"]
    if reference.shape[1:] != (5, 1024):
        raise ValueError("scene CA v1 expects the parent's five crop tokens")
    attach_scene_context(result, tokens, keep)
    if tokens.device != reference.device or keep.device != reference.device:
        raise ValueError("scene CA carrier device differs from crop context")
    if not bool(torch.isfinite(tokens).all()):
        raise ValueError("nonfinite scene CA tokens")
    tagged = tokens.to(reference) + embedding.to(reference).reshape(1, 1, 1024)
    scene = torch.where(keep[:, None, None], tagged, torch.zeros_like(tagged))
    result["global"] = torch.cat((reference, scene), dim=1)
    validity = result["global_image_valid_weight"]
    if validity.shape != (*reference.shape[:2], 1):
        raise ValueError("crop global validity differs")
    result["global_image_valid_weight"] = torch.cat((validity, torch.ones_like(validity)), dim=1)
    return result
