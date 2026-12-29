"""Deterministic RGB affine used by the scene-rayfill ROI data contract.

The Objaverse source builder and the fail-closed packer must call the same
function.  This makes the two processed images auditable consequences of the
original RGB instead of independent, self-declared files.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


SCENE_ROI_IMAGE_PREPROCESSING_VERSION = "scene-roi-rgb8-affine-v1"


def _implementation_sha256() -> str:
    digest = hashlib.sha256()
    with Path(__file__).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scene_roi_image_preprocessing_contract() -> dict[str, object]:
    """Return the exact source-to-processed RGB implementation identity."""
    return {
        "version": SCENE_ROI_IMAGE_PREPROCESSING_VERSION,
        "implementation_sha256": _implementation_sha256(),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "source_mode": "RGB8",
        "output_mode": "RGB8",
        "affine_direction": "source_pixel_edge_to_output_pixel_edge",
        "output_query": "inverse_affine(output_pixel_center)",
        "sampler": "torch.nn.functional.grid_sample",
        "mode": "bilinear",
        "padding_mode": "zeros",
        "align_corners": False,
        "quantization": "clip_0_255_round_ties_to_even_uint8",
        "sampling_grid_cache": "process-local-lru-8-shape-affine-v1",
    }


def _output_size(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("output_size must be a positive int or (H, W)")
    if isinstance(value, int):
        height = width = value
    elif isinstance(value, Sequence) and len(value) == 2:
        height, width = value
    else:
        raise ValueError("output_size must be a positive int or (H, W)")
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
    ):
        raise ValueError("output_size must contain positive integers")
    return height, width


@lru_cache(maxsize=8)
def _cached_sampling_grid(
    source_height: int,
    source_width: int,
    output_height: int,
    output_width: int,
    affine_values: tuple[float, ...],
) -> torch.Tensor:
    """Build one immutable CPU sampling grid per repeated affine contract.

    Scene DINO preprocessing applies the same 768→1024 canvas affine to every
    view.  Constructing its million-point float64 mesh for every image is both
    redundant and substantially more expensive than the DINO forward under
    CPU contention.  The cache changes no pixel math: its key contains the
    complete source/output shape and all nine float64 affine values.
    """
    affine = np.asarray(affine_values, dtype=np.float64).reshape(3, 3)
    columns = np.arange(output_width, dtype=np.float64) + 0.5
    rows = np.arange(output_height, dtype=np.float64) + 0.5
    x, y = np.meshgrid(columns, rows, indexing="xy")
    output_h = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
    source_h = output_h @ np.linalg.inv(affine).T
    source_xy = source_h[:, :2] / source_h[:, 2:3]
    ndc = np.empty_like(source_xy, dtype=np.float32)
    ndc[:, 0] = 2.0 * source_xy[:, 0] / float(source_width) - 1.0
    ndc[:, 1] = 2.0 * source_xy[:, 1] / float(source_height) - 1.0
    return torch.from_numpy(ndc).reshape(1, output_height, output_width, 2)


def warp_scene_roi_rgb8(
    source_rgb: np.ndarray,
    source_to_output_affine: np.ndarray,
    output_size: int | Sequence[int],
) -> np.ndarray:
    """Warp RGB8 with the sealed pixel-edge affine and deterministic CPU path.

    ``source_to_output_affine`` maps continuous pixel-edge coordinates.  Each
    output pixel center is inverse-mapped to the source and bilinearly sampled;
    samples outside the source image are black.  Keeping this helper CPU-only
    avoids a CUDA-kernel change silently altering sealed preprocessing bytes.
    """
    source = np.asarray(source_rgb)
    if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        raise ValueError("source_rgb must have shape [H, W, 3] and dtype uint8")
    affine = np.asarray(source_to_output_affine, dtype=np.float64)
    if affine.shape != (3, 3) or not np.isfinite(affine).all():
        raise ValueError("source_to_output_affine must be a finite [3,3] matrix")
    if not np.allclose(affine[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12):
        raise ValueError("source_to_output_affine must be affine")
    if abs(float(np.linalg.det(affine))) < 1e-12:
        raise ValueError("source_to_output_affine must be invertible")
    output_height, output_width = _output_size(output_size)
    source_height, source_width = source.shape[:2]

    grid = _cached_sampling_grid(
        source_height,
        source_width,
        output_height,
        output_width,
        tuple(float(value) for value in affine.reshape(-1)),
    )

    tensor = (
        torch.from_numpy(np.array(source, dtype=np.uint8, order="C", copy=True))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .div_(255.0)
    )
    sampled = F.grid_sample(
        tensor,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0].permute(1, 2, 0)
    pixels = torch.round(sampled.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    return np.ascontiguousarray(pixels.numpy())


__all__ = [
    "SCENE_ROI_IMAGE_PREPROCESSING_VERSION",
    "scene_roi_image_preprocessing_contract",
    "warp_scene_roi_rgb8",
]
