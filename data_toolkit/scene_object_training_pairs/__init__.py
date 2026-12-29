"""Scene-object pair inputs for the SS data loaders."""

import os

for _thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

from .context_sampling import (
    CONTEXT_TRIANGLE_SAMPLER_VERSION,
    ContextSamplingResult,
    sample_context_surfaces,
)
from .three_d_front import (
    DecodedWorldMesh,
    ThreeDFrontAdapterError,
    ThreeDFrontAdapterResult,
    load_3dfront_development_pair,
    validate_adapter_receipt,
)

__all__ = [
    "CONTEXT_TRIANGLE_SAMPLER_VERSION",
    "ContextSamplingResult",
    "DecodedWorldMesh",
    "ThreeDFrontAdapterError",
    "ThreeDFrontAdapterResult",
    "load_3dfront_development_pair",
    "sample_context_surfaces",
    "validate_adapter_receipt",
]
