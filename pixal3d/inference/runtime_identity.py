"""Canonical runtime identities shared by input and checkpoint preflights.

This module deliberately imports no Torch, Pillow, NumPy, or OpenEXR module at
module-import time.  The checkpoint preflight can therefore authenticate the
installed runtime before any model class is constructed.
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Mapping


RUNTIME_IDENTITY_SCHEMA = "live-spatial-runtime-identity-v1"
DECODER_RUNTIME_IDENTITY_SCHEMA = "live-spatial-decoder-runtime-identity-v1"


class RuntimeIdentityError(RuntimeError):
    """Raised when a sealed runtime differs from the current interpreter."""


def _package_version(distribution_name: str) -> str:
    try:
        value = importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeIdentityError(
            f"required distribution is missing: {distribution_name}"
        ) from exc
    if not value:
        raise RuntimeIdentityError(
            f"required distribution has an empty version: {distribution_name}"
        )
    return value


def _installed_torch_cuda_version() -> str:
    """Read the installed CUDA build tag without importing the Torch package."""
    try:
        version_path = Path(
            importlib.metadata.distribution("torch").locate_file("torch/version.py")
        ).resolve(strict=True)
        tree = ast.parse(version_path.read_text(encoding="utf-8"), filename=str(version_path))
    except (OSError, SyntaxError, importlib.metadata.PackageNotFoundError) as exc:
        raise RuntimeIdentityError("cannot inspect installed torch/version.py") from exc

    for node in tree.body:
        target_name = None
        value_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
            node.targets[0], ast.Name
        ):
            target_name = node.targets[0].id
            value_node = node.value
        if target_name == "cuda" and value_node is not None:
            try:
                value = ast.literal_eval(value_node)
            except (ValueError, SyntaxError) as exc:
                raise RuntimeIdentityError(
                    "installed Torch CUDA version is not a literal"
                ) from exc
            if not isinstance(value, str) or not value:
                raise RuntimeIdentityError(
                    "installed Torch does not declare a concrete CUDA build"
                )
            return value
    raise RuntimeIdentityError("installed torch/version.py has no CUDA identity")


def _installed_libwebp_version() -> str:
    """Query Pillow's linked libwebp in an isolated child interpreter.

    Pillow does not expose the linked codec version as distribution metadata.
    Keeping this import in a child preserves the stdlib-only model-preflight
    boundary of the calling process while still binding the actual codec.
    """
    command = [
        sys.executable,
        "-I",
        "-c",
        (
            "from PIL import features; "
            "value=features.version('webp'); "
            "assert isinstance(value,str) and value; print(value)"
        ),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeIdentityError("cannot query Pillow libwebp runtime") from exc
    value = result.stdout.strip()
    if not value or "\n" in value:
        raise RuntimeIdentityError("Pillow returned an invalid libwebp version")
    return value


@lru_cache(maxsize=1)
def _canonical_runtime_json() -> str:
    """Cache immutable canonical bytes; callers always receive a fresh mapping."""
    value = {
        "schema_version": RUNTIME_IDENTITY_SCHEMA,
        "python": sys.version,
        "torch": _package_version("torch"),
        "cuda": _installed_torch_cuda_version(),
        "transformers": _package_version("transformers"),
        "safetensors": _package_version("safetensors"),
        "pillow": _package_version("Pillow"),
        "libwebp": _installed_libwebp_version(),
        "natten": _package_version("natten"),
        "numpy": _package_version("numpy"),
        "openexr": _package_version("OpenEXR"),
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def current_runtime_identity() -> dict[str, str]:
    """Return the exact current Python/model/decoder runtime identity."""
    return json.loads(_canonical_runtime_json())


def current_decoder_runtime_identity() -> dict[str, str]:
    """Return the exact subset capable of changing decoded input arrays."""
    runtime = current_runtime_identity()
    return {
        "schema_version": DECODER_RUNTIME_IDENTITY_SCHEMA,
        "python": runtime["python"],
        "pillow": runtime["pillow"],
        "libwebp": runtime["libwebp"],
        "numpy": runtime["numpy"],
        "openexr": runtime["openexr"],
    }


def _validate_exact(
    expected: object,
    current: Mapping[str, str],
    *,
    label: str,
) -> dict[str, str]:
    if not isinstance(expected, Mapping) or dict(expected) != dict(current):
        expected_keys = set(expected) if isinstance(expected, Mapping) else set()
        drifted = sorted(
            key
            for key in expected_keys & set(current)
            if expected.get(key) != current[key]
        ) if isinstance(expected, Mapping) else []
        raise RuntimeIdentityError(
            f"{label} differs from current runtime: "
            f"missing={sorted(set(current) - expected_keys)}, "
            f"unexpected={sorted(expected_keys - set(current))}, drifted={drifted}"
        )
    return dict(current)


def validate_runtime_identity(expected: object) -> dict[str, str]:
    """Exact-compare a sealed full runtime with the current installation."""
    return _validate_exact(
        expected,
        current_runtime_identity(),
        label="sealed spatial runtime",
    )


def validate_decoder_runtime_identity(expected: object) -> dict[str, str]:
    """Exact-compare a producer's decoder runtime before request creation."""
    return _validate_exact(
        expected,
        current_decoder_runtime_identity(),
        label="producer decoder runtime",
    )


def validate_torch_module_runtime(
    expected: object,
    torch_module: object,
) -> None:
    """Cross-check the imported Torch object after the stdlib preflight gate."""
    runtime = validate_runtime_identity(expected)
    actual_torch = str(getattr(torch_module, "__version__", ""))
    version_object = getattr(torch_module, "version", None)
    actual_cuda = str(getattr(version_object, "cuda", ""))
    if actual_torch != runtime["torch"] or actual_cuda != runtime["cuda"]:
        raise RuntimeIdentityError(
            "imported Torch/CUDA identity differs from the sealed runtime"
        )


__all__ = [
    "DECODER_RUNTIME_IDENTITY_SCHEMA",
    "RUNTIME_IDENTITY_SCHEMA",
    "RuntimeIdentityError",
    "current_decoder_runtime_identity",
    "current_runtime_identity",
    "validate_decoder_runtime_identity",
    "validate_runtime_identity",
    "validate_torch_module_runtime",
]
