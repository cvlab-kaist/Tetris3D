"""Canonical native/runtime fingerprint for bitwise nearest-query cache reuse."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from functools import lru_cache
from typing import Any, Mapping

import numpy as np


QUERY_RUNTIME_IDENTITY_SCHEMA = "slat_surface_field_query_runtime_identity_v1"


class QueryRuntimeIdentityError(RuntimeError):
    """Raised when cached numeric provenance is incomplete or malformed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _distribution_build_identity(name: str) -> dict[str, Any]:
    """Hash wheel metadata and native payloads without trusting a version string."""
    distribution = importlib.metadata.distribution(name)
    files = tuple(distribution.files or ())
    metadata_files: dict[str, str] = {}
    native_files: dict[str, str] = {}
    for relative in files:
        relative_text = str(relative)
        path = Path(distribution.locate_file(relative))
        if not path.is_file():
            continue
        if relative_text.endswith((".dist-info/METADATA", ".dist-info/WHEEL")) or (
            relative_text.endswith(".dist-info/direct_url.json")
        ):
            metadata_files[relative_text] = _sha256_file(path)
        if path.suffix.lower() in {".so", ".pyd", ".dylib", ".dll"}:
            native_files[relative_text] = _sha256_file(path)
    return {
        "distribution": name,
        "version": distribution.version,
        "metadata_file_sha256": dict(sorted(metadata_files.items())),
        "native_file_sha256": dict(sorted(native_files.items())),
    }


def _numpy_build_config() -> dict[str, Any]:
    try:
        value = np.show_config(mode="dicts")
    except TypeError as exc:
        raise QueryRuntimeIdentityError(
            "NumPy build metadata lacks show_config(mode='dicts')"
        ) from exc
    if not isinstance(value, Mapping):
        raise QueryRuntimeIdentityError("NumPy build metadata is not a mapping")
    return dict(value)


def _scipy_build_config() -> dict[str, Any]:
    import scipy

    try:
        value = scipy.show_config(mode="dicts")
    except TypeError as exc:
        raise QueryRuntimeIdentityError(
            "SciPy build metadata lacks show_config(mode='dicts')"
        ) from exc
    if not isinstance(value, Mapping):
        raise QueryRuntimeIdentityError("SciPy build metadata is not a mapping")
    return dict(value)


def _cpu_flags() -> list[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return []
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip().lower() in {"flags", "features"}:
            return sorted(set(value.strip().split()))
    return []


def _floating_mode() -> dict[str, Any]:
    try:
        libc = ctypes.CDLL(None)
        fegetround = libc.fegetround
        fegetround.argtypes = []
        fegetround.restype = ctypes.c_int
        rounding_mode = int(fegetround())
    except Exception as exc:
        raise QueryRuntimeIdentityError("cannot read the active C floating mode") from exc
    smallest = np.nextafter(np.float64(0.0), np.float64(1.0))
    preserved = np.float64(smallest * np.float64(1.0))
    negative_zero = np.float64(-0.0)
    return {
        "c_fegetround": rounding_mode,
        "python_float_rounds": int(sys.float_info.rounds),
        "numpy_error_policy": dict(sorted(np.geterr().items())),
        "float64_eps_hex": np.float64(np.finfo(np.float64).eps).hex(),
        "float64_tiny_hex": np.float64(np.finfo(np.float64).tiny).hex(),
        "smallest_positive_subnormal_hex": np.float64(smallest).hex(),
        "subnormal_multiply_one_hex": preserved.hex(),
        "subnormal_preserved": bool(preserved == smallest and preserved != 0.0),
        "negative_zero_signbit": bool(np.signbit(negative_zero)),
    }


def _libspatialindex_identity() -> dict[str, Any]:
    import rtree.core

    library_path = Path(str(getattr(rtree.core.rt, "_name", "")))
    if not library_path.is_file():
        raise QueryRuntimeIdentityError("cannot resolve the loaded libspatialindex")
    raw_version = rtree.core.rt.SIDX_Version()
    version = (
        raw_version.decode("ascii")
        if isinstance(raw_version, bytes)
        else str(raw_version)
    )
    return {
        "version": version,
        "filename": library_path.name,
        "sha256": _sha256_file(library_path),
    }


@lru_cache(maxsize=8)
def _build_query_runtime_identity_cached(query_source_sha256: str) -> dict[str, Any]:
    """Build the full identity once per process/query-source snapshot."""
    if len(str(query_source_sha256)) != 64:
        raise QueryRuntimeIdentityError("query source identity must be SHA-256 hex")
    try:
        int(str(query_source_sha256), 16)
    except ValueError as exc:
        raise QueryRuntimeIdentityError("query source SHA-256 is malformed") from exc
    import scipy
    import trimesh
    import rtree

    multiarray = np._core._multiarray_umath
    identity = {
        "schema_version": QUERY_RUNTIME_IDENTITY_SCHEMA,
        "query": {
            "source_sha256": str(query_source_sha256),
            "candidate_policy": "nearest_vertex_closed_rtree_aabb_v1",
            "winner_policy": "finite_binary64_d2_source_ordinal_face_index_v1",
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "compiler": platform.python_compiler(),
            "pointer_bits": int(8 * np.dtype(np.intp).itemsize),
            "byteorder": sys.byteorder,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "architecture": list(platform.architecture()),
            "libc": list(platform.libc_ver()),
        },
        "cpu": {
            "os_flags": _cpu_flags(),
            "numpy_features": dict(
                sorted(
                    (str(key), bool(value))
                    for key, value in getattr(
                        multiarray, "__cpu_features__", {}
                    ).items()
                )
            ),
            "numpy_baseline": list(
                getattr(multiarray, "__cpu_baseline__", ())
            ),
            "numpy_dispatch": list(
                getattr(multiarray, "__cpu_dispatch__", ())
            ),
        },
        "floating_mode": _floating_mode(),
        "libraries": {
            "numpy": {
                **_distribution_build_identity("numpy"),
                "runtime_version": np.__version__,
                "build_config": _numpy_build_config(),
            },
            "scipy": {
                **_distribution_build_identity("scipy"),
                "runtime_version": scipy.__version__,
                "build_config": _scipy_build_config(),
            },
            "trimesh": {
                **_distribution_build_identity("trimesh"),
                "runtime_version": trimesh.__version__,
            },
            "rtree": {
                **_distribution_build_identity("rtree"),
                "runtime_version": rtree.__version__,
                "libspatialindex": _libspatialindex_identity(),
            },
        },
        "threading_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    }
    validate_query_runtime_identity(identity)
    return json.loads(_canonical_json_bytes(identity).decode("utf-8"))


def build_query_runtime_identity(query_source_sha256: str) -> dict[str, Any]:
    """Return an own-copy so one receipt cannot mutate the process cache."""
    cached = _build_query_runtime_identity_cached(str(query_source_sha256))
    return json.loads(_canonical_json_bytes(cached).decode("utf-8"))


def current_query_source_path() -> Path:
    """Resolve the authoritative query source without importing geometry code."""
    path = Path(__file__).resolve().parents[2] / "utils" / (
        "slat_surface_field_geometry.py"
    )
    if path.is_symlink() or not path.is_file():
        raise QueryRuntimeIdentityError(
            "authoritative surface-field query source is missing or a symlink"
        )
    return path


def current_query_source_sha256() -> str:
    """Hash the exact authoritative geometry-query implementation bytes."""
    return _sha256_file(current_query_source_path())


def build_current_query_runtime_identity() -> dict[str, Any]:
    """Fingerprint the current query implementation and numeric runtime."""
    return build_query_runtime_identity(current_query_source_sha256())


def current_query_runtime_identity_digest() -> str:
    """Return the canonical preprocessing/dataset runtime identity digest."""
    return query_runtime_identity_digest(build_current_query_runtime_identity())


def validate_query_runtime_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    """Require the exact v1 structural inventory before hashing/cache reuse."""
    if not isinstance(value, Mapping):
        raise QueryRuntimeIdentityError("query runtime identity must be a mapping")
    required_top = {
        "schema_version",
        "query",
        "python",
        "platform",
        "cpu",
        "floating_mode",
        "libraries",
        "threading_environment",
    }
    if set(value) != required_top or value.get("schema_version") != (
        QUERY_RUNTIME_IDENTITY_SCHEMA
    ):
        raise QueryRuntimeIdentityError("query runtime identity top-level schema differs")
    required_nested = {
        "query": {"source_sha256", "candidate_policy", "winner_policy"},
        "python": {"version", "implementation", "compiler", "pointer_bits", "byteorder"},
        "platform": {
            "system", "release", "version", "machine", "processor",
            "architecture", "libc",
        },
        "cpu": {"os_flags", "numpy_features", "numpy_baseline", "numpy_dispatch"},
        "floating_mode": {
            "c_fegetround", "python_float_rounds", "numpy_error_policy",
            "float64_eps_hex", "float64_tiny_hex",
            "smallest_positive_subnormal_hex", "subnormal_multiply_one_hex",
            "subnormal_preserved", "negative_zero_signbit",
        },
        "threading_environment": {
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        },
    }
    for name, keys in required_nested.items():
        child = value.get(name)
        if not isinstance(child, Mapping) or set(child) != keys:
            raise QueryRuntimeIdentityError(f"query runtime identity {name} schema differs")
    libraries = value.get("libraries")
    if not isinstance(libraries, Mapping) or set(libraries) != {
        "numpy", "scipy", "trimesh", "rtree"
    }:
        raise QueryRuntimeIdentityError("query runtime library inventory differs")
    common_library = {
        "distribution", "version", "metadata_file_sha256",
        "native_file_sha256", "runtime_version",
    }
    for name in ("trimesh",):
        if not isinstance(libraries[name], Mapping) or set(libraries[name]) != common_library:
            raise QueryRuntimeIdentityError(f"{name} build identity schema differs")
    for name in ("numpy", "scipy"):
        if not isinstance(libraries[name], Mapping) or set(libraries[name]) != (
            common_library | {"build_config"}
        ):
            raise QueryRuntimeIdentityError(f"{name} build identity schema differs")
    if not isinstance(libraries["rtree"], Mapping) or set(libraries["rtree"]) != (
        common_library | {"libspatialindex"}
    ):
        raise QueryRuntimeIdentityError("rtree build identity schema differs")
    spatial = libraries["rtree"].get("libspatialindex")
    if not isinstance(spatial, Mapping) or set(spatial) != {
        "version", "filename", "sha256"
    }:
        raise QueryRuntimeIdentityError("libspatialindex identity schema differs")
    for digest in (
        value["query"]["source_sha256"],
        spatial["sha256"],
        *[
            digest
            for library in libraries.values()
            for bucket in ("metadata_file_sha256", "native_file_sha256")
            for digest in library[bucket].values()
        ],
    ):
        if not isinstance(digest, str) or len(digest) != 64:
            raise QueryRuntimeIdentityError("query runtime identity has malformed SHA-256")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise QueryRuntimeIdentityError("query runtime identity has malformed SHA-256") from exc
    try:
        canonical = json.loads(_canonical_json_bytes(dict(value)).decode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise QueryRuntimeIdentityError("query runtime identity is not canonical JSON") from exc
    return canonical


def query_runtime_identity_digest(value: Mapping[str, Any]) -> str:
    canonical = validate_query_runtime_identity(value)
    return hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


__all__ = [
    "QUERY_RUNTIME_IDENTITY_SCHEMA",
    "QueryRuntimeIdentityError",
    "build_current_query_runtime_identity",
    "build_query_runtime_identity",
    "current_query_runtime_identity_digest",
    "current_query_source_path",
    "current_query_source_sha256",
    "query_runtime_identity_digest",
    "validate_query_runtime_identity",
]
