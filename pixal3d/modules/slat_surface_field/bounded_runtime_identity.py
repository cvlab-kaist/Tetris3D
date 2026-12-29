"""Runtime identity for the exact bounded scene-cache query implementation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Mapping

from .runtime_identity import (
    build_current_query_runtime_identity,
    query_runtime_identity_digest,
)


BOUNDED_QUERY_RUNTIME_SCHEMA = "slat_surface_field_bounded_query_runtime_v1"
BOUNDED_QUERY_RUNTIME_SCHEMA_V2 = "slat_surface_field_bounded_query_runtime_v2"
PYTHON_EXACT_BACKEND = "python_bucket_exact_v1"
NUMBA_EXACT_BACKEND = "numba_bruteforce_exact_v1"
MAX_COMPILED_AABB_TESTS = 100_000_000


class BoundedQueryRuntimeIdentityError(RuntimeError):
    """Raised when bounded-query numeric provenance is incomplete."""


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _query_contract() -> dict[str, Any]:
    return {
        "runtime_grid_resolution": 64,
        "cache_cutoff_cells": 10.0,
        "bucket_origin_cells": 0.0,
        "bucket_width_cells": 4.0,
        "bucket_index_dtype": "int64_floor",
        "max_face_bucket_span": 4096,
        "aabb_lower_bound": "float64_nextafter_negative_inf_each_op_v1",
        "closest_point": "legacy_scalar_certified_only",
        "winner_key": ["distance2", "source_ordinal", "original_face_index"],
        "transform_operation_sequence": (
            "source_to_world_then_world_to_target_float64_row_matmul"
        ),
        "fast_math": False,
    }


def build_bounded_query_runtime_identity(
    *, execution_backend: str = PYTHON_EXACT_BACKEND
) -> dict[str, Any]:
    """Fingerprint both the new broad phase and legacy scalar numeric core."""
    module_root = Path(__file__).resolve().parents[2]
    bounded_geometry = module_root / "utils/slat_surface_field_bounded_geometry.py"
    legacy_geometry = module_root / "utils/slat_surface_field_geometry.py"
    paths = [bounded_geometry, legacy_geometry]
    if execution_backend == NUMBA_EXACT_BACKEND:
        numba_geometry = module_root / "utils/slat_surface_field_numba_geometry.py"
        paths.append(numba_geometry)
    elif execution_backend != PYTHON_EXACT_BACKEND:
        raise BoundedQueryRuntimeIdentityError(
            f"unknown bounded execution backend: {execution_backend!r}"
        )
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise BoundedQueryRuntimeIdentityError("bounded query source is missing")
    base = build_current_query_runtime_identity()
    source_sha256 = {
        "bounded_geometry": _sha256_file(bounded_geometry),
        "legacy_scalar_geometry": _sha256_file(legacy_geometry),
    }
    identity = {
        "schema_version": (
            BOUNDED_QUERY_RUNTIME_SCHEMA_V2
            if execution_backend == NUMBA_EXACT_BACKEND
            else BOUNDED_QUERY_RUNTIME_SCHEMA
        ),
        "source_sha256": source_sha256,
        "base_numeric_runtime_identity": base,
        "base_numeric_runtime_identity_digest": query_runtime_identity_digest(base),
        "query_contract": _query_contract(),
    }
    if execution_backend == NUMBA_EXACT_BACKEND:
        import llvmlite
        import numba

        source_sha256["numba_geometry"] = _sha256_file(numba_geometry)
        identity["execution_backend"] = {
            "name": NUMBA_EXACT_BACKEND,
            "numba_version": numba.__version__,
            "llvmlite_version": llvmlite.__version__,
            "machine": platform.machine(),
            "fastmath": False,
            "parallel": False,
            "max_compiled_aabb_tests": MAX_COMPILED_AABB_TESTS,
            "fallback_backend": PYTHON_EXACT_BACKEND,
        }
    return validate_bounded_query_runtime_identity(identity)


def validate_bounded_query_runtime_identity(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise BoundedQueryRuntimeIdentityError("bounded runtime schema differs")
    schema = value.get("schema_version")
    expected_keys = {
        "schema_version",
        "source_sha256",
        "base_numeric_runtime_identity",
        "base_numeric_runtime_identity_digest",
        "query_contract",
    }
    if schema == BOUNDED_QUERY_RUNTIME_SCHEMA_V2:
        expected_keys.add("execution_backend")
    elif schema != BOUNDED_QUERY_RUNTIME_SCHEMA:
        raise BoundedQueryRuntimeIdentityError("bounded runtime version differs")
    if set(value) != expected_keys:
        raise BoundedQueryRuntimeIdentityError("bounded runtime schema differs")
    source = value.get("source_sha256")
    expected_source_keys = {"bounded_geometry", "legacy_scalar_geometry"}
    if schema == BOUNDED_QUERY_RUNTIME_SCHEMA_V2:
        expected_source_keys.add("numba_geometry")
    if not isinstance(source, Mapping) or set(source) != expected_source_keys:
        raise BoundedQueryRuntimeIdentityError("bounded source identity differs")
    for digest in (
        *source.values(),
        value.get("base_numeric_runtime_identity_digest"),
    ):
        if not isinstance(digest, str) or len(digest) != 64:
            raise BoundedQueryRuntimeIdentityError("bounded runtime digest is malformed")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise BoundedQueryRuntimeIdentityError(
                "bounded runtime digest is malformed"
            ) from exc
    base = value.get("base_numeric_runtime_identity")
    if query_runtime_identity_digest(base) != value["base_numeric_runtime_identity_digest"]:
        raise BoundedQueryRuntimeIdentityError("base runtime digest differs")
    if value.get("query_contract") != _query_contract():
        raise BoundedQueryRuntimeIdentityError("bounded query contract differs")
    if schema == BOUNDED_QUERY_RUNTIME_SCHEMA_V2:
        backend = value.get("execution_backend")
        expected_backend_keys = {
            "name",
            "numba_version",
            "llvmlite_version",
            "machine",
            "fastmath",
            "parallel",
            "max_compiled_aabb_tests",
            "fallback_backend",
        }
        if (
            not isinstance(backend, Mapping)
            or set(backend) != expected_backend_keys
            or backend.get("name") != NUMBA_EXACT_BACKEND
            or not isinstance(backend.get("numba_version"), str)
            or not backend["numba_version"]
            or not isinstance(backend.get("llvmlite_version"), str)
            or not backend["llvmlite_version"]
            or not isinstance(backend.get("machine"), str)
            or not backend["machine"]
            or backend.get("fastmath") is not False
            or backend.get("parallel") is not False
            or backend.get("max_compiled_aabb_tests")
            != MAX_COMPILED_AABB_TESTS
            or backend.get("fallback_backend") != PYTHON_EXACT_BACKEND
        ):
            raise BoundedQueryRuntimeIdentityError(
                "bounded compiled execution identity differs"
            )
    return json.loads(_canonical_json_bytes(dict(value)).decode("utf-8"))


def bounded_query_runtime_identity_digest(value: Mapping[str, Any]) -> str:
    canonical = validate_bounded_query_runtime_identity(value)
    return hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


__all__ = [
    "BOUNDED_QUERY_RUNTIME_SCHEMA",
    "BOUNDED_QUERY_RUNTIME_SCHEMA_V2",
    "BoundedQueryRuntimeIdentityError",
    "NUMBA_EXACT_BACKEND",
    "PYTHON_EXACT_BACKEND",
    "bounded_query_runtime_identity_digest",
    "build_bounded_query_runtime_identity",
    "validate_bounded_query_runtime_identity",
]
