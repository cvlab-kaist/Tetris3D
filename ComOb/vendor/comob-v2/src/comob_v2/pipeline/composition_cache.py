"""Persistent, lossless materialized-asset cache for composition workers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from comob_v2.contracts.errors import ContractError
from comob_v2.tags.general import GRID_DENOMINATOR


CACHE_VERSION = "composition-materialized-asset-v2-grid1e9-proxy1024"
CACHE_SCHEMA = "comob-v2-composition-materialized-asset-cache-v2"
CACHE_PROXY_VERTEX_LIMIT = 1024


class CacheVersionMismatch(ContractError):
    """The entry exists but belongs to a different cache contract."""


@dataclass(frozen=True, slots=True)
class CachedMaterializedArrays:
    proxy_vertices: np.ndarray
    proxy_faces: np.ndarray
    surface_vertices: np.ndarray
    surface_faces: np.ndarray


def cache_entry_path(cache_root: Path, item_id: str) -> Path:
    digest = hashlib.sha256(
        CACHE_VERSION.encode("ascii") + b"\0" + item_id.encode("utf-8")
    ).hexdigest()
    return cache_root / CACHE_VERSION / digest[:2] / f"{digest}.npz"


def load_cached_materialized_arrays(
    cache_root: Path,
    *,
    item_id: str,
    asset_id: str,
    surface_id: str,
) -> CachedMaterializedArrays | None:
    """Load one exact cache entry; return None only when it has not been built."""

    path = cache_entry_path(cache_root, item_id)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(payload["metadata"].tobytes())
            if not isinstance(metadata, dict):
                raise ContractError("composition asset cache metadata is not an object")
            encoding = metadata.get("proxy_vertices_encoding")
            if (
                metadata.get("cache_version") != CACHE_VERSION
                or metadata.get("schema") != CACHE_SCHEMA
                or metadata.get("proxy_vertex_limit") != CACHE_PROXY_VERTEX_LIMIT
                or encoding not in {"int-grid", "float64"}
            ):
                raise CacheVersionMismatch("composition asset cache version mismatch")
            identity = {
                "asset_id": asset_id,
                "item_id": item_id,
                "surface_equivalence_id": surface_id,
            }
            if any(metadata.get(name) != value for name, value in identity.items()):
                raise ContractError("composition asset cache identity mismatch")
            if encoding == "int-grid":
                proxy_vertices_int = np.ascontiguousarray(
                    payload["proxy_vertices_int"], dtype="<i8"
                )
                proxy_vertices = np.ascontiguousarray(
                    proxy_vertices_int.astype(np.float64) / GRID_DENOMINATOR,
                    dtype=np.float64,
                )
            else:
                proxy_vertices = np.ascontiguousarray(
                    payload["proxy_vertices_f64"], dtype=np.float64
                )
            proxy_faces = np.ascontiguousarray(payload["proxy_faces"], dtype=np.int32)
            surface_vertices_int = np.ascontiguousarray(
                payload["surface_vertices_int"], dtype="<i8"
            )
            surface_faces = np.ascontiguousarray(
                payload["surface_faces"], dtype=np.int64
            )
    except ContractError:
        raise
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise ContractError(f"composition asset cache is unreadable: {path}") from exc

    if (
        proxy_vertices.ndim != 2
        or proxy_vertices.shape[1:] != (3,)
        or proxy_faces.ndim != 2
        or proxy_faces.shape[1:] != (3,)
        or surface_vertices_int.ndim != 2
        or surface_vertices_int.shape[1:] != (3,)
        or surface_faces.ndim != 2
        or surface_faces.shape[1:] != (3,)
    ):
        raise ContractError("composition asset cache array shape mismatch")
    if (
        not len(proxy_vertices)
        or not len(proxy_faces)
        or not len(surface_vertices_int)
        or not len(surface_faces)
        or not np.isfinite(proxy_vertices).all()
        or np.any(proxy_faces < 0)
        or np.any(proxy_faces >= len(proxy_vertices))
        or np.any(surface_faces < 0)
        or np.any(surface_faces >= len(surface_vertices_int))
    ):
        raise ContractError("composition asset cache array content mismatch")
    return CachedMaterializedArrays(
        proxy_vertices=proxy_vertices,
        proxy_faces=proxy_faces,
        surface_vertices=np.ascontiguousarray(
            surface_vertices_int.astype(np.float64) / GRID_DENOMINATOR,
            dtype=np.float64,
        ),
        surface_faces=surface_faces,
    )
