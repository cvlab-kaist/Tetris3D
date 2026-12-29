"""Canonical semantic contract for Shape-SLat nearest-surface conditioning."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import unicodedata
from typing import Any, Mapping, Sequence

import numpy as np


SURFACE_FIELD_MODE = "proj_sdf_control"
SURFACE_FIELD_SCHEMA = "unsigned_numeric_nearest_triangle_surface_v2"
SURFACE_FIELD_CONTRACT_VERSION = "field_contract_v2"
SURFACE_FIELD_AUDIT_SCHEMA = "surface_field_winner_audit_v3"
SURFACE_FIELD_WIDTH = 10
SURFACE_NORMAL_ORIENTATIONS = (
    "canonical_unoriented",
    "raw_winding",
)
DISTANCE_WEIGHTING_NORMALIZED_TUDF = "normalized_truncated_distance_v1"
DISTANCE_WEIGHTING_SURFACE_PROXIMITY = (
    "surface_proximity_one_minus_normalized_distance_v1"
)
DISTANCE_WEIGHTING_POLICIES = (
    DISTANCE_WEIGHTING_NORMALIZED_TUDF,
    DISTANCE_WEIGHTING_SURFACE_PROXIMITY,
)
INACTIVE_SURFACE_ROW_LEARNABLE_NULL = "learnable_null_embedding_v1"
INACTIVE_SURFACE_ROW_EXACT_ZERO = "exact_zero_delta_v1"
INACTIVE_SURFACE_ROW_POLICIES = (
    INACTIVE_SURFACE_ROW_LEARNABLE_NULL,
    INACTIVE_SURFACE_ROW_EXACT_ZERO,
)
DROPPED_FACE_REASON_CODES = (
    "degenerate_or_nonfinite_normal",
    "nonfinite_vertex_or_transform",
)


class SurfaceFieldContractError(ValueError):
    """Raised when a semantic surface-field contract is not exact."""


@dataclass(frozen=True)
class SurfaceInteractionSpec:
    """Model-only ablation contract for typed nearest-surface conditioning.

    This contract is deliberately separate from :class:`SurfaceFieldSpec`:
    the latter describes cached geometry bytes, whereas these switches select
    which already-cached components the denoiser consumes.  Keeping every
    module instantiated makes all ablations share one checkpoint topology.
    """

    use_usdf_embedding: bool = True
    use_source_to_target_direction: bool = True
    use_nearby_surface_normal: bool = True
    use_interaction_type_embedding: bool = False
    num_interaction_types: int = 16
    generic_interaction_type_id: int = 0
    distance_weighting_policy: str = DISTANCE_WEIGHTING_NORMALIZED_TUDF
    inactive_surface_row_policy: str = INACTIVE_SURFACE_ROW_LEARNABLE_NULL

    def __post_init__(self) -> None:
        for name in (
            "use_usdf_embedding",
            "use_source_to_target_direction",
            "use_nearby_surface_normal",
            "use_interaction_type_embedding",
        ):
            if not isinstance(getattr(self, name), bool):
                raise SurfaceFieldContractError(f"{name} must be bool")
        count = self.num_interaction_types
        generic = self.generic_interaction_type_id
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise SurfaceFieldContractError(
                "num_interaction_types must be a positive int"
            )
        if (
            isinstance(generic, bool)
            or not isinstance(generic, int)
            or generic < 0
            or generic >= count
        ):
            raise SurfaceFieldContractError(
                "generic_interaction_type_id must index the embedding table"
            )
        if self.distance_weighting_policy not in DISTANCE_WEIGHTING_POLICIES:
            raise SurfaceFieldContractError(
                "distance_weighting_policy must be one of "
                f"{DISTANCE_WEIGHTING_POLICIES}"
            )
        if self.inactive_surface_row_policy not in INACTIVE_SURFACE_ROW_POLICIES:
            raise SurfaceFieldContractError(
                "inactive_surface_row_policy must be one of "
                f"{INACTIVE_SURFACE_ROW_POLICIES}"
            )

    @classmethod
    def from_value(
        cls,
        value: "SurfaceInteractionSpec | Mapping[str, Any] | None",
    ) -> "SurfaceInteractionSpec":
        if isinstance(value, cls):
            return value
        raw = {} if value is None else dict(value)
        aliases = {
            "usdf": "use_usdf_embedding",
            "direction": "use_source_to_target_direction",
            "normal": "use_nearby_surface_normal",
            "interaction_type": "use_interaction_type_embedding",
        }
        for old, new in aliases.items():
            if old in raw:
                if new in raw:
                    raise SurfaceFieldContractError(
                        f"surface interaction spec contains both {old!r} and {new!r}"
                    )
                raw[new] = raw.pop(old)
        known = {
            "use_usdf_embedding",
            "use_source_to_target_direction",
            "use_nearby_surface_normal",
            "use_interaction_type_embedding",
            "num_interaction_types",
            "generic_interaction_type_id",
            "distance_weighting_policy",
            "inactive_surface_row_policy",
        }
        unknown = sorted(set(raw) - known)
        if unknown:
            raise SurfaceFieldContractError(
                f"unknown surface interaction spec keys: {unknown}"
            )
        return cls(**raw)

    @property
    def any_component_enabled(self) -> bool:
        return any(
            (
                self.use_usdf_embedding,
                self.use_source_to_target_direction,
                self.use_nearby_surface_normal,
                self.use_interaction_type_embedding,
            )
        )

    @property
    def uses_surface_proximity(self) -> bool:
        return self.distance_weighting_policy == (
            DISTANCE_WEIGHTING_SURFACE_PROXIMITY
        )

    @property
    def uses_exact_zero_inactive_rows(self) -> bool:
        return self.inactive_surface_row_policy == INACTIVE_SURFACE_ROW_EXACT_ZERO

    def semantic_payload(self) -> dict[str, Any]:
        """Return checkpoint-bound behavior that tensor shapes cannot reveal."""
        legacy_payload = {
            "schema_version": "slat_surface_interaction_encoder_v1",
            "components": {
                "approximated_usdf_times_learnable_embedding": (
                    self.use_usdf_embedding
                ),
                "source_surface_to_target_query_direction": (
                    self.use_source_to_target_direction
                ),
                "nearby_mesh_surface_normal": self.use_nearby_surface_normal,
                "interaction_type_embedding": (
                    self.use_interaction_type_embedding
                ),
            },
            "direction_source": "negative_descriptor_query_to_surface_direction",
            "invalid_or_outside_cutoff": "learnable_null_embedding",
            "validity_flags_are_learned_features": False,
            "num_interaction_types": self.num_interaction_types,
            "generic_interaction_type_id": self.generic_interaction_type_id,
            "component_switches_change_parameter_topology": False,
            "residual_gate_initialization": "bitwise_positive_zero_fp32",
        }
        if (
            self.distance_weighting_policy == DISTANCE_WEIGHTING_NORMALIZED_TUDF
            and self.inactive_surface_row_policy
            == INACTIVE_SURFACE_ROW_LEARNABLE_NULL
        ):
            return legacy_payload
        return {
            "schema_version": "slat_surface_interaction_encoder_v2",
            "components": {
                "distance_embedding": {
                    "enabled": self.use_usdf_embedding,
                    "weighting_policy": self.distance_weighting_policy,
                    "descriptor_input": "normalized_unsigned_distance_d_over_tau",
                },
                "source_surface_to_target_query_direction": (
                    self.use_source_to_target_direction
                ),
                "nearby_mesh_surface_normal": self.use_nearby_surface_normal,
                "interaction_type_embedding": (
                    self.use_interaction_type_embedding
                ),
            },
            "direction_source": "negative_descriptor_query_to_surface_direction",
            "inactive_surface_row_policy": self.inactive_surface_row_policy,
            "inactive_row_definition": (
                "descriptor_invalid_or_all_enabled_components_cfg_dropped"
            ),
            "validity_flags_are_learned_features": False,
            "num_interaction_types": self.num_interaction_types,
            "generic_interaction_type_id": self.generic_interaction_type_id,
            "component_switches_change_parameter_topology": False,
            "residual_gate_initialization": "bitwise_positive_zero_fp32",
        }


def canonical_dropped_face_payload(
    value: Sequence[Mapping[str, Any]],
    *,
    total_face_count: int,
) -> tuple[list[dict[str, Any]], bytes]:
    """Validate and serialize exact dropped original-face membership."""
    if (
        isinstance(total_face_count, bool)
        or not isinstance(total_face_count, int)
        or total_face_count < 0
        or not isinstance(value, (list, tuple))
    ):
        raise SurfaceFieldContractError(
            "total_face_count must be a non-negative int and dropped_faces a sequence"
        )
    total = int(total_face_count)
    canonical: list[dict[str, Any]] = []
    previous = -1
    for record in value:
        if not isinstance(record, Mapping) or set(record) != {
            "face_index", "reason"
        }:
            raise SurfaceFieldContractError("dropped-face schema differs")
        index = record["face_index"]
        reason = record["reason"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index <= previous
            or index < 0
            or index >= total
        ):
            raise SurfaceFieldContractError(
                "dropped face indices must be strictly sorted and in bounds"
            )
        if reason not in DROPPED_FACE_REASON_CODES:
            raise SurfaceFieldContractError("unknown dropped-face reason code")
        canonical.append({"face_index": int(index), "reason": str(reason)})
        previous = index
    payload = "\n".join(
        f"{record['face_index']}:{record['reason']}" for record in canonical
    ).encode("utf-8")
    return canonical, payload


@dataclass(frozen=True)
class ValidatedSurfaceFieldAudit:
    """Immutable own-copy of source inventory and exact winner attribution.

    The byte fields deliberately avoid retaining aliases to a mutable builder
    result.  Array properties return fresh copies for human/debug comparison;
    ``payload_sha256`` is the compact stage/checkpoint provenance value.
    """

    source_ids: tuple[str, ...]
    row_count: int
    payload_sha256: str
    normal_orientation: str
    _inventory_payload: bytes = field(repr=False)
    _source_indices_payload: bytes = field(repr=False)
    _face_indices_payload: bytes = field(repr=False)
    _nearest_points_payload: bytes = field(repr=False)
    _nearest_exists_payload: bytes = field(repr=False)
    _winner_distance2_payload: bytes = field(repr=False)
    _winner_offsets_payload: bytes = field(repr=False)
    _winner_normals_payload: bytes = field(repr=False)

    @property
    def source_triangle_inventory(self) -> tuple[dict[str, Any], ...]:
        """Return a fresh JSON-safe copy of the canonical inventory."""
        decoded = json.loads(self._inventory_payload.decode("utf-8"))
        return tuple(decoded["source_triangle_inventory"])

    @property
    def source_indices(self) -> np.ndarray:
        return np.frombuffer(
            self._source_indices_payload, dtype=np.int32
        ).copy()

    @property
    def face_indices(self) -> np.ndarray:
        return np.frombuffer(self._face_indices_payload, dtype=np.int32).copy()

    @property
    def nearest_points(self) -> np.ndarray:
        return np.frombuffer(
            self._nearest_points_payload, dtype=np.float32
        ).reshape(self.row_count, 3).copy()

    @property
    def nearest_exists(self) -> np.ndarray:
        return np.frombuffer(
            self._nearest_exists_payload, dtype=np.uint8
        ).copy()

    @property
    def winner_distance2(self) -> np.ndarray:
        return np.frombuffer(
            self._winner_distance2_payload, dtype=np.float64
        ).copy()

    @property
    def winner_offsets(self) -> np.ndarray:
        return np.frombuffer(
            self._winner_offsets_payload, dtype=np.float64
        ).reshape(self.row_count, 3).copy()

    @property
    def winner_normals(self) -> np.ndarray:
        return np.frombuffer(
            self._winner_normals_payload, dtype=np.float64
        ).reshape(self.row_count, 3).copy()


def _require_audit_array(
    value: np.ndarray,
    *,
    name: str,
    dtype: np.dtype,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(dtype):
        raise SurfaceFieldContractError(
            f"{name} must be an exact {np.dtype(dtype)} ndarray"
        )
    if shape is not None and value.shape != shape:
        raise SurfaceFieldContractError(f"{name} shape differs from {shape}")
    if not value.flags.c_contiguous:
        raise SurfaceFieldContractError(f"{name} must be C-contiguous")
    return value


def validate_surface_field_audit(
    *,
    source_ids: Sequence[str],
    source_triangle_inventory: Sequence[Mapping[str, Any]],
    source_indices: np.ndarray,
    face_indices: np.ndarray,
    nearest_points: np.ndarray,
    nearest_exists: np.ndarray,
    winner_distance2: np.ndarray,
    winner_offsets: np.ndarray,
    winner_normals: np.ndarray,
    normal_orientation: str = "canonical_unoriented",
) -> ValidatedSurfaceFieldAudit:
    """Validate one shared offline/online/debug winner-audit contract."""
    if normal_orientation not in SURFACE_NORMAL_ORIENTATIONS:
        raise SurfaceFieldContractError("unknown surface normal orientation")
    if not isinstance(source_ids, (list, tuple)):
        raise SurfaceFieldContractError("source_ids must be a sequence")
    canonical_ids = tuple(source_ids)
    encoded_ids: list[bytes] = []
    for source_id in canonical_ids:
        if (
            not isinstance(source_id, str)
            or not source_id
            or "\x00" in source_id
            or unicodedata.normalize("NFC", source_id) != source_id
        ):
            raise SurfaceFieldContractError(
                "source IDs must be non-empty canonical Unicode NFC text"
            )
        try:
            encoded = source_id.encode("utf-8")
            if encoded.decode("utf-8") != source_id:
                raise UnicodeError
        except UnicodeError as exc:
            raise SurfaceFieldContractError(
                "source IDs must be canonical UTF-8"
            ) from exc
        encoded_ids.append(encoded)
    if len(set(canonical_ids)) != len(canonical_ids) or encoded_ids != sorted(
        encoded_ids
    ):
        raise SurfaceFieldContractError(
            "source IDs must be unique canonical UTF-8 byte order"
        )
    if not isinstance(source_triangle_inventory, (list, tuple)) or len(
        source_triangle_inventory
    ) != len(canonical_ids):
        raise SurfaceFieldContractError(
            "source inventory length differs from ordered source IDs"
        )

    inventory_keys = {
        "source_id",
        "total_face_count",
        "valid_face_count",
        "dropped_face_count",
        "dropped_faces",
        "dropped_face_reason_sha256",
    }
    canonical_inventory: list[dict[str, Any]] = []
    face_counts: list[int] = []
    dropped_sets: list[set[int]] = []
    for source_ordinal, inventory in enumerate(source_triangle_inventory):
        if not isinstance(inventory, Mapping) or set(inventory) != inventory_keys:
            raise SurfaceFieldContractError("source triangle inventory schema differs")
        if inventory["source_id"] != canonical_ids[source_ordinal]:
            raise SurfaceFieldContractError("source triangle inventory order differs")
        counts = (
            inventory["total_face_count"],
            inventory["valid_face_count"],
            inventory["dropped_face_count"],
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counts
        ):
            raise SurfaceFieldContractError("source face counts are invalid")
        total, valid, dropped = map(int, counts)
        if valid <= 0 or total != valid + dropped:
            raise SurfaceFieldContractError("source face counts do not partition")
        canonical_dropped, dropped_payload = canonical_dropped_face_payload(
            inventory["dropped_faces"], total_face_count=total
        )
        dropped_digest = inventory["dropped_face_reason_sha256"]
        if (
            not isinstance(dropped_digest, str)
            or len(dropped_digest) != 64
            or any(character not in "0123456789abcdef" for character in dropped_digest)
        ):
            raise SurfaceFieldContractError(
                "dropped-face reason digest must be lowercase SHA-256 hex"
            )
        if (
            canonical_dropped != inventory["dropped_faces"]
            or len(canonical_dropped) != dropped
            or hashlib.sha256(dropped_payload).hexdigest() != dropped_digest
        ):
            raise SurfaceFieldContractError(
                "dropped-face payload/count/digest disagree"
            )
        canonical_inventory.append(
            {
                "source_id": canonical_ids[source_ordinal],
                "total_face_count": total,
                "valid_face_count": valid,
                "dropped_face_count": dropped,
                "dropped_faces": canonical_dropped,
                "dropped_face_reason_sha256": dropped_digest,
            }
        )
        face_counts.append(total)
        dropped_sets.append(
            {int(record["face_index"]) for record in canonical_dropped}
        )

    source_array = _require_audit_array(
        source_indices, name="source_indices", dtype=np.int32
    )
    if source_array.ndim != 1:
        raise SurfaceFieldContractError("source_indices must be [N]")
    row_count = int(source_array.shape[0])
    face_array = _require_audit_array(
        face_indices,
        name="face_indices",
        dtype=np.int32,
        shape=(row_count,),
    )
    nearest_array = _require_audit_array(
        nearest_points,
        name="nearest_points",
        dtype=np.float32,
        shape=(row_count, 3),
    )
    exists_array = _require_audit_array(
        nearest_exists,
        name="nearest_exists",
        dtype=np.uint8,
        shape=(row_count,),
    )
    distance2_array = _require_audit_array(
        winner_distance2,
        name="winner_distance2",
        dtype=np.float64,
        shape=(row_count,),
    )
    offset_array = _require_audit_array(
        winner_offsets,
        name="winner_offsets",
        dtype=np.float64,
        shape=(row_count, 3),
    )
    normal_array = _require_audit_array(
        winner_normals,
        name="winner_normals",
        dtype=np.float64,
        shape=(row_count, 3),
    )
    if not np.isfinite(nearest_array).all():
        raise SurfaceFieldContractError("nearest_points contain NaN or Inf")
    if (
        not np.isfinite(distance2_array).all()
        or not np.isfinite(offset_array).all()
        or not np.isfinite(normal_array).all()
    ):
        raise SurfaceFieldContractError("authoritative winner audit contains NaN or Inf")
    if (
        np.signbit(nearest_array[nearest_array == 0.0]).any()
        or np.signbit(offset_array[offset_array == 0.0]).any()
        or np.signbit(normal_array[normal_array == 0.0]).any()
    ):
        raise SurfaceFieldContractError(
            "winner audit zero values must use canonical positive zero"
        )
    if not np.isin(exists_array, [0, 1]).all():
        raise SurfaceFieldContractError("nearest_exists must be binary")
    absent = exists_array == 0
    if (
        not np.all(source_array[absent] == -1)
        or not np.all(face_array[absent] == -1)
        or not np.array_equal(
            nearest_array[absent], np.zeros_like(nearest_array[absent])
        )
        or not np.array_equal(
            distance2_array[absent],
            np.full(int(absent.sum()), -1.0, dtype=np.float64),
        )
        or not np.array_equal(
            offset_array[absent], np.zeros_like(offset_array[absent])
        )
        or not np.array_equal(
            normal_array[absent], np.zeros_like(normal_array[absent])
        )
    ):
        raise SurfaceFieldContractError("empty-context audit sentinel is invalid")
    if not canonical_ids:
        if np.any(~absent):
            raise SurfaceFieldContractError(
                "empty source inventory cannot contain nearest winners"
            )
    else:
        if np.any(absent):
            raise SurfaceFieldContractError(
                "non-empty source inventory requires a winner for every row"
            )
        if (
            np.any(source_array < 0)
            or np.any(source_array >= len(canonical_ids))
            or np.any(face_array < 0)
        ):
            raise SurfaceFieldContractError("winner source/face index is out of bounds")
        if np.any(distance2_array < 0.0) or np.signbit(
            distance2_array[distance2_array == 0.0]
        ).any():
            raise SurfaceFieldContractError(
                "present winner d2 must be non-negative with canonical +0"
            )
        recomputed_distance2 = np.asarray(
            [np.dot(offset, offset) for offset in offset_array],
            dtype=np.float64,
        )
        if not np.array_equal(recomputed_distance2, distance2_array):
            raise SurfaceFieldContractError(
                "winner offset and authoritative d2 disagree"
            )
        normal_norm = np.linalg.norm(normal_array, axis=1)
        if not np.allclose(
            normal_norm, 1.0, rtol=0.0, atol=4 * np.finfo(np.float64).eps
        ):
            raise SurfaceFieldContractError(
                "authoritative winner normals must be unit length"
            )
        if normal_orientation == "canonical_unoriented":
            dominant = np.argmax(np.abs(normal_array), axis=1)
            if np.any(normal_array[np.arange(row_count), dominant] < 0.0):
                raise SurfaceFieldContractError(
                    "authoritative winner normal sign is not canonical"
                )
        maximum_face = np.asarray(
            [face_counts[int(index)] for index in source_array], dtype=np.int64
        )
        if np.any(face_array.astype(np.int64) >= maximum_face):
            raise SurfaceFieldContractError(
                "winner face index exceeds its source inventory"
            )
        for source_ordinal, dropped_faces in enumerate(dropped_sets):
            if not dropped_faces:
                continue
            selected = source_array == source_ordinal
            if selected.any() and np.isin(
                face_array[selected],
                np.fromiter(dropped_faces, dtype=np.int32),
            ).any():
                raise SurfaceFieldContractError(
                    "nearest face references a triangle dropped by the builder"
                )

    inventory_payload = _canonical_json_bytes(
        {
            "schema_version": SURFACE_FIELD_AUDIT_SCHEMA,
            "normal_orientation": normal_orientation,
            "source_ids": list(canonical_ids),
            "source_triangle_inventory": canonical_inventory,
        }
    )
    digest = hashlib.sha256()
    digest.update(inventory_payload)
    arrays = (
        ("source_indices", source_array),
        ("face_indices", face_array),
        ("nearest_points", nearest_array),
        ("nearest_exists", exists_array),
        ("winner_distance2", distance2_array),
        ("winner_offsets", offset_array),
        ("winner_normals", normal_array),
    )
    payloads: dict[str, bytes] = {}
    for name, array in arrays:
        payload = array.tobytes(order="C")
        payloads[name] = payload
        digest.update(name.encode("ascii"))
        digest.update(b"|")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"|")
        digest.update(",".join(map(str, array.shape)).encode("ascii"))
        digest.update(b"|")
        digest.update(payload)
    return ValidatedSurfaceFieldAudit(
        source_ids=canonical_ids,
        row_count=row_count,
        payload_sha256=digest.hexdigest(),
        normal_orientation=normal_orientation,
        _inventory_payload=inventory_payload,
        _source_indices_payload=payloads["source_indices"],
        _face_indices_payload=payloads["face_indices"],
        _nearest_points_payload=payloads["nearest_points"],
        _nearest_exists_payload=payloads["nearest_exists"],
        _winner_distance2_payload=payloads["winner_distance2"],
        _winner_offsets_payload=payloads["winner_offsets"],
        _winner_normals_payload=payloads["winner_normals"],
    )


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True)
class SurfaceFieldSpec:
    """Immutable model/data contract for the fixed-width v1 descriptor.

    The MLP topology is deliberately not part of this semantic digest.  It is
    covered by the model topology/schema receipt; this digest binds the meaning
    of every input channel and every allowed runtime lattice.
    """

    tau_cells: float = 4.0
    use_distance: bool = True
    use_direction: bool = True
    use_normal: bool = True
    use_projected_distance: bool = True
    normal_orientation: str = "canonical_unoriented"
    allowed_runtime_grid_resolutions: tuple[int, ...] = (32,)
    allow_runtime_grid_override: bool = False

    def __post_init__(self) -> None:
        tau = float(self.tau_cells)
        if not math.isfinite(tau) or tau <= 0:
            raise SurfaceFieldContractError("tau_cells must be finite and > 0")
        allowed = tuple(int(value) for value in self.allowed_runtime_grid_resolutions)
        if not allowed or any(value <= 1 for value in allowed):
            raise SurfaceFieldContractError(
                "allowed_runtime_grid_resolutions must contain integers > 1"
            )
        if len(set(allowed)) != len(allowed) or tuple(sorted(allowed)) != allowed:
            raise SurfaceFieldContractError(
                "allowed runtime resolutions must be unique and sorted"
            )
        if self.use_projected_distance and not self.use_normal:
            raise SurfaceFieldContractError(
                "projected distance requires the normal component; disable both "
                "for the normal ablation"
            )
        if self.normal_orientation not in SURFACE_NORMAL_ORIENTATIONS:
            raise SurfaceFieldContractError(
                "normal_orientation must be canonical_unoriented or raw_winding"
            )
        object.__setattr__(self, "tau_cells", tau)
        object.__setattr__(self, "allowed_runtime_grid_resolutions", allowed)

    @classmethod
    def from_value(
        cls,
        value: "SurfaceFieldSpec | Mapping[str, Any] | None",
        *,
        nominal_grid_resolution: int | None = None,
    ) -> "SurfaceFieldSpec":
        if isinstance(value, cls):
            spec = value
        else:
            raw = {} if value is None else dict(value)
            aliases = {
                "distance": "use_distance",
                "direction": "use_direction",
                "normal": "use_normal",
                "projected_distance": "use_projected_distance",
                "allowed_runtime_resolutions": "allowed_runtime_grid_resolutions",
            }
            for old, new in aliases.items():
                if old in raw:
                    if new in raw:
                        raise SurfaceFieldContractError(
                            f"surface field spec contains both {old!r} and {new!r}"
                        )
                    raw[new] = raw.pop(old)
            known = {
                "tau_cells",
                "use_distance",
                "use_direction",
                "use_normal",
                "use_projected_distance",
                "normal_orientation",
                "allowed_runtime_grid_resolutions",
                "allow_runtime_grid_override",
            }
            unknown = sorted(set(raw) - known)
            if unknown:
                raise SurfaceFieldContractError(
                    f"unknown surface field spec keys: {unknown}"
                )
            if "allowed_runtime_grid_resolutions" not in raw:
                if nominal_grid_resolution is None:
                    raise SurfaceFieldContractError(
                        "nominal_grid_resolution is required when allowed R is omitted"
                    )
                raw["allowed_runtime_grid_resolutions"] = (
                    int(nominal_grid_resolution),
                )
            else:
                raw["allowed_runtime_grid_resolutions"] = tuple(
                    raw["allowed_runtime_grid_resolutions"]
                )
            spec = cls(**raw)
        if nominal_grid_resolution is not None:
            nominal = int(nominal_grid_resolution)
            if nominal not in spec.allowed_runtime_grid_resolutions:
                raise SurfaceFieldContractError(
                    "nominal grid resolution must be in the allowed runtime set"
                )
            if (
                not spec.allow_runtime_grid_override
                and spec.allowed_runtime_grid_resolutions != (nominal,)
            ):
                raise SurfaceFieldContractError(
                    "runtime override disabled but allowed R is not the nominal singleton"
                )
        return spec

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "contract_version": SURFACE_FIELD_CONTRACT_VERSION,
            "descriptor": {
                "schema": SURFACE_FIELD_SCHEMA,
                "width": SURFACE_FIELD_WIDTH,
                "channels": [
                    "truncated_distance",
                    "query_to_surface_direction_x",
                    "query_to_surface_direction_y",
                    "query_to_surface_direction_z",
                    f"{self.normal_orientation}_normal_x",
                    f"{self.normal_orientation}_normal_y",
                    f"{self.normal_orientation}_normal_z",
                    "absolute_normal_projected_distance",
                    "normal_valid",
                    "surface_valid",
                ],
            },
            "coordinates": {
                "surface_query_center": "(coord+0.5)/runtime_R-0.5",
                "cell_size": "1/runtime_R",
                "distance_units": "runtime_grid_cells",
                "legacy_dino_endpoint_unchanged": "coord/(runtime_R-1)-0.5",
            },
            "truncation": {
                "tau_cells": self.tau_cells,
                "inside_boundary": "distance_cells<=tau_cells",
                "far_or_empty_sentinel": [1.0] + [0.0] * 9,
            },
            "components": {
                "distance": self.use_distance,
                "direction": self.use_direction,
                "normal": self.use_normal,
                "projected_distance": self.use_projected_distance,
            },
            "normal": {
                "orientation": self.normal_orientation,
                "sign_rule": (
                    "largest_abs_component_positive"
                    if self.normal_orientation == "canonical_unoriented"
                    else "source_triangle_vertex_winding_after_affine_transform"
                ),
                "axis_tie_order": ["x", "y", "z"],
                "zero_component_bytes": "+0.0_float32",
            },
            "projected_distance": "abs(dot((nearest-query)*runtime_R,normal))/tau_cells",
            "winner": {
                "comparison_scalar": "finite_nonnegative_ieee754_binary64_squared_distance",
                "ordering": ["d2", "source_ordinal", "source_face_index"],
                "tie": "exact_binary64_numeric_value_only",
                "signed_zero": "canonical_positive_zero",
                "positive_subnormal": "preserved",
                "sqrt": "once_after_winner_selection",
                "candidate_query": "nearest_vertex_upper_bound_closed_rtree_aabb",
            },
            "runtime_resolution": {
                "allowed": list(self.allowed_runtime_grid_resolutions),
                "override": self.allow_runtime_grid_override,
            },
        }

    @property
    def digest_bytes(self) -> bytes:
        return hashlib.sha256(_canonical_json_bytes(self.semantic_payload())).digest()

    @property
    def digest_hex(self) -> str:
        return self.digest_bytes.hex()

    def validate_runtime_resolution(
        self,
        runtime_grid_resolution: int,
        *,
        nominal_grid_resolution: int,
        pe_mode: str,
    ) -> int:
        runtime = int(runtime_grid_resolution)
        if runtime not in self.allowed_runtime_grid_resolutions:
            raise SurfaceFieldContractError(
                f"runtime R={runtime} is not allowed by the field contract"
            )
        nominal = int(nominal_grid_resolution)
        if runtime != nominal:
            if not self.allow_runtime_grid_override:
                raise SurfaceFieldContractError("runtime R override is disabled")
            if pe_mode != "rope":
                raise SurfaceFieldContractError(
                    "dynamic runtime R is allowed only for RoPE models"
                )
        return runtime


DEFAULT_SURFACE_FIELD_SPEC = SurfaceFieldSpec()


def coords_to_cell_centers(
    coords: np.ndarray,
    runtime_grid_resolution: int,
) -> np.ndarray:
    """Map int32 xyz rows to target-local SLat voxel centers."""
    array = np.asarray(coords)
    runtime = int(runtime_grid_resolution)
    if array.ndim != 2 or array.shape[1] != 3 or array.dtype != np.int32:
        raise SurfaceFieldContractError("coords must be int32 [N,3]")
    if runtime <= 1:
        raise SurfaceFieldContractError("runtime grid resolution must be > 1")
    if array.size and (array.min() < 0 or array.max() >= runtime):
        raise SurfaceFieldContractError("coords are outside the runtime lattice")
    return (array.astype(np.float64) + 0.5) / float(runtime) - 0.5


def validate_surface_field_descriptor(
    *,
    coords: np.ndarray,
    features: np.ndarray,
    runtime_grid_resolution: int,
    spec: SurfaceFieldSpec,
    audit: ValidatedSurfaceFieldAudit,
) -> None:
    """Validate the exact model-facing descriptor at every I/O boundary."""
    if (
        isinstance(runtime_grid_resolution, bool)
        or not isinstance(runtime_grid_resolution, int)
    ):
        raise SurfaceFieldContractError("runtime grid resolution must be an int")
    if not isinstance(spec, SurfaceFieldSpec):
        raise SurfaceFieldContractError("descriptor spec must be SurfaceFieldSpec")
    runtime = int(runtime_grid_resolution)
    if runtime not in spec.allowed_runtime_grid_resolutions:
        raise SurfaceFieldContractError(
            "descriptor runtime resolution is outside the field contract"
        )
    if not isinstance(audit, ValidatedSurfaceFieldAudit):
        raise SurfaceFieldContractError("descriptor requires a validated audit")
    if audit.normal_orientation != spec.normal_orientation:
        raise SurfaceFieldContractError(
            "descriptor spec and winner-audit normal orientation differ"
        )
    coords_array = _require_audit_array(
        coords, name="coords", dtype=np.int32
    )
    if coords_array.ndim != 2 or coords_array.shape[1] != 3:
        raise SurfaceFieldContractError("coords must be int32 [N,3]")
    row_count = int(coords_array.shape[0])
    feature_array = _require_audit_array(
        features,
        name="features",
        dtype=np.float32,
        shape=(row_count, SURFACE_FIELD_WIDTH),
    )
    if audit.row_count != row_count:
        raise SurfaceFieldContractError(
            "descriptor rows differ from the validated winner audit"
        )
    if coords_array.size and (
        np.any(coords_array < 0) or np.any(coords_array >= runtime)
    ):
        raise SurfaceFieldContractError("coords are outside the runtime lattice")
    if np.unique(coords_array, axis=0).shape[0] != row_count:
        raise SurfaceFieldContractError("coords contain duplicate sparse rows")
    if not np.isfinite(feature_array).all():
        raise SurfaceFieldContractError("descriptor contains NaN or Inf")
    if np.signbit(feature_array[feature_array == 0.0]).any():
        raise SurfaceFieldContractError(
            "descriptor zero values must be canonical +0.0"
        )
    if not np.isin(feature_array[:, 8:10], [0.0, 1.0]).all():
        raise SurfaceFieldContractError("validity channels must be binary")
    if (
        np.any(feature_array[:, 0] < 0.0)
        or np.any(feature_array[:, 0] > 1.0)
        or np.any(feature_array[:, 7] < 0.0)
        or np.any(feature_array[:, 7] > 1.0)
    ):
        raise SurfaceFieldContractError("distance channels must lie in [0,1]")
    if np.any(np.abs(feature_array[:, 1:7]) > 1.0 + 2e-6):
        raise SurfaceFieldContractError(
            "direction/normal components exceed unit range"
        )
    if np.any(feature_array[:, 8] > feature_array[:, 9]):
        raise SurfaceFieldContractError("normal_valid requires surface_valid")
    surface_valid = feature_array[:, 9] == 1.0
    nearest_exists = audit.nearest_exists == 1
    if np.any(surface_valid & ~nearest_exists):
        raise SurfaceFieldContractError(
            "surface_valid requires a receipted nearest winner"
        )
    if not audit.source_ids and np.any(surface_valid):
        raise SurfaceFieldContractError(
            "empty source context cannot contain surface-valid rows"
        )
    invalid_surface = ~surface_valid
    sentinel = np.zeros(
        (int(invalid_surface.sum()), SURFACE_FIELD_WIDTH), dtype=np.float32
    )
    sentinel[:, 0] = np.float32(1.0)
    if not np.array_equal(feature_array[invalid_surface], sentinel):
        raise SurfaceFieldContractError(
            "far/empty rows violate the exact [1,0,...,0] sentinel"
        )

    valid_features = feature_array[surface_valid]
    if not spec.use_distance and not np.array_equal(
        valid_features[:, 0], np.zeros(len(valid_features), dtype=np.float32)
    ):
        raise SurfaceFieldContractError("distance ablation payload must be zero")
    direction = valid_features[:, 1:4]
    if not spec.use_direction:
        if not np.array_equal(direction, np.zeros_like(direction)):
            raise SurfaceFieldContractError(
                "direction ablation payload must be zero"
            )
    elif len(direction):
        direction_norm = np.linalg.norm(direction.astype(np.float64), axis=1)
        if not np.all(
            np.isclose(direction_norm, 0.0, rtol=0.0, atol=1e-7)
            | np.isclose(direction_norm, 1.0, rtol=0.0, atol=2e-6)
        ):
            raise SurfaceFieldContractError(
                "valid direction must be exact-hit zero or unit length"
            )

    normal = valid_features[:, 4:7]
    if not spec.use_normal:
        if not np.array_equal(
            valid_features[:, 4:9], np.zeros_like(valid_features[:, 4:9])
        ):
            raise SurfaceFieldContractError(
                "normal ablation must zero normal/projected/normal_valid"
            )
    elif len(normal):
        if not np.all(valid_features[:, 8] == 1.0):
            raise SurfaceFieldContractError(
                "enabled normals require normal_valid on every valid row"
            )
        normal_norm = np.linalg.norm(normal.astype(np.float64), axis=1)
        if not np.allclose(normal_norm, 1.0, rtol=0.0, atol=2e-6):
            raise SurfaceFieldContractError("valid normals must be unit length")
        if spec.normal_orientation == "canonical_unoriented":
            dominant = np.argmax(np.abs(normal), axis=1)
            if np.any(normal[np.arange(len(normal)), dominant] < 0.0):
                raise SurfaceFieldContractError(
                    "normal violates the canonical unoriented sign rule"
                )
        if not spec.use_projected_distance and not np.array_equal(
            valid_features[:, 7],
            np.zeros(len(valid_features), dtype=np.float32),
        ):
            raise SurfaceFieldContractError(
                "projected-distance ablation payload must be zero"
            )

    centers = coords_to_cell_centers(coords_array, runtime)
    winner_exists = audit.nearest_exists == 1
    winner_offsets = audit.winner_offsets
    winner_distance2 = audit.winner_distance2
    winner_normals = audit.winner_normals
    expected_nearest = np.zeros((row_count, 3), dtype=np.float32)
    expected_nearest[winner_exists] = (
        centers[winner_exists] + winner_offsets[winner_exists]
    ).astype(np.float32)
    if not np.array_equal(expected_nearest, audit.nearest_points):
        raise SurfaceFieldContractError(
            "nearest-point float32 audit disagrees with authoritative offset"
        )

    expected = np.zeros((row_count, SURFACE_FIELD_WIDTH), dtype=np.float32)
    expected[:, 0] = np.float32(1.0)
    runtime64 = np.float64(runtime)
    tau = np.float64(spec.tau_cells)
    for row in np.nonzero(winner_exists)[0]:
        distance2 = np.float64(winner_distance2[row])
        distance_local = np.float64(math.sqrt(float(distance2)))
        distance_cells = distance_local * runtime64
        if distance_cells > tau:
            continue
        offset = winner_offsets[row]
        normal64 = winner_normals[row]
        expected[row, 0] = (
            np.float32(min(float(distance_cells / tau), 1.0))
            if spec.use_distance
            else np.float32(0.0)
        )
        if spec.use_direction and distance2 != 0.0:
            expected[row, 1:4] = (offset / distance_local).astype(np.float32)
        if spec.use_normal:
            expected[row, 4:7] = normal64.astype(np.float32)
            if spec.use_projected_distance:
                projected = abs(float(np.dot(offset * runtime64, normal64)))
                expected[row, 7] = np.float32(
                    min(projected / float(tau), 1.0)
                )
            expected[row, 8] = np.float32(1.0)
        expected[row, 9] = np.float32(1.0)
    expected[expected == 0.0] = np.float32(0.0)
    if not np.array_equal(feature_array, expected):
        raise SurfaceFieldContractError(
            "descriptor is not the exact total function of coords/winner audit/spec"
        )


def canonical_unoriented_normal(normal: Sequence[float]) -> np.ndarray:
    """Return the winding-invariant normal with x/y/z absolute tie order."""
    value = np.asarray(normal, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise SurfaceFieldContractError("normal must be one finite xyz vector")
    length = float(np.linalg.norm(value))
    if not math.isfinite(length) or length <= 0:
        raise SurfaceFieldContractError("normal must have positive finite length")
    value = value / length
    axis = int(np.argmax(np.abs(value)))
    if value[axis] < 0:
        value = -value
    value[value == 0.0] = 0.0
    return value


__all__ = [
    "DEFAULT_SURFACE_FIELD_SPEC",
    "DROPPED_FACE_REASON_CODES",
    "SURFACE_FIELD_AUDIT_SCHEMA",
    "SURFACE_FIELD_CONTRACT_VERSION",
    "SURFACE_FIELD_MODE",
    "SURFACE_FIELD_SCHEMA",
    "SURFACE_FIELD_WIDTH",
    "SURFACE_NORMAL_ORIENTATIONS",
    "SurfaceFieldContractError",
    "SurfaceFieldSpec",
    "SurfaceInteractionSpec",
    "ValidatedSurfaceFieldAudit",
    "canonical_dropped_face_payload",
    "canonical_unoriented_normal",
    "coords_to_cell_centers",
    "validate_surface_field_audit",
    "validate_surface_field_descriptor",
]
