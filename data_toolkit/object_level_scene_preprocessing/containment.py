"""Original-mesh containment audit that runs before any R64/SS encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes

from .contracts import (
    TARGET_CONTAINMENT_SCHEMA,
    ObjectLevelPreprocessError,
    ProductionCapabilityUnavailable,
    TargetContainmentInput,
    array_set_identity,
    canonical_array,
    canonical_metadata_identity,
    deterministic_npz_bytes,
    require_nonnegative_finite_number,
    sha256_bytes,
)


def _affine(value: np.ndarray, *, label: str) -> np.ndarray:
    transform = canonical_array(value, "<f8", label=label)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ObjectLevelPreprocessError(f"{label} must be finite <f8 [4,4]")
    if not np.array_equal(transform[3], np.asarray([0.0, 0.0, 0.0, 1.0])):
        raise ObjectLevelPreprocessError(f"{label} must be affine")
    return transform


@dataclass(frozen=True)
class TargetContainmentAudit:

    vertex_count: int
    outside_count: int
    contact_count: int
    hard_accept: bool
    max_abs_local: float
    input_arrays: Mapping[str, np.ndarray]
    receipt: Mapping[str, Any]

    def __post_init__(self) -> None:
        expected = {
            "vertices_object",
            "faces",
            "object_to_world",
            "world_to_local",
        }
        if not isinstance(self.input_arrays, Mapping) or set(self.input_arrays) != expected:
            raise ObjectLevelPreprocessError(
                "containment input arrays must use the exact replay schema"
            )
        owned: dict[str, np.ndarray] = {}
        for name in sorted(expected):
            array = np.ascontiguousarray(np.asarray(self.input_arrays[name])).copy()
            array.setflags(write=False)
            owned[name] = array
        object.__setattr__(self, "input_arrays", owned)

    @property
    def receipt_bytes(self) -> bytes:
        return canonical_json_bytes(dict(self.receipt)) + b"\n"

    @property
    def receipt_sha256(self) -> str:
        value = self.receipt.get("receipt_sha256")
        if not isinstance(value, str):
            raise ObjectLevelPreprocessError("containment receipt lacks self-hash")
        return value

    @property
    def receipt_payload_sha256(self) -> str:
        return sha256_bytes(self.receipt_bytes)

    @property
    def input_payload_bytes(self) -> bytes:
        """Serialize the exact decoded mesh/transforms needed to replay the gate."""
        return deterministic_npz_bytes(self.input_arrays)

    @property
    def input_payload_sha256(self) -> str:
        return sha256_bytes(self.input_payload_bytes)


def audit_target_containment(
    target: TargetContainmentInput,
    *,
    world_to_local: np.ndarray,
    containment_tolerance_local: float,
    encoder_safe_margin_local: float = 0.0,
) -> TargetContainmentAudit:
    if not isinstance(target, TargetContainmentInput):
        raise TypeError("target must be TargetContainmentInput")
    tolerance = require_nonnegative_finite_number(
        containment_tolerance_local,
        label="containment_tolerance_local",
    )
    if tolerance >= 0.5:
        raise ObjectLevelPreprocessError(
            "containment_tolerance_local must be below half the local cube"
        )
    margin = require_nonnegative_finite_number(
        encoder_safe_margin_local,
        label="encoder_safe_margin_local",
    )
    if margin != 0.0:
        raise ProductionCapabilityUnavailable(
            "Stage 2 has no genuine encoder margin provider; only zero-margin "
            "development audit is available"
        )

    vertices = canonical_array(
        target.vertices_object,
        "<f8",
        label="vertices_object",
    )
    faces = canonical_array(target.faces, "<i8", label="faces")
    object_to_world = _affine(target.object_to_world, label="object_to_world")
    world_to_local_f64 = _affine(world_to_local, label="world_to_local")
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 1
        or not np.isfinite(vertices).all()
    ):
        raise ObjectLevelPreprocessError(
            "vertices_object must be non-empty finite <f8 [N,3]"
        )
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1:
        raise ObjectLevelPreprocessError("faces must be non-empty <i8 [F,3]")
    if (faces < 0).any() or (faces >= len(vertices)).any():
        raise ObjectLevelPreprocessError("face index is outside vertex range")
    canonical_metadata_identity(target.decoder_identity)

    vertex_h = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)],
        axis=1,
    )
    world_h = vertex_h @ object_to_world.T
    local_h = world_h @ world_to_local_f64.T
    if (np.abs(local_h[:, 3]) <= 1e-12).any():
        raise ObjectLevelPreprocessError("mesh transform produced invalid homogeneous w")
    local = local_h[:, :3] / local_h[:, 3:4]
    max_abs = np.max(np.abs(local), axis=1)
    limit = 0.5 - margin
    outside = max_abs > (limit + tolerance)
    contact = (~outside) & (max_abs >= (limit - tolerance))
    outside_count = int(outside.sum())
    contact_count = int(contact.sum())
    hard_accept = outside_count == 0 and contact_count == 0

    input_arrays = {
        "vertices_object": vertices,
        "faces": faces,
        "object_to_world": object_to_world,
        "world_to_local": world_to_local_f64,
    }
    receipt: dict[str, Any] = {
        "schema_version": TARGET_CONTAINMENT_SCHEMA,
        "publication_tier": "development-audit-only-v1",
        "certifies_production_encoder": False,
        "evaluation_order": "original-decoded-mesh-before-r64-v1",
        "source_mesh_artifact": target.source_mesh_artifact.to_dict(),
        "decoder_identity": dict(target.decoder_identity),
        "input_array_set": array_set_identity(input_arrays),
        "encoder_safe_margin_local": margin,
        "containment_tolerance_local": tolerance,
        "limit_local": limit,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "outside_count": outside_count,
        "contact_count": contact_count,
        "inside_clear_count": int(len(vertices) - outside_count - contact_count),
        "max_abs_local": float(max_abs.max()),
        "hard_accept": hard_accept,
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json_bytes(receipt))
    return TargetContainmentAudit(
        vertex_count=len(vertices),
        outside_count=outside_count,
        contact_count=contact_count,
        hard_accept=hard_accept,
        max_abs_local=float(max_abs.max()),
        input_arrays=input_arrays,
        receipt=receipt,
    )


def require_target_containment(audit: TargetContainmentAudit) -> None:
    """Reject before downstream R64/SS work if the original mesh gate failed."""
    if not isinstance(audit, TargetContainmentAudit):
        raise TypeError("audit must be TargetContainmentAudit")
    if not audit.hard_accept:
        raise ObjectLevelPreprocessError(
            "original target mesh failed pre-encoder containment: "
            f"outside={audit.outside_count}, contact={audit.contact_count}"
        )


def certify_production_containment(*_: object, **__: object) -> None:
    raise ProductionCapabilityUnavailable(
        "production containment certification is unavailable in Stage 2"
    )
