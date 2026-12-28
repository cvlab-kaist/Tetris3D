"""Frozen height-field cavity-v2 bundle and typed consumer identities.

The primary contract is intentionally content addressed.  Production joins
call :func:`verify_cavity_v2_bundle` before accepting persisted cavity-v2
records, so an edited contract cannot silently mix with an existing cache.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Final, Iterable, Mapping

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


PRIMARY_SHA256_HEX: Final[str] = (
    "a3563b6d17b5a322518ea137642200dc9530576614aad7654d4403733ff7e423"
)
FRAMING_SHA256_HEX: Final[str] = (
    "de558b3954f5f02201e89d67ce2ceaff907842621f0fc8d979dcad572a1e958e"
)
FLOOD_GOLDENS_SHA256_HEX: Final[str] = (
    "870f86b6bf7c74a7a631a541f74320d4b8d22eaa9f0c5fa8d639fb575b222928"
)
JOIN_GOLDENS_SHA256_HEX: Final[str] = (
    "d49d51e75a3524d8e09d9258ac89cae4627f0b1d130abe4cb0aede75c0ff43c0"
)
PRIMARY_SHA256: Final[bytes] = bytes.fromhex(PRIMARY_SHA256_HEX)
FRAMING_SHA256: Final[bytes] = bytes.fromhex(FRAMING_SHA256_HEX)
ZERO32: Final[bytes] = bytes(32)
_EVIDENCE_VARIANTS: Final[dict[str, frozenset[int]]] = {
    "containment_witness_v2": frozenset((10, 11, 12)),
    "final_cavity_resolution_v2": frozenset((20, 21, 22)),
    "opening_authority_v2": frozenset((30,)),
    "proxy_quality_v2": frozenset((40, 41)),
    "rim_candidate_authority_v2": frozenset((51, 52)),
    "scene_recipe_v2": frozenset((60,)),
    "tag_contract_v2_CavityEvidence": frozenset((70, 71)),
    "tag_contract_v2_ScaleEvidence": frozenset((70, 71)),
}

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PRIMARY_PATH = _REPOSITORY_ROOT / "configs/cavity/heightfield-cavity-v2.json"
FRAMING_PATH = _REPOSITORY_ROOT / "configs/cavity/heightfield-cavity-v2-framing.json"
FLOOD_GOLDENS_PATH = (
    _REPOSITORY_ROOT / "configs/cavity/heightfield-cavity-v2-flood-goldens.json"
)
JOIN_GOLDENS_PATH = (
    _REPOSITORY_ROOT / "configs/cavity/heightfield-cavity-v2-join-goldens.json"
)

_LOWER_HEX_64 = re.compile(r"[0-9a-f]{64}\Z")


def _verified_json(path: Path, expected_sha256: str) -> dict[str, object]:
    payload = path.read_bytes()
    if not payload.endswith(b"\n") or payload.endswith(b"\n\n"):
        raise ContractError(f"{path.name} must end in exactly one LF")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ContractError(f"{path.name} content hash mismatch")
    try:
        decoded = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"{path.name} is not valid JSON") from exc
    if not isinstance(decoded, dict) or canonical_dumps(decoded) + b"\n" != payload:
        raise ContractError(f"{path.name} is not strict canonical JSON")
    return decoded


def verify_cavity_v2_bundle(*, include_goldens: bool = False) -> None:
    """Fail closed unless the installed v2 bundle is byte-for-byte approved.

    This intentionally is not cached: the persisted-record join contract
    requires both installed bundle files to be opened and hashed at every
    admitting join.
    """

    primary = _verified_json(PRIMARY_PATH, PRIMARY_SHA256_HEX)
    framing = _verified_json(FRAMING_PATH, FRAMING_SHA256_HEX)
    bundle = framing.get("bundle")
    if not isinstance(bundle, dict):
        raise ContractError("cavity-v2 framing lacks bundle metadata")
    if bundle.get("primary_sha256_including_one_lf") != PRIMARY_SHA256_HEX:
        raise ContractError("cavity-v2 framing points at another primary contract")
    if bundle.get("flood_goldens_sha256_including_one_lf") != FLOOD_GOLDENS_SHA256_HEX:
        raise ContractError("cavity-v2 framing points at other flood goldens")
    if primary.get("contract_id") != "heightfield-cavity-v2" or primary.get("version") != 2:
        raise ContractError("cavity-v2 primary identity/version mismatch")
    if include_goldens:
        _verified_json(FLOOD_GOLDENS_PATH, FLOOD_GOLDENS_SHA256_HEX)
        _verified_json(JOIN_GOLDENS_PATH, JOIN_GOLDENS_SHA256_HEX)


def typed_id(prefix: str, digest: bytes) -> str:
    if not isinstance(prefix, str) or not prefix or not prefix.endswith("_"):
        raise ContractError("typed ID prefix must be nonempty and end in underscore")
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ContractError("typed ID digest must contain exactly 32 bytes")
    return prefix + digest.hex()


def decode_typed_id(identifier: str, prefix: str) -> bytes:
    if not isinstance(identifier, str) or not identifier.startswith(prefix):
        raise ContractError(f"expected a {prefix} typed ID")
    suffix = identifier[len(prefix) :]
    if _LOWER_HEX_64.fullmatch(suffix) is None:
        raise ContractError(f"{prefix} typed ID must contain 64 lowercase hex characters")
    return bytes.fromhex(suffix)


def _digest32(value: bytes, label: str) -> bytes:
    if not isinstance(value, bytes) or len(value) != 32:
        raise ContractError(f"{label} must contain exactly 32 bytes")
    return value


def encode_face_ids(face_ids: Iterable[int]) -> bytes:
    rows = tuple(face_ids)
    if tuple(sorted(set(rows))) != rows:
        raise ContractError("face IDs must be strict ascending uint64 values")
    try:
        return b"".join(struct.pack(">Q", value) for value in rows)
    except (struct.error, TypeError) as exc:
        raise ContractError("face IDs must be strict ascending uint64 values") from exc


def cavity_digest_v2(
    asset_id: str,
    stable_digest: bytes,
    coarse_component_rank: int,
    coarse_bitmap_sha256: bytes,
    fine_bitmap_sha256: bytes,
) -> bytes:
    return H(
        "heightfield-cavity-id-v2",
        Text(asset_id),
        Bytes(_digest32(stable_digest, "stable digest")),
        U64(coarse_component_rank),
        Bytes(_digest32(coarse_bitmap_sha256, "coarse bitmap digest")),
        Bytes(_digest32(fine_bitmap_sha256, "fine bitmap digest")),
        Bytes(PRIMARY_SHA256),
    )


def cavity_id_v2(
    asset_id: str,
    stable_digest: bytes,
    coarse_component_rank: int,
    coarse_bitmap_sha256: bytes,
    fine_bitmap_sha256: bytes,
) -> str:
    return typed_id(
        "c2_",
        cavity_digest_v2(
            asset_id,
            stable_digest,
            coarse_component_rank,
            coarse_bitmap_sha256,
            fine_bitmap_sha256,
        ),
    )


def evidence_body_digest(consumer_key: str, variant_code: int, payload: bytes) -> bytes:
    if consumer_key not in _EVIDENCE_VARIANTS:
        raise ContractError("evidence body consumer is outside the closed v2 set")
    if variant_code not in _EVIDENCE_VARIANTS[consumer_key]:
        raise ContractError("evidence body variant is invalid for its consumer")
    if not isinstance(payload, bytes):
        raise ContractError("evidence body payload must be immutable bytes")
    return H(
        "heightfield-cavity-evidence-body-v2",
        Text(consumer_key),
        U64(variant_code),
        Bytes(payload),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )


def rim_set_digest_v2(asset_id: str, cavity_id: str, face_ids: Iterable[int]) -> bytes:
    faces = tuple(face_ids)
    cavity = decode_typed_id(cavity_id, "c2_")
    if cavity == ZERO32:
        raise ContractError("present cavity ID cannot use zero32")
    return H(
        "heightfield-cavity-rim-set-v2",
        Text(asset_id),
        Bytes(cavity),
        U64(len(faces)),
        Bytes(encode_face_ids(faces)),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )


def role_set_digest_v2(
    asset_id: str, cavity_id: str, role_code: int, face_ids: Iterable[int]
) -> bytes:
    if role_code not in {0, 1, 2}:
        raise ContractError("cavity-v2 role code is outside the closed enum")
    faces = tuple(face_ids)
    cavity = decode_typed_id(cavity_id, "c2_")
    if cavity == ZERO32:
        raise ContractError("present cavity ID cannot use zero32")
    return H(
        "heightfield-cavity-role-set-v2",
        Text(asset_id),
        Bytes(cavity),
        U64(role_code),
        U64(len(faces)),
        Bytes(encode_face_ids(faces)),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )


def cavity_id_set_digest(cavity_ids: Iterable[str]) -> bytes:
    raw = tuple(sorted(decode_typed_id(value, "c2_") for value in cavity_ids))
    if ZERO32 in raw:
        raise ContractError("present cavity ID cannot use zero32")
    if len(raw) != len(set(raw)):
        raise ContractError("duplicate cavity ID in scene cavity set")
    return H(
        "heightfield-scene-cavity-id-set-v2",
        U64(len(raw)),
        Bytes(b"".join(raw)),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )


@dataclass(frozen=True, slots=True)
class SceneRelation:
    cavity_id: str
    containment_witness_id: str
    lip_sector_id: str | None = None

    @property
    def digest(self) -> bytes:
        cavity = decode_typed_id(self.cavity_id, "c2_")
        containment = decode_typed_id(self.containment_witness_id, "cw2_")
        lip = (
            ZERO32
            if self.lip_sector_id is None
            else decode_typed_id(self.lip_sector_id, "ls2_")
        )
        if containment == ZERO32 or (self.lip_sector_id is not None and lip == ZERO32):
            raise ContractError("present scene relation digest cannot use zero32")
        if cavity == ZERO32:
            raise ContractError("present scene relation cavity cannot use zero32")
        return H(
            "heightfield-scene-cavity-relation-row-v2",
            Bytes(cavity),
            Bytes(containment),
            U64(0 if self.lip_sector_id is None else 1),
            Bytes(lip),
            Bytes(PRIMARY_SHA256),
            Bytes(FRAMING_SHA256),
        )


def relation_set_digest(relations: Iterable[SceneRelation]) -> bytes:
    rows = tuple(sorted(row.digest for row in relations))
    if len(rows) != len(set(rows)):
        raise ContractError("duplicate relation row in scene relation set")
    return H(
        "heightfield-scene-cavity-relation-set-v2",
        U64(len(rows)),
        Bytes(b"".join(rows)),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )


@dataclass(frozen=True, slots=True)
class CavityBoundConsumerRecord:
    typed_consumer_id: str
    cavity_id: str
    heightfield_cavity_v2_primary_sha256: str
    heightfield_cavity_v2_framing_sha256: str

    def validate(self, prefix: str) -> None:
        if decode_typed_id(self.typed_consumer_id, prefix) == ZERO32:
            raise ContractError("present consumer ID cannot use zero32")
        if decode_typed_id(self.cavity_id, "c2_") == ZERO32:
            raise ContractError("present consumer cavity cannot use zero32")
        if self.heightfield_cavity_v2_primary_sha256 != PRIMARY_SHA256_HEX:
            raise ContractError("consumer primary bundle hash mismatch")
        if self.heightfield_cavity_v2_framing_sha256 != FRAMING_SHA256_HEX:
            raise ContractError("consumer framing bundle hash mismatch")


def construct_scene_recipe_id_v2(
    scene_id: str,
    cavity_ids: Iterable[str],
    relations: Iterable[SceneRelation],
    evidence_digest: bytes,
) -> str:
    """Pure digest construction after a caller has completed all joins."""

    cavities = tuple(cavity_ids)
    rows = tuple(relations)
    cavity_population = set(cavities)
    if len(cavity_population) != len(cavities):
        raise ContractError("duplicate textual cavity ID in scene")
    relation_population = {row.cavity_id for row in rows}
    if cavity_population != relation_population:
        missing = cavity_population - relation_population
        if missing:
            raise ContractError("reject_cavity_without_relation")
        raise ContractError("reject_relation_cavity_missing_from_set")
    cavity_set = cavity_id_set_digest(cavities)
    relation_set = relation_set_digest(rows)
    evidence = _digest32(evidence_digest, "scene evidence digest")
    if evidence == ZERO32:
        raise ContractError("present scene evidence digest cannot use zero32")
    digest = H(
        "heightfield-scene-recipe-v2",
        Text(scene_id),
        Bytes(cavity_set),
        Bytes(relation_set),
        Bytes(evidence),
        Bytes(PRIMARY_SHA256),
        Bytes(FRAMING_SHA256),
    )
    return typed_id("sr2_", digest)


def scene_recipe_id_v2(
    scene_id: str,
    cavity_ids: Iterable[str],
    relations: Iterable[SceneRelation],
    evidence_digest: bytes,
    *,
    containment_records: Mapping[str, CavityBoundConsumerRecord],
    lip_records: Mapping[str, CavityBoundConsumerRecord],
) -> str:
    """Admit a persisted scene only after sealed bundle and cavity joins."""

    verify_cavity_v2_bundle()
    rows = tuple(relations)
    used_containment = {row.containment_witness_id for row in rows}
    used_lips = {row.lip_sector_id for row in rows if row.lip_sector_id is not None}
    if set(containment_records) != used_containment or set(lip_records) != used_lips:
        raise ContractError("scene joined-record population is not exact")
    for row in rows:
        containment = containment_records[row.containment_witness_id]
        containment.validate("cw2_")
        if (
            containment.typed_consumer_id != row.containment_witness_id
            or containment.cavity_id != row.cavity_id
        ):
            raise ContractError("reject_containment_cavity_mismatch")
        if row.lip_sector_id is not None:
            lip = lip_records[row.lip_sector_id]
            lip.validate("ls2_")
            if lip.typed_consumer_id != row.lip_sector_id or lip.cavity_id != row.cavity_id:
                raise ContractError("reject_lip_cavity_mismatch")
    return construct_scene_recipe_id_v2(
        scene_id, cavity_ids, rows, evidence_digest
    )


__all__ = [
    "FLOOD_GOLDENS_PATH",
    "FRAMING_PATH",
    "FRAMING_SHA256",
    "JOIN_GOLDENS_PATH",
    "PRIMARY_PATH",
    "PRIMARY_SHA256",
    "SceneRelation",
    "CavityBoundConsumerRecord",
    "cavity_digest_v2",
    "cavity_id_set_digest",
    "cavity_id_v2",
    "decode_typed_id",
    "evidence_body_digest",
    "relation_set_digest",
    "rim_set_digest_v2",
    "role_set_digest_v2",
    "scene_recipe_id_v2",
    "construct_scene_recipe_id_v2",
    "typed_id",
    "verify_cavity_v2_bundle",
]
