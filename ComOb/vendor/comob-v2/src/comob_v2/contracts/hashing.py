"""The approved ``run-contract-v1`` domain-separated hash framing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
import unicodedata
from typing import Final, TypeAlias

from comob_v2.contracts.errors import ContractError

PREFIX: Final[bytes] = b"COMOB-V2-HASH\x00"
MAX_U16: Final[int] = (1 << 16) - 1
MAX_U32: Final[int] = (1 << 32) - 1
MAX_U64: Final[int] = (1 << 64) - 1
BASE_RUN_SEED: Final[int] = 0x434F4D4F42563201
CATEGORY_ORDER: Final[tuple[str, ...]] = (
    "leaning",
    "stacking",
    "containing",
    "touching",
    "piled",
)
ALLOWED_ARITIES: Final[dict[str, tuple[int, ...]]] = {
    "leaning": (2,),
    "stacking": (2, 3, 4, 5),
    "containing": (2, 3, 4, 5),
    "touching": (2,),
    "piled": (3, 4, 5),
}


def _nfc(value: str, *, label: str, require_normalized: bool) -> bytes:
    if not isinstance(value, str):
        raise ContractError(f"{label} must be text")
    normalized = unicodedata.normalize("NFC", value)
    if require_normalized and normalized != value:
        raise ContractError(f"{label} must already be NFC")
    try:
        encoded = normalized.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise ContractError(f"{label} is not valid Unicode") from exc
    return encoded


@dataclass(frozen=True, slots=True)
class U64:
    value: int

    def encode(self) -> bytes:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise ContractError("U64 value must be an integer")
        if not 0 <= self.value <= MAX_U64:
            raise ContractError("U64 value outside [0, 2^64-1]")
        return b"\x55" + struct.pack(">Q", self.value)


@dataclass(frozen=True, slots=True)
class Text:
    value: str

    def encode(self) -> bytes:
        encoded = _nfc(self.value, label="TEXT", require_normalized=False)
        if len(encoded) > MAX_U32:
            raise ContractError("TEXT field exceeds uint32 length")
        return b"\x53" + struct.pack(">I", len(encoded)) + encoded


@dataclass(frozen=True, slots=True)
class Bytes:
    value: bytes

    def encode(self) -> bytes:
        if not isinstance(self.value, bytes):
            raise ContractError("BYTES value must be immutable bytes")
        if len(self.value) > MAX_U32:
            raise ContractError("BYTES field exceeds uint32 length")
        return b"\x42" + struct.pack(">I", len(self.value)) + self.value


HashField: TypeAlias = U64 | Text | Bytes


def frame(domain: str, *fields: HashField) -> bytes:
    domain_bytes = _nfc(domain, label="hash domain", require_normalized=True)
    if not domain_bytes:
        raise ContractError("hash domain must be nonempty")
    if len(domain_bytes) > MAX_U16:
        raise ContractError("hash domain exceeds uint16 length")
    if len(fields) > MAX_U16:
        raise ContractError("hash field count exceeds uint16")
    encoded_fields: list[bytes] = []
    for field in fields:
        if not isinstance(field, (U64, Text, Bytes)):
            raise ContractError("unknown hash field type")
        encoded_fields.append(field.encode())
    return b"".join(
        (
            PREFIX,
            struct.pack(">H", len(domain_bytes)),
            domain_bytes,
            struct.pack(">H", len(fields)),
            *encoded_fields,
        )
    )


def H(domain: str, *fields: HashField) -> bytes:
    """Return all 32 SHA-256 bytes of the approved typed frame."""

    return hashlib.sha256(frame(domain, *fields)).digest()


def digest_hex(domain: str, *fields: HashField) -> str:
    return H(domain, *fields).hex()


def digest_seed(digest: bytes) -> int:
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ContractError("numeric seed input must be a 32-byte digest")
    return int.from_bytes(digest[:8], "big", signed=False)


def proposal_digest(active_run_seed: int, category: str, ordinal: int) -> bytes:
    if category not in ALLOWED_ARITIES:
        raise ContractError(f"unknown category: {category!r}")
    return H("proposal-seed-v1", U64(active_run_seed), Text(category), U64(ordinal))


def proposal_seed(active_run_seed: int, category: str, ordinal: int) -> int:
    return digest_seed(proposal_digest(active_run_seed, category, ordinal))


def arity_digest(seed: int, category: str) -> bytes:
    if category not in ALLOWED_ARITIES:
        raise ContractError(f"unknown category: {category!r}")
    return H("arity-v1", U64(seed), Text(category))


def proposal_arity(active_run_seed: int, category: str, ordinal: int) -> int:
    seed = proposal_seed(active_run_seed, category, ordinal)
    digest = arity_digest(seed, category)
    allowed = ALLOWED_ARITIES[category]
    return allowed[digest_seed(digest) % len(allowed)]


def target_digest(target_count: int, *, base_run_seed: int = BASE_RUN_SEED) -> bytes:
    return H("target-seed-v1", U64(base_run_seed), U64(target_count))


def target_seed(target_count: int, *, base_run_seed: int = BASE_RUN_SEED) -> int:
    return digest_seed(target_digest(target_count, base_run_seed=base_run_seed))


def choice_digest(proposal_seed_value: int, choice_name: str, draw_index: int) -> bytes:
    return H(
        "choice-seed-v1",
        U64(proposal_seed_value),
        Text(choice_name),
        U64(draw_index),
    )
