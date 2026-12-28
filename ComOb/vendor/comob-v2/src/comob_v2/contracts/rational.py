"""Reduced rational values and the approved signed-big-rational bytes."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
import struct
from typing import Mapping, Any

from comob_v2.contracts.errors import ContractError

MAX_COMPONENT_BYTES = (1 << 32) - 1


@dataclass(frozen=True, order=True, slots=True)
class Rational:
    num: int
    den: int

    def __post_init__(self) -> None:
        if isinstance(self.num, bool) or not isinstance(self.num, int):
            raise ContractError("rational numerator must be an integer")
        if isinstance(self.den, bool) or not isinstance(self.den, int) or self.den <= 0:
            raise ContractError("rational denominator must be a positive integer")
        if gcd(abs(self.num), self.den) != 1:
            raise ContractError("rational must be reduced")

    @classmethod
    def reduced(cls, num: int, den: int = 1) -> "Rational":
        if isinstance(num, bool) or isinstance(den, bool):
            raise ContractError("boolean is not a rational component")
        if not isinstance(num, int) or not isinstance(den, int) or den == 0:
            raise ContractError("invalid rational components")
        if den < 0:
            num, den = -num, -den
        factor = gcd(abs(num), den)
        return cls(num // factor, den // factor)

    @classmethod
    def from_json(cls, value: Mapping[str, Any], *, positive: bool = False) -> "Rational":
        if not isinstance(value, Mapping) or set(value) != {"num", "den"}:
            raise ContractError("rational JSON must contain exactly num and den")
        result = cls(value["num"], value["den"])
        if positive and result.num <= 0:
            raise ContractError("rational must be strictly positive")
        return result

    @classmethod
    def from_fraction(cls, value: Fraction) -> "Rational":
        return cls(value.numerator, value.denominator)

    def as_fraction(self) -> Fraction:
        return Fraction(self.num, self.den)

    def to_json(self) -> dict[str, int]:
        return {"num": self.num, "den": self.den}


def _minimal_magnitude(value: int) -> bytes:
    if value < 0:
        raise ContractError("magnitude cannot be negative")
    if value == 0:
        return b""
    return value.to_bytes((value.bit_length() + 7) // 8, "big")


def encode_signed_big_rational(value: Rational) -> bytes:
    numerator = _minimal_magnitude(abs(value.num))
    denominator = _minimal_magnitude(value.den)
    if len(numerator) > MAX_COMPONENT_BYTES or len(denominator) > MAX_COMPONENT_BYTES:
        raise ContractError("rational component exceeds uint32 length")
    sign = 1 if value.num < 0 else 0
    return b"".join(
        (
            bytes((sign,)),
            struct.pack(">I", len(numerator)),
            numerator,
            struct.pack(">I", len(denominator)),
            denominator,
        )
    )


def decode_signed_big_rational(data: bytes) -> Rational:
    if not isinstance(data, bytes) or len(data) < 9:
        raise ContractError("truncated rational bytes")
    sign = data[0]
    if sign not in (0, 1):
        raise ContractError("unknown rational sign")
    n_len = struct.unpack(">I", data[1:5])[0]
    n_end = 5 + n_len
    if n_end + 4 > len(data):
        raise ContractError("truncated rational numerator")
    numerator_bytes = data[5:n_end]
    d_len = struct.unpack(">I", data[n_end : n_end + 4])[0]
    d_start = n_end + 4
    if d_start + d_len != len(data):
        raise ContractError("truncated or trailing rational denominator")
    denominator_bytes = data[d_start:]
    if numerator_bytes[:1] == b"\x00" or denominator_bytes[:1] == b"\x00":
        raise ContractError("rational magnitude has a leading zero")
    if n_len == 0 and sign != 0:
        raise ContractError("negative zero rational is forbidden")
    if d_len == 0:
        raise ContractError("zero denominator is forbidden")
    numerator = int.from_bytes(numerator_bytes, "big") if numerator_bytes else 0
    denominator = int.from_bytes(denominator_bytes, "big")
    if sign:
        numerator = -numerator
    return Rational(numerator, denominator)


def ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)

