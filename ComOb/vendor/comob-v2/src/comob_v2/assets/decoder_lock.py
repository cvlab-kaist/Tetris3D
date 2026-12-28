"""Verification for the C3 decoder extension layered on the frozen base env."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
from pathlib import Path
import re

from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import ContractError, IntegrityError


HEADER = (
    "# COMOB-v2 C3 decoder wheel extension v1",
    "# Install only after the frozen base environment lock.",
    "# platform: linux-64 / CPython 3.11",
)
ROW = re.compile(
    r"^# PIP-WHEEL (?P<name>[A-Za-z0-9_.-]+)==(?P<version>[A-Za-z0-9_.!+-]+) "
    r"(?P<url>https://[^\s#]+\.whl)#sha256=(?P<sha256>[0-9a-f]{64})$"
)
EXPECTED = {
    "assimp-py": ("1.1.0", "4ebe558accbbcf3d20194ea67850c6837667ae7eefd2f509ea51e20cba42b40d"),
    "bpy": ("4.2.23", "9670c0c10b0307e518d4a6b015365a7d7adbfddf99f28889634fe12623ec95ff"),
    "dracox": ("0.0.1", "06d8fa2b3587ad922520a63879efa215dbcd84a9346d223350f7897278dfebab"),
    "certifi": ("2026.7.22", "62f22742b58a1a33014a2b6b706588a8d7e2a88ae7bd1a6ebe8c992928483775"),
    "charset-normalizer": ("3.5.1", "c7b742bf31c88566b4bb6335a7f393bb322e580b6bb98df7bd0c25e6e3519ce8"),
    "idna": ("3.18", "7f952cbe720b688055e3f87de14f5c3e5fdaa8bc3928985c4077ca689de849a2"),
    "requests": ("2.34.2", "2a0d60c172f83ac6ab31e4554906c0f3b3588d37b5cb939b1c061f4907e278e0"),
    "urllib3": ("2.7.0", "9fb4c81ebbb1ce9531cce37674bbc6f1360472bc18ca9a553ede278ef7276897"),
    "zstandard": ("0.25.0", "9300d02ea7c6506f00e627e287e0492a5eb0371ec1670ae852fefffa6164b072"),
}


def _name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


@dataclass(frozen=True, slots=True)
class DecoderWheel:
    name: str
    version: str
    url: str
    sha256: str


@dataclass(frozen=True, slots=True)
class DecoderLock:
    sha256: str
    wheels: tuple[DecoderWheel, ...]


def parse_decoder_lock(data: bytes) -> DecoderLock:
    try:
        text = data.decode("ascii", "strict")
    except UnicodeError as exc:
        raise IntegrityError("decoder lock is not strict ASCII") from exc
    if not text.endswith("\n") or "\r" in text:
        raise IntegrityError("decoder lock must use LF with one final newline")
    lines = text[:-1].split("\n")
    if tuple(lines[:3]) != HEADER:
        raise IntegrityError("decoder lock header differs from authority")
    wheels = []
    for line in lines[3:]:
        match = ROW.fullmatch(line)
        if match is None:
            raise IntegrityError("decoder lock contains an unknown row")
        wheels.append(
            DecoderWheel(
                _name(match.group("name")),
                match.group("version"),
                match.group("url"),
                match.group("sha256"),
            )
        )
    observed = {wheel.name: (wheel.version, wheel.sha256) for wheel in wheels}
    if len(observed) != len(wheels) or observed != EXPECTED:
        raise IntegrityError("decoder lock wheel set differs from authority")
    return DecoderLock(hashlib.sha256(data).hexdigest(), tuple(wheels))


def load_decoder_lock(path: str | Path) -> DecoderLock:
    return parse_decoder_lock(read_regular_nofollow(path, max_bytes=1 << 20))


def verify_decoder_environment(lock: DecoderLock) -> dict[str, object]:
    for wheel in lock.wheels:
        try:
            actual = importlib.metadata.version(wheel.name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ContractError(f"decoder distribution is missing: {wheel.name}") from exc
        if actual != wheel.version:
            raise IntegrityError(f"decoder distribution version mismatch: {wheel.name}")
    return {
        "decoder_lock_sha256": lock.sha256,
        "distribution_count": len(lock.wheels),
        "schema": "c3-decoder-environment-verification-v1",
        "status": "PASS",
    }
