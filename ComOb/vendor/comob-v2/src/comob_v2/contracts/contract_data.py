"""Read and bind immutable semantic contract JSON documents."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from comob_v2.contracts.canonical_json import strict_loads
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.schemas import repository_root, validate_record

CONTRACT_FILES = (
    "asset-contract-v1.json",
    "balance-policy-v1.json",
    "geometry-contract-v1.json",
    "interaction-contract-v1.json",
    "run-contract-v1.json",
)


def load_contracts(root: str | Path | None = None) -> Mapping[str, Mapping[str, Any]]:
    base = Path(root).absolute() if root is not None else repository_root()
    directory = base / "configs" / "contracts"
    result: dict[str, Mapping[str, Any]] = {}
    for name in CONTRACT_FILES:
        data = read_regular_nofollow(directory / name)
        if not data.endswith(b"\n") or data.endswith(b"\n\n"):
            raise IntegrityError(f"contract must end in exactly one LF: {name}")
        value = strict_loads(data[:-1], require_canonical=True)
        if not isinstance(value, dict):
            raise IntegrityError(f"contract is not an object: {name}")
        validate_record(value)
        result[name] = value
    return result


def contract_file_hashes(root: str | Path | None = None) -> dict[str, str]:
    base = Path(root).absolute() if root is not None else repository_root()
    directory = base / "configs" / "contracts"
    return {
        name: hashlib.sha256(read_regular_nofollow(directory / name)).hexdigest()
        for name in CONTRACT_FILES
    }


def contract_bundle_hash(root: str | Path | None = None) -> str:
    hashes = contract_file_hashes(root)
    fields = []
    for name in CONTRACT_FILES:
        fields.extend((Text(name), Bytes(bytes.fromhex(hashes[name]))))
    return H("contract-bundle-v1", U64(len(CONTRACT_FILES)), *fields).hex()
