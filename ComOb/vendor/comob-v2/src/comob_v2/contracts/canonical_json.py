"""Strict canonical JSON for semantic records and JSONL rows."""

from __future__ import annotations

import json
import math
import unicodedata
from typing import Any

from comob_v2.contracts.errors import CanonicalizationError

JSONValue = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]


def _reject_constant(token: str) -> None:
    raise CanonicalizationError(f"non-finite JSON number is forbidden: {token}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CanonicalizationError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _validate_text(value: str, path: str) -> None:
    if unicodedata.normalize("NFC", value) != value:
        raise CanonicalizationError(f"non-NFC text at {path}")
    try:
        encoded = value.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise CanonicalizationError(f"invalid Unicode at {path}") from exc
    if b"\x00" in encoded:
        raise CanonicalizationError(f"NUL text is forbidden at {path}")


def validate_json_value(value: Any, path: str = "$") -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError(f"non-finite float at {path}")
        if value == 0.0 and math.copysign(1.0, value) < 0.0:
            raise CanonicalizationError(f"negative zero at {path}")
        return
    if isinstance(value, str):
        _validate_text(value, path)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError(f"non-text object key at {path}")
            _validate_text(key, f"{path}.<key>")
            validate_json_value(item, f"{path}.{key}")
        return
    raise CanonicalizationError(f"unsupported JSON value {type(value).__name__} at {path}")


def canonical_dumps(value: JSONValue) -> bytes:
    """Encode one value using the frozen Python-3.11 canonical profile.

    Keys are Unicode-codepoint sorted, text must already be NFC, insignificant
    whitespace and ASCII escaping are disabled, and finite binary64 values use
    Python 3.11's shortest round-trip representation.  Negative zero is rejected
    rather than silently normalized.
    """

    validate_json_value(value)
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return text.encode("utf-8", "strict")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise CanonicalizationError("canonical JSON encoding failed") from exc


def strict_loads(data: bytes | str, *, require_canonical: bool = False) -> JSONValue:
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8", "strict")
        except UnicodeError as exc:
            raise CanonicalizationError("JSON is not strict UTF-8") from exc
    elif isinstance(data, str):
        text = data
    else:
        raise CanonicalizationError("JSON input must be bytes or text")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except CanonicalizationError:
        raise
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise CanonicalizationError("invalid JSON") from exc
    validate_json_value(value)
    encoded = canonical_dumps(value)
    if require_canonical and encoded != text.encode("utf-8"):
        raise CanonicalizationError("JSON bytes are not canonical")
    return value


def canonical_hash(value: JSONValue) -> str:
    import hashlib

    return hashlib.sha256(canonical_dumps(value)).hexdigest()

