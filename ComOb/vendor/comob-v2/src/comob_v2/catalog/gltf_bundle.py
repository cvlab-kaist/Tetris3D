"""Closed textual-GLTF geometry-buffer inventory for Trellis C3."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from urllib.parse import unquote_to_bytes, urlsplit

from comob_v2.catalog.trellis import TrellisRejected, _relative_posix_path
from comob_v2.contracts.errors import CanonicalizationError, ContractError
from comob_v2.contracts.hashing import Bytes, H, Text, U64


EXTERNAL_BUFFER_COUNT_CAP = 64
EXTERNAL_BUFFER_BYTES_CAP = 256 << 20
BUNDLE_UNCOMPRESSED_BYTES_CAP = 256 << 20


def _reject(code: str, message: str, cause: BaseException | None = None) -> None:
    error = TrellisRejected(code, message)
    if cause is None:
        raise error
    raise error from cause


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            _reject("gltf_primary_invalid", "textual GLTF contains a duplicate JSON key")
        value[key] = item
    return value


def _reject_constant(token: str) -> None:
    del token
    _reject("gltf_primary_invalid", "textual GLTF contains a non-finite number")


def _validate_percent_escapes(raw: bytes) -> None:
    index = 0
    while index < len(raw):
        if raw[index] == 0x25:
            if index + 2 >= len(raw) or any(
                value not in b"0123456789ABCDEFabcdef" for value in raw[index + 1 : index + 3]
            ):
                _reject("gltf_sidecar_confinement_invalid", "GLTF buffer URI has an invalid percent escape")
            index += 3
        else:
            index += 1


def _validate_data_uri(uri: str) -> None:
    try:
        raw = uri.encode("ascii", "strict")
    except UnicodeError as exc:
        _reject("gltf_primary_invalid", "embedded GLTF buffer URI is not ASCII", exc)
    header, separator, payload = raw.partition(b",")
    if not separator or not header.lower().endswith(b";base64"):
        _reject("gltf_primary_invalid", "embedded GLTF buffer must use base64 data URI form")
    try:
        base64.b64decode(payload, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        _reject("gltf_primary_invalid", "embedded GLTF buffer has invalid base64", exc)


def _external_path(uri: str) -> bytes:
    try:
        raw = uri.encode("utf-8", "strict")
    except UnicodeError as exc:
        _reject("gltf_sidecar_confinement_invalid", "GLTF buffer URI is not strict UTF-8", exc)
    try:
        split = urlsplit(uri)
    except ValueError as exc:
        _reject("gltf_sidecar_confinement_invalid", "GLTF external buffer URI is malformed", exc)
    if split.scheme or split.netloc or split.query or split.fragment:
        _reject("gltf_sidecar_confinement_invalid", "GLTF external buffer URI is not a confined path")
    _validate_percent_escapes(raw)
    decoded = unquote_to_bytes(uri)
    try:
        decoded.decode("utf-8", "strict")
        _relative_posix_path(decoded, "GLTF external buffer URI")
    except (UnicodeError, ContractError) as exc:
        _reject("gltf_sidecar_confinement_invalid", "GLTF external buffer URI is unsafe", exc)
    return decoded


def external_buffer_paths(primary: bytes) -> tuple[bytes, ...]:
    """Return the unique normalized external buffer paths in byte order."""

    if not isinstance(primary, bytes) or len(primary) > BUNDLE_UNCOMPRESSED_BYTES_CAP:
        _reject("gltf_primary_invalid", "textual GLTF primary exceeds its cap")
    try:
        document = json.loads(
            primary.decode("utf-8", "strict"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except TrellisRejected:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        _reject("gltf_primary_invalid", "textual GLTF primary is invalid JSON", exc)
    if not isinstance(document, dict) or not isinstance(document.get("buffers"), list):
        _reject("gltf_primary_invalid", "textual GLTF requires a buffers array")
    external: list[bytes] = []
    seen: set[bytes] = set()
    for buffer in document["buffers"]:
        if not isinstance(buffer, dict) or not isinstance(buffer.get("uri"), str) or not buffer["uri"]:
            _reject("gltf_primary_invalid", "every textual GLTF buffer requires a nonempty URI")
        uri = buffer["uri"]
        if uri.lower().startswith("data:"):
            _validate_data_uri(uri)
            continue
        path = _external_path(uri)
        if path in seen:
            _reject("gltf_sidecar_confinement_invalid", "GLTF external buffer path is duplicated")
        seen.add(path)
        external.append(path)
        if len(external) > EXTERNAL_BUFFER_COUNT_CAP:
            _reject("gltf_bundle_too_large", "GLTF external buffer count exceeds 64")
    return tuple(sorted(external))


@dataclass(frozen=True, slots=True)
class GltfSidecar:
    path_utf8: str
    size_bytes: int
    sha256: str

    def digest(self) -> bytes:
        try:
            path = self.path_utf8.encode("utf-8", "strict")
            digest = bytes.fromhex(self.sha256)
        except (UnicodeError, ValueError) as exc:
            raise CanonicalizationError("GLTF sidecar record is invalid") from exc
        if len(digest) != 32 or self.sha256 != self.sha256.lower():
            raise CanonicalizationError("GLTF sidecar SHA-256 is invalid")
        if isinstance(self.size_bytes, bool) or not 0 <= self.size_bytes <= EXTERNAL_BUFFER_BYTES_CAP:
            raise CanonicalizationError("GLTF sidecar size is invalid")
        return H(
            "trellis-gltf-sidecar-v1",
            Bytes(path),
            U64(self.size_bytes),
            Bytes(digest),
        )


def geometry_bundle_digest(
    source_record_id: str,
    primary_sha256: str,
    sidecars: tuple[GltfSidecar, ...],
) -> str:
    ordered = tuple(sorted(sidecars, key=lambda item: item.path_utf8.encode("utf-8")))
    if len({item.path_utf8 for item in ordered}) != len(ordered):
        raise CanonicalizationError("duplicate GLTF sidecar record")
    try:
        primary = bytes.fromhex(primary_sha256)
    except ValueError as exc:
        raise CanonicalizationError("GLTF primary SHA-256 is invalid") from exc
    if len(primary) != 32 or primary_sha256 != primary_sha256.lower():
        raise CanonicalizationError("GLTF primary SHA-256 is invalid")
    return H(
        "trellis-gltf-geometry-bundle-v1",
        Text(source_record_id),
        Bytes(primary),
        U64(len(ordered)),
        Bytes(b"".join(item.digest() for item in ordered)),
    ).hex()
