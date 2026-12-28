"""Deterministic bounded ZIP/DEFLATE container used by ``*.cv2z`` files."""

from __future__ import annotations

from collections.abc import Mapping
import io
import re
import zipfile
import zlib

from comob_v2.contracts.errors import ContractError, IntegrityError

CV2Z_DATE = (1980, 1, 1, 0, 0, 0)
CV2Z_LEVEL = 1
_MEMBER_RE = re.compile(r"[a-z0-9][a-z0-9._/-]{0,254}\Z")


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not _MEMBER_RE.fullmatch(name):
        raise ContractError(f"invalid cv2z member name: {name!r}")
    if name.startswith("/") or "//" in name or any(part in ("", ".", "..") for part in name.split("/")):
        raise ContractError(f"unsafe cv2z member name: {name!r}")
    try:
        name.encode("ascii", "strict")
    except UnicodeError as exc:
        raise ContractError("cv2z member names are ASCII") from exc


def zlib_compress_bound(source_bytes: int) -> int:
    """The zlib 1.3.x ``compressBound`` formula used for admission bounds."""

    if isinstance(source_bytes, bool) or not isinstance(source_bytes, int) or source_bytes < 0:
        raise ContractError("source byte count must be a nonnegative integer")
    return (
        source_bytes
        + (source_bytes >> 12)
        + (source_bytes >> 14)
        + (source_bytes >> 25)
        + 13
    )


def encode_cv2z(
    members: Mapping[str, bytes],
    *,
    max_member_bytes: int = 64 << 20,
    max_archive_bytes: int = 64 << 20,
) -> bytes:
    if not isinstance(members, Mapping) or not members:
        raise ContractError("cv2z requires at least one member")
    ordered: list[tuple[str, bytes]] = []
    for name, payload in members.items():
        _validate_name(name)
        if not isinstance(payload, bytes):
            raise ContractError("cv2z member payloads must be bytes")
        if len(payload) > max_member_bytes:
            raise ContractError("cv2z member exceeds its byte cap")
        ordered.append((name, payload))
    ordered.sort(key=lambda item: item[0].encode("ascii"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=CV2Z_LEVEL,
        allowZip64=False,
        strict_timestamps=True,
    ) as archive:
        for name, payload in ordered:
            info = zipfile.ZipInfo(name, date_time=CV2Z_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.create_version = 20
            info.extract_version = 20
            info.external_attr = (0o100644 & 0xFFFF) << 16
            info.internal_attr = 0
            info.extra = b""
            info.comment = b""
            archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=CV2Z_LEVEL)
    result = buffer.getvalue()
    if len(result) > max_archive_bytes:
        raise ContractError("cv2z archive exceeds its byte cap")
    return result


def decode_cv2z(
    data: bytes,
    *,
    max_member_bytes: int = 64 << 20,
    max_total_uncompressed_bytes: int = 64 << 20,
    max_archive_bytes: int = 64 << 20,
    require_canonical: bool = True,
) -> dict[str, bytes]:
    if not isinstance(data, bytes) or len(data) > max_archive_bytes:
        raise ContractError("invalid or over-cap cv2z bytes")
    result: dict[str, bytes] = {}
    total = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data), mode="r", allowZip64=False) as archive:
            infos = archive.infolist()
            for info in infos:
                _validate_name(info.filename)
                if info.filename in result:
                    raise ContractError("duplicate cv2z member")
                if info.is_dir() or info.compress_type != zipfile.ZIP_DEFLATED:
                    raise ContractError("cv2z contains a noncanonical member type")
                if info.file_size > max_member_bytes:
                    raise ContractError("cv2z member declares an over-cap size")
                total += info.file_size
                if total > max_total_uncompressed_bytes:
                    raise ContractError("cv2z total uncompressed bytes exceed cap")
                payload = archive.read(info)
                if len(payload) != info.file_size:
                    raise IntegrityError("cv2z member size mismatch")
                result[info.filename] = payload
    except (zipfile.BadZipFile, RuntimeError, zlib.error) as exc:
        raise IntegrityError("invalid cv2z container") from exc
    if require_canonical:
        rebuilt = encode_cv2z(
            result,
            max_member_bytes=max_member_bytes,
            max_archive_bytes=max_archive_bytes,
        )
        if rebuilt != data:
            raise IntegrityError("cv2z bytes are not canonical")
    return result
