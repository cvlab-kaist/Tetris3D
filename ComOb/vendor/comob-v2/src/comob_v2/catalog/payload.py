"""Confined direct/ZIP payload verification for one Trellis manifest row."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import errno
import os
from pathlib import Path
import stat
import tempfile
from typing import Iterator, Sequence
import zipfile

from comob_v2.catalog.gltf_bundle import (
    BUNDLE_UNCOMPRESSED_BYTES_CAP,
    EXTERNAL_BUFFER_BYTES_CAP,
    GltfSidecar,
    external_buffer_paths,
    geometry_bundle_digest,
)
from comob_v2.catalog.trellis import (
    PRIMARY_PAYLOAD_CAP,
    TERMINAL_ORDER,
    TrellisManifestRow,
    TrellisRejected,
)
from comob_v2.contracts.errors import ContractError


READ_CHUNK = 1 << 20
ZIP_MEMBER_COMPRESSION_RATIO_CAP = 200


class _Missing(Exception):
    pass


class _SizeMismatch(Exception):
    pass


class _HashMismatch(Exception):
    pass


class _Confinement(Exception):
    pass


class _BundleTooLarge(Exception):
    pass


def _components(relative: str) -> tuple[bytes, ...]:
    try:
        raw = relative.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise ContractError("payload suffix is not strict UTF-8") from exc
    if not raw or raw.startswith(b"/") or raw.endswith(b"/") or b"\\" in raw or b"\x00" in raw:
        raise ContractError("payload suffix is not a confined relative path")
    parts = tuple(raw.split(b"/"))
    if len(parts) > 64 or any(part in {b"", b".", b".."} or len(part) > 255 for part in parts):
        raise ContractError("payload suffix has unsafe components")
    return parts


def _directory_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _regular_flags() -> int:
    return os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_absolute_directory(path: str | Path) -> int:
    raw = os.fsencode(os.fspath(path))
    if not raw.startswith(b"/") or raw == b"/" or raw.endswith(b"/"):
        raise ContractError("source root must be a canonical absolute path")
    parts = tuple(raw[1:].split(b"/"))
    if any(part in {b"", b".", b".."} for part in parts):
        raise ContractError("source root has unsafe components")
    current = os.open(b"/", _directory_flags())
    try:
        for part in parts:
            following = os.open(part, _directory_flags(), dir_fd=current)
            os.close(current)
            current = following
        return current
    except Exception:
        os.close(current)
        raise


def _open_regular_at(root_fd: int, relative: str) -> int:
    parts = _components(relative)
    current = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            following = os.open(part, _directory_flags(), dir_fd=current)
            os.close(current)
            current = following
        try:
            result = os.open(parts[-1], _regular_flags(), dir_fd=current)
        except FileNotFoundError as exc:
            raise _Missing from exc
    except _Missing:
        raise
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.EACCES, errno.EPERM}:
            raise _Confinement from exc
        raise _Missing from exc
    finally:
        os.close(current)
    info = os.fstat(result)
    if not stat.S_ISREG(info.st_mode):
        os.close(result)
        raise _Confinement
    return result


def _same_stat(left: os.stat_result, right: os.stat_result) -> bool:
    # A path replacement can update an open inode's ctime through its link
    # count.  That is not a byte mutation; size/mtime plus the authority hash
    # below are the content-integrity boundary.
    return (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_size,
        left.st_mtime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_size,
        right.st_mtime_ns,
    )


def _read_fd(
    fd: int,
    *,
    cap: int,
    expected_size: int | None = None,
    expected_hash: str | None = None,
    sidecar: bool = False,
) -> bytes:
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or before.st_size < 0:
        raise _SizeMismatch
    if before.st_size > cap:
        if sidecar:
            raise _BundleTooLarge
        raise _SizeMismatch
    if expected_size is not None and before.st_size != expected_size:
        raise _SizeMismatch
    chunks: list[bytes] = []
    digest = hashlib.sha256()
    remaining = before.st_size
    while remaining:
        chunk = os.read(fd, min(READ_CHUNK, remaining))
        if not chunk:
            raise _SizeMismatch
        remaining -= len(chunk)
        chunks.append(chunk)
        digest.update(chunk)
    if os.read(fd, 1):
        raise _SizeMismatch
    if not _same_stat(before, os.fstat(fd)):
        raise _HashMismatch
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise _HashMismatch
    return b"".join(chunks)


def _zip_info_by_name(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    infos = archive.infolist()
    names = [info.filename for info in infos]
    if len(names) != len(set(names)):
        raise TrellisRejected("route_invalid", "ZIP contains duplicate member names")
    return dict(zip(names, infos, strict=True))


def _checked_zip_info(info: zipfile.ZipInfo, *, cap: int, sidecar: bool = False) -> None:
    confinement_code = "gltf_sidecar_confinement_invalid" if sidecar else "route_invalid"
    try:
        raw = info.filename.encode("utf-8", "strict")
        text = info.filename
        _components(text)
    except (UnicodeError, ContractError) as exc:
        raise TrellisRejected(confinement_code, "ZIP member path is unsafe") from exc
    if raw.decode("utf-8") != text or info.flag_bits & 0x1:
        raise TrellisRejected(confinement_code, "ZIP member is encrypted or non-UTF-8")
    mode = (info.external_attr >> 16) & 0xFFFF
    member_type = stat.S_IFMT(mode)
    if member_type not in {0, stat.S_IFREG}:
        raise TrellisRejected(confinement_code, "ZIP member is not a regular file")
    if info.file_size < 0:
        raise _SizeMismatch
    if info.file_size > cap:
        if sidecar:
            raise _BundleTooLarge
        raise _SizeMismatch
    if info.file_size and (
        info.compress_size <= 0
        or info.file_size > info.compress_size * ZIP_MEMBER_COMPRESSION_RATIO_CAP
    ):
        raise TrellisRejected(confinement_code, "ZIP member exceeds compression-ratio cap")


def _read_zip_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    cap: int,
    expected_size: int | None = None,
    expected_hash: str | None = None,
    sidecar: bool = False,
) -> bytes:
    _checked_zip_info(info, cap=cap, sidecar=sidecar)
    if expected_size is not None and info.file_size != expected_size:
        raise _SizeMismatch
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    try:
        with archive.open(info, "r") as stream:
            while True:
                chunk = stream.read(READ_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap or total > info.file_size:
                    raise _SizeMismatch
                digest.update(chunk)
                chunks.append(chunk)
    except (RuntimeError, zipfile.BadZipFile, OSError, EOFError) as exc:
        raise _HashMismatch from exc
    if total != info.file_size or (expected_size is not None and total != expected_size):
        raise _SizeMismatch
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise _HashMismatch
    return b"".join(chunks)


@dataclass(frozen=True, slots=True)
class VerifiedTrellisPayload:
    row: TrellisManifestRow
    root_index: int
    primary: bytes
    sidecars: tuple[GltfSidecar, ...] = ()
    sidecar_bytes: tuple[tuple[str, bytes], ...] = ()
    bundle_digest: str | None = None

    def __post_init__(self) -> None:
        if tuple(item.path_utf8 for item in self.sidecars) != tuple(path for path, _ in self.sidecar_bytes):
            raise ContractError("GLTF sidecar evidence and bytes are not aligned")


class ConfinedRootSet:
    """A fixed-order read-only set of already-configured ``shared`` roots."""

    def __init__(self, roots: Sequence[str | Path]) -> None:
        if not roots:
            raise ContractError("at least one Trellis shared root is required")
        self._paths = tuple(roots)
        self._fds: list[int] = []

    def __enter__(self) -> "ConfinedRootSet":
        if self._fds:
            raise ContractError("Trellis root set is already open")
        try:
            self._fds = [_open_absolute_directory(path) for path in self._paths]
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        while self._fds:
            os.close(self._fds.pop())

    def __exit__(self, *_: object) -> None:
        self.close()

    def _direct(self, root_index: int, row: TrellisManifestRow) -> VerifiedTrellisPayload:
        fd = _open_regular_at(self._fds[root_index], row.shared_suffix)
        try:
            primary = _read_fd(
                fd,
                cap=PRIMARY_PAYLOAD_CAP,
                expected_size=row.declared_size,
                expected_hash=row.declared_sha256,
            )
        finally:
            os.close(fd)
        if row.route_suffix != ".gltf":
            return VerifiedTrellisPayload(row=row, root_index=root_index, primary=primary)
        paths = external_buffer_paths(primary)
        prefix = row.shared_suffix.rpartition("/")[0]
        sidecars: list[GltfSidecar] = []
        sidecar_bytes: list[tuple[str, bytes]] = []
        total = len(primary)
        for path in paths:
            path_text = path.decode("utf-8", "strict")
            relative = path_text if not prefix else prefix + "/" + path_text
            try:
                sidecar_fd = _open_regular_at(self._fds[root_index], relative)
            except _Missing as exc:
                raise TrellisRejected("gltf_sidecar_missing", "GLTF sidecar is missing") from exc
            except _Confinement as exc:
                raise TrellisRejected(
                    "gltf_sidecar_confinement_invalid",
                    "GLTF sidecar is not a confined regular file",
                ) from exc
            try:
                data = _read_fd(
                    sidecar_fd,
                    cap=EXTERNAL_BUFFER_BYTES_CAP,
                    sidecar=True,
                )
            except _BundleTooLarge as exc:
                raise TrellisRejected(
                    "gltf_bundle_too_large",
                    "GLTF sidecar exceeds its per-member cap",
                ) from exc
            except (_SizeMismatch, _HashMismatch) as exc:
                raise TrellisRejected("gltf_sidecar_size_or_hash_mismatch", "GLTF sidecar could not be verified") from exc
            finally:
                os.close(sidecar_fd)
            total += len(data)
            if total > BUNDLE_UNCOMPRESSED_BYTES_CAP:
                raise TrellisRejected("gltf_bundle_too_large", "GLTF geometry bundle exceeds 256 MiB")
            record = GltfSidecar(path_text, len(data), hashlib.sha256(data).hexdigest())
            sidecars.append(record)
            sidecar_bytes.append((path_text, data))
        records = tuple(sidecars)
        return VerifiedTrellisPayload(
            row=row,
            root_index=root_index,
            primary=primary,
            sidecars=records,
            sidecar_bytes=tuple(sidecar_bytes),
            bundle_digest=geometry_bundle_digest(row.source_record_id, row.declared_sha256, records),
        )

    def _archive(self, root_index: int, row: TrellisManifestRow) -> VerifiedTrellisPayload:
        assert row.member_path is not None
        fd = _open_regular_at(self._fds[root_index], row.shared_suffix)
        try:
            with os.fdopen(os.dup(fd), "rb") as stream, zipfile.ZipFile(stream, "r") as archive:
                by_name = _zip_info_by_name(archive)
                info = by_name.get(row.member_path)
                if info is None:
                    raise _Missing
                primary = _read_zip_member(
                    archive,
                    info,
                    cap=PRIMARY_PAYLOAD_CAP,
                    expected_size=row.declared_size,
                    expected_hash=row.declared_sha256,
                )
                if row.route_suffix != ".gltf":
                    return VerifiedTrellisPayload(row=row, root_index=root_index, primary=primary)
                paths = external_buffer_paths(primary)
                parent = row.member_path.rpartition("/")[0]
                sidecars: list[GltfSidecar] = []
                sidecar_bytes: list[tuple[str, bytes]] = []
                total = len(primary)
                for path in paths:
                    path_text = path.decode("utf-8", "strict")
                    member = path_text if not parent else parent + "/" + path_text
                    sidecar_info = by_name.get(member)
                    if sidecar_info is None:
                        raise TrellisRejected("gltf_sidecar_missing", "GLTF ZIP sidecar is missing")
                    try:
                        data = _read_zip_member(
                            archive,
                            sidecar_info,
                            cap=EXTERNAL_BUFFER_BYTES_CAP,
                            sidecar=True,
                        )
                    except _BundleTooLarge as exc:
                        raise TrellisRejected(
                            "gltf_bundle_too_large",
                            "GLTF ZIP sidecar exceeds its per-member cap",
                        ) from exc
                    except (_SizeMismatch, _HashMismatch) as exc:
                        raise TrellisRejected(
                            "gltf_sidecar_size_or_hash_mismatch",
                            "GLTF ZIP sidecar could not be verified",
                        ) from exc
                    total += len(data)
                    if total > BUNDLE_UNCOMPRESSED_BYTES_CAP:
                        raise TrellisRejected("gltf_bundle_too_large", "GLTF geometry bundle exceeds 256 MiB")
                    record = GltfSidecar(path_text, len(data), hashlib.sha256(data).hexdigest())
                    sidecars.append(record)
                    sidecar_bytes.append((path_text, data))
                records = tuple(sidecars)
                return VerifiedTrellisPayload(
                    row=row,
                    root_index=root_index,
                    primary=primary,
                    sidecars=records,
                    sidecar_bytes=tuple(sidecar_bytes),
                    bundle_digest=geometry_bundle_digest(row.source_record_id, row.declared_sha256, records),
                )
        except zipfile.BadZipFile as exc:
            raise TrellisRejected("route_invalid", "outer payload is not a valid ZIP archive") from exc
        finally:
            os.close(fd)

    def verify(self, row: TrellisManifestRow) -> VerifiedTrellisPayload:
        if not self._fds:
            raise ContractError("Trellis root set is not open")
        if row.declared_size > PRIMARY_PAYLOAD_CAP:
            raise TrellisRejected("raw_payload_too_large", "declared primary payload exceeds 256 MiB")
        failures: list[str] = []
        for root_index in range(len(self._fds)):
            try:
                return self._archive(root_index, row) if row.is_archive else self._direct(root_index, row)
            except TrellisRejected as exc:
                failures.append(exc.code)
            except (_Missing, _Confinement, _SizeMismatch, _HashMismatch) as exc:
                failures.append(
                    "payload_missing"
                    if isinstance(exc, (_Missing, _Confinement))
                    else "payload_size_mismatch"
                    if isinstance(exc, _SizeMismatch)
                    else "payload_sha256_mismatch"
                )
        code = min(failures, key=TERMINAL_ORDER.index)
        raise TrellisRejected(code, "no configured root contains a fully verified payload bundle")

    def reverify(self, evidence: VerifiedTrellisPayload) -> VerifiedTrellisPayload:
        """Reopen the stored exact bundle immediately before decoder dispatch."""

        try:
            fresh = self.verify(evidence.row)
        except (ContractError, OSError, zipfile.BadZipFile) as exc:
            raise TrellisRejected(
                "gltf_sidecar_changed_before_decode",
                "verified payload bundle changed before decoder dispatch",
            ) from exc
        if (
            hashlib.sha256(fresh.primary).digest() != hashlib.sha256(evidence.primary).digest()
            or fresh.sidecars != evidence.sidecars
            or fresh.bundle_digest != evidence.bundle_digest
        ):
            raise TrellisRejected(
                "gltf_sidecar_changed_before_decode",
                "verified payload bundle changed before decoder dispatch",
            )
        return fresh


@contextmanager
def materialized_decoder_payload(payload: VerifiedTrellisPayload) -> Iterator[Path]:
    """Materialize only authenticated decoder input bytes in an isolated tree."""

    if payload.row.decoder_id not in {
        "ASSIMP_STATIC_V1",
        "ASSIMP_GLTF_BUNDLE_V1",
        "BPY_ALEMBIC_V1",
    }:
        raise ContractError("payload route does not require path materialization")
    with tempfile.TemporaryDirectory(prefix="comob-v2-decode-") as temporary:
        root = Path(temporary)
        source_name = (payload.row.member_path or payload.row.shared_suffix).rsplit("/", 1)[-1]
        primary = root / source_name
        primary.write_bytes(payload.primary)
        for relative, data in payload.sidecar_bytes:
            target = root.joinpath(*relative.split("/"))
            if target == primary:
                raise ContractError("GLTF sidecar collides with its primary path")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        yield primary


materialized_assimp_payload = materialized_decoder_payload
