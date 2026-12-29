"""Stable two-pass leaf probes and closed recoverable failure taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping

from .contract import (
    BEHAVIOR,
    DOMAINS,
    TrustedV3ContractError,
    canonical_line,
    domain_digest,
    validate_probe_observation,
)
from .path_io import TrustedPathError, open_directory_no_symlinks


class FatalTrustedV3Error(TrustedV3ContractError):
    """A shared, unstable, permission, resource, or unknown failure."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "FATAL_UNKNOWN_EXCEPTION",
        stage: str = "materializer",
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.stage = stage


def _fatal_leaf(message: str, *, symlink_or_race: bool = False) -> FatalTrustedV3Error:
    return FatalTrustedV3Error(
        message,
        reason_code=(
            "FATAL_SYMLINK_RACE" if symlink_or_race else "FATAL_PERMISSION_IO"
        ),
        stage="leaf_probe",
    )


class RecoverableTrustedPairError(TrustedV3ContractError):
    """A stable pair-local failure that may enter deterministic fallback."""

    def __init__(
        self,
        reason_code: str,
        stage: str,
        observations: tuple[Mapping[str, Any], Mapping[str, Any]],
    ) -> None:
        super().__init__(f"{reason_code}: {stage}")
        self.reason_code = reason_code
        self.stage = stage
        self.observations = observations


@dataclass(frozen=True)
class StableProbeResult:
    payload: bytes | None
    observations: tuple[dict[str, Any], dict[str, Any]]


_TUPLES = {
    (row["reason_code"], row["stage"]): dict(row)
    for row in BEHAVIOR["probe_tuple_table_r5"]
}
def _stat_row(value: os.stat_result, *, sha256: str | None) -> dict[str, Any]:
    return {
        "exists": True,
        "st_dev": int(value.st_dev),
        "st_ino": int(value.st_ino),
        "st_mode": int(value.st_mode),
        "st_size": int(value.st_size),
        "st_mtime_ns": int(value.st_mtime_ns),
        "sha256": sha256,
    }


def _missing_stat() -> dict[str, Any]:
    return {
        "exists": False,
        "st_dev": None,
        "st_ino": None,
        "st_mode": None,
        "st_size": None,
        "st_mtime_ns": None,
        "sha256": None,
    }


def _stat_identity(value: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        value[name]
        for name in ("exists", "st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns")
    )


def _safe_parts(relative_path: str) -> tuple[str, ...]:
    candidate = PurePosixPath(relative_path)
    if (
        candidate.is_absolute()
        or not candidate.parts
        or any(part in {"", ".", ".."} for part in candidate.parts)
        or "\x00" in relative_path
        or "\n" in relative_path
        or "\r" in relative_path
    ):
        raise _fatal_leaf("unsafe pair-local relative path", symlink_or_race=True)
    return candidate.parts


def _close_quietly(descriptor: int | None) -> None:
    if descriptor is not None:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _open_parent(root: Path, parts: tuple[str, ...]) -> tuple[int, os.stat_result, os.stat_result]:
    current = open_directory_no_symlinks(root)
    try:
        for part in parts[:-1]:
            next_fd = os.open(
                part,
                os.O_RDONLY
                | os.O_DIRECTORY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=current,
            )
            os.close(current)
            current = next_fd
        parent_before = os.fstat(current)
        parent_path = root.joinpath(*parts[:-1]) if parts[:-1] else root
        parent_path_stat = os.lstat(parent_path)
        if (
            _stat_identity(_stat_row(parent_before, sha256=None))
            != _stat_identity(_stat_row(parent_path_stat, sha256=None))
            or not stat.S_ISDIR(parent_before.st_mode)
        ):
            raise _fatal_leaf(
                "probe parent changed before leaf open", symlink_or_race=True
            )
        return current, parent_before, parent_path_stat
    except BaseException:
        _close_quietly(current)
        raise


def _single_probe(
    *,
    root: Path,
    relative_path: str,
    ordinal: int,
    tuple_row: Mapping[str, Any],
    observed_exception_class: str | None,
) -> tuple[dict[str, Any], bytes | None]:
    parts = _safe_parts(relative_path)
    parent_fd = leaf_fd = None
    try:
        parent_fd, parent_before_raw, _ = _open_parent(root, parts)
        parent_before = _stat_row(parent_before_raw, sha256=None)
        try:
            leaf_fd = os.open(
                parts[-1],
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=parent_fd,
            )
        except FileNotFoundError as exc:
            if exc.errno != errno.ENOENT or tuple_row["result_kind"] != "missing":
                raise _fatal_leaf("unapproved leaf-open failure") from exc
            parent_between_raw = os.fstat(parent_fd)
            try:
                os.stat(parts[-1], dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError as after_exc:
                if after_exc.errno != errno.ENOENT:
                    raise _fatal_leaf("missing leaf errno changed") from after_exc
            else:
                raise _fatal_leaf(
                    "missing leaf appeared during probe", symlink_or_race=True
                )
            parent_after_raw = os.fstat(parent_fd)
            parent_between = _stat_row(parent_between_raw, sha256=None)
            parent_after = _stat_row(parent_after_raw, sha256=None)
            if not (
                _stat_identity(parent_before)
                == _stat_identity(parent_between)
                == _stat_identity(parent_after)
            ):
                raise _fatal_leaf(
                    "parent changed during missing probe", symlink_or_race=True
                )
            body = {
                "probe_ordinal": ordinal,
                "reason_code": tuple_row["reason_code"],
                "stage": tuple_row["stage"],
                "operation": tuple_row["operation"],
                "result_kind": tuple_row["result_kind"],
                "parent_before": parent_before,
                "parent_between": parent_between,
                "parent_after": parent_after,
                "descriptor_before": None,
                "descriptor_after": None,
                "leaf_after": _missing_stat(),
                "open_errno": "ENOENT",
                "bytes_read": None,
                "observed_exception_class": "FileNotFoundError",
            }
            identity_body = dict(body)
            identity_body.pop("probe_ordinal")
            body["observed_result_sha256"] = domain_digest(
                "probe_result", canonical_line(identity_body)
            )
            validate_probe_observation(body)
            return body, None

        descriptor_before_raw = os.fstat(leaf_fd)
        if not stat.S_ISREG(descriptor_before_raw.st_mode):
            raise _fatal_leaf(
                "pair-local leaf is not regular", symlink_or_race=True
            )
        digest = hashlib.sha256()
        chunks: list[bytes] = []
        bytes_read = 0
        while True:
            chunk = os.read(leaf_fd, 8 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            digest.update(chunk)
            bytes_read += len(chunk)
        descriptor_after_raw = os.fstat(leaf_fd)
        parent_between_raw = os.fstat(parent_fd)
        leaf_after_raw = os.stat(parts[-1], dir_fd=parent_fd, follow_symlinks=False)
        parent_after_raw = os.fstat(parent_fd)
        file_hash = digest.hexdigest()
        descriptor_before = _stat_row(descriptor_before_raw, sha256=file_hash)
        descriptor_after = _stat_row(descriptor_after_raw, sha256=file_hash)
        leaf_after = _stat_row(leaf_after_raw, sha256=file_hash)
        parent_between = _stat_row(parent_between_raw, sha256=None)
        parent_after = _stat_row(parent_after_raw, sha256=None)
        if not (
            _stat_identity(parent_before)
            == _stat_identity(parent_between)
            == _stat_identity(parent_after)
            and _stat_identity(descriptor_before)
            == _stat_identity(descriptor_after)
            == _stat_identity(leaf_after)
            and bytes_read == descriptor_before_raw.st_size
        ):
            raise _fatal_leaf(
                "pair-local leaf changed during probe", symlink_or_race=True
            )
        body = {
            "probe_ordinal": ordinal,
            "reason_code": tuple_row["reason_code"],
            "stage": tuple_row["stage"],
            "operation": tuple_row["operation"],
            "result_kind": tuple_row["result_kind"],
            "parent_before": parent_before,
            "parent_between": parent_between,
            "parent_after": parent_after,
            "descriptor_before": descriptor_before,
            "descriptor_after": descriptor_after,
            "leaf_after": leaf_after,
            "open_errno": None,
            "bytes_read": bytes_read,
            "observed_exception_class": observed_exception_class,
        }
        identity_body = dict(body)
        identity_body.pop("probe_ordinal")
        body["observed_result_sha256"] = domain_digest(
            "probe_result", canonical_line(identity_body)
        )
        validate_probe_observation(body)
        return body, b"".join(chunks)
    except (OSError, TrustedPathError) as exc:
        error_number = getattr(exc, "errno", None)
        raise _fatal_leaf(
            f"fatal path transition during leaf probe: {error_number}",
            symlink_or_race=(
                isinstance(exc, TrustedPathError)
                or error_number in {errno.ENOENT, errno.ELOOP}
            ),
        ) from exc
    finally:
        _close_quietly(leaf_fd)
        _close_quietly(parent_fd)


def stable_leaf_probe(
    *,
    root: str | Path,
    relative_path: str,
    reason_code: str,
    stage: str,
    observed_exception_class: str | None = None,
) -> StableProbeResult:
    """Read a pair-local leaf twice and reject any unstable observation."""
    tuple_row = _TUPLES.get((reason_code, stage))
    if tuple_row is None:
        raise FatalTrustedV3Error("reason/stage pair is outside the closed table")
    expected_classes = tuple(tuple_row.get("allowed_exception_classes", []))
    if expected_classes:
        if observed_exception_class not in expected_classes:
            raise FatalTrustedV3Error("exception class is outside the closed table")
    elif observed_exception_class is not None:
        raise FatalTrustedV3Error("this probe tuple forbids an exception class")
    root_path = Path(root)
    try:
        root_fd = open_directory_no_symlinks(root_path)
        os.close(root_fd)
    except (OSError, TrustedPathError) as exc:
        raise _fatal_leaf(
            "probe root cannot be opened without symlinks",
            symlink_or_race=True,
        ) from exc
    first, first_payload = _single_probe(
        root=root_path,
        relative_path=relative_path,
        ordinal=0,
        tuple_row=tuple_row,
        observed_exception_class=observed_exception_class,
    )
    second, second_payload = _single_probe(
        root=root_path,
        relative_path=relative_path,
        ordinal=1,
        tuple_row=tuple_row,
        observed_exception_class=observed_exception_class,
    )
    first_compare = dict(first)
    second_compare = dict(second)
    first_compare.pop("probe_ordinal")
    second_compare.pop("probe_ordinal")
    if canonical_line(first_compare) != canonical_line(second_compare):
        raise _fatal_leaf(
            "two-pass probe observation is unstable", symlink_or_race=True
        )
    if first_payload != second_payload:
        raise _fatal_leaf(
            "two-pass probe payload is unstable", symlink_or_race=True
        )
    return StableProbeResult(
        payload=first_payload,
        observations=(first, second),
    )


__all__ = [
    "FatalTrustedV3Error",
    "RecoverableTrustedPairError",
    "StableProbeResult",
    "stable_leaf_probe",
]
