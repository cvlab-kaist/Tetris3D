"""Clean-room source and path guards for COMOB-v2."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import stat
from typing import Iterable

from comob_v2.contracts.errors import ContractError

LEGACY_ROOT = Path(os.environ.get("COMOB_FORBIDDEN_LEGACY_ROOT", "/legacy/comob"))


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def guard_not_legacy_path(path: str | Path) -> Path:
    candidate = Path(path).absolute()
    legacy = LEGACY_ROOT.absolute()
    if candidate == legacy or _is_within(candidate, legacy):
        raise ContractError("legacy COMOB path access is forbidden")
    return candidate


def read_regular_nofollow(path: str | Path, *, max_bytes: int = 8 << 20) -> bytes:
    import os

    candidate = guard_not_legacy_path(path)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ContractError("max_bytes must be a nonnegative integer")
    parts = candidate.parts
    if not parts or parts[0] != os.path.sep or len(parts) < 2:
        raise ContractError("no-follow reads require an absolute regular-file path")
    if any(part in {"", ".", ".."} for part in parts[1:]):
        raise ContractError("no-follow reads reject empty, dot, and parent components")

    close_on_exec = getattr(os, "O_CLOEXEC", 0)
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | close_on_exec | no_follow
    file_flags = os.O_RDONLY | close_on_exec | no_follow
    directory_fd: int | None = None
    try:
        directory_fd = os.open(os.path.sep, directory_flags)
        for component in parts[1:-1]:
            next_fd = os.open(component, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        fd = os.open(parts[-1], file_flags, dir_fd=directory_fd)
    except OSError as exc:
        raise ContractError(f"cannot open regular no-follow file: {candidate}") from exc
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ContractError(f"not a regular file: {candidate}")
        if info.st_size < 0 or info.st_size > max_bytes:
            raise ContractError(f"file exceeds byte cap: {candidate}")
        chunks: list[bytes] = []
        remaining = info.st_size
        while remaining:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                raise ContractError(f"short read: {candidate}")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(fd, 1):
            raise ContractError(f"file grew during read: {candidate}")
        after = os.fstat(fd)
        if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
        ):
            raise ContractError(f"file changed during read: {candidate}")
        return b"".join(chunks)
    finally:
        os.close(fd)


def scan_production_tree(paths: Iterable[Path]) -> list[str]:
    """Return deterministic clean-room violations in production Python files."""

    violations: list[str] = []
    for path in sorted(paths, key=lambda item: str(item).encode("utf-8")):
        if path.name == "cleanroom.py":
            continue
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as exc:
            violations.append(f"{path}: unreadable production source: {type(exc).__name__}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "comob" or alias.name.startswith("comob."):
                        violations.append(f"{path}:{node.lineno}: legacy import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "comob" or module.startswith("comob."):
                    violations.append(f"{path}:{node.lineno}: legacy import {module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value == str(LEGACY_ROOT) or node.value.startswith(str(LEGACY_ROOT) + "/"):
                    violations.append(f"{path}:{node.lineno}: legacy path literal")
    return violations
