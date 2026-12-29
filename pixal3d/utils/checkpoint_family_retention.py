"""Opt-in retention for ordinary RAW/EMA/misc checkpoint families.

The existing Trusted-V3 retention code relies on its signed binding files.
SS training does not publish those bindings, so this module uses a small
completion marker written only after every artifact in the current save has
been published.  Runs that do not set ``checkpoint_keep_last`` are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import stat
from typing import Any

from ..inference.atomic_io import atomic_write_bytes_noreplace


MARKER_SCHEMA = "pixal3d-checkpoint-family-complete-v1"
_MARKER_RE = re.compile(
    r"^checkpoint_family_step(?P<step>[0-9]{7})\.complete\.json$"
)


def _checkpoint_root(value: str | Path) -> Path:
    root = Path(value)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"checkpoint root is not a real directory: {root}")
    return root


def _family_artifact_names(root: Path, step: int) -> list[str]:
    token = f"{step:07d}"
    patterns = (
        re.compile(rf"^[A-Za-z0-9_.-]+_step{token}\.pt$"),
        re.compile(
            rf"^[A-Za-z0-9_.-]+_ema[^/]+_step{token}\.pt"
            rf"(?:\.receipt\.json)?$"
        ),
        re.compile(rf"^surface_field_family_step{token}\.receipt\.json$"),
    )
    names = []
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            continue
        if any(pattern.fullmatch(path.name) for pattern in patterns):
            names.append(path.name)
    names.sort()
    required = {
        f"denoiser_step{token}.pt",
        f"misc_step{token}.pt",
    }
    if not required.issubset(names) or not any(
        name.startswith("denoiser_ema") and name.endswith(f"step{token}.pt")
        for name in names
    ):
        raise RuntimeError(
            f"checkpoint step {step} is not a complete RAW/EMA/misc family"
        )
    return names


def _read_marker(path: Path, expected_step: int) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read checkpoint completion marker: {path}") from exc
    if (
        not isinstance(value, dict)
        or set(value) != {"schema_version", "step", "artifacts"}
        or value.get("schema_version") != MARKER_SCHEMA
        or value.get("step") != expected_step
        or not isinstance(value.get("artifacts"), list)
    ):
        raise RuntimeError(f"invalid checkpoint completion marker: {path}")
    token = f"step{expected_step:07d}"
    for name in value["artifacts"]:
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or token not in name
        ):
            raise RuntimeError(f"unsafe checkpoint marker artifact: {name!r}")
    return value


def publish_and_prune_checkpoint_families(
    checkpoint_root: str | Path,
    *,
    step: int,
    keep_last: int,
) -> dict[str, Any]:
    """Commit ``step`` and retain only the newest complete families.

    The marker is removed before its old artifacts.  Therefore an interrupted
    prune cannot advertise a partially deleted family as complete.
    """

    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if (
        isinstance(keep_last, bool)
        or not isinstance(keep_last, int)
        or keep_last <= 0
    ):
        raise ValueError("keep_last must be a positive integer")
    root = _checkpoint_root(checkpoint_root)
    artifacts = _family_artifact_names(root, step)
    marker = root / f"checkpoint_family_step{step:07d}.complete.json"
    payload = (
        json.dumps(
            {
                "schema_version": MARKER_SCHEMA,
                "step": step,
                "artifacts": artifacts,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    atomic_write_bytes_noreplace(marker, payload)

    markers: list[tuple[int, Path]] = []
    for candidate in root.iterdir():
        match = _MARKER_RE.fullmatch(candidate.name)
        if (
            match is not None
            and not candidate.is_symlink()
            and candidate.is_file()
        ):
            markers.append((int(match.group("step")), candidate))
    markers.sort()
    removed_steps = []
    removed_files = 0
    for old_step, old_marker in markers[:-keep_last]:
        old_value = _read_marker(old_marker, old_step)
        marker_info = old_marker.stat(follow_symlinks=False)
        if not stat.S_ISREG(marker_info.st_mode):
            raise RuntimeError(f"checkpoint marker is not regular: {old_marker}")
        old_marker.unlink()
        removed_files += 1
        for name in old_value["artifacts"]:
            artifact = root / name
            if not artifact.exists():
                continue
            info = artifact.stat(follow_symlinks=False)
            if artifact.is_symlink() or not stat.S_ISREG(info.st_mode):
                raise RuntimeError(f"checkpoint artifact is not regular: {artifact}")
            artifact.unlink()
            removed_files += 1
        removed_steps.append(old_step)

    kept_steps = [value for value, _ in markers[-keep_last:]]
    return {
        "kept_steps": kept_steps,
        "removed_steps": removed_steps,
        "removed_files": removed_files,
    }


__all__ = [
    "MARKER_SCHEMA",
    "publish_and_prune_checkpoint_families",
]
