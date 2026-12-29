"""Checkpoint-family selection; corpus bytes and execution receipts are not gates."""

import hashlib
import json
from pathlib import Path
import re
import shutil


STEP_RE = re.compile(r"(?:^|_)step([0-9]{7})(?:\.|$)")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidates(root):
    directory = Path(root) / "ckpts"
    if not directory.is_dir():
        return []
    return sorted({int(match.group(1)) for path in directory.iterdir()
                   if (match := STEP_RE.search(path.name))}, reverse=True)


def family(root, step, ema_rates, *, require_marker=True, verify_hashes=True):
    directory = Path(root) / "ckpts"
    token = f"{step:07d}"
    names = [f"denoiser_step{token}.pt", f"misc_step{token}.pt"]
    names += [f"denoiser_ema{rate}_step{token}.pt" for rate in ema_rates]
    marker_path = directory / f"checkpoint_family_step{token}.complete.json"
    if require_marker or marker_path.exists():
        marker = json.loads(marker_path.read_text())
        if (not isinstance(marker, dict)
                or marker.get("schema_version") != "pixal3d-checkpoint-family-complete-v1"
                or marker.get("step") != step or not set(names).issubset(marker.get("artifacts", []))):
            raise ValueError("incomplete checkpoint publication marker")
        for name in marker["artifacts"]:
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError("unsafe checkpoint artifact name")
            path = directory / name
            if not path.is_file() or path.stat().st_size < 1:
                raise ValueError(f"missing checkpoint artifact: {name}")
    stats = {}
    for name in names:
        path = directory / name
        if not path.is_file() or path.stat().st_size < 1:
            raise ValueError(f"missing native RAW/EMA/misc: {name}")
        stats[name] = path.stat()
    receipt = directory / f"surface_field_family_step{token}.receipt.json"
    if receipt.exists():
        receipt_value = json.loads(receipt.read_text())
        if not isinstance(receipt_value, dict):
            raise ValueError("checkpoint checksum receipt must be an object")
        rows = receipt_value.get("artifacts", [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("checkpoint checksum inventory must contain objects")
        for name in names:
            matches = [row for row in rows if row.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"checksum inventory missing/duplicated: {name}")
            row = matches[0]
            if row.get("size_bytes") != stats[name].st_size:
                raise ValueError(f"checkpoint size differs: {name}")
            if verify_hashes and sha256(directory / name) != row.get("sha256"):
                raise ValueError(f"checkpoint checksum differs: {name}")
    for name, before in stats.items():
        after = (directory / name).stat()
        if any(getattr(before, key) != getattr(after, key)
               for key in ("st_size", "st_mtime_ns", "st_ino", "st_dev")):
            raise ValueError(f"checkpoint changed during validation: {name}")
    return {"root": str(Path(root).resolve()), "step": step,
            "marker_present": marker_path.exists(), "checksum_receipt_present": receipt.exists(),
            "files": names}


def latest(root, ema_rates, *, require_marker=True, verify_hashes=True, explicit_step=None):
    steps = candidates(root) if explicit_step is None else [explicit_step]
    for step in steps:
        try:
            return family(root, step, ema_rates, require_marker=require_marker, verify_hashes=verify_hashes)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[ICON3D-CHECKPOINT] unusable family step={step}: {exc}", flush=True)
            if explicit_step is not None:
                raise
    return None


def quarantine_uncommitted(root, selected_step, attempt_dir):
    """Only move new-run files newer than the selected committed family.

    Called under this run's exclusive writer lock. External source files are
    never passed here. Nothing is deleted; moved files remain in the attempt.
    """
    directory = Path(root) / "ckpts"
    moved = []
    if not directory.exists():
        return moved
    destination = Path(attempt_dir) / "uncommitted-checkpoints"
    for path in sorted(directory.iterdir()):
        match = STEP_RE.search(path.name)
        if match and int(match.group(1)) > selected_step:
            destination.mkdir(exist_ok=True)
            shutil.move(str(path), str(destination / path.name))
            moved.append(path.name)
    if moved:
        print(f"[ICON3D-CHECKPOINT] retained interrupted artifacts at {destination}: {moved}", flush=True)
    return moved
