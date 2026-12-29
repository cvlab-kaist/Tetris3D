"""Authenticated metric-depth metadata for the isolated successor."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any, Mapping

import numpy as np

from .record_index import (
    PinnedRecordIndexError,
    load_pinned_record_index,
)


SOURCE_HEIGHT = 768
SOURCE_WIDTH = 768
DEPTH_EVIDENCE_SCHEMA = "pixal3d-amodal-depth-evidence-v1"
DEPTH_EVIDENCE_ROOT_SCHEMA = "pixal3d-amodal-depth-evidence-root-v2"


class DepthEvidenceError(RuntimeError):
    """Raised when an EXR or its immutable sidecar no longer matches."""


def safe_relative_path(value: str | PurePosixPath) -> PurePosixPath:
    """Return one canonical, root-relative POSIX path."""
    text = str(value)
    path = PurePosixPath(text)
    if (
        not text
        or "\\" in text
        or "\0" in text
        or path.is_absolute()
        or path.as_posix() != text
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise DepthEvidenceError(f"unsafe relative path: {text!r}")
    return path


def evidence_relative_path(source_relative: str | PurePosixPath) -> PurePosixPath:
    """Mirror ``a/depth_0000.exr`` as one JSON evidence file."""
    source = safe_relative_path(source_relative)
    return PurePosixPath(source.as_posix() + ".depth_evidence.json")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_fp32_sha256(depth: np.ndarray) -> str:
    """Hash a portable little-endian, contiguous FP32 depth payload."""
    value = np.asarray(depth)
    if value.shape != (SOURCE_HEIGHT, SOURCE_WIDTH) or value.dtype != np.float32:
        raise DepthEvidenceError(
            f"decoded depth contract differs: {value.dtype} {value.shape}"
        )
    canonical = np.ascontiguousarray(value.astype("<f4", copy=False))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def read_planar_depth(path: str | Path) -> np.ndarray:
    """Decode either established 3D-FRONT RGB or COMOB Y depth encoding."""
    try:
        import OpenEXR
    except ImportError as exc:
        raise DepthEvidenceError("OpenEXR is required for metric depth") from exc
    source_path = Path(path)
    with OpenEXR.File(str(source_path)) as source:
        channels = source.channels()
        if set(channels) == {"RGB"}:
            rgb = np.asarray(channels["RGB"].pixels)
            if (
                rgb.shape != (SOURCE_HEIGHT, SOURCE_WIDTH, 3)
                or rgb.dtype != np.float32
                or not np.array_equal(rgb[..., 0], rgb[..., 1])
                or not np.array_equal(rgb[..., 0], rgb[..., 2])
            ):
                raise DepthEvidenceError(
                    f"depth RGB payload differs: {source_path}"
                )
            depth = rgb[..., 0]
        elif set(channels) == {"Y"}:
            depth = np.asarray(channels["Y"].pixels)
        else:
            raise DepthEvidenceError(
                "depth EXR channel contract differs: "
                f"{source_path}: {sorted(channels)}"
            )
    if depth.shape != (SOURCE_HEIGHT, SOURCE_WIDTH) or depth.dtype != np.float32:
        raise DepthEvidenceError(
            f"depth must be float32 768x768: {source_path} "
            f"({depth.dtype}, {depth.shape})"
        )
    return np.ascontiguousarray(depth)


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True)
class DepthEvidence:
    """One EXR's encoded bytes and decoded metric-depth identity."""

    relative_path: str
    encoded_size_bytes: int
    encoded_sha256: str
    decoded_fp32_le_sha256: str
    record_sha256: str

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": DEPTH_EVIDENCE_SCHEMA,
            "relative_path": self.relative_path,
            "encoded_size_bytes": self.encoded_size_bytes,
            "encoded_sha256": self.encoded_sha256,
            "decoded_dtype": "float32-le",
            "decoded_shape": [SOURCE_HEIGHT, SOURCE_WIDTH],
            "decoded_fp32_le_sha256": self.decoded_fp32_le_sha256,
            "record_sha256": self.record_sha256,
        }


def _record_without_sha(
    *,
    relative_path: str,
    encoded_size_bytes: int,
    encoded_sha256: str,
    decoded_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": DEPTH_EVIDENCE_SCHEMA,
        "relative_path": relative_path,
        "encoded_size_bytes": int(encoded_size_bytes),
        "encoded_sha256": encoded_sha256,
        "decoded_dtype": "float32-le",
        "decoded_shape": [SOURCE_HEIGHT, SOURCE_WIDTH],
        "decoded_fp32_le_sha256": decoded_sha256,
    }


def load_depth_evidence(path: str | Path) -> DepthEvidence:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DepthEvidenceError(f"depth evidence cannot decode: {source}") from exc
    if not isinstance(value, dict):
        raise DepthEvidenceError("depth evidence root must be an object")
    expected_keys = {
        "schema_version",
        "relative_path",
        "encoded_size_bytes",
        "encoded_sha256",
        "decoded_dtype",
        "decoded_shape",
        "decoded_fp32_le_sha256",
        "record_sha256",
    }
    if set(value) != expected_keys or value.get("schema_version") != DEPTH_EVIDENCE_SCHEMA:
        raise DepthEvidenceError(f"depth evidence schema differs: {source}")
    relative = safe_relative_path(value["relative_path"]).as_posix()
    size = value["encoded_size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise DepthEvidenceError("encoded_size_bytes must be positive")
    for name in ("encoded_sha256", "decoded_fp32_le_sha256", "record_sha256"):
        digest = value[name]
        if not isinstance(digest, str) or len(digest) != 64:
            raise DepthEvidenceError(f"{name} is not SHA-256")
        try:
            bytes.fromhex(digest)
        except ValueError as exc:
            raise DepthEvidenceError(f"{name} is not hexadecimal") from exc
    if value["decoded_dtype"] != "float32-le" or value["decoded_shape"] != [
        SOURCE_HEIGHT,
        SOURCE_WIDTH,
    ]:
        raise DepthEvidenceError("decoded depth ABI differs")
    unsigned = dict(value)
    observed_record_sha = unsigned.pop("record_sha256")
    if hashlib.sha256(_canonical_json(unsigned)).hexdigest() != observed_record_sha:
        raise DepthEvidenceError(f"depth evidence record hash differs: {source}")
    return DepthEvidence(
        relative_path=relative,
        encoded_size_bytes=size,
        encoded_sha256=value["encoded_sha256"],
        decoded_fp32_le_sha256=value["decoded_fp32_le_sha256"],
        record_sha256=observed_record_sha,
    )


def build_depth_evidence(
    source_path: str | Path,
    output_path: str | Path,
    *,
    relative_path: str,
) -> DepthEvidence:
    """Decode, hash, and atomically publish one immutable evidence record."""
    relative = safe_relative_path(relative_path).as_posix()
    source = Path(source_path).resolve(strict=True)
    encoded_size = source.stat().st_size
    encoded_sha = file_sha256(source)
    depth = read_planar_depth(source)
    decoded_sha = decoded_fp32_sha256(depth)
    unsigned = _record_without_sha(
        relative_path=relative,
        encoded_size_bytes=encoded_size,
        encoded_sha256=encoded_sha,
        decoded_sha256=decoded_sha,
    )
    record_sha = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    evidence = DepthEvidence(
        relative_path=relative,
        encoded_size_bytes=encoded_size,
        encoded_sha256=encoded_sha,
        decoded_fp32_le_sha256=decoded_sha,
        record_sha256=record_sha,
    )
    payload = _canonical_json(evidence.payload())
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    return evidence


class DepthEvidenceStore:
    """Read-only verifier used by DataLoader workers on demanded EXRs only."""

    def __init__(
        self,
        *,
        raw_root: str | Path,
        evidence_root: str | Path,
        expected_manifest_sha256: str,
    ) -> None:
        self.raw_root = Path(raw_root).expanduser().resolve(strict=True)
        self.evidence_root = Path(evidence_root).expanduser().resolve(strict=True)
        manifest_path = self.evidence_root / "manifest.json"
        manifest_payload = manifest_path.read_bytes()
        if hashlib.sha256(manifest_payload).hexdigest() != expected_manifest_sha256:
            raise DepthEvidenceError("depth evidence root manifest SHA differs")
        try:
            manifest = json.loads(manifest_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DepthEvidenceError("depth evidence root manifest cannot decode") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != DEPTH_EVIDENCE_ROOT_SCHEMA
            or manifest.get("complete") is not True
        ):
            raise DepthEvidenceError("depth evidence root is not a complete V2 build")
        manifest_raw_root = Path(str(manifest.get("raw_root", ""))).resolve()
        if manifest_raw_root != self.raw_root:
            raise DepthEvidenceError(
                "depth evidence was built for another resolved raw root"
            )
        try:
            self.record_index = load_pinned_record_index(
                self.evidence_root,
                manifest,
            )
        except PinnedRecordIndexError as exc:
            raise DepthEvidenceError(str(exc)) from exc
        self.manifest_sha256 = expected_manifest_sha256

    def read(self, source_path: str | Path) -> np.ndarray:
        """Verify both encoded and decoded identities before returning depth."""
        source = Path(source_path).resolve(strict=True)
        try:
            relative = source.relative_to(self.raw_root).as_posix()
        except ValueError as exc:
            raise DepthEvidenceError("depth source escaped the bound raw root") from exc
        evidence_path = self.evidence_root / evidence_relative_path(relative)
        try:
            self.record_index.verify_file(relative, evidence_path)
        except PinnedRecordIndexError as exc:
            raise DepthEvidenceError(str(exc)) from exc
        evidence = load_depth_evidence(evidence_path)
        if evidence.relative_path != relative:
            raise DepthEvidenceError("depth evidence relative path differs")
        if source.stat().st_size != evidence.encoded_size_bytes:
            raise DepthEvidenceError(f"depth encoded size differs: {relative}")
        if file_sha256(source) != evidence.encoded_sha256:
            raise DepthEvidenceError(f"depth encoded SHA differs: {relative}")
        depth = read_planar_depth(source)
        if decoded_fp32_sha256(depth) != evidence.decoded_fp32_le_sha256:
            raise DepthEvidenceError(f"depth decoded FP32 SHA differs: {relative}")
        return depth


__all__ = [
    "DEPTH_EVIDENCE_ROOT_SCHEMA",
    "DEPTH_EVIDENCE_SCHEMA",
    "DepthEvidence",
    "DepthEvidenceError",
    "DepthEvidenceStore",
    "build_depth_evidence",
    "decoded_fp32_sha256",
    "evidence_relative_path",
    "file_sha256",
    "load_depth_evidence",
    "read_planar_depth",
    "safe_relative_path",
]
