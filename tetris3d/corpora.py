"""Resolve local corpus descriptors and validate all data paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

DESCRIPTOR_SCHEMA = "pixal3d-comob-multicorpus-descriptor-v1"
CORPUS_KEYS = {
    "name",
    "stage2_root",
    "raw_root",
    "pair_index_path",
    "simulation_relation_index_path",
}
OPTIONAL_CORPUS_KEYS = {"distance2_arithmetic_compatibility", "artifact_roots", "surface_field_root"}


class MultiCorpusMaterializationError(ValueError):
    """A dataset descriptor contains invalid paths or corpus settings."""


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MultiCorpusMaterializationError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise MultiCorpusMaterializationError(f"{label} must be a JSON object")
    return value


def _resolve_entry_path(
    value: object,
    *,
    base: Path,
    label: str,
    directory: bool,
) -> Path:
    if not isinstance(value, str) or not value:
        raise MultiCorpusMaterializationError(f"{label} must be non-empty")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise MultiCorpusMaterializationError(f"{label} is unavailable: {path}") from exc
    if directory != resolved.is_dir():
        kind = "directory" if directory else "regular file"
        raise MultiCorpusMaterializationError(f"{label} must be a {kind}: {resolved}")
    return resolved


def load_descriptor(
    path: Path,
    *,
    dataset_root_override: str | Path | None = None,
    descriptor: dict | None = None,
) -> tuple[Path, list[dict[str, str | bool]]]:
    value = _read_json(path, "corpus descriptor") if descriptor is None else descriptor
    if "assets" in value:
        value = {k: v for k, v in value.items() if k != "assets"}
    if set(value) != {"schema_version", "dataset_root", "corpora"}:
        raise MultiCorpusMaterializationError(
            "descriptor keys must be schema_version, dataset_root, corpora"
        )
    if value.get("schema_version") != DESCRIPTOR_SCHEMA:
        raise MultiCorpusMaterializationError("descriptor schema differs")
    dataset_root = _resolve_entry_path(
        (value.get("dataset_root") if dataset_root_override is None else str(dataset_root_override)),
        base=path.parent,
        label=("dataset_root" if dataset_root_override is None else "dataset_root_override"),
        directory=True,
    )
    raw_corpora = value.get("corpora")
    if not isinstance(raw_corpora, list) or not raw_corpora:
        raise MultiCorpusMaterializationError("descriptor corpora must be a non-empty list")
    corpora = []
    names = set()
    for index, raw in enumerate(raw_corpora):
        if (
            not isinstance(raw, Mapping)
            or not CORPUS_KEYS.issubset(raw)
            or not set(raw).issubset(CORPUS_KEYS | OPTIONAL_CORPUS_KEYS)
        ):
            raise MultiCorpusMaterializationError(
                f"corpus[{index}] keys must contain exactly "
                f"{sorted(CORPUS_KEYS)} plus optional "
                f"{sorted(OPTIONAL_CORPUS_KEYS)}; "
                "weights/probabilities are intentionally unsupported"
            )
        arithmetic_compatibility = raw.get("distance2_arithmetic_compatibility", False)
        if not isinstance(arithmetic_compatibility, bool):
            raise MultiCorpusMaterializationError(
                f"corpus[{index}].distance2_arithmetic_compatibility must be bool"
            )
        name = raw.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise MultiCorpusMaterializationError(f"corpus[{index}] name is empty or duplicated")
        names.add(name)
        stage2_root = _resolve_entry_path(
            raw.get("stage2_root"),
            base=dataset_root,
            label=f"corpus[{name}].stage2_root",
            directory=True,
        )
        raw_root = _resolve_entry_path(
            raw.get("raw_root"),
            base=dataset_root,
            label=f"corpus[{name}].raw_root",
            directory=True,
        )
        pair_value = raw.get("pair_index_path")
        pair_base = stage2_root
        pair_index = _resolve_entry_path(
            pair_value,
            base=pair_base,
            label=f"corpus[{name}].pair_index_path",
            directory=False,
        )
        relation_value = raw.get("simulation_relation_index_path")
        relation_index = _resolve_entry_path(
            relation_value,
            base=stage2_root,
            label=f"corpus[{name}].simulation_relation_index_path",
            directory=False,
        )
        extra_roots = {}
        if "artifact_roots" in raw:
            if not isinstance(raw["artifact_roots"], dict):
                raise MultiCorpusMaterializationError("artifact_roots must be a mapping")
            extra_roots["artifact_roots"] = {
                family: str(
                    _resolve_entry_path(
                        path, base=stage2_root, label=f"artifact[{family}]", directory=True
                    )
                )
                for family, path in raw["artifact_roots"].items()
            }
        if "surface_field_root" in raw:
            extra_roots["surface_field_root"] = str(
                _resolve_entry_path(
                    raw["surface_field_root"],
                    base=stage2_root,
                    label="surface_field_root",
                    directory=True,
                )
            )
        corpora.append(
            {
                "name": name,
                "stage2_root": str(stage2_root),
                "raw_root": str(raw_root),
                "pair_index_path": str(pair_index),
                "simulation_relation_index_path": str(relation_index),
                **extra_roots,
                "distance2_arithmetic_compatibility": (arithmetic_compatibility),
            }
        )
    return dataset_root, corpora
