"""Uniform, direct-index composition of independent CoMoB SS corpora.

Each corpus keeps its own render root, Stage-2 root, pair index, and relation
SQLite.  This is important for SquashFS deployments: root-level manifests from
different images must never be overlaid or rewritten into one synthetic root.
The wrapper only concatenates the child logical sample spaces, so the normal
``ResumableSampler`` gives every sample exactly one slot without corpus weights.
"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from torch.utils.data import Dataset

from .comob_stage2_ss import (
    COMOB_INPUT_VARIANT_RECIPES,
    ComobStage2ExactDepthSparseStructureDataset,
    ComobStage2SSReadError,
    ComobTwoStageExactDepthSparseStructureDataset,
    _log_comob_read_event,
)


MULTICORPUS_RESUME_SCHEMA = "comob-multicorpus-exact-depth-resume-v1"
MULTICORPUS_DESCRIPTOR_SCHEMA = "pixal3d-comob-multicorpus-descriptor-v1"
UNIFORM_SAMPLE_POLICY = "uniform-logical-sample-concatenation-v1"
_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class ComobMultiCorpusDatasetError(RuntimeError):
    """Raised when a multi-corpus descriptor or child contract is invalid."""


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_path(base: Path, value: object, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ComobMultiCorpusDatasetError(f"{label} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    if path.is_symlink():
        raise ComobMultiCorpusDatasetError(f"{label} cannot be a symlink")
    try:
        return path.resolve(strict=True)
    except OSError as exc:
        raise ComobMultiCorpusDatasetError(
            f"{label} is unavailable: {path}"
        ) from exc


@dataclass(frozen=True)
class _CorpusRuntimeSpec:
    name: str
    stage2_root: Path
    raw_root: Path
    pair_index_path: Path
    relation_index_path: Path
    artifact_run_roots: Mapping[str, Path] | None = None
    distance2_arithmetic_compatibility: bool = False
    artifact_roots: Mapping[str, Path] | None = None
    surface_field_root: Path | None = None

    @classmethod
    def from_mapping(
        cls, base_root: Path, value: Mapping[str, Any], *, index: int
    ) -> "_CorpusRuntimeSpec":
        required = {
            "name",
            "stage2_root",
            "raw_root",
            "pair_index_path",
            "simulation_relation_index_path",
        }
        optional = {
            "artifact_run_roots", "distance2_arithmetic_compatibility",
            "artifact_roots", "surface_field_root",
        }
        if not required.issubset(value) or not set(value).issubset(
            required | optional
        ):
            raise ComobMultiCorpusDatasetError(
                f"corpus[{index}] keys must be exactly "
                f"{sorted(required)} plus optional {sorted(optional)}"
            )
        arithmetic_compatibility = value.get(
            "distance2_arithmetic_compatibility", False
        )
        if not isinstance(arithmetic_compatibility, bool):
            raise ComobMultiCorpusDatasetError(
                f"corpus[{index}].distance2_arithmetic_compatibility must be bool"
            )
        name = value.get("name")
        if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
            raise ComobMultiCorpusDatasetError(
                f"corpus[{index}].name must match {_NAME_PATTERN.pattern}"
            )
        stage2_root = _resolve_path(
            base_root, value["stage2_root"], label=f"corpus[{name}].stage2_root"
        )
        raw_root = _resolve_path(
            base_root, value["raw_root"], label=f"corpus[{name}].raw_root"
        )
        if not stage2_root.is_dir() or not raw_root.is_dir():
            raise ComobMultiCorpusDatasetError(
                f"corpus[{name}] Stage-2/raw roots must be directories"
            )

        pair_value = value["pair_index_path"]
        if not isinstance(pair_value, str) or not pair_value:
            raise ComobMultiCorpusDatasetError(
                f"corpus[{name}].pair_index_path must be non-empty"
            )
        pair_path = Path(pair_value).expanduser()
        if not pair_path.is_absolute():
            pair_path = stage2_root / pair_path
        pair_index = _resolve_path(
            stage2_root,
            str(pair_path),
            label=f"corpus[{name}].pair_index_path",
        )
        relation_value = value["simulation_relation_index_path"]
        if not isinstance(relation_value, str) or not relation_value:
            raise ComobMultiCorpusDatasetError(
                f"corpus[{name}].simulation_relation_index_path must be non-empty"
            )
        relation_path = Path(relation_value).expanduser()
        if not relation_path.is_absolute():
            relation_path = stage2_root / relation_path
        relation_index = _resolve_path(
            stage2_root,
            str(relation_path),
            label=f"corpus[{name}].simulation_relation_index_path",
        )
        if not pair_index.is_file() or not relation_index.is_file():
            raise ComobMultiCorpusDatasetError(
                f"corpus[{name}] pair index/relation index must be files"
            )
        artifact_run_roots_raw = value.get("artifact_run_roots")
        artifact_run_roots = None
        if artifact_run_roots_raw is not None:
            expected_families = {
                "r16",
                "shape_slat",
                "ss_voxel",
                "ss_latent",
                "exact_depth",
            }
            if (
                not isinstance(artifact_run_roots_raw, Mapping)
                or set(artifact_run_roots_raw) != expected_families
            ):
                raise ComobMultiCorpusDatasetError(
                    f"corpus[{name}].artifact_run_roots must contain exactly "
                    f"{sorted(expected_families)}"
                )
            artifact_run_roots = {
                family: _resolve_path(
                    base_root,
                    raw_path,
                    label=(
                        f"corpus[{name}].artifact_run_roots[{family}]"
                    ),
                )
                for family, raw_path in artifact_run_roots_raw.items()
            }
            if any(not path.is_dir() for path in artifact_run_roots.values()):
                raise ComobMultiCorpusDatasetError(
                    f"corpus[{name}] artifact run roots must be directories"
                )
        artifact_roots = None
        if "artifact_roots" in value:
            if not isinstance(value["artifact_roots"], Mapping):
                raise ComobMultiCorpusDatasetError("artifact_roots must be a mapping")
            artifact_roots = {
                family: _resolve_path(stage2_root, path, label=f"artifact[{family}]")
                for family, path in value["artifact_roots"].items()
            }
        surface_field_root = None
        if "surface_field_root" in value:
            surface_field_root = _resolve_path(
                stage2_root, value["surface_field_root"], label="surface_field_root"
            )
        return cls(
            name=name,
            stage2_root=stage2_root,
            raw_root=raw_root,
            pair_index_path=pair_index,
            relation_index_path=relation_index,
            artifact_run_roots=artifact_run_roots,
            distance2_arithmetic_compatibility=arithmetic_compatibility,
            artifact_roots=artifact_roots,
            surface_field_root=surface_field_root,
        )


class _CombinedRelationStatistics:
    """Aggregate child SQLite statistics without owning lookup state."""

    def __init__(self, children: Sequence[Dataset], names: Sequence[str]) -> None:
        entries = []
        for name, child in zip(names, children):
            relation_index = getattr(child, "simulation_relation_index", None)
            if relation_index is None:
                raise ComobMultiCorpusDatasetError(
                    f"corpus[{name}] lacks its required relation index"
                )
            entries.append((name, relation_index))
        self._entries = tuple(entries)
        self.identity = {
            "schema_version": "pixal3d-comob-multicorpus-relations-v1",
            "corpora": [
                {"name": name, "identity": deepcopy(index.identity)}
                for name, index in self._entries
            ],
        }

    def relation_type_statistics(self) -> dict[str, Any]:
        names = ("none", "onto", "contact", "contain", "lean")
        counts = {name: 0 for name in names}
        per_corpus = {}
        for corpus_name, relation_index in self._entries:
            statistics = relation_index.relation_type_statistics()
            per_corpus[corpus_name] = deepcopy(statistics)
            for name in names:
                counts[name] += int(statistics["counts"][name])
        total = sum(counts.values())
        return {
            "relation_row_count": total,
            "counts": counts,
            "fractions": {
                name: (float(count) / total if total else 0.0)
                for name, count in counts.items()
            },
            "per_corpus": per_corpus,
        }


class ComobMultiCorpusExactDepthSparseStructureDataset(Dataset):
    """Concatenate independent exact-depth CoMoB corpora without weighting.

    ``corpora`` is ordered and each child contributes exactly ``len(child)``
    logical samples.  Stage 1 therefore treats every physical pair once; Stage
    2 treats every physical pair through the same four-entry 25/25/50 variant
    cycle.  No global JSONL, join database, or corpus-wide SHA scan is built.
    """

    dataset_name = "comob-multicorpus-exact-depth-sparse-structure"
    requires_exact_unprefetched_resume = True
    allows_strict_native_resume_after_topology_migration = True
    stage1_child_dataset_cls = None
    stage2_child_dataset_cls = None

    def __init__(
        self,
        root: str | Path,
        *,
        corpora: Sequence[Mapping[str, Any]],
        child_args: Mapping[str, Any],
    ) -> None:
        super().__init__()
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir() or self.root.is_symlink():
            raise ComobMultiCorpusDatasetError(
                "multi-corpus base root must be a real directory"
            )
        if (
            not isinstance(corpora, Sequence)
            or isinstance(corpora, (str, bytes))
            or not corpora
        ):
            raise ComobMultiCorpusDatasetError("corpora must be a non-empty list")
        if not isinstance(child_args, Mapping):
            raise ComobMultiCorpusDatasetError("child_args must be a mapping")
        common_child_args = dict(child_args)
        input_variant_recipe = common_child_args.pop(
            "input_variant_recipe", None
        )
        if input_variant_recipe not in {
            "stage1_complete",
            "stage2_25_25_50",
        }:
            raise ComobMultiCorpusDatasetError(
                "child_args.input_variant_recipe must be stage1_complete or "
                "stage2_25_25_50"
            )
        forbidden = {
            "root",
            "pair_index_path",
            "raw_root_override",
            "expected_manifest_sha256",
            "exact_depth_root",
            "expected_exact_depth_manifest_sha256",
            "simulation_relation_index_path",
            "expected_simulation_relation_index_sha256",
            "artifact_run_roots",
            "artifact_roots",
        }
        overlap = forbidden.intersection(common_child_args)
        if overlap:
            raise ComobMultiCorpusDatasetError(
                f"child_args contains corpus-specific fields: {sorted(overlap)}"
            )

        specs = []
        for index, value in enumerate(corpora):
            if not isinstance(value, Mapping):
                raise ComobMultiCorpusDatasetError(
                    f"corpus[{index}] must be a mapping"
                )
            specs.append(_CorpusRuntimeSpec.from_mapping(self.root, value, index=index))
        names = [spec.name for spec in specs]
        if len(names) != len(set(names)):
            raise ComobMultiCorpusDatasetError("corpus names must be unique")

        children = []
        cumulative_ends = []
        total = 0
        try:
            for spec in specs:
                child_kwargs = {
                    **common_child_args,
                    "pair_index_path": spec.pair_index_path,
                    "raw_root_override": spec.raw_root,
                    "simulation_relation_index_path": spec.relation_index_path,
                    "expected_simulation_relation_index_sha256": None,
                }
                if spec.artifact_run_roots is not None:
                    child_kwargs["artifact_run_roots"] = {
                        family: str(path)
                        for family, path in spec.artifact_run_roots.items()
                    }
                if spec.artifact_roots is not None:
                    child_kwargs["artifact_roots"] = {
                        family: str(path)
                        for family, path in spec.artifact_roots.items()
                    }
                if input_variant_recipe == "stage1_complete":
                    child_cls = (
                        self.stage1_child_dataset_cls
                        or ComobStage2ExactDepthSparseStructureDataset
                    )
                    child = child_cls(
                        spec.stage2_root,
                        **child_kwargs,
                    )
                else:
                    child_cls = (
                        self.stage2_child_dataset_cls
                        or ComobTwoStageExactDepthSparseStructureDataset
                    )
                    child = child_cls(
                        spec.stage2_root,
                        input_variant_recipe=input_variant_recipe,
                        **child_kwargs,
                    )
                child_length = len(child)
                if child_length <= 0:
                    raise ComobMultiCorpusDatasetError(
                        f"corpus[{spec.name}] contains no logical samples"
                    )
                total += child_length
                children.append(child)
                cumulative_ends.append(total)
        except Exception:
            for child in children:
                close = getattr(child, "close", None)
                if callable(close):
                    close()
            raise

        exact_specs = [
            getattr(child, "exact_depth_floor_spec", None) for child in children
        ]
        if not exact_specs or any(value != exact_specs[0] for value in exact_specs):
            raise ComobMultiCorpusDatasetError(
                "all corpora must use the same exact-depth/floor specification"
            )
        self.corpus_specs = tuple(specs)
        self.children = tuple(children)
        self._cumulative_ends = tuple(cumulative_ends)
        self._logical_sample_count = total
        physical_counts = tuple(
            int(getattr(child, "_physical_pair_count", len(child)))
            for child in children
        )
        self._physical_pair_count = sum(physical_counts)
        self.exact_depth_floor_spec = exact_specs[0]
        self.input_variant_recipe = input_variant_recipe
        self.simulation_relation_index = _CombinedRelationStatistics(
            self.children, names
        )
        child_headers = [getattr(child, "header", None) for child in children]
        child_dino_identities = [
            None if not isinstance(header, Mapping) else header.get("dino_identity")
            for header in child_headers
        ]
        expected_dino_identity = common_child_args.get(
            "online_dino_runtime_identity"
        )
        if (
            not isinstance(expected_dino_identity, Mapping)
            or any(
                not isinstance(identity, Mapping)
                or dict(identity) != dict(expected_dino_identity)
                for identity in child_dino_identities
            )
        ):
            raise ComobMultiCorpusDatasetError(
                "all corpus DINO identities must equal the common runtime receipt"
            )
        child_dino_run_identities = [
            None
            if not isinstance(header, Mapping)
            else header.get("dino_run_identity_sha256")
            for header in child_headers
        ]
        if len(set(child_dino_run_identities)) != 1:
            raise ComobMultiCorpusDatasetError(
                "corpus cached-DINO run identities differ"
            )
        self.header = {
            "schema_version": MULTICORPUS_DESCRIPTOR_SCHEMA,
            "sampling_policy": UNIFORM_SAMPLE_POLICY,
            "corpus_count": len(self.children),
            "physical_pair_count": self._physical_pair_count,
            "logical_sample_count": self._logical_sample_count,
            "dino_identity": deepcopy(dict(expected_dino_identity)),
        }
        if child_dino_run_identities[0] is not None:
            self.header["dino_run_identity_sha256"] = (
                child_dino_run_identities[0]
            )
        self._corpus_identity_rows = tuple(
            {
                "name": spec.name,
                "stage2_root": str(spec.stage2_root),
                "raw_root": str(spec.raw_root),
                "pair_index_path": str(spec.pair_index_path),
                "relation_index_path": str(spec.relation_index_path),
                **(
                    {}
                    if spec.artifact_run_roots is None
                    else {"artifact_run_roots": {
                        family: str(path)
                        for family, path in sorted(
                            spec.artifact_run_roots.items()
                        )
                    }}
                ),
                "physical_pair_count": physical_count,
                "logical_sample_count": len(child),
                "dataset_identity": deepcopy(child.resume_identity),
            }
            for spec, child, physical_count in zip(
                specs, children, physical_counts
            )
        )

    def __len__(self) -> int:
        return self._logical_sample_count

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        child_index = bisect_right(self._cumulative_ends, index)
        start = 0 if child_index == 0 else self._cumulative_ends[child_index - 1]
        return child_index, index - start

    def _tag_sample(self, sample: dict[str, Any], child_index: int) -> dict[str, Any]:
        corpus_name = self.corpus_specs[child_index].name
        result = dict(sample)
        original_key = str(result.get("pair_key", ""))
        physical_key = str(result.get("physical_pair_key", ""))
        tagged_key = f"{corpus_name}\x1f{original_key}"
        result["pair_key"] = tagged_key
        result["physical_pair_key"] = f"{corpus_name}\x1f{physical_key}"
        result["corpus_name"] = corpus_name
        result["_dataset_name"] = f"{self.dataset_name}/{corpus_name}"
        result["_sha256"] = hashlib.sha256(tagged_key.encode("utf-8")).hexdigest()
        debug = result.get("_comob_stage2_debug")
        if isinstance(debug, Mapping):
            result["_comob_stage2_debug"] = {
                **dict(debug),
                "corpus_name": corpus_name,
            }
        return result

    def __getitem__(self, index: int) -> dict[str, Any]:
        child_index, child_offset = self._locate(index)
        child = self.children[child_index]
        period = len(COMOB_INPUT_VARIANT_RECIPES[self.input_variant_recipe])
        max_candidates = min(8, len(child) // period)
        last_error = None
        for candidate in range(max_candidates):
            replacement_offset = (child_offset + candidate * period) % len(child)
            try:
                sample = child[replacement_offset]
            except ComobStage2SSReadError as exc:
                last_error = exc
                _log_comob_read_event(
                    "SAMPLE-SKIP",
                    corpus=self.corpus_specs[child_index].name,
                    requested_index=index,
                    child_index=replacement_offset,
                    candidate=candidate + 1,
                    max_candidates=max_candidates,
                    error=str(exc),
                )
                continue
            if candidate:
                _log_comob_read_event(
                    "SAMPLE-REPLACED",
                    corpus=self.corpus_specs[child_index].name,
                    requested_index=index,
                    requested_child_index=child_offset,
                    replacement_child_index=replacement_offset,
                    replacement_pair_key=sample.get("pair_key"),
                )
            return self._tag_sample(sample, child_index)
        raise ComobMultiCorpusDatasetError(
            f"no readable replacement among {max_candidates} pairs: "
            f"corpus={self.corpus_specs[child_index].name} index={index}; "
            f"last_error={last_error}"
        ) from last_error

    def debug_sample(self, index: int) -> dict[str, Any]:
        child_index, child_offset = self._locate(index)
        return self._tag_sample(
            self.children[child_index].debug_sample(child_offset), child_index
        )

    def variant_at(self, index: int) -> str:
        child_index, child_offset = self._locate(index)
        variant_at = getattr(self.children[child_index], "variant_at", None)
        if callable(variant_at):
            return str(variant_at(child_offset))
        return "complete"

    @property
    def resume_identity(self) -> dict[str, Any]:
        return {
            "version": MULTICORPUS_RESUME_SCHEMA,
            "sampling_policy": UNIFORM_SAMPLE_POLICY,
            "input_variant_recipe": self.input_variant_recipe,
            "corpora": deepcopy(list(self._corpus_identity_rows)),
            "physical_pair_count": self._physical_pair_count,
            "logical_sample_count": self._logical_sample_count,
        }

    def validate_dataset_extension_resume(
        self,
        saved_dataset_identity: object,
        current_dataset_identity: object,
    ) -> dict[str, Any]:
        """Validate a one-time single/subset-corpus sampler reset.

        Model/EMA/optimizer state may continue, but the old permutation cannot
        be interpreted after the sample space changes.  This method proves
        that every old corpus is byte-identical to a named child before the
        trainer is allowed to reset only the sampler cursor.
        """
        current = self.resume_identity
        if current_dataset_identity != current:
            raise ComobMultiCorpusDatasetError(
                "current sampler identity does not match the active dataset"
            )
        current_rows = {
            row["name"]: row for row in current["corpora"]
        }
        children_by_name = {
            spec.name: child
            for spec, child in zip(self.corpus_specs, self.children)
        }

        def dataset_identity_matches(
            name: str, saved_identity: object, current_identity: object
        ) -> bool:
            if saved_identity == current_identity:
                return True
            compatibility = getattr(
                children_by_name[name],
                "validate_sampler_resume_identity_compatibility",
                None,
            )
            return bool(
                callable(compatibility)
                and compatibility(saved_identity, current_identity)
            )

        def corpus_row_matches(
            saved_row: Mapping[str, Any], current_row: Mapping[str, Any]
        ) -> bool:
            saved_without_identity = {
                key: value
                for key, value in saved_row.items()
                if key != "dataset_identity"
            }
            current_without_identity = {
                key: value
                for key, value in current_row.items()
                if key != "dataset_identity"
            }
            name = str(saved_row.get("name", ""))
            return (
                saved_without_identity == current_without_identity
                and name in children_by_name
                and dataset_identity_matches(
                    name,
                    saved_row.get("dataset_identity"),
                    current_row.get("dataset_identity"),
                )
            )
        if not isinstance(saved_dataset_identity, Mapping):
            raise ComobMultiCorpusDatasetError(
                "saved dataset identity is not a mapping"
            )

        same_family = saved_dataset_identity.get("version") == current.get("version")
        if same_family:
            variable = {"corpora", "physical_pair_count", "logical_sample_count"}
            if (
                {k: v for k, v in saved_dataset_identity.items() if k not in variable}
                != {k: v for k, v in current.items() if k not in variable}
            ):
                raise ComobMultiCorpusDatasetError(
                    "dataset-extension resume changed dataset family semantics"
                )
        if saved_dataset_identity.get("version") == MULTICORPUS_RESUME_SCHEMA or same_family:
            saved_rows = saved_dataset_identity.get("corpora")
            if (
                saved_dataset_identity.get("sampling_policy")
                != UNIFORM_SAMPLE_POLICY
                or saved_dataset_identity.get("input_variant_recipe")
                != self.input_variant_recipe
                or not isinstance(saved_rows, list)
                or not saved_rows
            ):
                raise ComobMultiCorpusDatasetError(
                    "saved multi-corpus identity contract differs"
                )
            matched_names = []
            saved_physical_count = 0
            saved_logical_count = 0
            for row in saved_rows:
                if not isinstance(row, Mapping) or not isinstance(
                    row.get("name"), str
                ):
                    raise ComobMultiCorpusDatasetError(
                        "saved multi-corpus row is malformed"
                    )
                current_row = current_rows.get(str(row["name"]))
                if current_row is None or not corpus_row_matches(
                    row, current_row
                ):
                    raise ComobMultiCorpusDatasetError(
                        f"existing corpus changed during extension: {row['name']}"
                    )
                matched_names.append(str(row["name"]))
                saved_physical_count += int(row["physical_pair_count"])
                saved_logical_count += int(row["logical_sample_count"])
            if len(matched_names) != len(set(matched_names)):
                raise ComobMultiCorpusDatasetError(
                    "saved multi-corpus identity duplicates a corpus"
                )
            if (
                saved_dataset_identity.get("physical_pair_count")
                != saved_physical_count
                or saved_dataset_identity.get("logical_sample_count")
                != saved_logical_count
            ):
                raise ComobMultiCorpusDatasetError(
                    "saved multi-corpus summary counts differ from its rows"
                )
        else:
            matches = [
                row["name"]
                for row in current["corpora"]
                if dataset_identity_matches(
                    row["name"],
                    saved_dataset_identity,
                    row["dataset_identity"],
                )
            ]
            if len(matches) != 1:
                raise ComobMultiCorpusDatasetError(
                    "saved single-corpus identity is not exactly one active child"
                )
            matched_names = matches

        added_names = [name for name in current_rows if name not in matched_names]
        if not added_names:
            raise ComobMultiCorpusDatasetError(
                "dataset-extension resume requires at least one added corpus"
            )
        return {
            "schema_version": "pixal3d-dataset-extension-resume-receipt-v1",
            "sampling_policy": UNIFORM_SAMPLE_POLICY,
            "preserved_corpora": matched_names,
            "added_corpora": added_names,
            "saved_dataset_identity_sha256": _canonical_sha256(
                saved_dataset_identity
            ),
            "current_dataset_identity_sha256": _canonical_sha256(current),
            "sampler_action": "reset-epoch-and-cursor",
            "training_state_action": "restore-all-non-sampler-state",
        }

    def close(self) -> None:
        for child in self.children:
            close = getattr(child, "close", None)
            if callable(close):
                close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "ComobMultiCorpusDatasetError",
    "ComobMultiCorpusExactDepthSparseStructureDataset",
    "MULTICORPUS_DESCRIPTOR_SCHEMA",
    "MULTICORPUS_RESUME_SCHEMA",
    "UNIFORM_SAMPLE_POLICY",
]
