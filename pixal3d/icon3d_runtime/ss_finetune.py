"""Opt-in native SS finetuning; no changes to the ordinary SS/SLat paths.

Logical repeats reuse the original loader, including its read recovery. The
trainer restores learning state, applies the requested fixed LR, and performs
synchronous checkpoint transactions so live Adam tensors cannot race a save.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
import os
from pathlib import Path
from typing import Any


WEIGHTED_POLICY = "icon3d-logical-corpus-repeat-v1"
DATASET_PREFIX = "Icon3DWeighted"
TRAINER_PREFIX = "Icon3DRemoteFinetune"


def validate_repeats(repeats: Mapping[str, int], names: Sequence[str]) -> dict[str, int]:
    """Resolve exact child names; never guess FRONT/FUTURE or shard aliases."""
    if not isinstance(repeats, Mapping) or not repeats:
        raise ValueError("ss_finetune.corpus_repeats must be a non-empty mapping")
    unknown = set(repeats).difference(names)
    if unknown:
        raise ValueError(f"repeat targets are absent from the descriptor: {sorted(unknown)}")
    for name, value in repeats.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"corpus repeat must be a positive integer: {name}")
    return {name: repeats.get(name, 1) for name in names}


def configure_finetune(config: dict[str, Any], settings: Mapping[str, Any]) -> None:
    """Add only the explicitly requested native-finetune execution adapters."""
    spec = settings["ss_finetune"]
    if settings["mode"] != "ss-resume" or not isinstance(spec, Mapping):
        raise ValueError("ss_finetune requires ss-resume and a mapping")
    rate = spec.get("learning_rate")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("ss_finetune.learning_rate must be finite and positive")
    trainer = config["trainer"]["args"]
    if trainer.get("lr_scheduler") is not None:
        raise ValueError("fixed-LR finetune expects the reviewed parent without a scheduler")
    repeats = validate_repeats(spec.get("corpus_repeats"), [
        row["name"] for row in config["dataset"]["args"]["corpora"]
    ])
    config["dataset"]["name"] = DATASET_PREFIX + config["dataset"]["name"]
    config["dataset"]["args"]["corpus_repeats"] = repeats
    original = config["trainer"]["name"].removeprefix("Icon3DRemote")
    config["trainer"]["name"] = TRAINER_PREFIX + original
    trainer["optimizer"]["args"].update(lr=float(rate), foreach=False)
    trainer["icon3d_finetune_lr"] = float(rate)
    trainer["icon3d_finetune_resume_origin"] = "external"
    trainer["sampler_resume_policy"] = "elastic_global_cursor_v1"
    config["_icon3d_remote"]["ss_finetune"] = {
        "learning_rate": float(rate), "foreach": False,
        "corpus_repeats": repeats, "checkpoint_write": "synchronous",
        "sampler": "external-restart-own-cursor-v1",
    }


def portable_dataset_identity(value: Any, root: str | Path) -> Any:
    """Canonicalize this attempt's data-root prefix, retaining data semantics.

Minimal-index records_sha256 is a digest of metadata *including its paths*,
not a payload hash. Recompute only that known digest after root relocation.
Do not strip real content hashes, row counts, mtimes or other identity fields.
"""
    from ..utils.fixed_grid_occluded_amodal import sha256_canonical_json

    root = str(root).rstrip("/")
    if isinstance(value, str):
        if value == root or value.startswith(root + "/"):
            return "@icon3d-data" + value[len(root):]
        return value
    if isinstance(value, Mapping):
        result = {key: portable_dataset_identity(item, root) for key, item in value.items()}
        rows = value.get("ordered_pair_index_identity")
        if isinstance(rows, list) and rows and all(
            isinstance(row, Mapping) and row.get("identity_policy") == "stat-only-squashfs-v1"
            for row in rows
        ):
            schema = value.get("pair_index_schema")
            expected = sha256_canonical_json({"schema_version": schema, "ordered_shards": rows})
            if value.get("records_sha256") != expected:
                raise ValueError("minimal-index metadata digest disagrees with its identity rows")
            result["records_sha256"] = sha256_canonical_json({
                "schema_version": schema,
                "ordered_shards": result["ordered_pair_index_identity"],
            })
        return result
    if isinstance(value, (list, tuple)):
        return [portable_dataset_identity(item, root) for item in value]
    return deepcopy(value)


class LogicalCorpusRepeatMixin:
    """Repeat index blocks without copying data, children, or sample keys.

    __getitem__/debug_sample/variant_at/collate stay inherited from the original
    loader. In particular, later same-corpus read recovery remains authoritative.
    """

    def __init__(self, *args: Any, corpus_repeats: Mapping[str, int], **kwargs: Any) -> None:
        names = [row["name"] for row in kwargs["corpora"]]
        repeats = validate_repeats(corpus_repeats, names)
        super().__init__(*args, **kwargs)
        self.corpus_repeats = repeats
        self._unweighted_logical_sample_count = self._logical_sample_count
        self._repeat_child_lengths = tuple(len(child) for child in self.children)
        total, ends = 0, []
        for name, length in zip(names, self._repeat_child_lengths):
            total += repeats[name] * length
            ends.append(total)
        self._repeat_cumulative_ends = tuple(ends)
        self._logical_sample_count = total
        self.header = {
            **self.header, "sampling_policy": WEIGHTED_POLICY,
            "logical_sample_count": total,
            "unweighted_logical_sample_count": self._unweighted_logical_sample_count,
            "corpus_repeats": dict(repeats),
        }
        if os.environ.get("RANK", "0") == "0":
            print(
                f"[ICON3D-SS-SAMPLING] physical={self._physical_pair_count:,} "
                f"unweighted_logical={self._unweighted_logical_sample_count:,} "
                f"weighted_logical={total:,} children={len(self.children)} "
                f"repeats={repeats}", flush=True,
            )

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        child = bisect_right(self._repeat_cumulative_ends, index)
        start = 0 if child == 0 else self._repeat_cumulative_ends[child - 1]
        return child, (index - start) % self._repeat_child_lengths[child]

    @property
    def resume_identity(self) -> dict[str, Any]:
        identity = portable_dataset_identity(super().resume_identity, self.root)
        identity.update(
            sampling_policy=WEIGHTED_POLICY,
            corpus_repeats=dict(self.corpus_repeats),
            unweighted_logical_sample_count=self._unweighted_logical_sample_count,
            logical_sample_count=len(self),
            path_policy="attempt-data-root-relative-v1",
        )
        return identity


class SSNativeFinetuneMixin:
    """Fixed post-load LR, initial-only sampler reset, synchronous family save."""

    def __init__(self, *args: Any, icon3d_finetune_lr: float,
                 icon3d_finetune_resume_origin: str = "external", **kwargs: Any) -> None:
        if icon3d_finetune_resume_origin not in {"external", "own"}:
            raise ValueError("finetune resume origin must be external or own")
        self.icon3d_finetune_lr = float(icon3d_finetune_lr)
        self.icon3d_finetune_resume_origin = icon3d_finetune_resume_origin
        super().__init__(*args, **kwargs)

    def _prepare_data_sampler_checkpoint_load(self, misc_ckpt: dict[str, Any]) -> bool:
        self._pending_dataset_extension_resume_receipt = None
        self.dataset_extension_resume_history = deepcopy(
            misc_ckpt.get("dataset_extension_resume_history", [])
        )
        if self.icon3d_finetune_resume_origin == "external":
            if self.is_master:
                print("[ICON3D-SS-FINETUNE] first external load: restart weighted sampler only", flush=True)
            return False
        self.data_sampler.validate_state_dict_identity(misc_ckpt["data_sampler"])
        if self.is_master:
            print("[ICON3D-SS-FINETUNE] own checkpoint: restore weighted sampler cursor", flush=True)
        return True

    def load(self, load_dir: str | Path, step: int = 0) -> None:
        super().load(load_dir, step)
        if self.lr_scheduler_config is not None:
            return
        for group in self.optimizer.param_groups:
            group["lr"] = self.icon3d_finetune_lr
            group["foreach"] = False
        if self.is_master:
            print(
                f"[ICON3D-SS-FINETUNE] native step={self.step} "
                f"effective_lr={[group['lr'] for group in self.optimizer.param_groups]} "
                "foreach=False scheduler=none checkpoint_write=synchronous; moments/counters retained",
                flush=True,
            )

    def save(self, non_blocking: bool = True) -> None:
        return super().save(non_blocking=False)

    def save_coordinated(self, non_blocking: bool = True) -> None:
        return super().save_coordinated(non_blocking=False)
