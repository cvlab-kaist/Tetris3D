"""Training mode and same-pair fallback counts."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from .config import MODES


def proposal_rows(dataset, indices: Iterable[int], *, epoch: int):
    """Read each requested pair directly; invalid source data stays fatal."""
    for index in indices:
        if hasattr(dataset, "children"):
            child_index, local_index = dataset._locate(index)
            child = dataset.children[child_index]
            corpus = dataset.corpus_specs[child_index].name
        else:
            child, local_index, corpus = dataset, index, "single"
        child._crop_aug_epoch = epoch
        sample = child.debug_sample(local_index)
        debug = sample.pop("_interaction_crop_debug")
        yield dict(debug["audit"], logical_index=index, epoch=epoch,
                   corpus=corpus, status="accepted"), sample, debug


def summarize(rows):
    rows = list(rows)
    groups = {"all": rows}
    for variant in sorted({row["input_variant"] for row in rows}):
        groups[f"variant/{variant}"] = [r for r in rows if r["input_variant"] == variant]
    result = {}
    for name, subset in groups.items():
        requested = Counter(r["requested_mode"] for r in subset)
        effective = Counter(r["effective_mode"] for r in subset)
        reasons = Counter(r["fallback_reason"] for r in subset if r["fallback_reason"] is not None)
        result[name] = dict(samples=len(subset),
            requested_modes={m: requested[m] for m in MODES},
            effective_modes={m: effective[m] for m in MODES},
            effective_fractions={m: effective[m] / max(1, len(subset)) for m in MODES},
            fallbacks=sum(reasons.values()), fallback_reasons=dict(reasons))
    return result
