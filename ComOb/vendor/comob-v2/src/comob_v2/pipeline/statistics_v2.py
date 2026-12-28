"""Readable diagnostic statistics for a redesign tagging checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from comob_v2.contracts.errors import ContractError
from comob_v2.pipeline import composition as composition_pipeline
from comob_v2.pipeline import tagging as tagging_pipeline


TAG_ORDER = ("general_object", "stable_standing", "can_contain", "stack_provider")
CATEGORY_ORDER = ("leaning", "stacking", "containing", "piled", "touching")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(raw) for raw in path.read_bytes().splitlines()]


def _read_telemetry(root: Path, item_count: int) -> list[dict[str, Any]]:
    """Read exactly the semantic checkpoint prefix, ignoring later shards."""

    rows: list[dict[str, Any]] = []
    for path in sorted((root / "telemetry").glob("shard-*.jsonl")):
        remaining = item_count - len(rows)
        if remaining <= 0:
            break
        rows.extend(_read_rows(path)[:remaining])
    if len(rows) != item_count:
        raise ContractError("telemetry prefix is shorter than tag results")
    return rows


def _unique_geometry(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "tagged":
            continue
        surface_id = row["general_object"]["surface_equivalence_id"]
        previous = result.get(surface_id)
        if previous is None or row["item_id"].encode("utf-8") < previous["item_id"].encode("utf-8"):
            result[surface_id] = row
    return result


def _source_locator(
    task: tagging_pipeline.TagTask,
    trellis_roots: tuple[Path, ...],
    front_root: Path,
) -> str:
    if task.trellis is not None:
        candidates = [root / task.trellis.shared_suffix for root in trellis_roots]
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        member = f" :: {task.trellis.member_path}" if task.trellis.member_path else ""
        return str(path.resolve()) + member
    if task.front is not None:
        return str((front_root / task.front.room_relative_path).resolve())
    raise ContractError("statistic source task has no locator")


def _partner_qualified_containers(
    unique: dict[str, dict[str, Any]],
) -> frozenset[str]:
    """Use the exact same stable-pose/scale/clearance pre-fit as composition."""

    inventory = tuple(
        composition_pipeline.InventoryRow(
            item_id=row["item_id"],
            asset_id=row["asset_id"],
            surface_id=surface_id,
            record=row,
        )
        for surface_id, row in sorted(unique.items())
    )
    qualified, _ = composition_pipeline._container_partner_qualification(inventory)
    return frozenset(
        surface_id
        for surface_id, _, payload_count in qualified
        if payload_count == 1
    )


def _quota(capacities: dict[str, int]) -> tuple[dict[str, float], dict[str, float]]:
    if set(capacities) != set(CATEGORY_ORDER) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in capacities.values()
    ):
        raise ContractError("quota capacities are invalid")
    total = sum(capacities.values())
    if total <= 0:
        raise ContractError("category capacities are empty")
    raw = {name: capacities[name] / total for name in CATEGORY_ORDER}
    corrected = dict(raw)
    removed = 0.0
    for category in ("piled", "touching"):
        if corrected[category] > 0.20:
            removed += corrected[category] - 0.20
            corrected[category] = 0.20
    bottlenecks = ("leaning", "stacking", "containing")
    bottleneck_total = sum(capacities[name] for name in bottlenecks)
    if removed and bottleneck_total:
        for name in bottlenecks:
            corrected[name] += removed * capacities[name] / bottleneck_total
    # Apply the agreed global cap only if it is needed.  Redistribution stays
    # within the three bottleneck categories and remains transparent.
    while True:
        over = [name for name in bottlenecks if corrected[name] > 0.40 + 1e-12]
        if not over:
            break
        removed = sum(corrected[name] - 0.40 for name in over)
        for name in over:
            corrected[name] = 0.40
        receivers = [name for name in bottlenecks if name not in over]
        receiver_total = sum(capacities[name] for name in receivers)
        if not receivers or not receiver_total:
            break
        for name in receivers:
            corrected[name] += removed * capacities[name] / receiver_total
    share_sum = sum(corrected.values())
    if (
        any(not math.isfinite(value) or value < 0.0 for value in corrected.values())
        or not math.isclose(share_sum, 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ContractError(
            f"quota_conflict:corrected_share_sum={share_sum:.17g}:"
            "capped share cannot be redistributed"
        )
    return raw, corrected


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def _projected_scene_counts(shares: dict[str, float], total: int) -> dict[str, int]:
    """Round a quota projection while preserving the requested total."""

    if (
        isinstance(total, bool)
        or not isinstance(total, int)
        or total <= 0
        or set(shares) != set(CATEGORY_ORDER)
        or any(not math.isfinite(value) or value < 0.0 for value in shares.values())
        or not math.isclose(sum(shares.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ContractError("quota_conflict:projection requires finite shares summing to one")

    exact = {name: total * shares[name] for name in CATEGORY_ORDER}
    result = {name: math.floor(exact[name]) for name in CATEGORY_ORDER}
    remainder = total - sum(result.values())
    order = sorted(
        CATEGORY_ORDER,
        key=lambda name: (-(exact[name] - result[name]), CATEGORY_ORDER.index(name)),
    )
    for name in order[:remainder]:
        result[name] += 1
    if sum(result.values()) != total:
        raise ContractError("quota_conflict:projected scene count differs from requested total")
    return result


def _optional_failure_counts(
    rows: list[dict[str, Any]], telemetry: list[dict[str, Any]]
) -> Counter[tuple[str, str]]:
    """Count detector/time-budget failures separately from geometry negatives."""

    if [row.get("item_id") for row in rows] != [row.get("item_id") for row in telemetry]:
        raise ContractError("tag and telemetry item order differs")
    counts: Counter[tuple[str, str]] = Counter()
    for semantic, timing in zip(rows, telemetry, strict=True):
        failures = timing.get("optional_failures", {})
        if not isinstance(failures, dict):
            raise ContractError("optional failure telemetry is invalid")
        expected = {
            tag: reason
            for tag in TAG_ORDER[1:]
            if isinstance((reason := semantic.get(tag, {}).get("reason")), str)
            and (
                reason.startswith("stable_proxy_error")
                or reason.startswith("cavity_detector_error")
                or reason == "optional_tags_skipped_after_timeout"
            )
        }
        if semantic.get("status") != "tagged" and expected:
            raise ContractError("rejected row contains an optional tag failure")
        if failures != expected:
            raise ContractError(
                "optional failure telemetry differs from complete semantic failure map"
            )
        for tag, reason in expected.items():
            counts[(tag, reason)] += 1
    return counts


def _cyclic_slot_count(scene_count: int, slots_per_scene: tuple[int, ...]) -> int:
    cycles, remainder = divmod(scene_count, len(slots_per_scene))
    return cycles * sum(slots_per_scene) + sum(slots_per_scene[:remainder])


def _balanced_reuse(capacity: int, slots: int) -> dict[str, int | None]:
    """Ideal least-used projection for one category-role pool."""

    if capacity <= 0:
        return {
            "covered": 0,
            "maximum": None,
            "p50": None,
            "p95": None,
            "zero_use": 0,
        }
    base, upper_count = divmod(slots, capacity)
    lower_count = capacity - upper_count

    def percentile(fraction: float) -> int:
        rank = math.ceil(fraction * capacity)
        return base if rank <= lower_count else base + 1

    return {
        "covered": min(capacity, slots),
        "maximum": base + int(upper_count > 0),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "zero_use": max(0, capacity - slots),
    }


def _select_examples(
    rows: Iterable[dict[str, Any]],
    predicate,
    count: int = 10,
) -> list[dict[str, Any]]:
    candidates = sorted(
        (row for row in rows if row.get("status") == "tagged" and predicate(row)),
        key=lambda row: (row["partition"], row["item_id"]),
    )
    if len(candidates) <= count:
        return candidates
    # Evenly cover the sorted pool rather than showing ten neighboring rows.
    indices = [round(index * (len(candidates) - 1) / (count - 1)) for index in range(count)]
    return [candidates[index] for index in indices]


def write_report(
    *,
    tag_results: Path,
    output_root: Path,
    report_path: Path,
    tasks: tuple[tagging_pipeline.TagTask, ...],
    trellis_roots: tuple[Path, ...],
    front_root: Path,
) -> dict[str, Any]:
    rows = _read_rows(tag_results)
    if not rows:
        raise ContractError("tag results are empty")
    telemetry = _read_telemetry(output_root, len(rows))
    task_map = {task.item_id: task for task in tasks}
    if len(rows) != len(telemetry):
        raise ContractError("tag and telemetry row counts differ")
    optional_failure_counts = _optional_failure_counts(rows, telemetry)
    tagged = [row for row in rows if row.get("status") == "tagged"]
    rejected = [row for row in rows if row.get("status") == "rejected"]
    unique = _unique_geometry(tagged)
    unique_rows = list(unique.values())
    partner_qualified = _partner_qualified_containers(unique)
    capacities = {
        "leaning": sum(row["stable_standing"]["eligible"] for row in unique_rows),
        "stacking": sum(row["stack_provider"]["eligible"] for row in unique_rows),
        "containing": len(partner_qualified),
        "piled": len(unique_rows),
        "touching": len(unique_rows),
    }
    raw_share, corrected_share = _quota(capacities)
    projected_scenes = _projected_scene_counts(corrected_share, 100_000)
    optional_skipped = sum(
        count
        for (tag, reason), count in optional_failure_counts.items()
        if tag == "stable_standing" and reason == "optional_tags_skipped_after_timeout"
    )
    tag_source_counts = {
        tag: sum(bool(row[tag]["eligible"]) for row in tagged) for tag in TAG_ORDER
    }
    tag_unique_counts = {
        tag: sum(bool(row[tag]["eligible"]) for row in unique_rows) for tag in TAG_ORDER
    }
    rejection_counts = Counter(row.get("failure_code", "missing_failure_code") for row in rejected)
    partition_counts = Counter(row["partition"] for row in rows)
    tagged_partition_counts = Counter(row["partition"] for row in tagged)
    overlap_counts = Counter(
        tuple(tag for tag in TAG_ORDER[1:] if row[tag]["eligible"])
        for row in unique_rows
    )
    elapsed = [float(row["elapsed_seconds"]) for row in telemetry]
    attempt_dispositions = Counter(
        attempt["disposition"] for row in telemetry for attempt in row["attempts"]
    )
    run_summary = json.loads((output_root / "run-summary.json").read_bytes())
    run_identity = json.loads((output_root / "run-identity.json").read_bytes())
    if run_summary.get("item_count") != len(rows):
        raise ContractError("run summary item count differs from tag results")
    membership_count = int(run_summary["membership_count"])
    if not 0 < len(rows) <= membership_count:
        raise ContractError("report checkpoint is outside the frozen membership")
    is_final = len(rows) == membership_count
    checkpoint_label = (
        f"{len(rows) // 1000}K" if len(rows) % 1000 == 0 else f"{len(rows):,}"
    )
    throughput = run_summary.get("throughput_fresh_items_per_second")
    throughput_text = (
        "resume-only (no fresh items)"
        if throughput is None
        else f"{float(throughput):.2f} objects/s"
    )

    lines = [
        f"# COMOB-v2 Renewed Tagging — {checkpoint_label} "
        f"{'Final' if is_final else 'Checkpoint'}",
        "",
        (
            "> **상태: 100K tagging complete — quota diagnostic.**"
            if is_final
            else "> **상태: cumulative diagnostic checkpoint — not final.**"
        ),
        (
            "> 전체 frozen membership의 tagging은 끝났지만 최종 quota와 scene generation은 별도 승인 대상이다."
            if is_final
            else f"> 동일 frozen membership의 {len(rows):,}/{membership_count:,} prefix를 집계했다."
        ),
        "",
        "## 1. 한눈에 보는 결과",
        "",
        f"- 입력: **{len(rows):,}**",
        f"- tagged general objects: **{len(tagged):,}** ({len(tagged) / len(rows):.2%})",
        f"- rejected: **{len(rejected):,}** ({len(rejected) / len(rows):.2%})",
        f"- unique geometry: **{len(unique):,}**",
        f"- optional tag timeout fallback: **{optional_skipped:,}** tagged rows",
        f"- wall time: **{float(run_summary['elapsed_seconds']) / 60:.2f} min**",
        f"- throughput: **{throughput_text}**",
        f"- workers: **{run_summary['worker_count']}**",
        "",
        "### Essential tag pool",
        "",
        "| tag | source rows | unique geometry | unique / evaluated geometry |",
        "|---|---:|---:|---:|",
    ]
    evaluated_unique = len(unique) - sum(
        row["stable_standing"].get("reason") == "optional_tags_skipped_after_timeout"
        for row in unique_rows
    )
    for tag in TAG_ORDER:
        denominator = len(unique) if tag == "general_object" else evaluated_unique
        lines.append(
            f"| `{tag}` | {tag_source_counts[tag]:,} | {tag_unique_counts[tag]:,} | "
            f"{tag_unique_counts[tag] / max(1, denominator):.2%} |"
        )

    lines.extend(
        (
            "",
            "## 2. 판단 로직 요약",
            "",
            "- `general_object`: 이름/경로/category를 보지 않는다. finite referenced triangle과 양의 extent, simulation mass/inertia approximation, lightweight convex proxy만 요구한다. Open/non-manifold를 허용한다.",
            "- `stable_standing`: canonical source-up + bounded support-hull pose 최대 6개를 각각 single-object MuJoCo settle한다. quiet speed, ground contact, 1 mm penetration, 12° orientation drift, bounded XY drift를 모두 통과한 실제 quaternion을 witness로 저장한다.",
            "- `can_contain`: decoder-canonical **+Z 접근 / -Z 깊이 한 방향만** 64×64 top-surface basin으로 검사한다. 이름/PCA/옆면/뒤집힌 축은 사용하지 않는다. 이 tag는 broad unary candidate이며 payload fit은 보장하지 않는다.",
            "- `stack_provider`: convex proxy의 nondegenerate 외부 face를 방향 중복 제거해 최대 6개 surface witness로 남긴다. 큰 평면·watertight·CoACD는 hard gate가 아니다.",
            "",
            "## 3. Source 및 rejection",
            "",
            "| partition | input | tagged |",
            "|---|---:|---:|",
        )
    )
    for partition in sorted(partition_counts):
        lines.append(
            f"| `{partition}` | {partition_counts[partition]:,} | {tagged_partition_counts[partition]:,} |"
        )
    lines.extend(("", "### Rejection reason", "", "| reason | count |", "|---|---:|"))
    for reason, count in rejection_counts.most_common():
        lines.append(f"| `{reason}` | {count:,} |")
    lines.extend(
        (
            "",
            "Payload missing은 다운로드되지 않은 source로 간주해 skip한다. `unexpected_*`, serialization invariant failure가 있으면 정상 data rejection과 구분해 확인해야 한다.",
            "",
            "### Optional tag implementation/time-budget failure",
            "",
            "아래 값은 geometry negative가 아니다. Detector 오류와 timeout fallback을 tag별로 별도 집계했다.",
            "",
            "| tag | reason | count |",
            "|---|---|---:|",
        )
    )
    if optional_failure_counts:
        for (tag, reason), count in sorted(optional_failure_counts.items()):
            lines.append(f"| `{tag}` | `{reason}` | {count:,} |")
    else:
        lines.append("| — | — | 0 |")
    lines.extend(
        (
            "",
            "## 4. Tag overlap (unique geometry)",
            "",
            "| optional tag combination | count |",
            "|---|---:|",
        )
    )
    for combination, count in overlap_counts.most_common():
        label = " + ".join(combination) if combination else "none / optional skipped"
        lines.append(f"| `{label}` | {count:,} |")

    lines.extend(
        (
            "",
            "## 5. Category capacity 및 quota 진단",
            "",
            "Containing `E`는 can_contain 중 distinct general payload와 strict `max(scale)/min(scale) < 2` 및 aperture pre-fit이 실제로 가능한 container만 센다.",
            "",
            "| category | bottleneck capacity E | raw p | corrected q | q/p | projected 100K scenes |",
            "|---|---:|---:|---:|---:|---:|",
        )
    )
    for category in CATEGORY_ORDER:
        ratio = corrected_share[category] / raw_share[category] if raw_share[category] else math.inf
        lines.append(
            f"| {category} | {capacities[category]:,} | {raw_share[category]:.2%} | "
            f"{corrected_share[category]:.2%} | {ratio:.3f} | {projected_scenes[category]:,} |"
        )
    lines.extend(
        (
            "",
            "- Piled와 Touching은 각각 20% cap을 적용했다.",
            "- 제거된 share는 Leaning/Stacking/Containing bottleneck capacity에 비례해 재분배했다.",
            "- corrected share의 40% cap과 `q/p ∈ [1/3, 3]`를 아래에서 audit한다.",
            "",
        )
    )
    audit_ok = math.isclose(
        sum(corrected_share.values()), 1.0, rel_tol=0.0, abs_tol=1e-12
    ) and sum(projected_scenes.values()) == 100_000 and all(
        corrected_share[name] <= 0.40 + 1e-12
        and (raw_share[name] == 0 or 1 / 3 <= corrected_share[name] / raw_share[name] <= 3)
        for name in CATEGORY_ORDER
    )
    lines.append(f"Quota audit: **{'PASS' if audit_ok else 'CONFLICT — do not freeze'}**")

    role_capacities = {
        "leaning": (
            ("reference", capacities["leaning"]),
            ("subject", len(unique)),
        ),
        "stacking": (
            ("provider", capacities["stacking"]),
            ("top", len(unique)),
        ),
        "containing": (
            ("container", capacities["containing"]),
            ("payload", len(unique)),
        ),
        "piled": (("member", len(unique)),),
        "touching": (("member", len(unique)),),
    }
    role_slots = {
        "leaning": (projected_scenes["leaning"], projected_scenes["leaning"]),
        "stacking": (
            _cyclic_slot_count(projected_scenes["stacking"], (1, 2, 3, 4)),
            projected_scenes["stacking"],
        ),
        "containing": (
            projected_scenes["containing"],
            _cyclic_slot_count(projected_scenes["containing"], (1, 2, 3, 4)),
        ),
        "piled": (
            _cyclic_slot_count(projected_scenes["piled"], (3, 4, 5)),
        ),
        "touching": (2 * projected_scenes["touching"],),
    }
    lines.extend(
        (
            "",
            "### 100K ideal least-used reuse projection",
            "",
            "아래 값은 10K pool을 100K scene quota에 균등 least-used scheduling한다고 가정한 diagnostic estimate다. 실제 production reuse나 최종 승인이 아니다.",
            "",
            "| category-role | eligible unique | projected slots | covered | zero-use | p50 | p95 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for category in CATEGORY_ORDER:
        for (role, capacity), slots in zip(
            role_capacities[category], role_slots[category], strict=True
        ):
            reuse = _balanced_reuse(capacity, slots)
            values = [reuse[name] for name in ("p50", "p95", "maximum")]
            rendered = ["n/a" if value is None else f"{value:,}" for value in values]
            lines.append(
                f"| {category}-{role} | {capacity:,} | {slots:,} | "
                f"{reuse['covered']:,} | {reuse['zero_use']:,} | "
                f"{rendered[0]} | {rendered[1]} | {rendered[2]} |"
            )

    lines.extend(
        (
            "",
            "## 6. Worker/속도 진단",
            "",
            f"- item elapsed p50 / p95 / max: {statistics.median(elapsed):.3f} / {_percentile(elapsed, 0.95):.3f} / {max(elapsed):.3f} s",
            f"- attempt dispositions: `{dict(attempt_dispositions)}`",
            f"- implementation version: `{run_identity['implementation_version']}`",
            f"- run identity: `{run_identity['run_identity_sha256']}`",
            "",
            "## 7. 절대 경로 예시",
            "",
        )
    )

    examples = {
        "general_object positive": _select_examples(tagged, lambda row: row["general_object"]["eligible"]),
        "stable_standing positive": _select_examples(tagged, lambda row: row["stable_standing"]["eligible"]),
        "stable_standing geometry negative": _select_examples(
            tagged,
            lambda row: row["stable_standing"].get("reason") == "no_bounded_stable_settle",
        ),
        "can_contain positive": _select_examples(tagged, lambda row: row["can_contain"]["eligible"]),
        "can_contain geometry negative": _select_examples(
            tagged,
            lambda row: row["can_contain"].get("reason") == "no_canonical_top_cavity",
        ),
        "stack_provider positive": _select_examples(tagged, lambda row: row["stack_provider"]["eligible"]),
    }
    for title, example_rows in examples.items():
        lines.extend((f"### {title}", ""))
        if not example_rows:
            lines.append("- 해당 checkpoint에 예시 없음")
        for row in example_rows:
            task = task_map[row["item_id"]]
            lines.append(
                f"- `{row['item_id']}` (`{row['partition']}`): "
                f"`{_source_locator(task, trellis_roots, front_root)}`"
            )
        lines.append("")

    category_predicates = {
        "leaning": lambda row: row["stable_standing"]["eligible"],
        "stacking": lambda row: row["stack_provider"]["eligible"],
        "containing": lambda row: row["general_object"]["surface_equivalence_id"]
        in partner_qualified,
        "piled": lambda row: row["general_object"]["eligible"],
        "touching": lambda row: row["general_object"]["eligible"],
    }
    lines.extend(("## 8. Category bottleneck object 예시", ""))
    for category in CATEGORY_ORDER:
        lines.extend((f"### {category}", ""))
        for row in _select_examples(tagged, category_predicates[category]):
            lines.append(
                f"- `{row['item_id']}`: `"
                f"{_source_locator(task_map[row['item_id']], trellis_roots, front_root)}`"
            )
        lines.append("")

    gate_lines = (
        (
            "1. 이 보고서의 exact E/p/q와 tag별 object pool을 검수한다.",
            "2. 최종 quota는 사용자 승인 후에만 고정한다.",
            "3. 그 승인 전에는 production scene generation을 시작하지 않는다.",
        )
        if is_final
        else (
            f"1. 이 보고서는 frozen 100K identity의 누적 {checkpoint_label} prefix다.",
            "2. 같은 identity/output root로 다음 10K boundary를 resume할 수 있다.",
            "3. 최종 quota와 production scene generation은 100K 완료 후 별도 승인 대상이다.",
        )
    )
    lines.extend(("## 9. 현재 gate 이후", "", *gate_lines, ""))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "capacities": capacities,
        "corrected_share": corrected_share,
        "input_count": len(rows),
        "partner_qualified_containers": len(partner_qualified),
        "optional_failure_counts": {
            f"{tag}:{reason}": count
            for (tag, reason), count in sorted(optional_failure_counts.items())
        },
        "rejected_count": len(rejected),
        "tagged_count": len(tagged),
        "unique_geometry_count": len(unique),
    }


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag-results", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("tagging_renewal_statistic.md"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--front-root", type=Path, required=True)
    parser.add_argument("--trellis-root", action="append", default=[])
    args = parser.parse_args()
    tasks = tagging_pipeline.load_tasks(
        args.manifest, args.front_groups, sample_membership_path=args.membership
    )
    roots = tuple(Path(value) for value in args.trellis_root) or tuple(
        Path(value) for value in tagging_pipeline.DEFAULT_TRELLIS_ROOTS
    )
    summary = write_report(
        tag_results=args.tag_results,
        output_root=args.output_root,
        report_path=args.report,
        tasks=tasks,
        trellis_roots=roots,
        front_root=args.front_root,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
