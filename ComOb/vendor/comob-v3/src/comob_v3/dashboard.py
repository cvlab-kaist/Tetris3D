"""Self-contained run statistics dashboard."""

from __future__ import annotations

import html
from typing import Any, Iterable


def _text(value: Any) -> str:
    return html.escape(str(value))


def _number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return _text(value)


def _percent(value: Any) -> str:
    return "—" if value is None else f"{100.0 * float(value):.2f}%"


def _percentage_points(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):+.2f} pp"


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    head = "".join(f"<th>{_text(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _distribution_rows(name: str, row: dict[str, Any]) -> list[list[str]]:
    if not row or not row.get("count"):
        return [[_text(name), "0", "—", "—", "—", "—", "—"]]
    return [[
        _text(name),
        _number(row.get("count")),
        _number(row.get("minimum")),
        _number(row.get("p25")),
        _number(row.get("median")),
        _number(row.get("p75")),
        _number(row.get("maximum")),
    ]]


def render_dashboard(
    record: dict[str, Any], *, gallery_href: str = "class-gallery/index.html"
) -> bytes:
    """Render one portable dashboard from an in-progress or final progress record."""

    interactions = tuple(record.get("accepted_per_category", {}).keys())
    accepted = record.get("accepted_per_category", {})
    quotas = record.get("quota_per_category", {})
    attempts = record.get("attempts_per_category", {})
    yields = record.get("yield_per_category", {})
    category_rows = [
        [
            _text(name),
            _number(accepted.get(name, 0)),
            _number(quotas.get(name, 0)),
            _number(attempts.get(name, 0)),
            _percent(yields.get(name, 0.0)),
        ]
        for name in interactions
    ]

    corpus = record.get("corpus_statistics", {})
    primitive_plan = record.get("primitive_kind_plan", {})
    interaction_plan = primitive_plan.get("interactions", {})
    primitive_rows: list[list[str]] = []
    live_primitive = record.get("primitive_kind_by_interaction", {})
    for interaction in dict.fromkeys((*interactions, *interaction_plan, *live_primitive)):
        kinds = live_primitive.get(interaction, {})
        planned_kinds = interaction_plan.get(interaction, {}).get(
            "primary_counts", {}
        )
        for kind in sorted(set(kinds) | set(planned_kinds)):
            values = kinds.get(kind, {})
            primitive_rows.append(
                [
                    _text(interaction),
                    _text(kind),
                    _number(values.get("planned_primary_count")),
                    _percent(values.get("planned_primary_share")),
                    _number(values.get("attempts", 0)),
                    _percent(values.get("attempt_share")),
                    _number(values.get("accepted", 0)),
                    _percent(values.get("accepted_share")),
                    _percentage_points(
                        values.get("accepted_minus_planned_share")
                    ),
                    _percent(values.get("accept_rate", 0.0)),
                ]
            )

    scene_counts_by_interaction = corpus.get("primitive_kind_scene_counts", {})
    member_counts_by_interaction = corpus.get("primitive_kind_member_counts", {})
    composition_rows: list[list[str]] = []
    balance_rows: list[list[str]] = []
    for interaction in dict.fromkeys(
        (
            *interactions,
            *interaction_plan,
            *scene_counts_by_interaction,
            *member_counts_by_interaction,
        )
    ):
        scene_counts = scene_counts_by_interaction.get(interaction, {})
        member_counts = member_counts_by_interaction.get(interaction, {})
        planned_counts = interaction_plan.get(interaction, {}).get(
            "primary_counts", {}
        )
        scene_total = sum(int(value) for value in scene_counts.values())
        member_total = sum(int(value) for value in member_counts.values())
        for kind in sorted(set(planned_counts) | set(scene_counts) | set(member_counts)):
            scene_count = int(scene_counts.get(kind, 0))
            member_count = int(member_counts.get(kind, 0))
            composition_rows.append(
                [
                    _text(interaction),
                    _text(kind),
                    _number(scene_count),
                    _percent(scene_count / scene_total if scene_total else None),
                    _number(member_count),
                    _percent(member_count / member_total if member_total else None),
                ]
            )
        planned_shares = interaction_plan.get(interaction, {}).get(
            "primary_shares", {}
        )
        planned_max = max(planned_shares.values(), default=None)
        accepted_max = (
            max(int(value) for value in scene_counts.values()) / scene_total
            if scene_total and scene_counts
            else None
        )
        balance_rows.append(
            [
                _text(interaction),
                _number(scene_total),
                _number(len(scene_counts)),
                _number(len(planned_counts)),
                _percent(planned_max),
                _percent(accepted_max),
                _percentage_points(
                    accepted_max - planned_max
                    if accepted_max is not None and planned_max is not None
                    else None
                ),
            ]
        )

    failure_rows: list[list[str]] = []
    for interaction, reasons in record.get(
        "failure_reasons_per_category", {}
    ).items():
        for reason, count in reasons.items():
            failure_rows.append(
                [_text(interaction), _text(reason), _number(count)]
            )

    containing = corpus.get("containing", {})
    distribution_rows: list[list[str]] = []
    distribution_rows += _distribution_rows(
        "U5 sampled object/aperture ratio",
        containing.get("sampled_object_aperture_ratio", {}),
    )
    distribution_rows += _distribution_rows(
        "U5 final object/aperture ratio",
        containing.get("final_object_aperture_ratio", {}),
    )
    distribution_rows += _distribution_rows(
        "U5 insertion depth fraction",
        containing.get("insertion_depth_fraction", {}),
    )
    distribution_rows += _distribution_rows(
        "lean tilt degrees", corpus.get("accepted_lean_tilt_degrees", {})
    )

    placement_rows = [
        [_text(name), _number(count)]
        for name, count in containing.get("placement_bucket_counts", {}).items()
    ]
    ring = corpus.get("piled_ring_mixture", {})
    planned_ring_counts = primitive_plan.get("piled_ring_mode_counts", {})
    planned_ring_shares = primitive_plan.get("piled_ring_mode_shares", {})
    accepted_ring_counts = ring.get("mode_counts", {})
    accepted_ring_total = sum(int(value) for value in accepted_ring_counts.values())
    ring_mode_rows = [
        [
            _text(name),
            _number(planned_ring_counts.get(name, 0)),
            _percent(planned_ring_shares.get(name)),
            _number(accepted_ring_counts.get(name, 0)),
            _percent(
                int(accepted_ring_counts.get(name, 0)) / accepted_ring_total
                if accepted_ring_total
                else None
            ),
        ]
        for name in sorted(set(planned_ring_counts) | set(accepted_ring_counts))
    ]
    ring_combination_rows = [
        [_text(name), _number(count)]
        for name, count in ring.get("kind_combination_counts", {}).items()
    ]

    stage = record.get("stage_timing", {})
    totals = stage.get("total_seconds", {})
    counts = stage.get("counts", {})
    means = stage.get("mean_seconds", {})
    stage_rows = [
        [_text(name), _number(seconds), "total CPU-s"]
        for name, seconds in totals.items()
    ] + [
        [_text(name), _number(count), "count"] for name, count in counts.items()
    ] + [
        [_text(name), _number(seconds, 6), "mean s"]
        for name, seconds in means.items()
    ]

    coverage = record.get("coverage_audit", {})
    scheduler = record.get("scheduler", {})
    terminal = bool(record.get("terminal"))
    status = (
        "complete"
        if record.get("complete")
        else str(record.get("terminal_status", "stopped"))
        if terminal
        else "running"
    )
    refresh = "" if record.get("complete") or terminal else "<meta http-equiv='refresh' content='30'>"
    elapsed = float(record.get("elapsed_seconds", 0.0))
    eta = record.get("remaining_seconds")
    headline = (
        f"{_number(record.get('accepted', 0))} / {_number(record.get('target_scenes', 0))}"
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>COMOB-v3 run dashboard</title>
<style>
:root{{--bg:#eef2f7;--card:#fff;--ink:#172033;--muted:#5a687b;--line:#d5dde8;--blue:#2367ad;--ok:#177245}}
*{{box-sizing:border-box}} body{{margin:0;padding:24px;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}}
header{{display:flex;gap:18px;align-items:flex-end;justify-content:space-between;flex-wrap:wrap}} h1{{margin:0}} h2{{font-size:17px;margin:0 0 12px}}
.sub{{color:var(--muted);margin-top:5px}} .pill{{display:inline-block;border-radius:999px;padding:5px 10px;background:#dbeafe;color:#174f8a;font-weight:700}}
.pill.complete{{background:#dcfce7;color:var(--ok)}} .hero{{font-size:30px;font-weight:750}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;margin-top:18px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:15px;box-shadow:0 2px 8px #23354d10}} .wide{{grid-column:1/-1}}
.scroll{{overflow:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}} th,td{{padding:7px 9px;border-bottom:1px solid #e7ecf2;text-align:right;white-space:nowrap}} th{{background:#f7f9fc;color:#425168}} th:first-child,td:first-child{{text-align:left}}
code{{font-size:12px;overflow-wrap:anywhere}} a{{color:var(--blue)}} dl{{display:grid;grid-template-columns:max-content 1fr;gap:7px 12px;margin:0}} dt{{color:var(--muted)}} dd{{margin:0;font-variant-numeric:tabular-nums}}
</style></head><body>
<header><div><h1>COMOB-v3 run dashboard</h1><div class="sub">self-contained snapshot · refreshes every 30s while running · <a href="{html.escape(gallery_href)}">class gallery</a></div></div>
<div><span class="pill {status}">{status}</span> <span class="hero">{headline}</span></div></header>
<div class="grid">
<section><h2>Run</h2><dl><dt>elapsed</dt><dd>{elapsed / 60.0:.2f} min</dd><dt>ETA</dt><dd>{'—' if eta is None else f'{float(eta) / 60.0:.2f} min'}</dd><dt>accepted/h</dt><dd>{_number(record.get('accepted_per_hour', 0.0), 1)}</dd><dt>attempts/h</dt><dd>{_number(record.get('attempts_per_hour', 0.0), 1)}</dd><dt>workers</dt><dd>{_number(record.get('worker_count', 0))}</dd><dt>in-flight units</dt><dd>{_number(record.get('in_flight_work_units', 0))}</dd></dl></section>
<section><h2>Coverage & identity</h2><dl><dt>objects</dt><dd>{_number(coverage.get('distinct_objects', 0))}</dd><dt>cells</dt><dd>{_number(coverage.get('distinct_cells', 0))} / {_number(record.get('target_cells', 0))}</dd><dt>coverage pass</dt><dd>{_text(coverage.get('passed', False))}</dd><dt>digest</dt><dd><code>{_text(record.get('accepted_records_sha256', ''))}</code></dd></dl></section>
<section class="wide"><h2>Category yield</h2>{_table(('interaction','accepted','quota','attempts','accept rate'), category_rows)}</section>
<section class="wide"><h2>Primitive plan vs live results</h2><div class="sub">plan = seeded attempt-0 assignment; accepted share may move when a primary kind exhausts 20 attempts and falls back</div>{_table(('interaction','primitive','planned n','planned share','attempts','attempt share','accepted','accepted share','accepted − plan','accept rate'), primitive_rows)}</section>
<section class="wide"><h2>Accepted primitive composition</h2><div class="sub">scene = primary kind per accepted scene; member includes every scaffold member in mixed piled rings</div>{_table(('interaction','primitive','accepted scenes','scene share','accepted members','member share'), composition_rows)}</section>
<section class="wide"><h2>Primitive balance summary</h2>{_table(('interaction','accepted scenes','observed kinds','planned kinds','planned max share','accepted max share','max-share delta'), balance_rows)}</section>
<section class="wide"><h2>Failure taxonomy</h2>{_table(('interaction','failure','count'), failure_rows)}</section>
<section><h2>U5 placement buckets</h2>{_table(('bucket','count'), placement_rows)}</section>
<section><h2>Piled ring mode balance</h2>{_table(('mode','planned n','planned share','accepted n','accepted share'), ring_mode_rows)}</section>
<section><h2>Piled accepted combinations</h2><div class="sub">accepted mixed share {_percent(ring.get('mixed_share', 0.0))}</div>{_table(('combination','count'), ring_combination_rows)}</section>
<section class="wide"><h2>Continuous distributions</h2>{_table(('metric','n','min','p25','median','p75','max'), distribution_rows)}</section>
<section class="wide"><h2>Stage time & throughput</h2>{_table(('metric','value','unit'), stage_rows)}</section>
<section class="wide"><h2>Async scheduler</h2><dl>{''.join(f'<dt>{_text(key)}</dt><dd>{_text(value)}</dd>' for key,value in scheduler.items())}</dl></section>
</div></body></html>"""
    return page.encode("utf-8")
